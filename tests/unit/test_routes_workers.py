"""jobd.broker.routes.workers: /heartbeat, /workers, DELETE /workers/{host},
/next-job and /gpu-holders, driven through the real app on a real SQLite file.

The two race tests pin one request at a chosen SQL statement (a
`before_cursor_execute` hook on the app's own engine) and commit a second
writer in the gap, so they reproduce the interleaving on every run instead of
hoping a stress loop hits it.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, select

from jobd.db import Job, Worker

HB = {"free_vram_gb": 0, "unregistered_vram_gb": 0, "free_ram_gb": 8, "idle_cpus": 4}


def _hb(host: str, **extra) -> dict:
    return {
        "host": host,
        **HB,
        "arch": "x86_64",
        "os": "linux",
        "gpu": False,
        "tags": [],
        "host_aliases": [],
        **extra,
    }


def _set_state(app, host: str, state: str) -> None:
    with app.state.SessionLocal() as s:
        s.execute(Worker.__table__.update().where(Worker.host == host).values(state=state))
        s.commit()


def _worker(app, host: str) -> Worker | None:
    with app.state.SessionLocal() as s:
        return s.execute(select(Worker).where(Worker.host == host)).scalar_one_or_none()


def _db_path(app) -> str:
    path = app.state.engine.url.database
    assert path, "these tests need a file-backed SQLite database"
    return path


def _run_paused(
    app, match: Callable[[str], bool], request: Callable[[], object], gap: Callable[[], None]
):
    """Start `request`, hold it before its first SQL statement matching `match`,
    run `gap` while it waits, then let it finish. Returns what `request`
    returned, or raises what it raised.

    A held statement has not run yet, and pysqlite opens its transaction inside
    cursor.execute, so a request held at its first write holds no lock."""
    reached = threading.Event()
    go = threading.Event()
    fired = threading.Lock()
    state = {"fired": False}

    def hook(conn, cursor, statement, parameters, context, executemany):
        with fired:
            if state["fired"] or not match(statement):
                return
            state["fired"] = True
        reached.set()
        assert go.wait(30), "paused statement was never released"

    event.listen(app.state.engine, "before_cursor_execute", hook)
    result: list[object] = []

    def run() -> None:
        try:
            result.append(request())
        except BaseException as e:  # noqa: BLE001 - re-raised below
            result.append(e)

    t = threading.Thread(target=run)
    try:
        t.start()
        assert reached.wait(30), "the request never reached the statement to pause at"
        gap()
    finally:
        go.set()
        t.join(30)
        event.remove(app.state.engine, "before_cursor_execute", hook)
    assert not t.is_alive()
    if isinstance(result[0], BaseException):
        raise result[0]
    return result[0]


def _sql_is(verb: str, table: str) -> Callable[[str], bool]:
    def match(sql: str) -> bool:
        s = " ".join(sql.split()).upper()
        return s.startswith(verb) and f" {table.upper()} " in f"{s} "

    return match


# --------------------------------------------------------------------------
# DELETE /workers/{host}: "refuse an online worker" must hold at the delete.
# --------------------------------------------------------------------------


def test_delete_refuses_a_worker_that_came_back_online_mid_request(app):
    """The endpoint read the row, saw it offline, and then deleted it by id. A
    heartbeat that committed in between brought the worker back online, and
    the delete removed the row of a live worker anyway, the one thing its 409
    promises never to do (an agent reaches this through jobd_worker_delete)."""
    client = TestClient(app)
    assert client.post("/heartbeat", json=_hb("comeback")).status_code == 200
    _set_state(app, "comeback", "offline")

    def heartbeat_lands() -> None:
        r = client.post("/heartbeat", json=_hb("comeback"))
        assert r.status_code == 200, r.text

    r = _run_paused(
        app,
        _sql_is("DELETE", "workers"),
        lambda: client.delete("/workers/comeback"),
        heartbeat_lands,
    )
    assert r.status_code == 409, r.text
    assert "online" in r.json()["detail"]
    w = _worker(app, "comeback")
    assert w is not None and w.state == "online"

    # Positive control: once the worker is offline again, the same call deletes.
    _set_state(app, "comeback", "offline")
    r = client.delete("/workers/comeback")
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "deleted": "comeback"}
    assert _worker(app, "comeback") is None


@pytest.mark.parametrize("state", ["offline", "stale"])
def test_delete_removes_any_worker_that_is_not_online(app, state):
    client = TestClient(app)
    client.post("/heartbeat", json=_hb("gone"))
    client.post("/heartbeat", json=_hb("keep"))
    _set_state(app, "gone", state)
    r = client.delete("/workers/gone")
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "deleted": "gone"}
    assert _worker(app, "gone") is None
    # Only the named host goes.
    assert _worker(app, "keep") is not None


def test_delete_answers_404_for_unknown_and_409_for_online(app):
    client = TestClient(app)
    r = client.delete("/workers/nobody")
    assert r.status_code == 404
    assert r.json()["detail"] == "no such worker: nobody"

    client.post("/heartbeat", json=_hb("live"))
    r = client.delete("/workers/live")
    assert r.status_code == 409
    assert "'live' is online" in r.json()["detail"]
    assert _worker(app, "live") is not None


# --------------------------------------------------------------------------
# POST /heartbeat: a delete that lands mid-heartbeat must not make it a 500.
# --------------------------------------------------------------------------


def _registered(tmp_path, host: str) -> int:
    rows = [json.loads(x) for x in (tmp_path / "logs" / "events.jsonl").read_text().splitlines()]
    return sum(
        1 for x in rows if x["event"] == "worker_registered" and x["payload"]["host"] == host
    )


def test_heartbeat_survives_a_delete_racing_its_update(app, tmp_path):
    """The heartbeat read the worker row, then updated the object it got back.
    A delete of the (offline) worker that committed in between left the update
    matching no row: the ORM raised StaleDataError, the heartbeat was a 500,
    and the returning worker stayed unregistered until its next beat.

    The heartbeat is held before its UPDATE of the workers table while another
    connection, refusing to wait, tries to delete the row. The heartbeat's
    register INSERT already holds the write lock, so the delete is locked out
    and runs only after the heartbeat commits. (On the old code the delete
    lands in the gap and the heartbeat raises StaleDataError out of
    `_run_paused`.)"""
    client = TestClient(app)
    assert client.post("/heartbeat", json=_hb("flappy")).status_code == 200
    _set_state(app, "flappy", "offline")
    gap: list[str] = []

    def operator_deletes_it() -> None:
        conn = sqlite3.connect(_db_path(app), timeout=0)
        try:
            n = conn.execute("DELETE FROM workers WHERE host = ?", ("flappy",)).rowcount
            conn.commit()
            gap.append(f"deleted {n}")
        except sqlite3.OperationalError as e:
            assert "locked" in str(e), e
            gap.append("locked out")
        finally:
            conn.close()

    r = _run_paused(
        app,
        _sql_is("UPDATE", "workers"),
        lambda: client.post("/heartbeat", json=_hb("flappy", idle_cpus=7)),
        operator_deletes_it,
    )
    assert gap == ["locked out"]
    assert r.status_code == 200, r.text
    w = _worker(app, "flappy")
    assert w is not None and w.state == "online" and w.idle_cpus == 7
    assert _registered(tmp_path, "flappy") == 1
    # Positive control: the delete is ordered, not refused. Once this heartbeat
    # has committed, the same delete of the (again offline) worker goes through.
    _set_state(app, "flappy", "offline")
    operator_deletes_it()
    assert gap[-1] == "deleted 1"
    assert _worker(app, "flappy") is None


def test_heartbeat_whose_report_update_matches_no_row_fails_loud(app):
    """The report UPDATE is keyed on the host and assumed to match the row the
    register INSERT just made or found. If it matches none (the row went
    between the two statements, which SQLite's write lock prevents but nothing
    else enforces), the heartbeat must not answer 200 with nothing stored:
    it raises, and the transaction, the vanished row included, rolls back.

    The row is removed on the heartbeat's own connection, inside its
    transaction, just before the UPDATE: the state a broken lock would leave,
    reached without one."""
    client = TestClient(app)
    assert client.post("/heartbeat", json=_hb("vanish", idle_cpus=1)).status_code == 200
    fired: list[bool] = []

    def drop_row_first(conn, cursor, statement, parameters, context, executemany):
        if not fired and _sql_is("UPDATE", "workers")(statement):
            fired.append(True)
            cursor.connection.execute("DELETE FROM workers WHERE host = ?", ("vanish",))

    event.listen(app.state.engine, "before_cursor_execute", drop_row_first)
    try:
        with pytest.raises(RuntimeError, match="matched 0 rows"):
            client.post("/heartbeat", json=_hb("vanish", idle_cpus=7))
    finally:
        event.remove(app.state.engine, "before_cursor_execute", drop_row_first)
    assert fired == [True]
    # Nothing of the failed heartbeat was committed: the row is back as it was.
    w = _worker(app, "vanish")
    assert w is not None and w.idle_cpus == 1
    # Positive control: the same heartbeat with the row left alone is stored.
    assert client.post("/heartbeat", json=_hb("vanish", idle_cpus=7)).status_code == 200
    w = _worker(app, "vanish")
    assert w is not None and w.idle_cpus == 7


def test_heartbeat_updates_an_existing_row_without_re_registering(app, tmp_path):
    """Positive control: with no delete in the way, a repeat heartbeat updates
    the one row in place and registers nothing."""
    client = TestClient(app)
    client.post("/heartbeat", json=_hb("steady", idle_cpus=1, in_flight_pids={"5": [55]}))
    _set_state(app, "steady", "offline")
    r = client.post("/heartbeat", json=_hb("steady", idle_cpus=9))
    assert r.status_code == 200, r.text
    with app.state.SessionLocal() as s:
        rows = s.execute(select(Worker).where(Worker.host == "steady")).scalars().all()
    assert len(rows) == 1
    assert (rows[0].state, rows[0].idle_cpus) == ("online", 9)
    # A beat that omits the inventory leaves the stored one alone.
    assert json.loads(rows[0].in_flight_pids_json) == {"5": [55]}
    assert _registered(tmp_path, "steady") == 1


def test_heartbeat_after_a_delete_registers_the_host_again(app, tmp_path):
    client = TestClient(app)
    client.post("/heartbeat", json=_hb("again"))
    _set_state(app, "again", "offline")
    assert client.delete("/workers/again").status_code == 200
    r = client.post("/heartbeat", json=_hb("again"))
    assert r.status_code == 200, r.text
    assert _worker(app, "again") is not None
    assert _registered(tmp_path, "again") == 2


# --------------------------------------------------------------------------
# GET /workers
# --------------------------------------------------------------------------


def test_list_workers_reports_what_the_last_heartbeat_said(app):
    client = TestClient(app)
    client.post(
        "/heartbeat",
        json=_hb(
            "box",
            host_aliases=["box.lan", "any"],
            tags=["cuda", "cuda-24gb"],
            mount_roots=["/home", "/data"],
            gpu=True,
            free_vram_gb=20.5,
            max_concurrent=3,
            running=2,
            version="9.9.9",
        ),
    )
    client.post("/heartbeat", json=_hb("box", tags=["cuda"], gpu=True, version=None))
    rows = client.get("/workers").json()
    assert len(rows) == 1
    row = rows[0]
    assert row["host"] == "box"
    assert row["tags"] == ["cuda"]
    assert row["host_aliases"] == []
    # The second beat sent no mount roots, so none are claimed any more.
    assert row["mount_roots"] == []
    assert row["max_concurrent"] == 1 and row["running"] == 0
    # A worker that stops reporting a version reads as one that has none.
    assert row["version"] is None
    assert row["state"] == "online"
    assert row["last_heartbeat"].endswith(("Z", "+00:00"))


# --------------------------------------------------------------------------
# POST /next-job
# --------------------------------------------------------------------------


def _submit(client: TestClient, cwd: str = "/tmp", **extra) -> int:
    r = client.post("/submit", json={"cmd": ["true"], "cwd": cwd, "project": "project-a", **extra})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_next_job_uses_the_registered_mount_roots_over_the_query(app):
    client = TestClient(app)
    client.post("/heartbeat", json=_hb("covered", mount_roots=["/tmp"]))
    client.post("/heartbeat", json=_hb("rooted", mount_roots=["/srv"]))
    jid = _submit(client, cwd="/tmp")
    # The query claims /tmp, but the registered worker said /srv: not offered.
    r = client.post("/next-job", json={"host": "rooted", **HB, "mount_roots": ["/tmp"]})
    assert r.status_code == 200 and r.json() is None
    # Positive control: a host whose registered roots cover the cwd gets it.
    r = client.post("/next-job", json={"host": "covered", **HB})
    assert r.json()["id"] == jid


def test_next_job_skips_a_job_held_by_not_before(app):
    client = TestClient(app)
    jid = _submit(client)
    with app.state.SessionLocal() as s:
        s.execute(
            Job.__table__.update()
            .where(Job.id == jid)
            .values(not_before=datetime.now(UTC) + timedelta(hours=1))
        )
        s.commit()
    assert client.post("/next-job", json={"host": "h", **HB}).json() is None
    with app.state.SessionLocal() as s:
        s.execute(
            Job.__table__.update()
            .where(Job.id == jid)
            .values(not_before=datetime.now(UTC) - timedelta(seconds=1))
        )
        s.commit()
    got = client.post("/next-job", json={"host": "h", **HB}).json()
    assert got["id"] == jid
    with app.state.SessionLocal() as s:
        job = s.get(Job, jid)
        assert job is not None and job.not_before is None and job.worker == "h"


def test_next_job_negative_wait_is_a_single_attempt(app):
    client = TestClient(app)
    r = client.post("/next-job", json={"host": "h", **HB, "wait_s": -5})
    assert r.status_code == 200 and r.json() is None
    jid = _submit(client)
    r = client.post("/next-job", json={"host": "h", **HB, "wait_s": -5})
    assert r.json()["id"] == jid


# --------------------------------------------------------------------------
# GET /gpu-holders
# --------------------------------------------------------------------------


def test_gpu_holders_skips_an_unreadable_inventory_and_attributes_the_rest(app, monkeypatch):
    from jobd import gpu_holder_probe
    from jobd.gpu_holder_probe import GpuHolder

    seen: list[set[int]] = []

    def fake_probe(known_pids: set[int]):
        seen.append(set(known_pids))
        return [
            GpuHolder(pid=p, gpu_id=0, mem_mb=1, source="nvml", known=p in known_pids)
            for p in (101, 202, 303)
        ]

    monkeypatch.setattr(gpu_holder_probe, "probe_gpu_holders", fake_probe)
    client = TestClient(app)
    client.post("/heartbeat", json=_hb("good", in_flight_pids={"7": [101]}))
    client.post("/heartbeat", json=_hb("bad", in_flight_pids={"8": [202]}))
    with app.state.SessionLocal() as s:
        s.execute(
            Worker.__table__.update().where(Worker.host == "bad").values(in_flight_pids_json="{")
        )
        s.commit()
    rows = {r["pid"]: r for r in client.get("/gpu-holders").json()}
    assert seen[-1] == {101}
    assert (rows[101]["job_id"], rows[101]["worker"], rows[101]["known"]) == (7, "good", True)
    assert (rows[202]["job_id"], rows[202]["worker"], rows[202]["known"]) == (None, None, False)

    # ?host= scopes attribution to one worker's inventory.
    rows = {r["pid"]: r for r in client.get("/gpu-holders", params={"host": "bad"}).json()}
    assert seen[-1] == set()
    assert rows[101]["job_id"] is None
