"""`/jobs/{id}/refuse-admission`, every branch, on a frozen clock with each event read back whole.

The nightly mutation run (issue #189) left 160 mutants of
`jobd.broker.admission.refuse_admission` alive: event fields no test read back, the
dispatch-seq fence, the cwd branch's requeue values, and both CAS outcomes no test
reached ("lost" to a concurrent write, "cancelled" by a cancel that lands mid-request).

- `admission.datetime.now(UTC)` returns `T`; `now()` without a zone returns a
  different time, so a write stamped from the wrong clock is caught.
- A concurrent `/complete` is committed from another connection just before the
  route's first UPDATE, while it holds no write lock.
- A cancel that lands between the route's own cancel check and its requeue is
  written on the route's connection. SQLite's write lock rules that interleaving
  out; on a server database at READ COMMITTED (`JOBD_DB_URL` takes any SQLAlchemy
  URL) a cancel committed between the two statements is visible to the second.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import datetime, timedelta

import pytest
from sqlalchemy import event, select, update

from jobd.broker import admission
from jobd.db import Job
from jobd.events import EVENTS_FILENAME

T = datetime(2026, 6, 1, 12, 0, 0)  # admission's now(UTC), stored naive
LOCAL = T + timedelta(hours=5)  # what now() without a zone would stamp
OLD = datetime(2026, 5, 1, 8, 0, 0)
HONOR = "jobs.signal = ?"  # the WHERE of each pending-cancel check


class _FrozenClock(datetime):
    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        return T.replace(tzinfo=tz) if tz is not None else LOCAL


@pytest.fixture(autouse=True)
def _frozen(monkeypatch):
    monkeypatch.setattr(admission, "datetime", _FrozenClock)


@pytest.fixture
def logs_dir(tmp_path):
    return tmp_path / "logs"


def _worker(client, host, tags=()):
    r = client.post(
        "/heartbeat",
        json={
            "host": host,
            "free_vram_gb": 20,
            "unregistered_vram_gb": 0,
            "free_ram_gb": 30,
            "idle_cpus": 8,
            "mount_roots": ["/home"],
            "tags": list(tags),
        },
    )
    assert r.status_code == 200, r.text


def _assigned(client, host="desktop", **submit) -> int:
    body = {"cmd": ["true"], "cwd": "/home/u/p", "project": "p", **submit}
    r = client.post("/submit", json=body)
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    got = client.post(
        "/next-job",
        json={
            "host": host,
            "free_vram_gb": 30.0,
            "unregistered_vram_gb": 0.0,
            "free_ram_gb": 28.0,
            "idle_cpus": 10,
            "mount_roots": ["/home"],
            "tags": ["R"],
        },
    ).json()
    assert got is not None and got["id"] == jid and got["state"] == "assigned", got
    return jid


def _child(client, parent: int) -> int:
    r = client.post(
        "/submit",
        json={"cmd": ["true"], "cwd": "/home/u/c", "project": "c", "depends_on": [parent]},
    )
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _set(client, job_id: int, **values) -> None:
    with client.app.state.engine.begin() as conn:
        conn.execute(update(Job).where(Job.id == job_id).values(**values))


def _row(client, job_id: int) -> Job:
    with client.app.state.SessionLocal() as s:
        return s.execute(select(Job).where(Job.id == job_id)).scalar_one()


def _events(logs_dir, *names) -> list[dict]:
    path = logs_dir / EVENTS_FILENAME
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    for r in rows:
        r.pop("ts")
    return [r for r in rows if r["event"] in names]


def _event(name, job_id, project, **payload) -> dict:
    return {
        "source": "broker",
        "event": name,
        "job_id": job_id,
        "project": project,
        "payload": payload,
    }


def _user_cancel(job_id) -> dict:
    return _event(
        "job_cancelled", job_id, "p", prior_state="assigned", by="user", via="refuse_admission"
    )


def _cascade(child, parent, parent_state) -> dict:
    return _event(
        "job_cancelled",
        child,
        "c",
        prior_state="queued",
        by="cascade",
        parent_job=parent,
        parent_state=parent_state,
    )


def _cwd_refused(job_id) -> dict:
    return _event("cwd_refused", job_id, "p", worker="desktop", cwd="/home/u/p")


def _before_update(client, nth: int, sql: str, job_id: int, *, other_connection: bool) -> list:
    """Run `sql` (bound to `job_id`) just before the route's `nth` pending-cancel
    check. Returns a list that records that it fired."""
    hit: list = []
    seen = [0]
    engine = client.app.state.engine

    def before(conn, cursor, statement, parameters, context, executemany):
        if hit or not statement.startswith("UPDATE jobs ") or HONOR not in statement:
            return
        seen[0] += 1
        if seen[0] < nth:
            return
        hit.append(statement)
        if other_connection:
            with contextlib.closing(sqlite3.connect(engine.url.database, timeout=0)) as other:
                with other:
                    other.execute(sql, (job_id,))
        else:
            cursor.connection.execute(sql, (job_id,))

    event.listen(engine, "before_cursor_execute", before)
    return hit


COMPLETE = "UPDATE jobs SET state = 'completed', exit_code = 0 WHERE id = ?"
CANCEL = "UPDATE jobs SET signal = 'cancel' WHERE id = ?"
GPU = {"required_gb": 8.0, "free_gb": 1.0}
CWD = {"reason": "cwd_missing", "cwd": "/home/u/p"}


def test_a_report_from_another_worker_or_an_earlier_claim_is_refused_by_name(client):
    _worker(client, "desktop")
    jid = _assigned(client)
    _set(client, jid, dispatch_seq=2)  # requeued and claimed again by the same host

    foreign = client.post(
        f"/jobs/{jid}/refuse-admission",
        json=GPU,
        headers={"X-Jobd-Worker": "ghost", "X-Jobd-Dispatch": "2"},
    )
    assert foreign.status_code == 409
    assert foreign.json()["detail"] == (
        f"job {jid} is owned by worker 'desktop', not 'ghost'; refusing stale admission refusal"
    )
    earlier = client.post(
        f"/jobs/{jid}/refuse-admission",
        json=GPU,
        headers={"X-Jobd-Worker": "desktop", "X-Jobd-Dispatch": "1"},
    )
    assert earlier.status_code == 409
    assert earlier.json()["detail"] == (
        f"job {jid} is on dispatch 2, not 1; refusing stale admission refusal from an earlier claim"
    )
    assert client.get(f"/jobs/{jid}").json()["state"] == "assigned"

    current = client.post(
        f"/jobs/{jid}/refuse-admission",
        json=GPU,
        headers={"X-Jobd-Worker": "desktop", "X-Jobd-Dispatch": "2"},
    )
    assert current.status_code == 200, current.text
    assert current.json()["state"] == "queued"


def test_refusing_a_job_that_is_not_assigned_says_so(client):
    jid = client.post("/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "p"}).json()["id"]
    r = client.post(f"/jobs/{jid}/refuse-admission", json=GPU)
    assert r.status_code == 409
    assert r.json()["detail"] == (
        f"job {jid} is in state queued; can't refuse-admission (must be 'assigned')"
    )


def test_a_pending_cancel_is_honored_with_its_events(client, logs_dir):
    _worker(client, "desktop")
    jid = _assigned(client)
    child = _child(client, jid)
    _set(client, jid, signal="cancel")

    info = client.post(f"/jobs/{jid}/refuse-admission", json=GPU).json()

    assert (info["state"], info["worker"]) == ("cancelled", None)
    assert _row(client, jid).finished_at == T
    assert _events(logs_dir, "job_cancelled", "admission_blocked") == [
        _user_cancel(jid),
        _cascade(child, jid, "cancelled"),
    ]


def test_cwd_unreachable_fails_the_job_clean_and_cascades(client, logs_dir):
    _worker(client, "desktop")
    jid = _assigned(client)
    child = _child(client, jid)
    _set(client, jid, signal="preempt")

    info = client.post(f"/jobs/{jid}/refuse-admission", json=CWD).json()

    assert (info["state"], info["termination_reason"]) == ("failed", "cwd_unreachable")
    row = _row(client, jid)
    assert (row.worker, row.signal, row.finished_at) == (None, None, T)
    assert _events(logs_dir, "cwd_refused", "job_cancelled") == [
        _cwd_refused(jid),
        _cascade(child, jid, "failed"),
    ]


def test_cwd_missing_requeues_without_the_host_and_keeps_the_queue_clock(client, logs_dir):
    _worker(client, "desktop")
    _worker(client, "laptop")
    jid = _assigned(client)
    _set(client, jid, started_at=OLD, last_enqueued_at=OLD, signal="preempt")

    info = client.post(f"/jobs/{jid}/refuse-admission", json=CWD).json()

    assert info["state"] == "queued"
    row = _row(client, jid)
    assert (row.worker, row.started_at, row.signal) == (None, None, None)
    assert row.last_enqueued_at == OLD  # a re-route; the job never ran
    assert json.loads(row.excluded_workers_json) == ["desktop"]
    assert _events(logs_dir, "cwd_refused", "job_cancelled") == [_cwd_refused(jid)]


def test_a_host_already_excluded_is_not_listed_twice(client):
    _worker(client, "desktop")
    _worker(client, "laptop")
    jid = _assigned(client)
    _set(client, jid, excluded_workers_json='["desktop"]')

    assert client.post(f"/jobs/{jid}/refuse-admission", json=CWD).json()["state"] == "queued"
    assert json.loads(_row(client, jid).excluded_workers_json) == ["desktop"]


def test_cwd_eligibility_honors_the_jobs_requirements(client):
    """laptop lacks the tag the job needs, so it cannot take the re-route."""
    _worker(client, "desktop", tags=["R"])
    _worker(client, "laptop")
    plain = _assigned(client)
    needs_r = _assigned(client, requires={"needs": ["R"]})

    assert client.post(f"/jobs/{plain}/refuse-admission", json=CWD).json()["state"] == "queued"
    info = client.post(f"/jobs/{needs_r}/refuse-admission", json=CWD).json()
    assert (info["state"], info["termination_reason"]) == ("failed", "cwd_unreachable")


def test_requirements_that_no_longer_parse_count_as_none(client):
    """A row written by an older broker can carry a field this one forbids."""
    _worker(client, "desktop")
    _worker(client, "laptop")
    jid = _assigned(client)
    _set(client, jid, requires_json='{"retired_field": true}')

    r = client.post(f"/jobs/{jid}/refuse-admission", json=CWD)
    assert r.status_code == 200, r.text
    assert r.json()["state"] == "queued"


def test_gpu_contention_keeps_the_queue_clock(client):
    _worker(client, "desktop")
    jid = _assigned(client)
    _set(client, jid, last_enqueued_at=OLD)

    assert client.post(f"/jobs/{jid}/refuse-admission", json=GPU).json()["state"] == "queued"
    assert _row(client, jid).last_enqueued_at == OLD


@pytest.mark.parametrize(
    ("hosts", "payload", "quiet"),
    [
        (["desktop"], CWD, "cwd_refused"),  # terminal branch
        (["desktop", "laptop"], CWD, "cwd_refused"),  # re-route branch
        (["desktop"], GPU, "admission_blocked"),
    ],
    ids=["cwd-terminal", "cwd-requeue", "gpu"],
)
def test_a_complete_that_lands_first_wins(client, logs_dir, hosts, payload, quiet):
    for h in hosts:
        _worker(client, h)
    jid = _assigned(client)
    hit = _before_update(client, 1, COMPLETE, jid, other_connection=True)

    r = client.post(f"/jobs/{jid}/refuse-admission", json=payload)

    assert hit
    assert r.status_code == 200, r.text
    info = r.json()
    assert (info["state"], info["termination_reason"]) == ("completed", None)
    assert _events(logs_dir, quiet, "job_cancelled") == []


@pytest.mark.parametrize(
    ("payload", "first"),
    [(CWD, ["cwd_refused"]), (GPU, [])],
    ids=["cwd-requeue", "gpu"],
)
def test_a_cancel_that_lands_before_the_requeue_is_honored(client, logs_dir, payload, first):
    _worker(client, "desktop")
    _worker(client, "laptop")
    jid = _assigned(client)
    child = _child(client, jid)
    hit = _before_update(client, 2, CANCEL, jid, other_connection=False)

    info = client.post(f"/jobs/{jid}/refuse-admission", json=payload).json()

    assert hit
    assert (info["state"], info["worker"]) == ("cancelled", None)
    assert _row(client, jid).finished_at == T
    expected = [_cwd_refused(jid)] if first else []
    assert _events(logs_dir, "cwd_refused", "admission_blocked", "job_cancelled") == [
        *expected,
        _user_cancel(jid),
        _cascade(child, jid, "cancelled"),
    ]
