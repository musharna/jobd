"""`refuse_admission`: the decisions it makes must match the ones dispatch makes.

Real broker app in this process, real SQLite file, real events.jsonl. Helpers
come from `test_refuse_admission_survivors` (frozen clock, whole events).

1. A cwd_missing refusal re-routes the job only if another online worker could
   take it. `/next-job` never offers a job to a worker that advertises
   `mount_roots` none of which covers the job's cwd; admission counted such a
   worker anyway, requeued the job, and the job sat QUEUED with no worker that
   would ever claim it: the silent queue `cwd_unreachable` exists to end.
2. The cwd-terminal write is the one teardown in the module that did not
   qualify on `signal`: a user cancel landing after the route's opening cancel
   check was erased and the job labelled failed/cwd_unreachable, while both
   requeue branches honour the same cancel.
"""

from __future__ import annotations

import pytest
from sqlalchemy import event

from tests.unit.test_refuse_admission_survivors import (
    CANCEL,
    CWD,
    T,
    _assigned,
    _cascade,
    _child,
    _cwd_refused,
    _event,
    _events,
    _frozen,  # noqa: F401  (autouse: freezes admission's clock here too)
    _row,
    _user_cancel,
    _worker,
)

NEXT_JOB = {
    "free_vram_gb": 30.0,
    "unregistered_vram_gb": 0.0,
    "free_ram_gb": 28.0,
    "idle_cpus": 10,
    "tags": ["R"],
}


@pytest.fixture
def logs_dir(tmp_path):
    return tmp_path / "logs"


def _heartbeat(client, host: str, mount_roots: list[str]) -> None:
    r = client.post(
        "/heartbeat",
        json={
            "host": host,
            "free_vram_gb": 20,
            "unregistered_vram_gb": 0,
            "free_ram_gb": 30,
            "idle_cpus": 8,
            "mount_roots": mount_roots,
        },
    )
    assert r.status_code == 200, r.text


def _poll(client, host: str, mount_roots: list[str]):
    r = client.post("/next-job", json={"host": host, "mount_roots": mount_roots, **NEXT_JOB})
    assert r.status_code == 200, r.text
    return r.json()


# --- 1. mount_roots ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("laptop_roots", "routable"),
    [
        (["/data"], False),  # advertises roots, none covers /home/u/p
        (["/data", "/scratch"], False),
        (["/home"], True),  # covers it
        (["/data", "/home/u"], True),  # one of several covers it
        ([], True),  # advertises nothing: an older worker, never ruled out
        (["/home/u/p", "/hom"], True),  # the cwd itself is a root
        (["/hom", "/home/u/pp"], False),  # text prefixes of the cwd, not path ones
    ],
    ids=[
        "other-root",
        "other-roots",
        "covering-root",
        "one-root-covers",
        "no-roots",
        "cwd-is-root",
        "text-prefix-roots",
    ],
)
def test_a_cwd_refusal_reroutes_only_to_a_worker_dispatch_would_offer_the_job(
    client, logs_dir, laptop_roots, routable
):
    _worker(client, "desktop")  # /home, gets the job, then finds the cwd missing
    _heartbeat(client, "laptop", laptop_roots)
    jid = _assigned(client)  # cwd /home/u/p

    info = client.post(f"/jobs/{jid}/refuse-admission", json=CWD).json()

    if routable:
        assert (info["state"], info["termination_reason"]) == ("queued", None)
        # ...and the worker it was re-routed to is in fact offered it.
        got = _poll(client, "laptop", laptop_roots)
        assert got is not None and got["id"] == jid, got
    else:
        assert (info["state"], info["termination_reason"]) == ("failed", "cwd_unreachable")
        assert _row(client, jid).finished_at == T
        # Dispatch agrees there was nowhere to send it: a QUEUED twin with the
        # same cwd is not offered to laptop.
        twin = client.post("/submit", json={"cmd": ["true"], "cwd": "/home/u/p", "project": "p"})
        assert twin.status_code == 200, twin.text
        assert _poll(client, "laptop", laptop_roots) is None
        assert _row(client, twin.json()["id"]).state == "queued"
    assert _events(logs_dir, "cwd_refused") == [_cwd_refused(jid)]


def test_the_failure_log_line_names_the_exclusions_when_roots_rule_a_worker_out(client, tmp_path):
    _worker(client, "desktop")
    _heartbeat(client, "laptop", ["/data"])
    jid = _assigned(client)

    client.post(f"/jobs/{jid}/refuse-admission", json=CWD)

    assert (tmp_path / "logs" / f"{jid}.log").read_text() == (
        "[broker] cwd '/home/u/p' exists on no eligible worker (excluded: ['desktop']); "
        "failing cwd_unreachable\n"
    )


# --- 2. a cancel that lands before the cwd-terminal write ---------------------------


def _before_terminal_write(client, job_id: int, sql: str) -> list:
    """Run `sql` on the route's own connection just before the UPDATE that would
    fail the job cwd_unreachable. As in the survivors module: SQLite's write lock
    rules this interleaving out between connections, a server database at READ
    COMMITTED does not."""
    hit: list = []
    engine = client.app.state.engine

    def before(conn, cursor, statement, parameters, context, executemany):
        if hit or not statement.startswith("UPDATE jobs ") or "termination_reason" not in statement:
            return
        hit.append(statement)
        cursor.connection.execute(sql, (job_id,))

    event.listen(engine, "before_cursor_execute", before)
    return hit


@pytest.mark.parametrize("cancel_lands", [True, False], ids=["cancel-lands", "control"])
def test_a_cancel_that_lands_before_the_cwd_terminal_write_is_honored(
    client, logs_dir, cancel_lands
):
    _worker(client, "desktop")  # the only worker: no re-route, so the terminal branch
    jid = _assigned(client)
    child = _child(client, jid)
    hit = _before_terminal_write(client, jid, CANCEL if cancel_lands else "SELECT ?")

    r = client.post(f"/jobs/{jid}/refuse-admission", json=CWD)

    assert hit
    assert r.status_code == 200, r.text
    info = r.json()
    row = _row(client, jid)
    assert (row.worker, row.signal, row.finished_at) == (None, None, T)
    seen = _events(logs_dir, "cwd_refused", "job_cancelled")
    if cancel_lands:
        assert (info["state"], info["termination_reason"]) == ("cancelled", None)
        assert seen == [_cwd_refused(jid), _user_cancel(jid), _cascade(child, jid, "cancelled")]
    else:
        assert (info["state"], info["termination_reason"]) == ("failed", "cwd_unreachable")
        assert seen == [_cwd_refused(jid), _cascade(child, jid, "failed")]


def test_a_cancel_already_pending_beats_the_cwd_terminal_branch(client, logs_dir):
    """The opening check: no cwd_refused, no log line, no failure."""
    _worker(client, "desktop")
    jid = _assigned(client)
    client.post(f"/jobs/{jid}/cancel")  # an ASSIGNED job: cancel arms the signal

    info = client.post(f"/jobs/{jid}/refuse-admission", json=CWD).json()

    assert (info["state"], info["termination_reason"]) == ("cancelled", None)
    assert _events(logs_dir, "cwd_refused") == []
    assert _events(logs_dir, "job_cancelled")[-1] == _event(
        "job_cancelled", jid, "p", prior_state="assigned", by="user", via="refuse_admission"
    )


def test_a_refusal_of_a_job_that_does_not_exist_is_a_404(client):
    _worker(client, "desktop")
    jid = _assigned(client)  # the control: the same request on a real job is accepted

    missing = client.post(f"/jobs/{jid + 1}/refuse-admission", json=CWD)

    assert missing.status_code == 404
    assert missing.json()["detail"] == f"no such job: {jid + 1}"
    assert client.post(f"/jobs/{jid}/refuse-admission", json=CWD).status_code == 200
