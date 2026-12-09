"""`/jobs/{id}/complete`'s retry path, every outcome, on a frozen clock with each write read back.

The nightly mutation run (#189) left mutants of `jobd.broker.routes.jobs.build_router`
alive. mutmut 3.8 does not mutate a decorated function, so every mutant of
`build_router` is in the deps it unpacks or in `_retry_failed_attempt`, its one
undecorated closure: what `/complete` does with a plain non-zero exit of a job
submitted with `max_retries`. tests/test_retry.py compares the requeued job's
state, attempt and claim fields, and the job id and payload of a no-delay retry's
event. It reads neither that event's source and project, nor a delayed retry's
event, nor the queue clock the retry writes (`last_enqueued_at`), nor the hold of
a job with no delay; it runs on the real clock, and never reaches two outcomes of
the guarded write: a cancel that lands mid-request, and a row that another write
took first.

- `jobs.datetime.now(UTC)` returns `T`; `now()` without a zone returns a
  different time, so a write stamped from the wrong clock is caught.
- A concurrent write is committed from another connection just before the
  request's first UPDATE (the pending-cancel check). The request has only read
  until then, so it holds no write lock and the other commit goes through.
- Each test that shows a retry NOT happening also retries another job in the
  same test.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import datetime, timedelta

import pytest
from sqlalchemy import event, select

from jobd.broker import state as broker_state
from jobd.broker.routes import jobs
from jobd.db import Job
from jobd.events import EVENTS_FILENAME

T = datetime(2026, 6, 1, 12, 0, 0)  # the route's now(UTC), stored naive
LOCAL = T + timedelta(hours=5)  # what now() without a zone would stamp
T_ISO = "2026-06-01T12:00:00+00:00"
HELD = T + timedelta(seconds=600)  # a 600 s retry delay from T
HELD_ISO = "2026-06-01T12:10:00+00:00"
HONOR = "jobs.signal = ?"  # the WHERE of the pending-cancel check, the retry's first UPDATE
HB = {"free_vram_gb": 0, "unregistered_vram_gb": 0, "free_ram_gb": 30, "idle_cpus": 8}


class _FrozenClock(datetime):
    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        return T.replace(tzinfo=tz) if tz is not None else LOCAL


@pytest.fixture(autouse=True)
def _frozen(monkeypatch):
    monkeypatch.setattr(jobs, "datetime", _FrozenClock)
    # The cascade stamps a cancelled child with its own clock.
    monkeypatch.setattr(broker_state, "datetime", _FrozenClock)


def _submit(client, **extra) -> int:
    body = {"cmd": ["false"], "cwd": "/tmp", "project": "project-a", **extra}
    r = client.post("/submit", json=body)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _claim(client, job_id: int, host: str = "desktop", *, start: bool = True) -> dict:
    """Claim `job_id` on `host` (and report /started unless start=False)."""
    r = client.post("/heartbeat", json={"host": host, **HB})
    assert r.status_code == 200, r.text
    got = client.post("/next-job", json={"host": host, **HB}).json()
    assert got is not None and (got["id"], got["state"]) == (job_id, "assigned"), got
    if start:
        r = client.post(f"/jobs/{job_id}/started", headers=_headers(got))
        assert (r.status_code, r.json()["state"]) == (200, "running"), r.text
    return got


def _headers(claim: dict) -> dict:
    """What the claiming worker sends with each report."""
    return {"X-Jobd-Worker": claim["worker"], "X-Jobd-Dispatch": str(claim["dispatch_seq"])}


def _complete(client, claim: dict, **payload) -> dict:
    r = client.post(f"/jobs/{claim['id']}/complete", json=payload, headers=_headers(claim))
    assert r.status_code == 200, r.text
    return r.json()


def _row(client, job_id: int) -> Job:
    with client.app.state.SessionLocal() as s:
        return s.execute(select(Job).where(Job.id == job_id)).scalar_one()


def _events(logs_dir, after: int = 0) -> list[dict]:
    """Every event after the first `after`, without its timestamp."""
    path = logs_dir / EVENTS_FILENAME
    rows = [json.loads(line) for line in path.read_text().splitlines() if line][after:]
    for r in rows:
        r.pop("ts")
    return rows


def _event(name, job_id, project, **payload) -> dict:
    return {
        "source": "broker",
        "event": name,
        "job_id": job_id,
        "project": project,
        "payload": payload,
    }


def _retry_scheduled(job_id, *, exit_code, attempt, max_retries, retry_delay_s, worker) -> dict:
    return _event(
        "job_retry_scheduled",
        job_id,
        "project-a",
        exit_code=exit_code,
        attempt=attempt,
        max_retries=max_retries,
        retry_delay_s=retry_delay_s,
        worker=worker,
    )


# The fields a retry writes, as the response reports them.
RETRY_FIELDS = (
    "state",
    "attempt",
    "worker",
    "started_at",
    "finished_at",
    "exit_code",
    "not_before",
    "signal",
    "termination_reason",
)


def _fields(job: dict) -> dict:
    return {k: job[k] for k in RETRY_FIELDS}


def _requeued(attempt: int, not_before: str | None) -> dict:
    return {
        "state": "queued",
        "attempt": attempt,
        "worker": None,
        "started_at": None,
        "finished_at": None,
        "exit_code": None,
        "not_before": not_before,
        "signal": None,
        "termination_reason": None,
    }


def _before_first_update(client, sql: str, job_id: int) -> list:
    """Commit `sql` (bound to `job_id`) from another connection just before the
    request's pending-cancel check, its first UPDATE. Returns a list that
    records that it fired."""
    hit: list = []
    engine = client.app.state.engine

    def before(conn, cursor, statement, parameters, context, executemany):
        if hit or not statement.startswith("UPDATE jobs ") or HONOR not in statement:
            return
        hit.append(statement)
        with contextlib.closing(sqlite3.connect(engine.url.database, timeout=0)) as other:
            with other:
                other.execute(sql, (job_id,))

    event.listen(engine, "before_cursor_execute", before)
    return hit


CANCEL = "UPDATE jobs SET signal = 'cancel' WHERE id = ?"
# Another /complete for the same job, committed first: a worker retry, or the
# owner's report racing a duplicate.
COMPLETED_FIRST = (
    "UPDATE jobs SET state = 'completed', exit_code = 0,"
    " finished_at = '2026-06-01 11:00:00.000000' WHERE id = ?"
)


def test_a_plain_failure_is_requeued_with_every_field_reset(client_logs):
    client, logs = client_logs
    jid = _submit(client, max_retries=2)
    claim = _claim(client, jid)
    mark = len(_events(logs))

    job = _complete(client, claim, exit_code=3)

    # A requeued attempt is a fresh claim: no worker, start, finish or exit code.
    assert _fields(job) == _requeued(attempt=1, not_before=None)
    row = _row(client, jid)
    # The queue clock restarts at the requeue; with no delay nothing holds the job.
    assert (row.last_enqueued_at, row.not_before, row.attempt) == (T, None, 1)
    assert _events(logs, mark) == [
        _retry_scheduled(
            jid, exit_code=3, attempt=1, max_retries=2, retry_delay_s=0, worker="desktop"
        )
    ]


def test_a_delayed_retry_holds_each_attempt_and_counts_from_the_last(client_logs):
    client, logs = client_logs
    jid = _submit(client, max_retries=2, retry_delay_s=600)
    first = _claim(client, jid)
    mark = len(_events(logs))

    job = _complete(client, first, exit_code=1)

    assert _fields(job) == _requeued(attempt=1, not_before=HELD_ISO)
    row = _row(client, jid)
    # The scheduling_timeout clock starts when the hold ends, not at the requeue.
    assert (row.last_enqueued_at, row.not_before, row.attempt) == (HELD, HELD, 1)
    assert _events(logs, mark) == [
        _retry_scheduled(
            jid, exit_code=1, attempt=1, max_retries=2, retry_delay_s=600, worker="desktop"
        )
    ]

    # T is in the past for the matcher, so the held job is claimable at once.
    # The second attempt runs, and fails, on another worker.
    second = _claim(client, jid, host="laptop")
    assert (second["attempt"], second["not_before"]) == (1, None)
    mark = len(_events(logs))

    job = _complete(client, second, exit_code=2)

    assert _fields(job) == _requeued(attempt=2, not_before=HELD_ISO)
    row = _row(client, jid)
    assert (row.last_enqueued_at, row.not_before, row.attempt) == (HELD, HELD, 2)
    assert _events(logs, mark) == [
        _retry_scheduled(
            jid, exit_code=2, attempt=2, max_retries=2, retry_delay_s=600, worker="laptop"
        )
    ]


def _control_is_retried(client) -> None:
    """The positive control: with nothing landing mid-request, a plain failure
    of a job with a retry left is requeued."""
    control = _submit(client, max_retries=1)
    job = _complete(client, _claim(client, control), exit_code=3)
    assert _fields(job) == _requeued(attempt=1, not_before=None)


@pytest.mark.parametrize("prior", ["running", "assigned"])
def test_a_cancel_that_lands_before_the_requeue_cancels_and_cascades(client_logs, prior):
    """`assigned` is a job whose /started was lost: its worker still reports
    the exit, and the retry takes it from either state. The cancel event names
    the state the job was in, as the sweeper's and the heartbeat's do."""
    client, logs = client_logs
    jid = _submit(client, max_retries=1)
    child = _submit(client, cmd=["true"], depends_on=[jid])
    claim = _claim(client, jid, start=prior == "running")
    mark = len(_events(logs))
    hit = _before_first_update(client, CANCEL, jid)

    job = _complete(client, claim, exit_code=3)

    assert len(hit) == 1
    # The cancel is honoured the way a claim teardown honours one
    # (`_honor_pending_cancel`): no worker or start stamp is kept, and the
    # failed attempt's exit code is not recorded.
    assert _fields(job) == {
        "state": "cancelled",
        "attempt": 0,
        "worker": None,
        "started_at": None,
        "finished_at": T_ISO,
        "exit_code": None,
        "not_before": None,
        "signal": None,
        "termination_reason": None,
    }
    kid = _row(client, child)
    assert (kid.state, kid.finished_at, kid.warning, kid.warning_at) == (
        "cancelled",
        T,
        f"parent_failed: {jid} → cancelled",
        T,
    )
    assert _events(logs, mark) == [
        _event("job_cancelled", jid, "project-a", prior_state=prior, by="user", via="retry"),
        _event(
            "job_cancelled",
            child,
            "project-a",
            prior_state="queued",
            by="cascade",
            parent_job=jid,
            parent_state="cancelled",
        ),
    ]
    _control_is_retried(client)


def test_a_retry_that_loses_the_row_to_another_completion_changes_nothing(client_logs):
    client, logs = client_logs
    jid = _submit(client, max_retries=1)
    claim = _claim(client, jid)
    claimed = _row(client, jid)
    mark = len(_events(logs))
    hit = _before_first_update(client, COMPLETED_FIRST, jid)

    job = _complete(client, claim, exit_code=3)

    # The first report stands: the job is not requeued, and this report writes
    # nothing and emits nothing.
    assert len(hit) == 1
    assert claim["started_at"] is not None
    assert _fields(job) == {
        "state": "completed",
        "attempt": 0,
        "worker": "desktop",
        "started_at": claim["started_at"],
        "finished_at": "2026-06-01T11:00:00+00:00",
        "exit_code": 0,
        "not_before": None,
        "signal": None,
        "termination_reason": None,
    }
    row = _row(client, jid)
    assert (row.state, row.attempt, row.exit_code, row.last_enqueued_at) == (
        "completed",
        0,
        0,
        claimed.last_enqueued_at,
    )
    assert _events(logs, mark) == []
    _control_is_retried(client)
