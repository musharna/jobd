"""Exact-value tests for `jobd.broker.sweeper.prune_old_jobs` (#189).

The nightly mutation run left 13 of its 66 mutants alive. The tests in
`test_job_retention.py` place each job days from the 7-day cutoff on the real
clock, in UTC, and never make an unlink fail with anything but
FileNotFoundError, so the `<` at the cutoff, which zone the default clock
reads, and the whole warning a failed unlink logs went unobserved.

Everything here is real: the app's SQLite database, the per-job log files in a
tmp dir, `events.jsonl`, and the OS refusing to `unlink` a directory. No broker
service, worker or child process is started.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import time
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from jobd.broker.sweeper import prune_old_jobs
from jobd.db import Job

NOW = datetime(2026, 6, 1, 12, 0, 0)  # naive UTC, as the schema stores it
FORMAT = "retention: could not unlink %s.log: %s"


@pytest.fixture
def rig(app):
    client = TestClient(app)
    return app, client, app.state.shared["logs_dir"]


def _job(rig, *, state: str = "completed", finished_at: datetime | None, log: bool = True) -> int:
    app, client, logs_dir = rig
    r = client.post("/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a"})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    with app.state.engine.begin() as conn:
        conn.execute(update(Job).where(Job.id == jid).values(state=state, finished_at=finished_at))
    if log:
        (logs_dir / f"{jid}.log").write_text(f"output of {jid}\n")
    return jid


def _rows(rig) -> set[int]:
    app, _, _ = rig
    with app.state.engine.begin() as conn:
        return set(conn.execute(select(Job.id)).scalars())


def _logs(rig) -> set[int]:
    _, _, logs_dir = rig
    return {int(p.stem) for p in logs_dir.glob("*.log")}


def _event_lines(rig) -> list[str]:
    _, _, logs_dir = rig
    f = logs_dir / "events.jsonl"
    return f.read_text().splitlines() if f.exists() else []


def _new_events(rig, before: list[str]) -> list[dict]:
    after = _event_lines(rig)
    assert after[: len(before)] == before
    return [json.loads(line) for line in after[len(before) :]]


def _assert_one_pruned_event(rows: list[dict], *, count: int, retention_days: int) -> None:
    assert len(rows) == 1, rows
    row = dict(rows[0])
    ts = datetime.fromisoformat(row.pop("ts"))
    assert ts.tzinfo is not None and ts.utcoffset() == timedelta(0)
    assert row == {
        "source": "broker",
        "event": "jobs_pruned",
        "job_id": None,
        "project": None,
        "payload": {"count": count, "retention_days": retention_days},
    }


class _Records(logging.Handler):
    """Keeps every record as emitted, unformatted, so a test compares the
    format string and the args themselves."""

    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def jobd_records(monkeypatch):
    logger = logging.getLogger("jobd")
    handler = _Records()
    logger.addHandler(handler)
    # Off the root logger: pytest's capture handler would raise on a broken
    # format string, and a kill must come from the comparison, not from that.
    monkeypatch.setattr(logger, "propagate", False)
    monkeypatch.setattr(logger, "level", logging.WARNING)
    yield handler.records
    logger.removeHandler(handler)


def test_one_pass_deletes_exactly_the_jobs_finished_before_the_cutoff(rig, monkeypatch):
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "7")
    cutoff = NOW - timedelta(days=7)
    just_past = _job(rig, finished_at=cutoff - timedelta(microseconds=1))
    old_failed = _job(rig, state="failed", finished_at=NOW - timedelta(days=90), log=False)
    at_cutoff = _job(rig, finished_at=cutoff)  # not OLDER than the window: kept
    not_terminal = _job(rig, state="running", finished_at=NOW - timedelta(days=90))
    never_finished = _job(rig, finished_at=None)
    recent = _job(rig, finished_at=NOW - timedelta(days=1))
    before = _event_lines(rig)

    assert prune_old_jobs(rig[0].state.SessionLocal, rig[2], now=NOW) == 2

    assert _rows(rig) == {at_cutoff, not_terminal, never_finished, recent}
    assert _logs(rig) == {at_cutoff, not_terminal, never_finished, recent}
    assert just_past not in _rows(rig) and old_failed not in _rows(rig)
    _assert_one_pruned_event(_new_events(rig, before), count=2, retention_days=7)


def test_a_failed_unlink_warns_and_the_rest_are_still_pruned(rig, monkeypatch, jobd_records):
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "7")
    logs_dir = rig[2]
    stuck = _job(rig, finished_at=NOW - timedelta(days=90), log=False)
    stuck_path = logs_dir / f"{stuck}.log"
    stuck_path.mkdir()  # the real OS refuses to unlink a directory: EISDIR
    fine = _job(rig, finished_at=NOW - timedelta(days=90))
    kept = _job(rig, finished_at=NOW - timedelta(days=1))
    before = _event_lines(rig)

    assert prune_old_jobs(rig[0].state.SessionLocal, logs_dir, now=NOW) == 2

    # The rows go regardless: the log left behind is harmless disk.
    assert _rows(rig) == {kept}
    assert _logs(rig) == {stuck, kept}
    assert fine not in _logs(rig)
    _assert_one_pruned_event(_new_events(rig, before), count=2, retention_days=7)
    assert len(jobd_records) == 1
    rec = jobd_records[0]
    assert (rec.name, rec.levelno, rec.msg) == ("jobd", logging.WARNING, FORMAT)
    assert len(rec.args) == 2
    assert rec.args[0] == stuck
    err = rec.args[1]
    assert type(err) is IsADirectoryError
    assert (err.errno, err.filename) == (errno.EISDIR, str(stuck_path))
    assert rec.getMessage() == (
        f"retention: could not unlink {stuck}.log: [Errno 21] Is a directory: '{stuck_path}'"
    )


@pytest.mark.parametrize(
    ("setting", "days"),
    [("1", 1), (" 30 ", 30)],
)
def test_the_window_comes_from_the_setting(rig, monkeypatch, setting, days):
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", setting)
    inside = _job(rig, finished_at=NOW - timedelta(days=days) + timedelta(hours=1))
    outside = _job(rig, finished_at=NOW - timedelta(days=days) - timedelta(hours=1))
    before = _event_lines(rig)

    assert prune_old_jobs(rig[0].state.SessionLocal, rig[2], now=NOW) == 1

    assert _rows(rig) == {inside}
    assert _logs(rig) == {inside}
    assert outside not in _rows(rig)
    _assert_one_pruned_event(_new_events(rig, before), count=1, retention_days=days)


# A setting that does not parse is refused: test_broker_env_fails_loud.py.
@pytest.mark.parametrize("setting", [None, "", "0", "-3"])
def test_unset_or_non_positive_keeps_everything(rig, monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv("JOBD_JOB_RETENTION_DAYS", raising=False)
    else:
        monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", setting)
    old = _job(rig, finished_at=NOW - timedelta(days=9999))
    before = _event_lines(rig)

    assert prune_old_jobs(rig[0].state.SessionLocal, rig[2], now=NOW) == 0
    assert _rows(rig) == {old} and _logs(rig) == {old}
    assert _new_events(rig, before) == []

    # Positive control: the same job, with retention on, is pruned.
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "7")
    assert prune_old_jobs(rig[0].state.SessionLocal, rig[2], now=NOW) == 1
    assert _rows(rig) == set() and _logs(rig) == set()
    _assert_one_pruned_event(_new_events(rig, before), count=1, retention_days=7)


@pytest.fixture
def local_clock_14h_ahead_of_utc():
    """Move the process's local zone to UTC+14 (POSIX names it Etc/GMT-14), so
    a clock that reads local time is told apart from one that reads UTC. In UTC
    (as in CI) the two are the same clock."""
    saved = os.environ.get("TZ")
    os.environ["TZ"] = "Etc/GMT-14"
    time.tzset()
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = saved
        time.tzset()


def test_without_now_the_window_is_measured_on_the_utc_clock(
    rig, monkeypatch, local_clock_14h_ahead_of_utc
):
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "7")
    utc_now = datetime.now(UTC).replace(tzinfo=None)
    # The setup took: local time really is 14 h ahead of UTC here.
    assert round((datetime.now() - utc_now).total_seconds() / 3600) == 14
    cutoff = utc_now - timedelta(days=7)
    inside = _job(rig, finished_at=cutoff + timedelta(hours=7))
    outside = _job(rig, finished_at=cutoff - timedelta(hours=7))

    assert prune_old_jobs(rig[0].state.SessionLocal, rig[2]) == 1

    assert _rows(rig) == {inside}
    assert outside not in _logs(rig)
