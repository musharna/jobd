"""Exact-value tests for `jobd.broker.sweeper.prune_old_logs` (#189).

The nightly mutation run left 30 of its 77 mutants alive. The tests in
`tests/test_log_retention.py` each prune a single job and read only the return
value or whether one file exists, so which rows the SELECT picks (the terminal
filter, the `<` at the cutoff, the `log_pruned_at IS NULL` filter), which zone
the default clock reads, what each settled row is stamped with, the count once
two logs go, the warning a failed unlink logs, and the whole `logs_pruned`
event went unobserved.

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

from jobd.broker.sweeper import prune_old_logs
from jobd.db import Job

NOW = datetime(2026, 6, 1, 12, 0, 0)  # naive UTC, as the schema stores it
FORMAT = "log retention: could not unlink %s.log: %s"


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


def _stamps(rig) -> dict[int, datetime | None]:
    app, _, _ = rig
    with app.state.engine.begin() as conn:
        return dict(conn.execute(select(Job.id, Job.log_pruned_at)).all())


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
    """The pass appended exactly one row, and it is the whole `logs_pruned` row."""
    assert len(rows) == 1, rows
    row = dict(rows[0])
    ts = datetime.fromisoformat(row.pop("ts"))
    assert ts.tzinfo is not None and ts.utcoffset() == timedelta(0)
    assert row == {
        "source": "broker",
        "event": "logs_pruned",
        "job_id": None,
        "project": None,
        "payload": {"count": count, "retention_days": retention_days},
    }


class _Records(logging.Handler):
    """Keeps every record as emitted, unformatted, so a test compares the
    format string and the args themselves rather than whatever a formatter
    makes of them."""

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


def test_one_pass_picks_exactly_the_old_terminal_logs(rig, monkeypatch, jobd_records):
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", "60")
    cutoff = NOW - timedelta(days=60)
    just_past = _job(rig, finished_at=cutoff - timedelta(microseconds=1))
    old_failed = _job(rig, state="failed", finished_at=NOW - timedelta(days=90))
    at_cutoff = _job(rig, finished_at=cutoff)  # not OLDER than the window: kept
    not_terminal = _job(rig, state="running", finished_at=NOW - timedelta(days=90))
    no_log = _job(rig, state="cancelled", finished_at=NOW - timedelta(days=90), log=False)
    recent = _job(rig, finished_at=NOW - timedelta(days=5))
    never_finished = _job(rig, finished_at=None)
    before = _event_lines(rig)

    assert prune_old_logs(rig[0].state.SessionLocal, rig[2], now=NOW) == 2

    assert _logs(rig) == {at_cutoff, not_terminal, recent, never_finished}
    assert _stamps(rig) == {
        just_past: NOW,
        old_failed: NOW,
        at_cutoff: None,
        not_terminal: None,
        no_log: NOW,  # nothing to unlink, but settled so it is not re-checked
        recent: None,
        never_finished: None,
    }
    _assert_one_pruned_event(_new_events(rig, before), count=2, retention_days=60)
    assert jobd_records == []


@pytest.mark.parametrize(
    ("setting", "days"),
    [
        (None, 60),  # unset: the default
        ("", 60),
        ("   ", 60),
        # one that will not parse is refused: test_broker_env_fails_loud.py
        ("1", 1),  # the smallest window that prunes
        (" 7 ", 7),
    ],
)
def test_the_window_comes_from_the_setting(rig, monkeypatch, setting, days):
    if setting is None:
        monkeypatch.delenv("JOBD_LOG_RETENTION_DAYS", raising=False)
    else:
        monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", setting)
    inside = _job(rig, finished_at=NOW - timedelta(days=days) + timedelta(hours=1))
    outside = _job(rig, finished_at=NOW - timedelta(days=days) - timedelta(hours=1))
    before = _event_lines(rig)

    assert prune_old_logs(rig[0].state.SessionLocal, rig[2], now=NOW) == 1

    assert _logs(rig) == {inside}
    assert _stamps(rig) == {inside: None, outside: NOW}
    _assert_one_pruned_event(_new_events(rig, before), count=1, retention_days=days)


@pytest.mark.parametrize("setting", ["0", "-3"])
def test_zero_or_negative_disables_it_and_a_positive_window_then_prunes(rig, monkeypatch, setting):
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", setting)
    old = _job(rig, finished_at=NOW - timedelta(days=999))
    before = _event_lines(rig)

    assert prune_old_logs(rig[0].state.SessionLocal, rig[2], now=NOW) == 0
    assert _logs(rig) == {old}
    assert _stamps(rig) == {old: None}
    assert _new_events(rig, before) == []

    # Positive control: the same job, with retention on, is pruned.
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", "60")
    assert prune_old_logs(rig[0].state.SessionLocal, rig[2], now=NOW) == 1
    assert _logs(rig) == set()
    assert _stamps(rig) == {old: NOW}
    _assert_one_pruned_event(_new_events(rig, before), count=1, retention_days=60)


def test_a_failed_unlink_warns_stays_unstamped_and_the_next_pass_retries_it(
    rig, monkeypatch, jobd_records
):
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", "60")
    logs_dir = rig[2]
    stuck = _job(rig, finished_at=NOW - timedelta(days=90), log=False)
    stuck_path = logs_dir / f"{stuck}.log"
    stuck_path.mkdir()  # the real OS refuses to unlink a directory: EISDIR
    fine = _job(rig, finished_at=NOW - timedelta(days=90))
    before = _event_lines(rig)

    assert prune_old_logs(rig[0].state.SessionLocal, logs_dir, now=NOW) == 1

    assert _logs(rig) == {stuck}
    assert _stamps(rig) == {stuck: None, fine: NOW}
    _assert_one_pruned_event(_new_events(rig, before), count=1, retention_days=60)
    assert len(jobd_records) == 1
    rec = jobd_records[0]
    assert (rec.name, rec.levelno, rec.msg) == ("jobd", logging.WARNING, FORMAT)
    assert len(rec.args) == 2
    assert rec.args[0] == stuck
    err = rec.args[1]
    assert type(err) is IsADirectoryError
    assert (err.errno, err.filename) == (errno.EISDIR, str(stuck_path))
    assert rec.getMessage() == (
        f"log retention: could not unlink {stuck}.log: [Errno 21] Is a directory: '{stuck_path}'"
    )

    # The next pass retries the unstamped one, and only that one.
    stuck_path.rmdir()
    stuck_path.write_text("now a file\n")
    later = NOW + timedelta(days=1)
    before = _event_lines(rig)
    jobd_records.clear()

    assert prune_old_logs(rig[0].state.SessionLocal, logs_dir, now=later) == 1

    assert _logs(rig) == set()
    assert _stamps(rig) == {stuck: later, fine: NOW}
    _assert_one_pruned_event(_new_events(rig, before), count=1, retention_days=60)
    assert jobd_records == []


def test_a_settled_job_is_never_revisited(rig, monkeypatch):
    """`log_pruned_at IS NULL` keeps the scan shrinking: a stamped job is not
    re-stamped, and a file that reappears under its id is not its log to take."""
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", "60")
    logs_dir = rig[2]
    settled = _job(rig, finished_at=NOW - timedelta(days=90))
    assert prune_old_logs(rig[0].state.SessionLocal, logs_dir, now=NOW) == 1
    assert _stamps(rig) == {settled: NOW}

    (logs_dir / f"{settled}.log").write_text("reappeared\n")
    fresh = _job(rig, finished_at=NOW - timedelta(days=90))
    later = NOW + timedelta(days=1)
    before = _event_lines(rig)

    assert prune_old_logs(rig[0].state.SessionLocal, logs_dir, now=later) == 1

    assert _logs(rig) == {settled}
    assert (logs_dir / f"{settled}.log").read_text() == "reappeared\n"
    assert _stamps(rig) == {settled: NOW, fresh: later}
    _assert_one_pruned_event(_new_events(rig, before), count=1, retention_days=60)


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
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", "60")
    utc_now = datetime.now(UTC).replace(tzinfo=None)
    # The setup took: local time really is 14 h ahead of UTC here.
    assert round((datetime.now() - utc_now).total_seconds() / 3600) == 14
    cutoff = utc_now - timedelta(days=60)
    inside = _job(rig, finished_at=cutoff + timedelta(hours=7))
    outside = _job(rig, finished_at=cutoff - timedelta(hours=7))

    t0 = datetime.now(UTC).replace(tzinfo=None)
    assert prune_old_logs(rig[0].state.SessionLocal, rig[2]) == 1
    t1 = datetime.now(UTC).replace(tzinfo=None)

    assert _logs(rig) == {inside}
    stamps = _stamps(rig)
    assert stamps[inside] is None
    assert stamps[outside] is not None and t0 <= stamps[outside] <= t1
