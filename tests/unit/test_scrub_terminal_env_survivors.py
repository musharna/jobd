"""Exact-value tests for `jobd.broker.sweeper.scrub_terminal_env` (#189).

The nightly mutation run left 12 of its 79 mutants alive. The tests in
`test_env_scrub.py` scrub one or two rows hours from the cutoff on the real UTC
clock, never more rows than one batch, never a non-terminal row that carries a
`finished_at`, and never an `env_json` of `""`. So the per-pass batch limit and
its id order, the state filter, the `<` at the cutoff, the `""` exclusion, the
count once two rows go, and which zone the default clock reads went unobserved.

Everything is real: the app's SQLite database (with its own indexes, so the
order a query without ORDER BY returns is the planner's, not the test's) and
`events.jsonl`. No broker service or worker is started.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import insert, select

from jobd.broker.constants import ENV_SCRUB_BATCH
from jobd.broker.sweeper import scrub_terminal_env
from jobd.db import Job

NOW = datetime(2026, 6, 1, 12, 0, 0)  # naive UTC, as the schema stores it
SECRET = {"HF_TOKEN": "hf_secret123", "WANDB_API_KEY": "wb_secret"}
MASKED = json.dumps({"HF_TOKEN": "***", "WANDB_API_KEY": "***"})


@pytest.fixture
def rig(app, tmp_path, monkeypatch):
    monkeypatch.delenv("JOBD_ENV_SCRUB_HOURS", raising=False)
    return app, tmp_path / "logs"


def _row(**kw) -> dict:
    values = dict(
        project="p",
        priority=50,
        cmd_json='["true"]',
        cwd="/tmp",
        state="completed",
        submitted_at=NOW - timedelta(days=30),
        finished_at=NOW - timedelta(hours=2),
        env_json=json.dumps(SECRET),
    )
    values.update(kw)
    return values


def _insert(rig, *rows: dict) -> list[int]:
    app, _ = rig
    with app.state.engine.begin() as conn:
        first = conn.execute(select(Job.id).order_by(Job.id.desc()).limit(1)).scalar() or 0
        conn.execute(insert(Job), list(rows))
    return list(range(first + 1, first + 1 + len(rows)))


def _envs(rig) -> dict[int, tuple[str | None, datetime | None]]:
    app, _ = rig
    with app.state.engine.begin() as conn:
        rows = conn.execute(select(Job.id, Job.env_json, Job.env_scrubbed_at)).all()
    return {jid: (env, stamp) for jid, env, stamp in rows}


def _events(rig) -> list[dict]:
    _, logs_dir = rig
    f = logs_dir / "events.jsonl"
    rows = [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []
    for r in rows:
        ts = datetime.fromisoformat(r.pop("ts"))
        assert ts.utcoffset() == timedelta(0)
    return rows


def _scrubbed_event(count: int, scrub_hours: float) -> dict:
    return {
        "source": "broker",
        "event": "env_scrubbed",
        "job_id": None,
        "project": None,
        "payload": {"count": count, "scrub_hours": scrub_hours},
    }


def _run(rig, now: datetime | None = NOW) -> int:
    app, logs_dir = rig
    if now is None:
        return scrub_terminal_env(app.state.SessionLocal, logs_dir)
    return scrub_terminal_env(app.state.SessionLocal, logs_dir, now)


def test_one_pass_scrubs_exactly_the_old_terminal_rows_with_an_env(rig):
    cutoff = NOW - timedelta(hours=1)  # the 1 h default
    just_past, failed, at_cutoff, running, blank, empty_obj, unfinished = _insert(
        rig,
        _row(finished_at=cutoff - timedelta(microseconds=1)),
        _row(state="failed", finished_at=NOW - timedelta(days=9)),
        _row(finished_at=cutoff),  # not OLDER than the window: kept
        # Non-terminal with a finished_at (a resurrected job keeps its old one):
        # its env is still needed for the run in progress.
        _row(state="running", finished_at=NOW - timedelta(days=9)),
        _row(env_json=""),  # nothing to scrub: not selected, not stamped
        _row(env_json="{}"),
        # SQL's `NULL < cutoff` is not true: never selected.
        _row(finished_at=None),
    )

    assert _run(rig) == 2

    assert _envs(rig) == {
        just_past: (MASKED, NOW),
        failed: (MASKED, NOW),
        at_cutoff: (json.dumps(SECRET), None),
        running: (json.dumps(SECRET), None),
        blank: ("", None),
        empty_obj: ("{}", None),
        unfinished: (json.dumps(SECRET), None),
    }
    assert _events(rig) == [_scrubbed_event(2, 1.0)]

    # Nothing left: a second pass is silent.
    assert _run(rig) == 0
    assert _events(rig) == [_scrubbed_event(2, 1.0)]


def test_a_pass_takes_one_batch_lowest_ids_first(rig):
    """The first row is the one whose state sorts last, so a pass that read
    rows in the state index's order instead of id order would leave it."""
    ids = _insert(
        rig,
        _row(state="failed"),
        *[_row(state="completed") for _ in range(ENV_SCRUB_BATCH)],
    )
    assert len(ids) == ENV_SCRUB_BATCH + 1

    assert _run(rig) == ENV_SCRUB_BATCH

    envs = _envs(rig)
    assert [jid for jid in ids if envs[jid][1] is None] == [ids[-1]]
    assert all(envs[jid] == (MASKED, NOW) for jid in ids[:-1])
    assert _events(rig) == [_scrubbed_event(ENV_SCRUB_BATCH, 1.0)]

    # The backlog drains on the next pass.
    later = NOW + timedelta(seconds=30)
    assert _run(rig, later) == 1
    assert _envs(rig)[ids[-1]] == (MASKED, later)
    assert _events(rig) == [_scrubbed_event(ENV_SCRUB_BATCH, 1.0), _scrubbed_event(1, 1.0)]


@pytest.mark.parametrize(
    ("setting", "hours"),
    # One that will not parse is refused: test_broker_env_fails_loud.py.
    [(None, 1.0), ("", 1.0), (" 0.5 ", 0.5), ("48", 48.0)],
)
def test_the_window_comes_from_the_setting(rig, monkeypatch, setting, hours):
    if setting is not None:
        monkeypatch.setenv("JOBD_ENV_SCRUB_HOURS", setting)
    window = timedelta(hours=hours)
    inside, outside = _insert(
        rig,
        _row(finished_at=NOW - window + timedelta(minutes=1)),
        _row(finished_at=NOW - window - timedelta(minutes=1)),
    )

    assert _run(rig) == 1

    assert _envs(rig) == {inside: (json.dumps(SECRET), None), outside: (MASKED, NOW)}
    assert _events(rig) == [_scrubbed_event(1, hours)]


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


def test_without_now_the_window_is_measured_on_the_utc_clock(rig, local_clock_14h_ahead_of_utc):
    utc_now = datetime.now(UTC).replace(tzinfo=None)
    # The setup took: local time really is 14 h ahead of UTC here.
    assert round((datetime.now() - utc_now).total_seconds() / 3600) == 14
    # Finished 7 h in the future on the UTC clock: not yet past a 1 h window,
    # but long past it on a clock 14 h ahead.
    inside, outside = _insert(
        rig,
        _row(finished_at=utc_now + timedelta(hours=7)),
        _row(finished_at=utc_now - timedelta(hours=2)),
    )

    t0 = datetime.now(UTC).replace(tzinfo=None)
    assert _run(rig, None) == 1
    t1 = datetime.now(UTC).replace(tzinfo=None)

    envs = _envs(rig)
    assert envs[inside] == (json.dumps(SECRET), None)
    assert envs[outside][0] == MASKED and t0 <= envs[outside][1] <= t1
