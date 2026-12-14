"""Exact-value tests for `jobd.broker.sweeper.warn_version_drift` (#189).

The nightly mutation run left 19 of its 70 mutants alive. The tests in
`test_version_drift.py` cross the threshold by an hour, read `mismatch_hours`
as `>= 25.0`, run one online worker at a time, always start an episode from
both stamps empty, and never call the pass without `now` or with a setting it
cannot parse. So the `>` at the threshold, the hours arithmetic and its
rounding, the event's `source`, a worker after an aligned one, an aligned
worker carrying only one of the two stamps, the clock read when `now` is
omitted, and the fallback for a bad setting all went unobserved.

Everything is real: the app's SQLite database and `events.jsonl`. No broker
service or worker is started.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import insert, select

from jobd import __version__ as BROKER_VERSION
from jobd.broker.sweeper import warn_version_drift
from jobd.db import Worker

T = datetime(2026, 6, 1, 12, 0, 0)  # naive UTC, as the schema stores it


@pytest.fixture
def rig(app, tmp_path, monkeypatch):
    monkeypatch.delenv("JOBD_VERSION_DRIFT_WARN_HOURS", raising=False)
    return app, tmp_path / "logs"


def _worker(rig, host: str, *, version: str | None, state: str = "online", **stamps) -> None:
    app, _ = rig
    with app.state.engine.begin() as conn:
        conn.execute(
            insert(Worker).values(
                host=host, last_heartbeat=T, state=state, version=version, **stamps
            )
        )


def _stamps(rig) -> dict[str, tuple[datetime | None, datetime | None]]:
    app, _ = rig
    with app.state.engine.begin() as conn:
        rows = conn.execute(
            select(Worker.host, Worker.version_mismatch_since, Worker.version_drift_warned_at)
        ).all()
    return {h: (since, warned) for h, since, warned in rows}


def _events(rig) -> list[dict]:
    _, logs_dir = rig
    f = logs_dir / "events.jsonl"
    rows = [json.loads(line) for line in f.read_text().splitlines()] if f.exists() else []
    for r in rows:
        ts = datetime.fromisoformat(r.pop("ts"))
        assert ts.utcoffset() == timedelta(0)
    return rows


def _drift_event(host: str, worker_version: str | None, mismatch_hours: float) -> dict:
    return {
        "source": "broker",
        "event": "version_drift",
        "job_id": None,
        "project": None,
        "payload": {
            "host": host,
            "worker_version": worker_version,
            "broker_version": BROKER_VERSION,
            "mismatch_hours": mismatch_hours,
        },
    }


def _run(rig, now: datetime | None = None) -> int:
    app, logs_dir = rig
    if now is None:
        return warn_version_drift(app.state.SessionLocal, logs_dir)
    return warn_version_drift(app.state.SessionLocal, logs_dir, now)


def test_the_threshold_is_strict_and_the_event_is_whole(rig):
    """24 h exactly (the default) is not yet drift; one microsecond more is."""
    _worker(rig, "on-edge", version="0.0.1", version_mismatch_since=T - timedelta(hours=24))
    _worker(
        rig,
        "past",
        version="0.0.1",
        version_mismatch_since=T - timedelta(hours=24, microseconds=1),
    )

    assert _run(rig, T) == 1

    assert _stamps(rig) == {
        "on-edge": (T - timedelta(hours=24), None),
        "past": (T - timedelta(hours=24, microseconds=1), T),
    }
    assert _events(rig) == [_drift_event("past", "0.0.1", 24.0)]


@pytest.mark.parametrize(
    ("drift", "expected_hours"),
    [
        # 1000.44 h: one decimal is 1000.4, two would be 1000.44, none 1000,
        # and over 3601 s an hour it would read 1000.2.
        (timedelta(hours=1000, seconds=1584), 1000.4),
        (timedelta(hours=30), 30.0),
    ],
)
def test_mismatch_hours_is_the_drift_in_hours_to_one_decimal(rig, drift, expected_hours):
    _worker(rig, "old", version="0.0.1", version_mismatch_since=T - drift)

    assert _run(rig, T) == 1

    [event] = _events(rig)
    assert event == _drift_event("old", "0.0.1", expected_hours)
    assert type(event["payload"]["mismatch_hours"]) is float


def test_an_aligned_worker_does_not_end_the_scan(rig):
    """Workers come back in insert order; the aligned ones go first."""
    _worker(rig, "a-current", version=BROKER_VERSION)
    _worker(
        rig,
        "b-cleared",
        version=BROKER_VERSION,
        version_mismatch_since=T - timedelta(hours=50),
        version_drift_warned_at=T - timedelta(hours=10),
    )
    _worker(rig, "c-new-episode", version="0.0.1")
    _worker(rig, "d-drifted", version="0.0.2", version_mismatch_since=T - timedelta(hours=48))

    assert _run(rig, T) == 1

    assert _stamps(rig) == {
        "a-current": (None, None),
        "b-cleared": (None, None),
        "c-new-episode": (T, None),
        "d-drifted": (T - timedelta(hours=48), T),
    }
    assert _events(rig) == [_drift_event("d-drifted", "0.0.2", 48.0)]


def test_a_new_episode_does_not_end_the_scan(rig):
    _worker(rig, "a-new-episode", version="0.0.1")
    _worker(rig, "b-drifted", version="0.0.1", version_mismatch_since=T - timedelta(hours=25))

    assert _run(rig, T) == 1

    assert _stamps(rig) == {"a-new-episode": (T, None), "b-drifted": (T - timedelta(hours=25), T)}
    assert _events(rig) == [_drift_event("b-drifted", "0.0.1", 25.0)]


def test_alignment_clears_either_stamp_on_its_own(rig):
    """Either stamp left over (one without the other) is cleared when the
    versions align, so the next episode starts afresh and can warn."""
    _worker(rig, "since-only", version=BROKER_VERSION, version_mismatch_since=T)
    _worker(rig, "warned-only", version=BROKER_VERSION, version_drift_warned_at=T)
    _worker(rig, "neither", version=BROKER_VERSION)

    assert _run(rig, T + timedelta(hours=1)) == 0

    assert _stamps(rig) == {
        "since-only": (None, None),
        "warned-only": (None, None),
        "neither": (None, None),
    }
    assert _events(rig) == []


def test_a_setting_that_does_not_parse_is_refused_and_unset_is_24_hours(rig, monkeypatch):
    monkeypatch.setenv("JOBD_VERSION_DRIFT_WARN_HOURS", "one day")
    _worker(rig, "under", version="0.0.1", version_mismatch_since=T - timedelta(hours=24))
    _worker(rig, "over", version="0.0.1", version_mismatch_since=T - timedelta(hours=25))

    with pytest.raises(ValueError, match="^JOBD_VERSION_DRIFT_WARN_HOURS='one day' is not a"):
        _run(rig, T)
    assert _events(rig) == []

    monkeypatch.delenv("JOBD_VERSION_DRIFT_WARN_HOURS")
    assert _run(rig, T) == 1

    assert _events(rig) == [_drift_event("over", "0.0.1", 25.0)]


def test_a_setting_that_parses_is_used(rig, monkeypatch):
    monkeypatch.setenv("JOBD_VERSION_DRIFT_WARN_HOURS", " 2.5 ")
    _worker(rig, "under", version="0.0.1", version_mismatch_since=T - timedelta(hours=2.5))
    _worker(rig, "over", version="0.0.1", version_mismatch_since=T - timedelta(hours=3))

    assert _run(rig, T) == 1

    assert _events(rig) == [_drift_event("over", "0.0.1", 3.0)]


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


def test_without_now_the_episode_is_measured_on_the_utc_clock(rig, local_clock_14h_ahead_of_utc):
    utc_now = datetime.now(UTC).replace(tzinfo=None)
    # The setup took: local time really is 14 h ahead of UTC here.
    assert round((datetime.now() - utc_now).total_seconds() / 3600) == 14
    # 20 h ago on the UTC clock: under 24 h, but over it on a local clock.
    _worker(rig, "under", version="0.0.1", version_mismatch_since=utc_now - timedelta(hours=20))
    _worker(rig, "over", version="0.0.1", version_mismatch_since=utc_now - timedelta(hours=30))
    _worker(rig, "new", version="0.0.1")

    t0 = datetime.now(UTC).replace(tzinfo=None)
    assert _run(rig) == 1
    t1 = datetime.now(UTC).replace(tzinfo=None)

    stamps = _stamps(rig)
    assert stamps["under"] == (utc_now - timedelta(hours=20), None)
    assert t0 <= stamps["new"][0] <= t1 and stamps["new"][1] is None
    since, warned = stamps["over"]
    assert since == utc_now - timedelta(hours=30) and t0 <= warned <= t1
    [event] = _events(rig)
    assert event == _drift_event("over", "0.0.1", 30.0)
