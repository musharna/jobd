"""Regression tests for three wrong results in `jobd.estimator`.

Each test below was run against the unfixed module and failed for the reason
its docstring gives, and each sits beside a positive control: the same call on
the input the function already handled.

1. `_quantile` interpolated as `a * (1 - f) + b * f`, which in floating point
   is not bounded by `a` and `b`: three runs of exactly 32200.176639 s gave a
   p90 of 32200.176638999998, below every sample and below the p50.
2. `predict_wall` skipped a history row whose `cmd_json` did not parse, but a
   row whose JSON parsed to something other than a list of strings raised out
   of `cmd_head`, so one such row in a project made `GET /jobs/{id}` a 500 for
   every active job of that project. `queue_start_eta` read its competitors'
   `cmd_json` with no check at all, so one such queued or running row made
   every queued job's response a 500.
3. `remaining_for_running` subtracted a negative elapsed time when `started_at`
   was after `now` (the broker's clock stepped back), so the time left came
   out longer than the whole predicted run.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from jobd.db import Job, init_db, migrate
from jobd.estimator import (
    WallPrediction,
    _quantile,
    make_predict_cache,
    predict_wall,
    queue_start_eta,
    remaining_for_running,
)
from jobd.models import JobState

NOW = datetime(2026, 4, 1, 12, 0, 0, tzinfo=UTC)
T0 = datetime(2026, 4, 1)  # naive, as SQLite hands DateTime columns back

# A wall that `timedelta.total_seconds()` really produces (microsecond
# resolution) and on which the old interpolation rounded below itself.
SKEWED_WALL = timedelta(seconds=32200, microseconds=176639).total_seconds()

# JSON that parses but is not an argv: each made the unfixed module raise.
WRONG_SHAPES = [
    '{"argv": ["python", "t.py"]}',  # KeyError on cmd[0]
    "5",  # TypeError: int is not subscriptable
    '[["python"], "t.py"]',  # TypeError from Path(list)
    '["python", 3]',  # TypeError from Path(int)
]


@pytest.fixture
def session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/est.db", future=True)
    init_db(engine)
    migrate(engine)
    with sessionmaker(engine, future=True)() as s:
        yield s
    engine.dispose()


def _done(job_id: int, wall_s: float, *, cmd_json: str | None = None) -> Job:
    start = T0 + timedelta(seconds=job_id * 100000)
    return Job(
        id=job_id,
        project="p1",
        host_pin="any",
        priority=50,
        state=JobState.COMPLETED.value,
        cmd_json=cmd_json or json.dumps(["python", "t.py"]),
        cwd="/tmp",
        env_json="{}",
        submitted_at=start,
        started_at=start,
        finished_at=start + timedelta(seconds=wall_s),
    )


def _active(
    job_id: int,
    *,
    state: str = JobState.QUEUED.value,
    cmd_json: str | None = None,
    started_at: datetime | None = None,
) -> Job:
    return Job(
        id=job_id,
        project="p1",
        host_pin="any",
        priority=50,
        state=state,
        cmd_json=cmd_json or json.dumps(["python", "t.py"]),
        cwd="/tmp",
        env_json="{}",
        submitted_at=NOW,
        started_at=started_at,
    )


# ---------------- 1. _quantile stays inside the samples ----------------


def test_identical_runs_give_that_run_as_every_quantile() -> None:
    walls = [SKEWED_WALL] * 3
    assert _quantile(walls, 0.5) == SKEWED_WALL
    # Old code: 32200.176638999998, below the only value in the list.
    assert _quantile(walls, 0.9) == SKEWED_WALL
    # Positive control: distinct values still interpolate between neighbours.
    assert _quantile([100.0, 200.0, 300.0], 0.9) == 280.0
    assert _quantile([100.0, 200.0, 300.0], 0.25) == 150.0


def test_predict_wall_never_reports_a_p90_below_its_p50(session) -> None:
    session.add_all([_done(i, SKEWED_WALL) for i in (1, 2, 3)])
    session.commit()
    pred = predict_wall(session, "p1", "python t.py")
    assert pred == WallPrediction(p50_s=SKEWED_WALL, p90_s=SKEWED_WALL, n_samples=3, clipped=False)


# ---------------- 2. one bad stored cmd does not break the rest ----------------


@pytest.mark.parametrize("bad", WRONG_SHAPES)
def test_a_history_row_whose_cmd_is_not_an_argv_is_passed_over(session, bad) -> None:
    session.add_all(
        [
            _done(1, 100.0),
            _done(2, 300.0),
            _done(3, 50.0, cmd_json=bad),  # newest-but-one: read before the rest
            _done(4, 200.0),
        ]
    )
    session.commit()
    assert predict_wall(session, "p1", "python t.py") == WallPrediction(
        p50_s=200.0, p90_s=280.0, n_samples=3, clipped=False
    )


@pytest.mark.parametrize("bad", [*WRONG_SHAPES, "not json"])
@pytest.mark.parametrize("where", ["queued", "running"])
def test_a_competitor_whose_cmd_is_not_an_argv_is_passed_over(session, bad, where) -> None:
    cache = make_predict_cache(session)
    cache.cache[("p1", "python t.py")] = WallPrediction(
        p50_s=100.0, p90_s=150.0, n_samples=5, clipped=False
    )
    target = _active(10)
    good_queued = _active(2)  # ahead of the target: adds its p50
    good_running = _active(1, state=JobState.RUNNING.value, started_at=NOW)  # adds 100
    if where == "queued":
        bad_job = _active(3, cmd_json=bad)
        queued, running = [bad_job, good_queued, target], [good_running]
    else:
        bad_job = _active(3, state=JobState.RUNNING.value, cmd_json=bad, started_at=NOW)
        queued, running = [good_queued, target], [bad_job, good_running]
    assert queue_start_eta(target, queued, running, cache, NOW) == 200.0
    # Positive control: the same row with a readable cmd is counted.
    bad_job.cmd_json = json.dumps(["python", "t.py"])
    assert queue_start_eta(target, queued, running, cache, NOW) == 300.0


def test_a_bad_history_row_does_not_turn_the_job_listing_into_a_500(client) -> None:
    """The same row through the real broker: `GET /jobs/{id}` and `GET /jobs`."""
    SessionLocal = client.app.state.SessionLocal
    with SessionLocal() as s:
        for i, wall in enumerate([100.0, 200.0, 300.0], start=1):
            job = _done(i, wall)
            job.project = "project-a"
            s.add(job)
        bad = _done(4, 50.0, cmd_json=WRONG_SHAPES[0])
        bad.project = "project-a"
        s.add(bad)
        s.commit()
    r = client.post(
        "/submit", json={"cmd": ["python", "t.py"], "cwd": "/tmp", "project": "project-a"}
    )
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]
    one = client.get(f"/jobs/{job_id}")
    assert one.status_code == 200, one.text
    assert one.json()["eta_basis"] == "history-N=3"
    assert one.json()["eta_p50_s"] == 200.0
    listing = client.get("/jobs", params={"state_filter": "queued"})
    assert listing.status_code == 200, listing.text
    assert [j["id"] for j in listing.json()] == [job_id]


# ---------------- 3. time left never exceeds the prediction ----------------


def test_a_start_after_now_leaves_the_whole_prediction_not_more() -> None:
    pred = WallPrediction(p50_s=100.0, p90_s=150.0, n_samples=5, clipped=False)
    ahead = _active(1, state=JobState.RUNNING.value, started_at=NOW + timedelta(seconds=30))
    # Old code: (130.0, 180.0).
    assert remaining_for_running(ahead, pred, NOW) == (100.0, 150.0)
    # Positive control: 30 s into the run, 30 s are gone.
    behind = _active(1, state=JobState.RUNNING.value, started_at=NOW - timedelta(seconds=30))
    assert remaining_for_running(behind, pred, NOW) == (70.0, 120.0)
