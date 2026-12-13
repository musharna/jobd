"""`queue_start_eta`: seconds until a queued job is expected to start.

The nightly mutation run (#189) left 19 of its 65 mutants alive (a local run
agreed): its tests had at most one competitor each, so a `continue` that
became `break`, a `+=` that became `=`, which of two pins may be `any`, and
every tie-break on priority and id went unobserved. Each case here builds the
queue and the running set by hand, reads the exact sum, and sits beside the
same competitor counted.

Predictions are put straight into the cache under their (project, cmd_head)
key, so each competitor's figure is a chosen binary-exact number; a lookup
under any other key falls through to an empty database and reads cold.

Three survivors are equivalent. Mutants 15 and 16 start `counted` at None or
True: `total` is still 0.0 whenever nothing was counted, so `return 0.0` and
`return total` give the same float. Mutant 49 reads `q.id >= target.id` for
`>`: a job whose id equals the target's was already skipped two lines up.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from jobd.db import Job, init_db, migrate
from jobd.estimator import WallPrediction, make_predict_cache, queue_start_eta
from jobd.models import JobState

NOW = datetime(2026, 4, 1, 12, 0, 0, tzinfo=UTC)

# p50 per (project, script). Chosen so every sum of a subset is distinct.
P50 = {
    ("p1", "a.py"): 1000.0,
    ("p1", "b.py"): 200.0,
    ("p2", "a.py"): 40.0,
    ("p2", "c.py"): 8.0,
}


def _pred(p50: float) -> WallPrediction:
    return WallPrediction(p50_s=p50, p90_s=p50 * 2, n_samples=5, clipped=False)


@pytest.fixture
def cache(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/empty.db", future=True)
    init_db(engine)
    migrate(engine)
    with sessionmaker(engine, future=True)() as s:
        c = make_predict_cache(s)
        for (project, script), p50 in P50.items():
            c.cache[(project, f"python {script}")] = _pred(p50)
        yield c


def _job(
    job_id: int,
    *,
    state: str = JobState.QUEUED.value,
    project: str = "p1",
    script: str = "a.py",
    pin: str = "any",
    priority: int = 50,
    elapsed_s: float | None = None,
) -> Job:
    return Job(
        id=job_id,
        project=project,
        host_pin=pin,
        priority=priority,
        state=state,
        cmd_json=json.dumps(["python", script]),
        cwd="/tmp",
        env_json="{}",
        submitted_at=NOW,
        started_at=None if elapsed_s is None else NOW - timedelta(seconds=elapsed_s),
    )


def _running(job_id: int, elapsed_s: float = 0.0, **kw) -> Job:
    return _job(job_id, state=JobState.RUNNING.value, elapsed_s=elapsed_s, **kw)


@pytest.mark.parametrize(
    "state",
    [JobState.RUNNING.value, JobState.ASSIGNED.value, JobState.COMPLETED.value],
)
def test_only_a_queued_target_has_a_start_eta(cache, state) -> None:
    running = [_running(1, script="b.py")]
    assert queue_start_eta(_job(9, state=state), [], running, cache, NOW) is None
    # Positive control: the same job, queued, waits out the running one.
    assert queue_start_eta(_job(9), [], running, cache, NOW) == 200.0


@pytest.mark.parametrize(
    ("target_pin", "other_pin", "shared"),
    [
        ("any", "any", True),
        ("any", "laptop", True),
        ("laptop", "any", True),
        ("laptop", "laptop", True),
        ("laptop", "desktop", False),
    ],
)
def test_two_jobs_share_a_pool_when_either_is_any_or_both_pin_one_host(
    cache, target_pin, other_pin, shared
) -> None:
    target = _job(9, pin=target_pin)
    running = [_running(1, script="b.py", pin=other_pin)]
    queued = [_job(2, script="b.py", pin=other_pin), target]
    assert queue_start_eta(target, [], running, cache, NOW) == (200.0 if shared else 0.0)
    assert queue_start_eta(target, queued, [], cache, NOW) == (200.0 if shared else 0.0)


def test_every_running_competitor_adds_its_remaining_p50(cache) -> None:
    running = [
        _running(1, script="a.py", elapsed_s=500.0),  # 1000 - 500
        _running(2, script="b.py", elapsed_s=72.0),  # 200 - 72
        _running(3, project="p2", script="c.py", elapsed_s=9.0),  # overdue: 0
        _running(4, project="p2", script="a.py", elapsed_s=0.0),  # 40
    ]
    assert queue_start_eta(_job(9), [], running, cache, NOW) == 500.0 + 128.0 + 0.0 + 40.0


def test_an_overdue_competitor_counts_as_starting_now(cache) -> None:
    running = [_running(1, script="b.py", elapsed_s=5000.0)]
    assert queue_start_eta(_job(9), [], running, cache, NOW) == 0.0
    # Positive control: a second of it left is a second's wait.
    running = [_running(1, script="b.py", elapsed_s=199.0)]
    assert queue_start_eta(_job(9), [], running, cache, NOW) == 1.0


def test_a_running_job_in_another_pool_or_with_no_prediction_is_passed_over(cache) -> None:
    target = _job(9, pin="laptop")
    running = [
        _running(1, script="a.py", pin="desktop"),  # other pool
        _running(2, script="cold.py"),  # no history
        _running(3, project="p3", script="a.py"),  # no history in p3
        _running(4, script="b.py", pin="laptop", elapsed_s=8.0),  # 192
        _running(5, project="p2", script="c.py", pin="any"),  # 8
    ]
    assert queue_start_eta(target, [], running, cache, NOW) == 200.0


def test_every_queued_job_ahead_adds_its_p50(cache) -> None:
    target = _job(10, priority=50)
    # Each job that is passed over comes before one that counts.
    queued = [
        target,  # itself
        _job(11, script="a.py", priority=50),  # same priority, later id: behind
        _job(2, script="a.py", priority=49),  # lower priority, earlier id: behind
        _job(3, script="b.py", priority=50),  # same priority, earlier id: ahead
        _job(20, project="p2", script="a.py", priority=51),  # higher priority, later id: ahead
        _job(4, project="p2", script="c.py", priority=90),  # higher priority, earlier id: ahead
    ]
    assert queue_start_eta(target, queued, [], cache, NOW) == 200.0 + 40.0 + 8.0


def test_a_queued_job_in_another_pool_or_with_no_prediction_is_passed_over(cache) -> None:
    target = _job(10, pin="laptop")
    queued = [
        _job(1, pin="desktop"),  # other pool
        _job(2, script="cold.py"),  # no history
        _job(3, project="p3"),  # no history in p3
        target,
        _job(4, script="b.py", pin="laptop"),  # 200
        _job(5, project="p2", script="c.py"),  # 8
    ]
    assert queue_start_eta(target, queued, [], cache, NOW) == 208.0


def test_running_and_queued_competition_add_up(cache) -> None:
    target = _job(10)
    running = [_running(1, script="a.py", elapsed_s=250.0)]  # 750
    queued = [_job(2, script="b.py"), target]  # 200
    assert queue_start_eta(target, queued, running, cache, NOW) == 950.0


def test_with_nothing_predictable_ahead_it_starts_now(cache) -> None:
    target = _job(10)
    queued = [_job(2, script="cold.py"), target, _job(11, script="a.py")]
    running = [_running(1, script="cold.py")]
    assert queue_start_eta(target, queued, running, cache, NOW) == 0.0
    # Positive control: one predictable job ahead and the wait is its p50.
    queued.append(_job(3, script="b.py"))
    assert queue_start_eta(target, queued, running, cache, NOW) == 200.0


def test_the_remaining_time_is_measured_at_the_now_passed_in(cache) -> None:
    running = [_running(1, script="a.py", elapsed_s=0.0)]
    later = NOW + timedelta(seconds=300)
    assert queue_start_eta(_job(9), [], running, cache, later) == 700.0
    assert queue_start_eta(_job(9), [], running, cache, NOW) == 1000.0
