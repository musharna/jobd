"""Property-based tests of `jobd.estimator`'s invariants.

Each property is checked against an oracle that does not share the code it
checks: `statistics.quantiles` for the interpolation, a plain re-statement of
the documented query (newest first, at most four windows of rows, at most one
window of matching runs) for `predict_wall`, and a per-competitor sum for
`queue_start_eta`. Deterministic (`derandomize=True`, no example database) and
bounded, so the module runs in seconds on every CI pass.

`_quantile`'s bounds were found false by a scratch run of this file before the
fix: three equal runs gave a p90 below the run.
"""

from __future__ import annotations

import itertools
import json
import random
import statistics
from datetime import UTC, datetime, timedelta

import pytest
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, delete
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from jobd.db import Job, init_db, migrate
from jobd.estimator import (
    CLIP_THRESHOLD,
    CMD_HEAD_MAX,
    HISTORY_WINDOW,
    MIN_SAMPLES,
    WRAPPERS,
    ColdStart,
    QueueStartPricer,
    WallPrediction,
    _quantile,
    cmd_head,
    make_predict_cache,
    predict_wall,
    queue_start_eta,
    remaining_for_running,
)
from jobd.models import JobState

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=200,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

NOW = datetime(2026, 4, 1, 12, 0, 0, tzinfo=UTC)
T0 = datetime(2026, 1, 1)  # naive, as SQLite hands DateTime columns back

# Sample values: wall-like positives at microsecond resolution, plus a small
# pool so that duplicates (the case the old interpolation got wrong) are common.
WALL_US = st.integers(1, 10**12)
WALLS = st.lists(
    st.one_of(
        WALL_US.map(lambda us: timedelta(microseconds=us).total_seconds()),
        st.sampled_from([32200.176639, 21198.183561, 0.1, 1.0, 3.0]),
        st.floats(min_value=-1e12, max_value=1e12, allow_nan=False),
    ),
    min_size=1,
    max_size=60,
)
QS = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)
TOKEN = st.text(min_size=0, max_size=20) | st.sampled_from(
    ["-m", "-c", "-u", "--", "-", "", ".", "..", "/", "a/b.py", "x" * 100, "é.py", "\x00"]
)
ARGV = st.lists(TOKEN, max_size=6)


# ---------------- _quantile ----------------


@PROPS
@given(vals=WALLS, q=QS)
@example(vals=[32200.176639] * 3, q=0.9)
def test_a_quantile_lies_between_the_least_and_greatest_value(vals, q) -> None:
    vals = sorted(vals)
    assert vals[0] <= _quantile(vals, q) <= vals[-1]


@PROPS
@given(vals=WALLS, q1=QS, q2=QS)
@example(vals=[21198.183561] * 3, q1=0.5, q2=0.9)
def test_a_higher_quantile_is_never_smaller(vals, q1, q2) -> None:
    vals = sorted(vals)
    lo, hi = sorted((q1, q2))
    assert _quantile(vals, lo) <= _quantile(vals, hi)


@PROPS
@given(vals=WALLS)
def test_the_ends_are_the_extremes_and_equal_values_are_returned_exactly(vals) -> None:
    vals = sorted(vals)
    assert _quantile(vals, 0.0) == vals[0]
    assert _quantile(vals, 1.0) == vals[-1]
    for q in (0.1, 0.5, 0.9):
        assert _quantile([vals[0]] * len(vals), q) == vals[0]


@PROPS
@given(vals=WALLS.filter(lambda v: len(v) >= 2))
def test_the_median_and_p90_agree_with_the_standard_library(vals) -> None:
    vals = sorted(vals)
    # `method="inclusive"` is the same (n - 1) * q linear interpolation.
    assert _quantile(vals, 0.5) == pytest.approx(
        statistics.quantiles(vals, n=2, method="inclusive")[0], rel=1e-12, abs=1e-9
    )
    assert _quantile(vals, 0.9) == pytest.approx(
        statistics.quantiles(vals, n=10, method="inclusive")[8], rel=1e-12, abs=1e-9
    )


def test_an_empty_list_is_zero() -> None:
    assert _quantile([], 0.9) == 0.0
    # Positive control: one value is that value at any q.
    assert _quantile([7.5], 0.9) == 7.5


# ---------------- cmd_head ----------------


@PROPS
@given(cmd=ARGV)
def test_a_head_is_a_bounded_string(cmd) -> None:
    head = cmd_head(cmd)
    assert isinstance(head, str)
    assert len(head) <= CMD_HEAD_MAX
    assert (head == "") == (cmd == [] or cmd[0] == "")


@PROPS
@given(
    name=st.text(min_size=1, max_size=20).filter(lambda s: "/" not in s and s not in {".", ".."}),
    parent=st.sampled_from(["/usr/bin", "./bin", "/opt/x/../y", "rel"]),
    rest=ARGV,
)
def test_the_program_counts_only_by_its_base_name(name, parent, rest) -> None:
    assert cmd_head([f"{parent}/{name}", *rest]) == cmd_head([name, *rest])


@PROPS
@given(head=st.text(min_size=1, max_size=20).filter(lambda s: "/" not in s), rest=ARGV)
def test_a_program_that_is_not_a_wrapper_ignores_its_arguments(head, rest) -> None:
    assume(head not in WRAPPERS and head not in {".", ".."})
    assert cmd_head([head, *rest]) == head[:CMD_HEAD_MAX]


@PROPS
@given(
    wrapper=st.sampled_from(sorted(WRAPPERS)),
    flags=st.lists(st.sampled_from(["-u", "-O", "--", "-", "-B"]), max_size=3),
    script=st.text(min_size=1, max_size=20).filter(
        lambda s: not s.startswith("-") and "/" not in s and s not in {".", ".."}
    ),
    extra=ARGV,
)
def test_a_wrapper_buckets_by_its_script_whatever_follows_it(wrapper, flags, script, extra) -> None:
    head = cmd_head([wrapper, *flags, f"/some/dir/{script}", *extra])
    assert head == f"{wrapper} {script}"[:CMD_HEAD_MAX]


# ---------------- predict_wall against an oracle ----------------


@pytest.fixture(scope="module")
def db():
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    init_db(engine)
    migrate(engine)
    yield sessionmaker(engine, future=True)
    engine.dispose()


HEADS = {"a": ["python", "a.py"], "b": ["python", "b.py"]}
ROW = st.fixed_dictionaries(
    {
        "project": st.sampled_from(["p1", "p2"]),
        "head": st.sampled_from(["a", "b", "bad"]),
        "state": st.sampled_from([JobState.COMPLETED.value, JobState.FAILED.value]),
        # Zero and negative walls, and runs on and around the clip line.
        "wall_us": st.integers(-5, 10**10) | st.sampled_from([0, 95_000_000, 100_000_000]),
        "started": st.booleans() | st.just(True),
        "max_wall_s": st.none() | st.sampled_from([0, 100, 1000]),
    }
)


def _oracle(rows, project: str, head_key: str):
    """The documented query, restated: newest first, four windows of rows, one
    window of positive-length matching runs, clipped if any is near its cap."""
    pool = [
        (i, r)
        for i, r in enumerate(rows, start=1)
        if r["project"] == project and r["state"] == JobState.COMPLETED.value and r["started"]
    ]
    pool.sort(key=lambda ir: -ir[0])
    pool = pool[: HISTORY_WINDOW * 4]
    walls, clipped = [], False
    for _, r in pool:
        if r["head"] != head_key or r["wall_us"] <= 0:
            continue
        wall = timedelta(microseconds=r["wall_us"]).total_seconds()
        walls.append(wall)
        clipped |= bool(r["max_wall_s"]) and wall >= CLIP_THRESHOLD * r["max_wall_s"]
        if len(walls) == HISTORY_WINDOW:
            break
    return walls, clipped


@PROPS
@given(rows=st.lists(ROW, max_size=70), project=st.sampled_from(["p1", "p2"]))
def test_predict_wall_matches_the_documented_query(db, rows, project) -> None:
    with db() as s:
        s.execute(delete(Job))
        for i, r in enumerate(rows, start=1):
            start = T0 + timedelta(seconds=i)
            s.add(
                Job(
                    id=i,
                    project=r["project"],
                    host_pin="any",
                    priority=50,
                    state=r["state"],
                    cmd_json='{"not": "an argv"}'
                    if r["head"] == "bad"
                    else json.dumps(HEADS[r["head"]]),
                    cwd="/tmp",
                    env_json="{}",
                    submitted_at=start,
                    started_at=start if r["started"] else None,
                    finished_at=start + timedelta(microseconds=r["wall_us"]),
                    max_wall_s=r["max_wall_s"],
                )
            )
        s.commit()
        pred = predict_wall(s, project, "python a.py")

    walls, clipped = _oracle(rows, project, "a")
    if len(walls) < MIN_SAMPLES:
        assert pred == ColdStart(n_samples=len(walls))
        return
    walls.sort()
    assert isinstance(pred, WallPrediction)
    assert (pred.n_samples, pred.clipped) == (len(walls), clipped)
    assert walls[0] <= pred.p50_s <= pred.p90_s <= walls[-1]
    assert pred.p50_s == pytest.approx(statistics.median(walls), rel=1e-12)
    assert pred.p90_s == pytest.approx(
        statistics.quantiles(walls, n=10, method="inclusive")[8], rel=1e-12
    )


# ---------------- remaining_for_running ----------------


@PROPS
@given(
    p50=st.floats(min_value=0, max_value=1e9),
    spread=st.floats(min_value=0, max_value=1e9),
    offset_us=st.none() | st.integers(-(10**13), 10**13),
    naive=st.booleans(),
)
def test_time_left_is_between_zero_and_the_prediction(p50, spread, offset_us, naive) -> None:
    pred = WallPrediction(p50_s=p50, p90_s=p50 + spread, n_samples=5, clipped=False)
    if offset_us is None:
        # Not started yet (no `started_at`): all of the prediction is left.
        assert remaining_for_running(Job(), pred, NOW) == (pred.p50_s, pred.p90_s)
        return
    started = NOW - timedelta(microseconds=offset_us)
    job = Job(started_at=started.replace(tzinfo=None) if naive else started)
    rem50, rem90 = remaining_for_running(job, pred, NOW)
    assert 0.0 <= rem50 <= pred.p50_s
    assert 0.0 <= rem90 <= pred.p90_s
    assert rem50 <= rem90
    # Elapsed time is what it takes off, and only when it has elapsed.
    elapsed = max(0.0, offset_us / 1e6)
    assert rem50 == pytest.approx(max(0.0, pred.p50_s - elapsed), abs=1e-6)


# ---------------- queue_start_eta ----------------

# Integer p50s keep every sum exact, so reordering the lists cannot move it.
P50 = {"a.py": 1000.0, "b.py": 64.0}
COMPETITOR = st.fixed_dictionaries(
    {
        "running": st.booleans(),
        "pin": st.sampled_from(["any", "h1", "h2"]),
        "priority": st.integers(40, 60),
        "script": st.sampled_from(["a.py", "b.py", "cold.py", "bad"]),
        "elapsed_s": st.integers(-100, 2000),
    }
)


def _competitor(job_id: int, c: dict) -> Job:
    cmd_json = "[1, 2]" if c["script"] == "bad" else json.dumps(["python", c["script"]])
    return Job(
        id=job_id,
        project="p1",
        host_pin=c["pin"],
        priority=c["priority"],
        state=JobState.RUNNING.value if c["running"] else JobState.QUEUED.value,
        cmd_json=cmd_json,
        started_at=(NOW - timedelta(seconds=c["elapsed_s"])) if c["running"] else None,
    )


def _expected(target: Job, comps: list[Job], specs: list[dict]) -> float:
    total = 0.0
    for job, c in zip(comps, specs, strict=True):
        if not (target.host_pin == "any" or job.host_pin in ("any", target.host_pin)):
            continue
        p50 = P50.get(c["script"])
        if p50 is None:
            continue
        if c["running"]:
            total += max(0.0, p50 - max(0, c["elapsed_s"]))
        elif job.priority > target.priority or (
            job.priority == target.priority and job.id < target.id
        ):
            total += p50
    return total


@PROPS
@given(
    specs=st.lists(COMPETITOR, max_size=12),
    target_pin=st.sampled_from(["any", "h1"]),
    target_priority=st.integers(40, 60),
    target_slot=st.integers(0, 12),
    seed=st.integers(0, 2**32 - 1),
)
def test_the_start_eta_is_the_sum_over_competitors_in_any_order(
    db, specs, target_pin, target_priority, target_slot, seed
) -> None:
    ids = list(range(1, len(specs) + 2))
    target_id = ids.pop(min(target_slot, len(specs)))
    comps = [_competitor(i, c) for i, c in zip(ids, specs, strict=True)]
    target = Job(
        id=target_id,
        project="p1",
        host_pin=target_pin,
        priority=target_priority,
        state=JobState.QUEUED.value,
        cmd_json=json.dumps(["python", "a.py"]),
    )
    with db() as s:
        s.execute(delete(Job))
        s.commit()
        cache = make_predict_cache(s)
        for script, p50 in P50.items():
            cache.cache[("p1", f"python {script}")] = WallPrediction(
                p50_s=p50, p90_s=p50 * 2, n_samples=5, clipped=False
            )
        queued = [target, *(j for j in comps if j.state == JobState.QUEUED.value)]
        running = [j for j in comps if j.state == JobState.RUNNING.value]
        want = _expected(target, comps, specs)
        assert queue_start_eta(target, queued, running, cache, NOW) == want
        rng = random.Random(seed)
        rng.shuffle(queued)
        rng.shuffle(running)
        assert queue_start_eta(target, queued, running, cache, NOW) == want
        # One more competitor never makes the wait shorter.
        extra = Job(
            id=0,
            project="p1",
            host_pin="any",
            priority=target_priority,
            state=JobState.QUEUED.value,
            cmd_json=json.dumps(["python", "b.py"]),
        )
        assert queue_start_eta(target, [*queued, extra], running, cache, NOW) == want + 64.0


def test_every_permutation_of_a_small_queue_gives_one_answer(db) -> None:
    """Exhaustive positive control for the order property above."""
    specs = [
        {"running": False, "pin": "any", "priority": 50, "script": "a.py", "elapsed_s": 0},
        {"running": False, "pin": "h1", "priority": 55, "script": "b.py", "elapsed_s": 0},
        {"running": False, "pin": "any", "priority": 50, "script": "bad", "elapsed_s": 0},
        {"running": False, "pin": "h2", "priority": 60, "script": "a.py", "elapsed_s": 0},
    ]
    comps = [_competitor(i, c) for i, c in enumerate(specs, start=1)]
    target = Job(
        id=9,
        project="p1",
        host_pin="h1",
        priority=50,
        state=JobState.QUEUED.value,
        cmd_json=json.dumps(["python", "a.py"]),
    )
    with db() as s:
        cache = make_predict_cache(s)
        for script, p50 in P50.items():
            cache.cache[("p1", f"python {script}")] = WallPrediction(
                p50_s=p50, p90_s=p50, n_samples=5, clipped=False
            )
        answers = {
            queue_start_eta(target, [target, *perm], [], cache, NOW)
            for perm in itertools.permutations(comps)
        }
    # a.py any (1000) + b.py on h1 (64); the bad row and the h2 job do not count.
    assert answers == {1064.0}


@PROPS
@given(specs=st.lists(COMPETITOR, max_size=16), seed=st.integers(0, 2**32 - 1))
def test_one_pricer_prices_every_queued_row_of_a_snapshot_as_alone(db, specs, seed) -> None:
    """GET /jobs prices every queued row with one `QueueStartPricer` (its pool
    prefix sums and per-job predictions are shared across rows). In any row
    order, each answer is the per-competitor sum for that row alone, and each
    job's prediction is looked up at most once for the whole snapshot."""
    comps = [_competitor(i, c) for i, c in enumerate(specs, start=1)]
    queued = [j for j in comps if j.state == JobState.QUEUED.value]
    running = [j for j in comps if j.state == JobState.RUNNING.value]
    with db() as s:
        s.execute(delete(Job))
        s.commit()
        cache = make_predict_cache(s)
        for script, p50 in P50.items():
            cache.cache[("p1", f"python {script}")] = WallPrediction(
                p50_s=p50, p90_s=p50 * 2, n_samples=5, clipped=False
            )
        lookups: list[tuple[str, str]] = []

        class _Counting:
            def get(self, project: str, head: str) -> WallPrediction | ColdStart:
                lookups.append((project, head))
                return cache.get(project, head)

        pricer = QueueStartPricer(queued, running, _Counting(), NOW)
        rows = list(queued)
        random.Random(seed).shuffle(rows)
        got = {t.id: pricer.start_eta(t) for t in rows}
        want = {}
        for t in rows:
            others = [(j, c) for j, c in zip(comps, specs, strict=True) if j is not t]
            want[t.id] = _expected(t, [j for j, _ in others], [c for _, c in others])
        assert got == want
        # Positive control: the one-target entry point agrees row by row.
        assert got == {t.id: queue_start_eta(t, queued, running, cache, NOW) for t in rows}
        # A running row is not a queued one, whatever the pricer has cached.
        for r in running:
            assert pricer.start_eta(r) is None
        assert len(lookups) <= len(comps), lookups
