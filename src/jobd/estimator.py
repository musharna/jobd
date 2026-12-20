"""Wall-time prediction + queue-aware ETA for jobd.

V1 design:
- Buckets: (project, cmd_head). cmd_head extracts a stable string from cmd
  (Path(argv[0]).name, plus next non-flag token for known wrappers).
- Source: existing jobs.db `started_at` / `finished_at` on completed jobs.
- Cold-start: <3 historical samples → return None for the bucket.
- Clip detection: any sample that ran within CLIP_THRESHOLD of its
  --max-wall cap is flagged so callers can warn "upper-bound clipped".
"""

from __future__ import annotations

import json
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from operator import attrgetter
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from jobd.db import Job
from jobd.models import JobState

HISTORY_WINDOW = 50
MIN_SAMPLES = 3
CLIP_THRESHOLD = 0.95
CMD_HEAD_MAX = 80
WRAPPERS = frozenset({"python", "python3", "python2", "Rscript", "R", "uv", "uvx", "bash", "sh"})


def cmd_head(cmd: list[str]) -> str:
    """Bucket key: stable digest of a command for time-estimation grouping.

    Examples:
        ["python", "train.py", "--seed", "0"]      -> "python train.py"
        ["/usr/bin/python3", "/abs/path/run.py"]   -> "python3 run.py"
        ["python", "-m", "torch.distributed.run"]  -> "python -m torch.distributed.run"
        ["Rscript", "pipeline.R"]                  -> "Rscript pipeline.R"
        ["./train.sh"]                             -> "train.sh"
        ["bash", "-c", "..."]                      -> "bash -c"
        []                                         -> ""
    """
    if not cmd:
        return ""
    head = Path(cmd[0]).name or cmd[0]
    if head not in WRAPPERS or len(cmd) < 2:
        return head[:CMD_HEAD_MAX]

    rest = cmd[1:]
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok == "-m" and i + 1 < len(rest):
            return f"{head} -m {rest[i + 1]}"[:CMD_HEAD_MAX]
        if tok == "-c":
            return f"{head} -c"[:CMD_HEAD_MAX]
        if tok.startswith("-"):
            i += 1
            continue
        return f"{head} {Path(tok).name}"[:CMD_HEAD_MAX]
    return head[:CMD_HEAD_MAX]


def _stored_head(cmd_json: str) -> str | None:
    """`cmd_head` of a stored row's `cmd_json`, or None if it is not an argv.

    The API stores only a JSON list of strings, but a row is read back as
    whatever the column holds; one that is not an argv (or not JSON, or NULL:
    `json.loads(None)` is a TypeError) is passed over by every reader here
    instead of raising out of `cmd_head` and failing the whole request it is a
    bystander to.
    """
    try:
        cmd = json.loads(cmd_json)
    except (TypeError, ValueError):
        return None
    if not isinstance(cmd, list):
        return None
    # A loop, not all(<genexpr>): this runs once per history row, and a
    # generator is one more counted call per row in benchmarks/perf.
    for tok in cmd:
        if not isinstance(tok, str):
            return None
    return cmd_head(cmd)


def _quantile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated quantile. Empty list → 0.0.

    The result lies between the two neighbours it interpolates. Written as
    `a * (1 - f) + b * f`, floating-point rounding could put it outside them:
    three runs of exactly 32200.176639 s gave a p90 of 32200.176638999998,
    below every sample and below the p50. Interpolating from the nearer
    neighbour (`a + d * f` below the midpoint, `b - d * (1 - f)` above it) is
    exact when `a == b` and stays within `[a, b]` otherwise.
    """
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = (n - 1) * q
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    a, b = sorted_vals[lo], sorted_vals[hi]
    d = b - a
    if frac < 0.5:
        return a + d * frac
    return b - d * (1 - frac)


@dataclass(frozen=True)
class WallPrediction:
    p50_s: float
    p90_s: float
    n_samples: int
    clipped: bool

    @property
    def basis(self) -> str:
        return f"history-N={self.n_samples}"


@dataclass(frozen=True)
class ColdStart:
    n_samples: int

    @property
    def basis(self) -> str:
        return f"insufficient-history-N={self.n_samples}"


def predict_wall(session: Session, project: str, head: str) -> WallPrediction | ColdStart:
    """Predict wall-time for a (project, cmd_head) bucket from history.

    Pulls completed jobs in this project (filtered to matching cmd_head in
    Python — cheap because HISTORY_WINDOW * 4 bound), computes p50/p90 on
    the most recent HISTORY_WINDOW matches, flags clipping.
    """
    if not head:
        return ColdStart(n_samples=0)

    stmt = (
        select(Job)
        .where(
            Job.project == project,
            Job.state == JobState.COMPLETED.value,
            Job.started_at.is_not(None),
            Job.finished_at.is_not(None),
        )
        .order_by(Job.id.desc())
        .limit(HISTORY_WINDOW * 4)
    )
    walls: list[float] = []
    clipped = 0
    for job in session.execute(stmt).scalars():
        if _stored_head(job.cmd_json) != head:
            continue
        if job.started_at is None or job.finished_at is None:
            continue
        wall = (job.finished_at - job.started_at).total_seconds()
        if wall <= 0:
            continue
        walls.append(wall)
        if job.max_wall_s and wall >= CLIP_THRESHOLD * job.max_wall_s:
            clipped += 1
        if len(walls) >= HISTORY_WINDOW:
            break

    n = len(walls)
    if n < MIN_SAMPLES:
        return ColdStart(n_samples=n)
    walls.sort()
    return WallPrediction(
        p50_s=_quantile(walls, 0.5),
        p90_s=_quantile(walls, 0.9),
        n_samples=n,
        clipped=clipped > 0,
    )


def remaining_for_running(
    job: Job, prediction: WallPrediction, now: datetime
) -> tuple[float, float]:
    """For a running job: (p50_remaining, p90_remaining), floored at 0.

    Never more than the prediction itself: a `started_at` after `now` (the
    clock stepped back) counts as no time elapsed, not as negative time.
    """
    if job.started_at is None:
        return prediction.p50_s, prediction.p90_s
    started = job.started_at
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    elapsed = max(0.0, (now - started).total_seconds())
    return max(0.0, prediction.p50_s - elapsed), max(0.0, prediction.p90_s - elapsed)


@dataclass
class _PredictCache:
    session: Session
    cache: dict[tuple[str, str], WallPrediction | ColdStart]

    def get(self, project: str, head: str) -> WallPrediction | ColdStart:
        key = (project, head)
        if key not in self.cache:
            self.cache[key] = predict_wall(self.session, project, head)
        return self.cache[key]


def make_predict_cache(session: Session) -> _PredictCache:
    return _PredictCache(session=session, cache={})


@dataclass
class _PoolQueue:
    """One pool's view of a queue snapshot, in scheduling order.

    `jobs` are the queued jobs competing for the pool, `keys` their scheduling
    keys (for bisect), and `sums[i]` the pool's running remainder plus the p50
    of the first `i` jobs; `sums` grows only as far as a priced target needs.
    """

    jobs: list[Job]
    keys: list[tuple[int, int]]
    sums: list[float]


class QueueStartPricer:
    """Start ETAs for the queued jobs of one queue snapshot, sharing the work.

    V1 model: eligible-worker set is approximated by host_pin equality (or
    `any`-pinned jobs share a single pool). For each running job competing
    for the same pool, sum max(0, p50 - elapsed). For each queued job ahead
    of the target in the same pool (higher priority, or equal priority and a
    lower id: the matcher's order), sum p50.

    Pricing every row of a listing one target at a time re-read and re-priced
    every competitor for each row: O(Q^2) parses and lookups per GET /jobs.
    Here the queue is sorted once, each pool's prefix sums are extended only
    as far as the furthest target priced so far, and each competitor's head
    and prediction are read at most once per snapshot, so pricing all Q rows
    is O(Q log Q) and pricing one is no more work than the queue ahead of it.

    Ids are assumed unique within the snapshot (they are primary keys).
    """

    def __init__(
        self,
        queued_jobs: Iterable[Job],
        running_jobs: Iterable[Job],
        cache: _PredictCache,
        now: datetime,
    ) -> None:
        self._queued = list(queued_jobs)
        self._running = list(running_jobs)
        self._cache = cache
        self._now = now
        self._order: list[Job] | None = None
        self._pools: dict[str, _PoolQueue] = {}
        # Per-snapshot memo by job id: p50 (queued) or remaining p50
        # (running), None when the job has no prediction.
        self._queued_p50: dict[int, float | None] = {}
        self._running_rem: dict[int, float | None] = {}

    def _predicted(self, job: Job) -> WallPrediction | None:
        head = _stored_head(job.cmd_json)
        if head is None:
            return None
        pred = self._cache.get(job.project, head)
        if not isinstance(pred, WallPrediction):
            return None
        return pred

    def _build_pool(self, pin: str) -> _PoolQueue:
        if self._order is None:
            # Higher priority value = scheduled first (matcher uses priority
            # desc), then lower id. Two stable attrgetter sorts, not a key
            # function: a lambda is one more counted call per row.
            order = sorted(self._queued, key=attrgetter("id"))
            order.sort(key=attrgetter("priority"), reverse=True)
            self._order = order
        if pin == "any":
            jobs = self._order
        else:
            jobs = [q for q in self._order if q.host_pin in ("any", pin)]
        base = 0.0
        for r in self._running:
            if pin != "any" and r.host_pin not in ("any", pin):
                continue
            if r.id not in self._running_rem:
                pred = self._predicted(r)
                self._running_rem[r.id] = (
                    None if pred is None else remaining_for_running(r, pred, self._now)[0]
                )
            rem = self._running_rem[r.id]
            if rem is not None:
                base += rem
        pool = _PoolQueue(jobs=jobs, keys=[(-q.priority, q.id) for q in jobs], sums=[base])
        self._pools[pin] = pool
        return pool

    def start_eta(self, target: Job) -> float | None:
        """Estimate seconds until `target` (a queued job) starts.

        Returns None for a target that is not QUEUED. It does not look up the
        target's own prediction: the caller (`_populate_eta`) asks for a start
        ETA only once the target has a wall prediction, since there is no
        point reporting a start ETA without a wall ETA to add to it.

        A competitor whose stored `cmd_json` is not an argv has no prediction
        and is passed over like any other unpredictable one. No competition,
        or no predictable competition, is 0.0: start immediately.
        """
        if target.state != JobState.QUEUED.value:
            return None
        # Inline, not a helper: the perf ratchet counts a call per row.
        pool = self._pools.get(target.host_pin)
        if pool is None:
            pool = self._build_pool(target.host_pin)
        # The target's own row has its own key, so bisect_left stops before it.
        ahead = bisect_left(pool.keys, (-target.priority, target.id))
        sums = pool.sums
        while len(sums) <= ahead:
            q = pool.jobs[len(sums) - 1]
            if q.id not in self._queued_p50:
                pred = self._predicted(q)
                self._queued_p50[q.id] = None if pred is None else pred.p50_s
            p50 = self._queued_p50[q.id]
            sums.append(sums[-1] if p50 is None else sums[-1] + p50)
        return sums[ahead]


def queue_start_eta(
    target: Job,
    queued_jobs: Iterable[Job],
    running_jobs: Iterable[Job],
    cache: _PredictCache,
    now: datetime,
) -> float | None:
    """Estimate seconds until `target` (a queued job) starts.

    One target against one snapshot; see `QueueStartPricer` for the model.
    To price many rows of the same snapshot, build one `QueueStartPricer`
    and call `start_eta` per row instead.
    """
    return QueueStartPricer(queued_jobs, running_jobs, cache, now).start_eta(target)
