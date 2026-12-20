"""Job state-machine transitions, dependency cascade, and heartbeat reconcile.

Helpers over a SQLAlchemy session + Job rows — no app/closure scope — so the
app factory and the sweeper can share the exact same transition rules. One
layering wart: `_reject_stale_worker` raises `fastapi.HTTPException` directly,
so this module isn't fully web-framework-free.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import and_, func, or_, select

from jobd.broker.constants import (
    _DEPENDS_TERMINAL,
    _DEPENDS_TERMINAL_ANY,
    _FAILED_SIDE_TERMINAL,
    _PARENT_FAILED_WARNING_PREFIX,
    ORPHAN_SETTLE_S_DEFAULT,
    RECONCILE_MIN_AGE_SECONDS,
    RECONCILE_MISS_THRESHOLD,
)
from jobd.broker.events import _emit_event
from jobd.db import Job, Worker
from jobd.envnum import env_number
from jobd.models import JobRequires, JobState

# Parent ids per IN (...) list in `_deps_satisfied_bulk`. SQLite refuses a
# statement with more than 32766 bound parameters ("too many SQL variables";
# 999 before 3.32), and the dispatch gate binds one per distinct parent of
# every queued job, so a deep queue failed every /next-job.
_PARENT_CHUNK = 500


def _deps_satisfied(job: Job, session) -> bool:
    """True iff job's depends_on list is empty OR every parent has reached a
    terminal state that matches the child's policy.

    Policy:
      - depends_on_any_exit=False (default): parents must reach COMPLETED.
        If any parent is FAILED/CANCELLED/ORPHANED/PREEMPTED/SCHEDULING_TIMEOUT,
        the child will be cascade-cancelled elsewhere — return False here so the
        matcher doesn't dispatch it while the cascade is still pending.
      - depends_on_any_exit=True: any terminal state unblocks, except an
        UNSETTLED orphan (`_unsettled_orphans`): ORPHANED for a worker-gone reason
        is the one terminal a heartbeat can turn back into RUNNING, so until that
        is ruled out the parent may still be running beside the child.

    Single-job convenience wrapper over `_deps_satisfied_bulk`, which is the one
    implementation of this policy. Keeping two copies of the terminal-state rules in
    sync by hand is exactly the drift the 2026-07-12 audit kept finding, so there is
    only one.
    """
    return job.id in _deps_satisfied_bulk([job], session)


def _deps_satisfied_bulk(jobs: Sequence[Job], session) -> set[int]:
    """Batched `_deps_satisfied`: return the ids of `jobs` whose deps are satisfied.

    Same policy as `_deps_satisfied` — this exists purely to collapse its N+1 read
    pattern. The dispatch path calls it once per queued job, per claim attempt, per
    parked worker, and every parked worker re-attempts on each wake and again every
    _LONGPOLL_RECHECK_S seconds, so a per-parent point-read multiplies fast.

    Reads every distinct parent's state in ONE query, then decides in memory.

    Freshness note (this is load-bearing — see the H-1 regression, v0.5.13): the
    parent states come from a direct `SELECT id, state`, which returns row tuples
    and therefore bypasses the identity map entirely. `session.get()` does not: with
    `expire_on_commit=False` it can hand back a cached ORM object carrying a
    pre-commit state, which is precisely how the original H-1 cascade fix became a
    silent no-op. So this is not merely as fresh as the loop it replaces, it is
    strictly fresher. Do NOT "optimize" it by caching the result across attempts —
    the freshness is the point, not the query count.
    """
    if not jobs:
        return set()

    deps_by_job: dict[int, list[int]] = {}
    parent_ids: set[int] = set()
    for job in jobs:
        deps = json.loads(job.depends_on_json or "[]")
        deps_by_job[job.id] = deps
        parent_ids.update(deps)

    parent_state: dict[int, str] = {}
    unsettled: set[int] = set()
    if parent_ids:
        # One IN (...) per _PARENT_CHUNK ids: the queue's distinct parents are
        # unbounded, SQLite's bound-variable limit is not.
        ordered = sorted(parent_ids)
        rows = []
        for start in range(0, len(ordered), _PARENT_CHUNK):
            rows += session.execute(
                select(
                    Job.id, Job.state, Job.termination_reason, Job.finished_at, Job.worker
                ).where(Job.id.in_(ordered[start : start + _PARENT_CHUNK]))
            ).all()
        parent_state = {r[0]: r[1] for r in rows}
        gone = [r for r in rows if r[1] == JobState.ORPHANED.value and r[2] in _WORKER_GONE_REASONS]
        if gone and any(j.depends_on_any_exit for j in jobs):
            unsettled = _unsettled_orphans(session, gone)

    satisfied: set[int] = set()
    for job in jobs:
        deps = deps_by_job[job.id]
        if not deps:
            satisfied.add(job.id)
            continue
        terminal = _DEPENDS_TERMINAL_ANY if job.depends_on_any_exit else _DEPENDS_TERMINAL
        for dep_id in deps:
            if dep_id not in parent_state:
                # Pruned parent — treat as satisfied (generous default), matching
                # `_deps_satisfied`'s `parent is None` branch.
                continue
            if parent_state[dep_id] not in terminal:
                break
            if dep_id in unsettled and job.depends_on_any_exit:
                break
        else:
            satisfied.add(job.id)
    return satisfied


def _naive_utc(dt: datetime | None) -> datetime | None:
    if dt is None or dt.tzinfo is None:
        return dt
    return dt.astimezone(UTC).replace(tzinfo=None)


def _unsettled_orphans(session, rows) -> set[int]:
    """Ids of worker-gone orphans whose worker could still resurrect them.

    `rows` are (id, state, termination_reason, finished_at, worker) for ORPHANED
    parents with a `_WORKER_GONE_REASONS` reason. Such an orphan SETTLES when either:
      - its worker has heartbeated since the orphan was written: that heartbeat ran
        `_resurrect_reported_orphans` in the same transaction that stamped
        `last_heartbeat`, so a job still ORPHANED after it was not reported, or
      - JOBD_ORPHAN_SETTLE_S has passed since the orphan (a worker that never
        returns must not strand the child; a freeze longer than this can still
        resurrect a parent beside a running child — the bounded residual).
    An orphan with no finished_at (no writer leaves one) is treated as settled,
    which is the pre-0.5.54 behavior. Both reads are direct row selects, so they
    are as fresh as the parent-state read (see the freshness note above).
    """
    settle_s = orphan_settle_s()
    now = datetime.now(UTC).replace(tzinfo=None)
    hosts = {r[4] for r in rows if r[4]}
    last_hb = (
        dict(
            session.execute(
                select(Worker.host, Worker.last_heartbeat).where(Worker.host.in_(hosts))
            ).all()
        )
        if hosts
        else {}
    )
    unsettled: set[int] = set()
    for jid, _state, _reason, finished_at, worker in rows:
        fin = _naive_utc(finished_at)
        if fin is None or (now - fin).total_seconds() >= settle_s:
            continue
        hb = _naive_utc(last_hb.get(worker))
        if hb is not None and hb > fin:
            continue
        unsettled.add(jid)
    return unsettled


def orphan_settle_s() -> float:
    """JOBD_ORPHAN_SETTLE_S. A value that is not a number raises ValueError
    naming it (build_app checks it at start-up); it used to read as 1800."""
    return env_number("JOBD_ORPHAN_SETTLE_S", ORPHAN_SETTLE_S_DEFAULT, float)


def _job_requires_idempotent(job: Job) -> bool:
    """Whether the submitter declared this job idempotent (requires.idempotent).

    Malformed or absent requires_json => False: non-idempotent is the safe
    default (longer reclaim windows; orphan instead of requeue). This is a
    POLICY decision that used to be pasted at three reclaim/reconcile sites —
    the kind of triplication where one copy gets edited and two don't
    (audit 2026-07-15 L-5).
    """
    if not job.requires_json or job.requires_json == "{}":
        return False
    try:
        return bool(JobRequires.model_validate_json(job.requires_json).idempotent)
    except Exception:
        return False


def _cas_state(
    session, job_id: int, expected: tuple[JobState, ...], *, fence: tuple = (), **values
) -> int:
    """Compare-and-swap a job's state: apply `values` only if the row is still
    in one of `expected`. Returns the affected rowcount — 1 = we won, 0 = the
    state changed between the caller's read and this write (another request, or
    the matcher's atomic queued->assigned claim).

    Mirrors that claim (next_job) so every transition write is guarded, closing
    the read-check-write TOCTOU: without it a `cancel` could overwrite a
    concurrent claim to CANCELLED without setting `signal`, and the worker would
    then run to completion a job the user was told was cancelled; likewise a
    late `/complete` could clobber a sweeper-set ORPHANED (and vice versa).

    `fence` adds predicates to the same WHERE, for a decision that rested on
    more of the row than its state (see `_same_claim`)."""
    result = session.execute(
        Job.__table__.update()  # type: ignore[attr-defined]  # SQLAlchemy: Table.update on __table__
        .where(Job.id == job_id, Job.state.in_([s.value for s in expected]), *fence)
        .values(**values)
    )
    return int(result.rowcount)


def _same_claim(job: Job) -> tuple:
    """WHERE predicates: the row still carries the claim `job` was read with.

    A worker report (/started, /complete, /refuse-admission) is checked against
    the claim by `_reject_stale_worker` on a READ. Between that read and the
    write, the sweeper can requeue the job and another worker claim it, or a
    duplicate of the same report can requeue it for a retry; a write guarded on
    state alone then lands on the next claim. Fencing the write on the owner and
    dispatch_seq it was validated against makes the check and the write one
    atomic step. A claim bumps dispatch_seq and sets worker; a requeue clears
    worker; so any of them moves the row off this predicate."""
    owner = Job.worker.is_(None) if job.worker is None else Job.worker == job.worker
    return (owner, func.coalesce(Job.dispatch_seq, 0) == (job.dispatch_seq or 0))


def _requeue_or_honor_cancel(
    session,
    job_id: int,
    expected: tuple[JobState, ...],
    *,
    now: datetime,
    reset_queue_clock: bool = True,
    fence: tuple = (),
    **requeue_values,
) -> str:
    """Tear down a claim: requeue the job — unless a user cancel is pending.

    Every requeue site clears `signal` (M1) so a stale preempt can't kill the
    re-run. But a pending *cancel* is durable user intent, not an
    incarnation-scoped artifact: erasing it re-runs — possibly on another
    host — a job the user was already told was being cancelled (audit
    2026-07-05 A2). Honor it instead: the workload never started (ASSIGNED)
    or is being torn down anyway, so CANCELLED is the truthful outcome.

    Both writes qualify the WHERE on `signal` as well as `state`, so a cancel
    landing between the caller's read and this write can't be dropped either.

    Returns "cancelled" (caller must refresh, cascade, and emit job_cancelled
    after its commit — a cancel is a failed-side terminal), "requeued" (normal
    requeue; any non-cancel signal cleared), or "lost" (the row left
    `expected`, or `fence`, under us — caller must not touch it)."""
    if _honor_pending_cancel(session, job_id, expected, now=now, fence=fence):
        return "cancelled"
    # M-1 (audit 2026-07-10): reset the scheduling_timeout queue-clock on
    # requeue, so a job that dispatched, ran for hours, then got reclaimed on a
    # worker death is not immediately killed by a scheduling_timeout measured
    # from its original submit. submitted_at is left untouched (it orders the
    # queue). audit 2026-07-12: but NOT on a refuse-admission requeue — that
    # job never ran and is being RE-ROUTED, which is exactly the "unscheduled"
    # time scheduling_timeout is meant to bound. Resetting the clock there lets
    # a job oscillating on gpu_contention (refusal doesn't grow the exclusion
    # set) evade scheduling_timeout forever, so those callers pass
    # reset_queue_clock=False.
    values: dict = {"signal": None, **requeue_values}
    if reset_queue_clock:
        values["last_enqueued_at"] = now
    result = session.execute(
        Job.__table__.update()  # type: ignore[attr-defined]  # SQLAlchemy: Table.update on __table__
        .where(
            Job.id == job_id,
            Job.state.in_([s.value for s in expected]),
            or_(Job.signal.is_(None), Job.signal != "cancel"),
            *fence,
        )
        .values(**values)
    )
    return "requeued" if int(result.rowcount) else "lost"


def _honor_pending_cancel(
    session, job_id: int, expected: tuple[JobState, ...], *, now: datetime, fence: tuple = ()
) -> int:
    """Signal-qualified CAS: transition the job to CANCELLED iff it is still in
    one of `expected` AND a user 'cancel' signal is pending. Returns rowcount
    (1 = cancel honored; the caller must refresh, cascade, and emit
    job_cancelled after its commit). Used wherever a claim is being torn down
    and a pending cancel makes the teardown disposition moot (A2)."""
    result = session.execute(
        Job.__table__.update()  # type: ignore[attr-defined]  # SQLAlchemy: Table.update on __table__
        .where(
            Job.id == job_id,
            Job.state.in_([s.value for s in expected]),
            Job.signal == "cancel",
            *fence,
        )
        .values(
            state=JobState.CANCELLED.value,
            finished_at=now,
            worker=None,
            started_at=None,
            signal=None,
        )
    )
    return int(result.rowcount)


def _reject_stale_worker(
    job_worker: str | None,
    reporting: str | None,
    job_id: int,
    action: str,
    *,
    job_seq: int | None = None,
    reporting_seq: int | None = None,
) -> None:
    """Raise 409 if a worker other than the job's current owner is reporting.

    A job reclaimed after a partition (sweeper/reconcile requeue) and
    re-dispatched to a fresh worker can still receive /log, /started, or
    /complete from the ORIGINAL worker, which kept running the workload.
    Accepting those would clobber the current run's record/log or terminal-ize
    the re-dispatched job under the wrong worker (M2 double-execution). The
    reporting worker is carried in the `X-Jobd-Worker` header; `reporting is
    None` means a pre-header worker binary — skip the check (backward
    compatible), preserving the old best-effort behavior for old workers.

    The hostname alone cannot tell two runs on the SAME host apart: a job
    requeued and re-claimed by the host that ran it first gets reports from both
    runs under one X-Jobd-Worker. So the claim's `dispatch_seq` is compared too
    (X-Jobd-Dispatch); absent = an older worker, hostname check only."""
    if reporting is not None and reporting != job_worker:
        raise HTTPException(
            status_code=409,
            detail=(
                f"job {job_id} is owned by worker {job_worker!r}, not {reporting!r}; "
                f"refusing stale {action}"
            ),
        )
    if reporting_seq is not None and reporting_seq != (job_seq or 0):
        raise HTTPException(
            status_code=409,
            detail=(
                f"job {job_id} is on dispatch {job_seq or 0}, not {reporting_seq}; "
                f"refusing stale {action} from an earlier claim"
            ),
        )


class CascadeCancel(tuple[int, str]):
    """One child `_cascade_on_parent_terminal` cancelled: the `(job_id, project)`
    pair every caller unpacks, plus the parent it was cancelled THROUGH as
    attributes (the way `os.stat_result` carries fields beyond its tuple). In
    A<-B<-C a cascade started by A cancels C through B, and C's event must say
    so, as its `parent_failed` stamp does."""

    parent_job: int
    parent_state: str

    def __new__(cls, job_id: int, project: str, parent_job: int, parent_state: str):
        self = super().__new__(cls, (job_id, project))
        self.parent_job = parent_job
        self.parent_state = parent_state
        return self


def _cascade_on_parent_terminal(session, parent: Job) -> list[tuple[int, str]]:
    """When `parent` reaches a failed-side terminal state, transitively cancel
    the QUEUED descendants that did not opt into depends_on_any_exit. Returns
    a `CascadeCancel` (child_id, project; the parent it was cancelled through)
    for every cancelled job so the caller can emit
    `job_cancelled` events (by='cascade', schema-v2) AFTER its commit.

    Transitive: a cancelled child is itself a failed-side terminal, so its own
    default-policy children must cascade too. In A<-B<-C, A failing cancels B,
    and B's cancellation must cancel C — the old single-level pass stranded C in
    QUEUED forever. Fan-in is handled by the depends_on membership test: a
    non-any-exit child needs ALL parents COMPLETED, so any one failing cancels
    it. Diamonds are safe — each job is cancelled at most once (`processed`)."""
    if parent.state not in _FAILED_SIDE_TERMINAL:
        return []
    # SQLite stores datetimes as naive UTC; keep finished_at/warning_at naive.
    now = datetime.now(UTC).replace(tzinfo=None)
    # Index the currently-QUEUED default-policy children by every parent id they
    # depend on. Built once from a snapshot: the traversal only cancels rows
    # (shrinking the live QUEUED set), never adds, so the snapshot stays a valid
    # superset and no row is re-queried mid-cascade.
    candidates = (
        session.execute(select(Job).where(Job.state == JobState.QUEUED.value)).scalars().all()
    )
    children_by_parent: dict[int, list[Job]] = {}
    for child in candidates:
        if child.depends_on_any_exit:
            continue
        for dep_id in json.loads(child.depends_on_json or "[]"):
            children_by_parent.setdefault(dep_id, []).append(child)
    cancelled: list[tuple[int, str]] = []
    processed: set[int] = set()
    # (parent_id, parent_state) frontier — the state annotates each child's
    # warning so it names the actual failed ancestor.
    frontier: list[tuple[int, object]] = [(parent.id, parent.state)]
    while frontier:
        pid, pstate = frontier.pop()
        for child in children_by_parent.get(pid, []):
            if child.id in processed:
                continue
            processed.add(child.id)
            # CAS on QUEUED rather than a plain ORM assignment (F5, audit
            # 2026-07-15): a user cancel that lands between the snapshot above
            # and this write must win untouched — overwriting it would stamp a
            # parent_failed warning on a HUMAN cancel, making it wrongly
            # restorable by a later parent resurrect's un-cascade.
            if not _cas_state(
                session,
                child.id,
                (JobState.QUEUED,),
                state=JobState.CANCELLED.value,
                finished_at=now,
                warning=f"{_PARENT_FAILED_WARNING_PREFIX}{pid} → {pstate}",
                warning_at=now,
            ):
                continue
            cancelled.append(CascadeCancel(child.id, child.project, pid, str(pstate)))
            # The cancelled child is now a failed-side terminal; cascade to its
            # own default-policy children.
            frontier.append((child.id, JobState.CANCELLED.value))
    return cancelled


def _emit_cascade_cancellations(
    logs_dir: Path,
    cancelled: list[tuple[int, str]],
    parent_id: int,
    parent_state: str,
) -> None:
    """Emit one `job_cancelled` event (by='cascade') per child cancelled by
    `_cascade_on_parent_terminal`. Call this AFTER the caller's commit so a
    failed commit can't leave events.jsonl claiming a cancel the DB never
    recorded.

    `parent_id` / `parent_state` name the job whose terminal started the
    cascade. A `CascadeCancel` names the parent the child was cancelled
    through instead: for a grandchild that is not the same job."""
    for record in cancelled:
        child_id, child_project = record
        _emit_event(
            logs_dir,
            "job_cancelled",
            source="broker",
            job_id=child_id,
            project=child_project,
            prior_state=JobState.QUEUED.value,
            by="cascade",
            parent_job=getattr(record, "parent_job", parent_id),
            parent_state=getattr(record, "parent_state", parent_state),
        )


def _promote_launched(session, host: str, pid_job_ids: set[int]) -> list[tuple[int, str]]:
    """ASSIGNED -> RUNNING for each job `host` reports pids for.

    The worker registers a job's pid inventory only after Popen returns, so a
    heartbeat carrying it is launch evidence — the same fact `/started` reports,
    on a channel that repeats every few seconds. `/started` is sent once; when it
    was lost, the job used to stay ASSIGNED for its whole run, outside the
    wall-clock backstop and inside the "never launched" requeue paths.

    CAS on ASSIGNED and on the claiming host. Mutates rows only; the caller
    commits and emits. Returns (job_id, project) for each promotion."""
    if not pid_job_ids:
        return []
    rows = (
        session.execute(
            select(Job).where(
                Job.id.in_(pid_job_ids),
                Job.worker == host,
                Job.state == JobState.ASSIGNED.value,
            )
        )
        .scalars()
        .all()
    )
    promoted: list[tuple[int, str]] = []
    for j in rows:
        if _cas_state(session, j.id, (JobState.ASSIGNED,), state=JobState.RUNNING.value):
            session.refresh(j)
            promoted.append((j.id, j.project))
    return promoted


def _reconcile_worker_in_flight(
    session,
    host: str,
    reported: set[int],
) -> tuple[
    list[tuple[int, str]],
    list[tuple[int, str, list[tuple[int, str]]]],
    list[int],
    list[tuple[int, str, str]],
    list[tuple[int, str]],
    list[tuple[int, str]],
]:
    """SIGTERM-drain Phase 2: reconcile a worker's reported in-flight set
    against broker-side claims (docs/runbook.md, "Drain / restart a worker").

    Reconciles BOTH directions. Forward: a job the broker claims is running that
    the worker does not report (the worker died and restarted) is requeued or
    orphaned. Reverse: a job the worker DOES report that the broker wrote off as
    worker_died/worker_restarted is resurrected — see `_resurrect_reported_orphans`,
    added after a live worker's job ran four hours past its own obituary.

    A worker that died without draining (SIGKILL, crash, power loss) restarts
    within seconds under Restart=on-failure and heartbeats again — refreshing
    the liveness clock the dead-worker reaper keys on — while knowing nothing
    about the jobs it was running. Those jobs would strand in RUNNING/ASSIGNED
    forever. Any job claimed by `host`, older than RECONCILE_MIN_AGE_SECONDS
    since its claim, and missing from RECONCILE_MISS_THRESHOLD consecutive
    reports gets the worker-died disposition. Idempotent jobs requeue. A
    non-idempotent ASSIGNED job the worker NEVER reported in flight requeues:
    the /next-job response was lost, so nothing launched (the heartbeat-keyed
    reaper never catches this). Every other non-idempotent job goes ORPHANED
    with termination_reason="worker_restarted" and cascades to dependents —
    including an ASSIGNED one the worker did acknowledge, because ASSIGNED does
    not mean "never launched": a lost /started leaves a launched job ASSIGNED,
    and a restarted worker does not kill its scope (2026-12-02, TLA+ model).

    Mutates job rows only — the caller commits, then emits the returned
    (orphan_records, cascade_records, requeued_ids, cancelled_records).
    """
    now = datetime.now(UTC).replace(tzinfo=None)
    orphan_records: list[tuple[int, str]] = []
    cascade_records: list[tuple[int, str, list[tuple[int, str]]]] = []
    requeued: list[int] = []
    cancelled_records: list[tuple[int, str, str]] = []
    claimed = (
        session.execute(
            select(Job).where(
                Job.state.in_([JobState.ASSIGNED.value, JobState.RUNNING.value]),
                Job.worker == host,
            )
        )
        .scalars()
        .all()
    )
    for j in claimed:
        if j.id in reported:
            if j.reconcile_misses:
                j.reconcile_misses = 0
            if not j.worker_acked:
                j.worker_acked = True
            continue
        if j.started_at is None or (now - j.started_at).total_seconds() < RECONCILE_MIN_AGE_SECONDS:
            continue
        j.reconcile_misses = (j.reconcile_misses or 0) + 1
        if j.reconcile_misses < RECONCILE_MISS_THRESHOLD:
            continue
        idempotent = _job_requires_idempotent(j)
        # CAS-guarded on the state we read (ASSIGNED or RUNNING) so a /complete
        # from the just-revived worker — which lands on its own session right as
        # this reconcile decides the worker is gone — isn't clobbered (F1). If
        # the row already left that state, skip it (don't requeue/orphan/emit).
        cur = JobState(j.state)
        if idempotent or (cur == JobState.ASSIGNED and not j.worker_acked):
            # M1: clear a stale preempt signal so the fresh worker this requeue
            # re-dispatches to doesn't honor it and kill the re-run — but a
            # pending user CANCEL is honored, not erased (A2).
            outcome = _requeue_or_honor_cancel(
                session,
                j.id,
                (cur,),
                now=now,
                state=JobState.QUEUED.value,
                worker=None,
                started_at=None,
                reconcile_misses=0,
            )
            if outcome == "requeued":
                requeued.append(j.id)
            elif outcome == "cancelled":
                session.refresh(j)  # sync ORM state so the cascade sees CANCELLED
                cascaded = _cascade_on_parent_terminal(session, j)
                if cascaded:
                    cascade_records.append((j.id, j.state, cascaded))
                cancelled_records.append((j.id, j.project, cur.value))
        else:
            # A pending signal is deliberately PRESERVED (audit 2026-07-15 F1):
            # this orphan is resurrectable, and the resurrect path relies on the
            # revived worker polling GET /signal to honor a cancel/preempt the
            # frozen worker never saw. Erasing it here silently dropped a user
            # cancel across an orphan->resurrect round trip. On a terminal row
            # the signal is inert; nothing re-dispatches an ORPHANED job.
            if _cas_state(
                session,
                j.id,
                (cur,),
                state=JobState.ORPHANED.value,
                finished_at=now,
                termination_reason="worker_restarted",
            ):
                session.refresh(j)  # sync ORM state so the cascade sees ORPHANED
                cascaded = _cascade_on_parent_terminal(session, j)
                cascade_records.append((j.id, j.state, cascaded))
                orphan_records.append((j.id, j.project))

    # The REVERSE direction. Everything above answers "the broker claims this job
    # is running — is it?". Nothing answered the mirror question: "the WORKER says
    # it is running a job we wrote off — is it?"
    resurrected, restored = _resurrect_reported_orphans(
        session, host, reported, {j.id for j in claimed}
    )
    return orphan_records, cascade_records, requeued, cancelled_records, resurrected, restored


# The two dispositions whose entire premise is "this worker is gone": the
# sweeper's heartbeat reaper (worker_died) and the reconcile's restart detector
# (worker_restarted). A heartbeat FROM that worker, naming the job as in flight,
# falsifies that premise — as does a /complete from that worker's own claim
# (`_land_late_completion`) — and only those may undo them. Every other
# terminal is somebody's deliberate decision (a user cancel, a real failure, a
# drained worker_shutdown) and must stick.
_WORKER_GONE_REASONS = ("worker_died", "worker_restarted")


def _resurrectable_orphan():
    """SQL predicate for the one terminal row that can still change: ORPHANED for
    a worker-gone reason. Its worker may be alive (frozen, not dead) and bring it
    back on a heartbeat (`_resurrect_reported_orphans`), so it is the resurrect's
    input set and a cancel on it must be recorded (`_arm_cancel_signal`)."""
    return and_(
        Job.state == JobState.ORPHANED.value,
        Job.termination_reason.in_(_WORKER_GONE_REASONS),
    )


def _land_late_completion(session, job_id: int, *, fence: tuple = (), **values) -> bool:
    """Apply a terminal report to a worker-gone orphan. The caller has proved the
    report comes from the owning worker's own claim (X-Jobd-Worker and
    X-Jobd-Dispatch both present and matching) — the same evidence a heartbeat
    gives a resurrect. Without this, a job that finished while its worker was
    cut off stayed ORPHANED once the worker gave up on /complete and dropped
    it: no later heartbeat names it, so nothing resurrected it (2026-12-02).

    CAS on `_resurrectable_orphan()`, so a deliberate terminal never moves."""
    result = session.execute(
        Job.__table__.update()  # type: ignore[attr-defined]  # SQLAlchemy: Table.update on __table__
        .where(Job.id == job_id, _resurrectable_orphan(), *fence)
        .values(**values)
    )
    return bool(result.rowcount)


def _arm_cancel_signal(session, job_id: int) -> bool:
    """Stamp signal='cancel' on a job whose workload may be running: ASSIGNED,
    RUNNING, or a resurrectable orphan. The one write for a signal-based cancel.

    The worker polls GET /jobs/{id}/signal and SIGTERMs the workload. A
    resurrectable orphan needs the signal as much as a running job: if its
    worker thaws, the resurrect puts it back to RUNNING and this signal is the
    only thing that stops it. Without it the cancel route answered 200, recorded
    nothing, and the job resurrected and ran to completion.

    A CAS on the same predicate, so a row that reached a real terminal between
    the caller's read and this write gets no stale signal. Returns True if the
    signal was armed; False too when a cancel is already pending, so a repeat
    cancel records nothing new (no second `job_cancelled`), as on a queued job."""
    result = session.execute(
        Job.__table__.update()  # type: ignore[attr-defined]  # SQLAlchemy: Table.update on __table__
        .where(
            Job.id == job_id,
            or_(
                Job.state.in_([JobState.RUNNING.value, JobState.ASSIGNED.value]),
                _resurrectable_orphan(),
            ),
            or_(Job.signal.is_(None), Job.signal != "cancel"),
        )
        .values(signal="cancel")
    )
    return bool(result.rowcount)


def _resurrect_reported_orphans(
    session,
    host: str,
    reported: set[int],
    claimed_ids: set[int],
) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Resurrect a job this worker is demonstrably still running.

    2026-07-14, production: the laptop worker's heartbeat lapsed (a WSL freeze).
    The sweeper did its job and orphaned its in-flight job as `worker_died`. But
    the worker had not died — it came back, and it never stopped running the job.
    It then reported that job in `in_flight_job_ids` on EVERY heartbeat for three
    hours, and the broker ignored it every time, because the reconcile only ever
    looked at rows it already believed were ASSIGNED/RUNNING. Terminal rows were
    outside its query. The job (four hours of GPU folds, 55 compounds) ran to
    completion and its `/complete` was discarded by the terminal-is-terminal CAS.

    The scope of the guard excluded exactly the case it needed to catch.

    So: a job is resurrected only when every one of these holds.
      - the worker REPORTS it in flight right now (this heartbeat),
      - the broker has it as ORPHANED — not completed, failed, or cancelled,
      - for a reason that means "we assumed the worker was gone" (_WORKER_GONE_REASONS),
      - and it is still OURS (`Job.worker == host`) — never a job re-dispatched
        elsewhere, or we would have two live copies racing to /complete.

    A user CANCEL is deliberately NOT undoable here: the worker learns about it
    through `GET /jobs/{id}/signal` and kills the workload. Resurrecting it would
    override a human. That holds whether the cancel landed before the orphan
    (the orphan write preserves the signal) or after it (`_arm_cancel_signal`
    stamps it on the orphan): the resurrect keeps `signal`, so the revived
    worker's next poll SIGTERMs the job and it reports `cancelled`.
    """
    unclaimed = reported - claimed_ids
    if not unclaimed:
        return [], []

    stale = (
        session.execute(
            select(Job).where(
                Job.id.in_(unclaimed),
                Job.worker == host,
                _resurrectable_orphan(),
            )
        )
        .scalars()
        .all()
    )

    resurrected: list[tuple[int, str]] = []
    restored: list[tuple[int, str]] = []
    for j in stale:
        if not _cas_state(
            session,
            j.id,
            (JobState.ORPHANED,),
            state=JobState.RUNNING.value,
            finished_at=None,
            termination_reason=None,
            reconcile_misses=0,
        ):
            continue  # lost a race with something else — leave it alone
        session.refresh(j)
        resurrected.append((j.id, j.project))
        restored.extend(_uncascade_on_parent_resurrect(session, j))
    return resurrected, restored


def _uncascade_on_parent_resurrect(session, parent: Job) -> list[tuple[int, str]]:
    """Undo the cancellations that THIS parent's orphaning cascaded.

    Resurrecting a parent without this leaves a broken DAG: the parent runs and
    completes, while the children cancelled solely because it "died" stay dead
    forever. `_cascade_on_parent_terminal` stamps each child it cancels with
    `warning = "parent_failed: {pid} → {state}"`, so its work is identifiable and
    invertible — a child cancelled by a USER has no such warning and is untouched.

    Transitive, mirroring the cascade: a restored child may itself have cascaded
    to ITS children. A child is restored to QUEUED only if no OTHER parent of it
    is still in a failed-side terminal — otherwise it remains genuinely
    un-runnable and must stay cancelled.

    The stamp names only the FIRST parent whose failure reached the child: once
    cancelled it is no longer QUEUED, so a second failing parent leaves no stamp.
    So a child is also found through its depends_on (any `parent_failed:` stamp,
    and `pid` among its parents), and a child held by another failed parent is
    not written off: when the walk restores that parent later, the child is found
    again through it. Without both, a fan-in child whose parents were orphaned
    together stayed cancelled after they all came back.
    """
    now = datetime.now(UTC).replace(tzinfo=None)
    restored: list[tuple[int, str]] = []
    frontier: list[int] = [parent.id]
    while frontier:
        pid = int(frontier.pop())
        children = (
            session.execute(
                select(Job).where(
                    Job.state == JobState.CANCELLED.value,
                    or_(
                        Job.warning.like(f"{_PARENT_FAILED_WARNING_PREFIX}{pid} → %"),
                        # Coarse SQL prefilter (any id containing pid's digits);
                        # the exact depends_on membership is checked below.
                        and_(
                            Job.warning.like(f"{_PARENT_FAILED_WARNING_PREFIX}%"),
                            Job.depends_on_json.like(f"%{pid}%"),
                        ),
                    ),
                )
            )
            .scalars()
            .all()
        )
        for c in children:
            deps = json.loads(c.depends_on_json or "[]")
            if pid not in deps and not c.warning.startswith(
                f"{_PARENT_FAILED_WARNING_PREFIX}{pid} → "
            ):
                continue  # only shares digits with pid
            # No `processed` set: a restored row leaves CANCELLED, so the SQL
            # above never returns it again, and a held row must stay findable.
            others = [d for d in deps if d != pid]
            if others:
                still_failed = (
                    session.execute(
                        select(Job.id).where(
                            Job.id.in_(others),
                            Job.state.in_(tuple(_FAILED_SIDE_TERMINAL)),
                        )
                    )
                    .scalars()
                    .all()
                )
                if still_failed:
                    continue  # another parent really did fail — it stays cancelled
            if _cas_state(
                session,
                c.id,
                (JobState.CANCELLED,),
                state=JobState.QUEUED.value,
                finished_at=None,
                warning=None,
                warning_at=None,
                # F5 (audit 2026-07-15): restart the scheduling_timeout clock —
                # the interval spent cascade-cancelled is not time "waiting to
                # be scheduled", and without this a child that sat cancelled
                # longer than its timeout goes straight to SCHEDULING_TIMEOUT
                # on the next sweep.
                last_enqueued_at=now,
            ):
                restored.append((c.id, c.project))
                frontier.append(c.id)
    return restored


def _excluded_workers(job: Job) -> list[str]:
    """Hosts that refused this job for a missing cwd (back-compat: NULL/"[]" -> [])."""
    return json.loads(job.excluded_workers_json or "[]")
