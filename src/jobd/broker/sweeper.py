"""Background sweep: scheduling-timeout, worker offline/stale transitions,
orphan reclaim, auto-preempt/blocker warnings, and retention pruning.

Module-level functions taking their broker deps (session factory, logs dir, and
the long-poll wake callback) explicitly, so the app factory keeps only a thin
wrapper and the whole sweep pass is testable in isolation.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from sqlalchemy import select

from jobd import __version__ as _jobd_version
from jobd.broker.constants import (
    _AUTO_PREEMPT_WARNING_PREFIX,
    _BLOCKED_WARNING_PREFIX,
    _PARENT_FAILED_WARNING_PREFIX,
    _UNMATCHEABLE_WARNING_PREFIX,
    DEAD_WORKER_SECONDS,
    ENV_SCRUB_BATCH,
    ENV_SCRUB_HOURS_DEFAULT,
    IDEMPOTENT_RECLAIM_SECONDS,
    JOB_RETENTION_DAYS_DEFAULT,
    LOG_RETENTION_DAYS_DEFAULT,
    OFFLINE_AFTER_SECONDS,
    QUEUE_BLOCKED_THRESHOLD_SECONDS,
    STALE_WORKER_THRESHOLD_S_DEFAULT,
    SWEEP_INTERVAL_SECONDS,
    UNMATCHEABLE_THRESHOLD_SECONDS,
    VERSION_DRIFT_WARN_HOURS_DEFAULT,
    WALL_CLOCK_BACKSTOP_GRACE_SECONDS,
)
from jobd.broker.events import _emit_event
from jobd.broker.jobinfo import _redact_env
from jobd.broker.joblog import job_log_path
from jobd.broker.scheduling import (
    _build_snapshots,
    _current,
    _find_nonpreemptible_blocker,
    _find_preemptible_candidate,
)
from jobd.broker.state import (
    _cas_state,
    _cascade_on_parent_terminal,
    _deps_satisfied_bulk,
    _emit_cascade_cancellations,
    _job_requires_idempotent,
    _requeue_or_honor_cancel,
    orphan_settle_s,
)
from jobd.db import Job, Worker
from jobd.envnum import env_number
from jobd.matcher import eligible_workers, selectors_only_match
from jobd.models import TERMINAL_STATES, JobRequires, JobState, _as_utc_iso

log = logging.getLogger("jobd")


# The sweep's numeric knobs, read on every pass. Each raises ValueError naming
# the variable when it is set to something that is not a number: they used to
# read as their default without a word, so JOBD_JOB_RETENTION_DAYS=30d kept
# history forever. check_env runs them all once at start-up.


def job_retention_days() -> int:
    return env_number("JOBD_JOB_RETENTION_DAYS", JOB_RETENTION_DAYS_DEFAULT, int)


def log_retention_days() -> int:
    return env_number("JOBD_LOG_RETENTION_DAYS", LOG_RETENTION_DAYS_DEFAULT, int)


def _not_nan(name: str, value: float) -> float:
    """`value`, refusing NaN as `env_number` refuses any other non-number.

    `float()` parses "nan", and no window can be NaN hours long: it passed
    check_env and then raised ValueError in every sweep, so (for the scrub)
    secrets stayed at rest in plaintext with only a log line to say why."""
    if math.isnan(value):
        raw = os.environ.get(name, "").strip()
        raise ValueError(
            f"{name}={raw!r} is not a number: write the bare number, or unset it "
            "for the default (a negative value disables the pass)"
        )
    return value


def env_scrub_hours() -> float:
    return _not_nan(
        "JOBD_ENV_SCRUB_HOURS",
        env_number("JOBD_ENV_SCRUB_HOURS", ENV_SCRUB_HOURS_DEFAULT, float),
    )


def version_drift_warn_hours() -> float:
    return _not_nan(
        "JOBD_VERSION_DRIFT_WARN_HOURS",
        env_number("JOBD_VERSION_DRIFT_WARN_HOURS", VERSION_DRIFT_WARN_HOURS_DEFAULT, float),
    )


def stale_worker_threshold_s() -> int:
    return env_number("JOBD_STALE_WORKER_THRESHOLD_S", STALE_WORKER_THRESHOLD_S_DEFAULT, int)


def _cutoff(now: datetime, **window: float) -> datetime | None:
    """`now - timedelta(**window)`, or None when that instant is before the
    first datetime Python can represent (or the window is past timedelta's own
    range, `inf` included). Nothing stored can be older than that, so None
    means "nothing qualifies" — the reading a million-day retention asks for.
    These raised OverflowError on every sweep instead."""
    try:
        return now - timedelta(**window)
    except OverflowError:
        return None


# Rows per IN (...) list. SQLite refuses a statement with more than 32766 bound
# parameters ("too many SQL variables"; 999 before 3.32), and a retention pass
# that bound one per row failed every sweep once its backlog passed that.
_ID_CHUNK = 500


def _chunks(ids: list[int]) -> Iterator[list[int]]:
    for start in range(0, len(ids), _ID_CHUNK):
        yield ids[start : start + _ID_CHUNK]


def check_env() -> None:
    """Raise ValueError for the first sweep knob that is set but not a number,
    so the broker refuses to start rather than fail every sweep."""
    job_retention_days()
    log_retention_days()
    env_scrub_hours()
    version_drift_warn_hours()
    stale_worker_threshold_s()
    orphan_settle_s()


def prune_old_jobs(session_local, logs_dir: Path, now: datetime | None = None) -> int:
    """Delete terminal jobs and their per-job .log files whose ``finished_at``
    is older than ``JOBD_JOB_RETENTION_DAYS``. Returns the count pruned; 0
    days (the default) disables pruning entirely — opt-in so an existing
    deployment never silently loses history.

    Keeps the jobs table and log dir bounded by the retention window on a
    long-running broker (events.jsonl is bounded separately by size
    rotation). Freed SQLite pages are reused under WAL, so the DB file stays
    bounded without a global-locking VACUUM. Removing old terminal rows is
    safe for any still-pending dependents: ``_deps_satisfied`` already treats
    a pruned parent as satisfied.
    """
    retention_days = job_retention_days()
    if retention_days <= 0:
        return 0
    if now is None:
        now = datetime.now(UTC).replace(tzinfo=None)
    cutoff = _cutoff(now, days=retention_days)
    if cutoff is None:
        return 0
    terminal = [s.value for s in TERMINAL_STATES]
    with session_local() as session:
        pruned_ids = list(
            session.execute(
                select(Job.id).where(
                    Job.state.in_(terminal),
                    Job.finished_at.is_not(None),
                    Job.finished_at < cutoff,
                )
            ).scalars()
        )
        if not pruned_ids:
            return 0
        for chunk in _chunks(pruned_ids):
            session.execute(Job.__table__.delete().where(Job.id.in_(chunk)))  # type: ignore[attr-defined]  # SQLAlchemy: Table.delete on __table__
        session.commit()
    # Unlink each per-job .log AFTER the rows are gone: a leftover log for a
    # deleted row is harmless disk, whereas deleting the log of a row that
    # survived (had the delete failed) would 404 a live `job output`.
    for jid in pruned_ids:
        try:
            job_log_path(logs_dir, jid).unlink()
        except FileNotFoundError:
            pass
        except OSError as e:
            log.warning("retention: could not unlink %s.log: %s", jid, e)
    _emit_event(
        logs_dir,
        "jobs_pruned",
        source="broker",
        count=len(pruned_ids),
        retention_days=retention_days,
    )
    return len(pruned_ids)


def prune_old_logs(session_local, logs_dir: Path, now: datetime | None = None) -> int:
    """Unlink the per-job ``.log`` of terminal jobs finished longer ago than
    ``JOBD_LOG_RETENTION_DAYS``, **keeping the job row**. Returns the number of
    files actually unlinked; 0 days disables it.

    Logs and rows are pruned on separate clocks because their cost/value ratio
    differs by ~400x — see ``LOG_RETENTION_DAYS_DEFAULT`` for the measurements
    and the reasoning. In short: the log dir is the real disk cost, while the
    rows are cheap and feed the ETA estimator, so bounding one should not
    require discarding the other.

    ``log_pruned_at`` is stamped on every job whose log is dealt with (unlinked,
    or already absent). That keeps this scan shrinking monotonically instead of
    re-stat'ing all of history on every 30s sweep, and it lets ``job logs``
    distinguish "pruned by retention" from "the worker never captured output".
    A job whose unlink genuinely FAILED is deliberately left unstamped so the
    next sweep retries it.
    """
    retention_days = log_retention_days()
    if retention_days <= 0:
        return 0
    if now is None:
        now = datetime.now(UTC).replace(tzinfo=None)
    cutoff = _cutoff(now, days=retention_days)
    if cutoff is None:
        return 0
    terminal = [s.value for s in TERMINAL_STATES]
    with session_local() as session:
        candidates = list(
            session.execute(
                select(Job.id).where(
                    Job.state.in_(terminal),
                    Job.finished_at.is_not(None),
                    Job.finished_at < cutoff,
                    Job.log_pruned_at.is_(None),
                )
            ).scalars()
        )
        if not candidates:
            return 0
        settled: list[int] = []
        unlinked = 0
        for jid in candidates:
            try:
                job_log_path(logs_dir, jid).unlink()
                unlinked += 1
                settled.append(jid)
            except FileNotFoundError:
                # Nothing to remove (job never produced output, or a previous
                # prune raced). Still settle it so we stop re-checking.
                settled.append(jid)
            except OSError as e:
                # Leave UNSTAMPED so the next sweep retries this one.
                log.warning("log retention: could not unlink %s.log: %s", jid, e)
        if settled:
            for chunk in _chunks(settled):
                session.execute(
                    Job.__table__.update()  # type: ignore[attr-defined]  # SQLAlchemy: Table.update on __table__
                    .where(Job.id.in_(chunk))
                    .values(log_pruned_at=now)
                )
            session.commit()
    if unlinked:
        _emit_event(
            logs_dir,
            "logs_pruned",
            source="broker",
            count=unlinked,
            retention_days=retention_days,
        )
    return unlinked


def scrub_terminal_env(session_local, logs_dir: Path, now: datetime | None = None) -> int:
    """Mask the ``env_json`` VALUES of terminal jobs finished more than
    ``JOBD_ENV_SCRUB_HOURS`` ago (keys kept, values → ``"***"``). Returns the
    number of rows scrubbed; a negative setting disables the pass.

    Rows are kept forever by default (``JOB_RETENTION_DAYS_DEFAULT=0``), so a
    secret submitted via ``env`` otherwise sits plaintext in the SQLite file —
    and every backup of it — indefinitely. Nothing observable is lost: every
    read surface already masks values (``_redact_env``); the real values are
    only ever consumed by the ``/next-job`` claim, which no terminal row can
    reach again. The one terminal→QUEUED path — a cascade-cancelled child a
    parent resurrect can restore — is excluded by its ``parent_failed:``
    warning stamp (the exact predicate the un-cascade matches on), so a
    restored child is re-claimed with its real env intact.

    ``env_scrubbed_at`` keeps the scan monotonic (a scrubbed row is never
    re-examined). Unparseable ``env_json`` is replaced with ``{}`` — for a
    write whose whole point is removing secrets at rest, dropping malformed
    ciphertext-of-nothing beats retrying it every 30s forever.

    Bounded to ``ENV_SCRUB_BATCH`` rows per pass (audit 2026-07-24): this is
    the one sweeper query that reads TERMINAL rows, and terminal rows are kept
    forever by default — so it was the only pass whose per-sweep cost grew
    without a ceiling, with the whole backlog loaded as ORM objects in one
    transaction on the first sweep after an upgrade. The monotonic marker
    means a backlog simply drains over consecutive sweeps.
    """
    scrub_hours = env_scrub_hours()
    if scrub_hours < 0:
        return 0
    if now is None:
        now = datetime.now(UTC).replace(tzinfo=None)
    cutoff = _cutoff(now, hours=scrub_hours)
    if cutoff is None:
        return 0
    terminal = [s.value for s in TERMINAL_STATES]
    scrubbed = 0
    with session_local() as session:
        rows = (
            session.execute(
                select(Job)
                .where(
                    Job.state.in_(terminal),
                    Job.finished_at.is_not(None),
                    Job.finished_at < cutoff,
                    Job.env_scrubbed_at.is_(None),
                    Job.env_json.is_not(None),
                    Job.env_json.not_in(("{}", "")),
                    (
                        Job.warning.is_(None)
                        | ~Job.warning.like(f"{_PARENT_FAILED_WARNING_PREFIX}%")
                    ),
                )
                .order_by(Job.id)
                .limit(ENV_SCRUB_BATCH)
            )
            .scalars()
            .all()
        )
        for job in rows:
            try:
                env = json.loads(job.env_json)
            except ValueError:
                env = None
            job.env_json = json.dumps(_redact_env(env)) if isinstance(env, dict) else "{}"
            job.env_scrubbed_at = now
            scrubbed += 1
        if scrubbed:
            session.commit()
    if scrubbed:
        _emit_event(
            logs_dir,
            "env_scrubbed",
            source="broker",
            count=scrubbed,
            scrub_hours=scrub_hours,
        )
    return scrubbed


def warn_version_drift(session_local, logs_dir: Path, now: datetime | None = None) -> int:
    """Emit one ``version_drift`` event per episode for each ONLINE worker whose
    self-reported version has mismatched the broker's continuously for more
    than ``JOBD_VERSION_DRIFT_WARN_HOURS``. Returns the number warned.

    The metric half already exists (``jobd_worker_version_info`` vs
    ``jobd_build_info``) but only helps someone watching a dashboard. A
    mismatch is NORMAL for a while — the worker CD defers while a job runs —
    so this warns only when the episode outlives the threshold: the case that
    never self-heals (a worker busy or wedged for days, silently running code
    from several releases ago; the 12-day cwd_missing incident is the
    canonical cost of not noticing). A worker too old to report a version
    mismatches by definition. Episode state lives on the worker row:
    ``version_mismatch_since`` stamps first observation, ``warned_at`` dedups
    to one event; both clear when versions align, so a future episode warns
    afresh.

    "Continuously" spans OFFLINE gaps, deliberately (audit 2026-07-24). Only
    online workers are examined, but a worker that goes away and returns still
    carries its original ``version_mismatch_since``, so a host absent for three
    days and back on an old build warns on the first sweep that sees it. That
    is the intent: the elapsed time being measured is "how long this host has
    been running stale code", which an offline stretch does not undo. Clearing
    the stamp on absence would instead let a flapping host reset the clock
    forever and never warn."""
    warn_hours = version_drift_warn_hours()
    if warn_hours < 0:
        return 0
    if now is None:
        now = datetime.now(UTC).replace(tzinfo=None)
    # drift > warn window  <=>  mismatch began before now - window. None: a
    # window longer than the calendar, which no episode can outlast.
    warn_before = _cutoff(now, hours=warn_hours)
    warned: list[tuple[str, str | None, float]] = []
    with session_local() as session:
        workers = session.execute(select(Worker).where(Worker.state == "online")).scalars().all()
        for w in workers:
            if w.version == _jobd_version:
                if w.version_mismatch_since is not None or w.version_drift_warned_at is not None:
                    w.version_mismatch_since = None
                    w.version_drift_warned_at = None
                continue
            if w.version_mismatch_since is None:
                w.version_mismatch_since = now
                continue
            drift = now - w.version_mismatch_since
            if (
                w.version_drift_warned_at is None
                and warn_before is not None
                and w.version_mismatch_since < warn_before
            ):
                w.version_drift_warned_at = now
                warned.append((w.host, w.version, drift.total_seconds() / 3600))
        session.commit()
    for host, worker_version, hours in warned:
        _emit_event(
            logs_dir,
            "version_drift",
            source="broker",
            host=host,
            worker_version=worker_version,
            broker_version=_jobd_version,
            mismatch_hours=round(hours, 1),
        )
    return len(warned)


# --- observation-gap guard (audit 2026-07-25 H-1) ----------------------------
# Every reclaim decision below is a wall-clock delta against a stored timestamp:
# "this worker last heartbeat 400s ago, so it is dead." That inference is only
# valid if the broker was WATCHING for those 400s. It has two ways not to be:
#
#   1. it just started — the first sweep runs immediately at boot, before any
#      worker has had a chance to re-heartbeat, so every stored last_heartbeat
#      still reads from before the downtime;
#   2. it was frozen — the host suspended, or the loop stalled, and `now`
#      jumped forward while nothing was observed. This fleet is laptops and
#      desktops that sleep.
#
# Either way the first post-gap sweep sees the whole fleet as dead and every
# in-flight job as reclaimable, and acts on all of it at once — including the
# `wall_clock_exceeded` branch, which is a DELIBERATE terminal that resurrect
# does not undo, so healthy long jobs die permanently.
#
# The guard suppresses only the time-based TERMINAL phases (scheduling-timeout
# expiry, ASSIGNED reclaim, RUNNING wall-clock backstop + dead-worker
# reclaim/orphan) for one pass. Worker offline/stale marking, retention, env
# scrub, version drift and the queue warnings keep running: none of them ends a
# job, and all self-correct on the next heartbeat.
_RECLAIM_GAP_FACTOR = 3
_last_sweep_wall: datetime | None = None
_process_start_monotonic: float | None = None


def reset_observation_state() -> None:
    """Forget that any sweep has run. Test seam, and the honest reset for a
    fresh process."""
    global _last_sweep_wall, _process_start_monotonic
    _last_sweep_wall = None
    _process_start_monotonic = None


def _note_sweep_and_suppression(now: datetime) -> str | None:
    """Record this sweep and report why reclaim must be skipped, or None.

    Uses WALL time for the gap (a suspend or a clock jump both show up there —
    and it is wall time the reclaim decisions are made in) and MONOTONIC for
    uptime (which must not be fooled by the same clock jump).
    """
    global _last_sweep_wall, _process_start_monotonic
    if _process_start_monotonic is None:
        _process_start_monotonic = time.monotonic()
    uptime_s = time.monotonic() - _process_start_monotonic
    previous = _last_sweep_wall
    _last_sweep_wall = now

    if uptime_s < DEAD_WORKER_SECONDS:
        return (
            f"broker uptime {uptime_s:.0f}s is under the {DEAD_WORKER_SECONDS}s reclaim "
            "window — workers have not had a full window to re-register since start"
        )
    if previous is not None:
        gap_s = (now - previous).total_seconds()
        if gap_s > _RECLAIM_GAP_FACTOR * SWEEP_INTERVAL_SECONDS:
            return (
                f"{gap_s:.0f}s since the previous sweep (expected ~{SWEEP_INTERVAL_SECONDS}s) "
                "— the broker was not observing, so elapsed time proves nothing about workers"
            )
    return None


def sweep_once(session_local, logs_dir: Path, wake_dispatchers: Callable[[], None]) -> None:
    """One full sweep pass. In order: expire queued jobs past their
    scheduling_timeout_s (with dependency cascade); mark silent workers
    offline/stale; reclaim ASSIGNED jobs from dead workers; reclaim or orphan
    RUNNING jobs (wall-clock backstop + dead-worker check, honoring pending
    cancels); then the phase-2 queue probes — auto-preempt a blocker for a
    starved high-priority job that could dispatch now, set/clear unmatcheable +
    blocked warnings — and
    finally retention pruning. Events are emitted only after each phase's
    commit."""
    # SQLite stores datetimes as naive UTC; compare naive-to-naive.
    now = datetime.now(UTC).replace(tzinfo=None)
    # H-1: did we actually watch the interval we are about to reason about?
    reclaim_suppressed = _note_sweep_and_suppression(now)
    if reclaim_suppressed:
        # Loud, and an event — a sweep that declines to reclaim must never look
        # like a sweep that found nothing to reclaim.
        log.warning("sweep: reclaim phases suppressed — %s", reclaim_suppressed)
        _emit_event(
            logs_dir,
            "reclaim_suppressed",
            source="broker",
            reason=reclaim_suppressed,
        )
    going_offline_records: list[tuple[str, datetime | None]] = []
    scheduling_timeout_records: list[tuple[int, str, int]] = []
    # Declared up here (not at the running-reclaim loop) so the
    # scheduling_timeout cascade above can append to them too; all emitted
    # once after the single commit below.
    orphan_records: list[tuple[int, str, str | None, datetime | None, str]] = []
    cascade_records: list[tuple[int, str, list[tuple[int, str]]]] = []
    # Requeues (RUNNING/ASSIGNED -> QUEUED) are the one state change that makes a job
    # newly dispatchable, and they were the only outcome the sweep did NOT record.
    # Tracked so the dispatcher wake below can fire only on a sweep that changed
    # something, instead of broadcasting on every pass.
    requeued_ids: list[int] = []
    # (job_id, project, prior_state) — reclaim found a pending user cancel and
    # honored it instead of requeuing (A2).
    cancelled_records: list[tuple[int, str, str]] = []
    with session_local() as session:
        # Audit 2026-05-18 (runtime-zombies S3): expire queued jobs whose
        # caller-supplied scheduling_timeout_s elapsed. Hatchet pattern,
        # motivated by jobs 577/578 on server. Done FIRST so subsequent
        # sweeper passes (unmatcheable warning, blocker probe) don't
        # waste work on already-terminal rows.
        # H-1: an unobserved gap makes every queued job look starved, exactly as
        # it makes every worker look dead. Same suppression.
        timeout_candidates = (
            []
            if reclaim_suppressed
            else session.execute(
                _current(
                    select(Job).where(
                        Job.state == JobState.QUEUED,
                        Job.scheduling_timeout_s.is_not(None),
                    )
                )
            )
            .scalars()
            .all()
        )
        for j in timeout_candidates:
            # M-1 (audit 2026-07-10): key the scheduling_timeout on the last
            # time the job entered QUEUED, not its original submit — a job that
            # dispatched, ran, then got reclaimed on a worker death must get a
            # fresh queue clock (last_enqueued_at is reset on every requeue).
            # NULL on pre-migration rows → fall back to submitted_at.
            queue_clock = j.last_enqueued_at or j.submitted_at
            deadline_age_s = (now - queue_clock).total_seconds()
            if deadline_age_s <= j.scheduling_timeout_s:
                continue
            # Guarded so a job the matcher claims (queued->assigned) at the
            # same instant isn't clobbered back to a terminal
            # scheduling_timeout: the sweeper reads QUEUED then writes,
            # racing the atomic claim. If the claim won, skip — the job is
            # dispatching, not stuck. (The orphan/reclaim writes below are
            # instead gated by their worker-liveness check, which a live
            # /complete's fresh heartbeat can't slip past.)
            won = _cas_state(
                session,
                j.id,
                (JobState.QUEUED,),
                state=JobState.SCHEDULING_TIMEOUT.value,
                finished_at=now,
                termination_reason="scheduling_timeout",
                signal=None,
            )
            if not won:
                continue
            # Cascade over the timed-out parent: it never dispatched, so it
            # can never produce the output a default-policy dependent needs.
            # Without this the child strands in QUEUED forever — the matcher
            # won't dispatch it (deps unsatisfied) and nothing else cancels
            # it. any-exit dependents are unblocked separately by
            # _deps_satisfied. Reverses the 2026-05-18 S3 "out of scope"
            # call, which left non-any-exit children stranded (audit
            # 2026-07-01 H2; the deps test only passed by calling the hook
            # manually).
            session.refresh(j)  # sync ORM state so the cascade sees the terminal
            cascaded = _cascade_on_parent_terminal(session, j)
            if cascaded:
                cascade_records.append((j.id, j.state, cascaded))
            scheduling_timeout_records.append((j.id, j.project, int(j.scheduling_timeout_s)))
        # Mark workers offline past threshold (split SELECT-then-set so we
        # can emit one worker_offline event per transitioning worker).
        offline_cutoff = now - timedelta(seconds=OFFLINE_AFTER_SECONDS)
        going_offline = (
            session.execute(
                _current(
                    select(Worker).where(
                        Worker.last_heartbeat < offline_cutoff,
                        Worker.state != "offline",
                    )
                )
            )
            .scalars()
            .all()
        )
        for w in going_offline:
            # Guarded write (WHERE re-checks the cutoff): a heartbeat committing
            # between the SELECT above and this write must not be clobbered to
            # offline — the worker just proved it's alive. rowcount 0 = it won.
            fresh = session.execute(
                Worker.__table__.update()  # type: ignore[attr-defined]  # SQLAlchemy: Table.update on __table__
                .where(
                    Worker.host == w.host,
                    Worker.last_heartbeat < offline_cutoff,
                    Worker.state != "offline",
                )
                .values(state="offline")
            )
            if not fresh.rowcount:
                continue
            # Capture into local Python values BEFORE commit to avoid
            # SQLA detached-instance issues when emitting after commit.
            going_offline_records.append((w.host, w.last_heartbeat))

        # Audit 2026-05-18 (runtime-zombies S6): stale-worker transition.
        # Workers silent for >threshold but <OFFLINE_AFTER get marked
        # `stale` so the matcher (which only sees state=='online' rows)
        # stops dispatching to them. The longer offline transition
        # above still wins for fully-dead workers. Configurable via
        # JOBD_STALE_WORKER_THRESHOLD_S.
        stale_threshold_s = stale_worker_threshold_s()
        stale_cutoff = _cutoff(now, seconds=stale_threshold_s)
        going_stale = (
            []
            if stale_cutoff is None  # a threshold longer than the calendar
            else session.execute(
                _current(
                    select(Worker).where(
                        Worker.last_heartbeat < stale_cutoff,
                        Worker.state == "online",
                    )
                )
            )
            .scalars()
            .all()
        )
        going_stale_records: list[tuple[str, datetime | None]] = []
        for w in going_stale:
            # Same guarded write as the offline transition above: don't mark a
            # worker stale over a heartbeat that landed after our SELECT.
            fresh = session.execute(
                Worker.__table__.update()  # type: ignore[attr-defined]  # SQLAlchemy: Table.update on __table__
                .where(
                    Worker.host == w.host,
                    Worker.last_heartbeat < stale_cutoff,
                    Worker.state == "online",
                )
                .values(state="stale")
            )
            if not fresh.rowcount:
                continue
            going_stale_records.append((w.host, w.last_heartbeat))

        # Reclaim assigned jobs whose worker is stale (H-1: not while suppressed —
        # "stale" here means "silent for N seconds", which we cannot assert
        # about seconds we did not watch).
        assigned = (
            []
            if reclaim_suppressed
            else session.execute(_current(select(Job).where(Job.state == JobState.ASSIGNED)))
            .scalars()
            .all()
        )
        for j in assigned:
            idempotent = _job_requires_idempotent(j)
            reclaim_seconds = IDEMPOTENT_RECLAIM_SECONDS if idempotent else DEAD_WORKER_SECONDS
            cutoff = now - timedelta(seconds=reclaim_seconds)
            w = session.execute(
                _current(select(Worker).where(Worker.host == j.worker))
            ).scalar_one_or_none()
            if not idempotent and (w is None or w.last_heartbeat < cutoff):
                # ASSIGNED does not mean "never launched": `/started` is sent
                # once, and when it is lost a launched job stays ASSIGNED. From a
                # silent worker the broker cannot tell the two apart, so a
                # non-idempotent job gets the RUNNING disposition — a
                # resurrectable worker_died orphan, signal preserved — never a
                # requeue that a second worker would run beside the first
                # (2026-12-02, TLA+ model). Cost: a worker that truly died
                # before launching leaves an orphan, not a re-run.
                if not _cas_state(
                    session,
                    j.id,
                    (JobState.ASSIGNED,),
                    state=JobState.ORPHANED.value,
                    finished_at=now,
                    termination_reason="worker_died",
                ):
                    continue
                session.refresh(j)  # sync ORM state so the cascade sees ORPHANED
                cascaded = _cascade_on_parent_terminal(session, j)
                cascade_records.append((j.id, j.state, cascaded))
                orphan_records.append(
                    (j.id, j.project, j.worker, w.last_heartbeat if w else None, "worker_died")
                )
            elif w is None or w.last_heartbeat < cutoff:
                # CAS-guarded (WHERE state=ASSIGNED): the reclaim DECISION is
                # gated by worker-liveness, but the WRITE must still not clobber
                # a /complete that a briefly-revived worker commits between this
                # pass's SELECT and its trailing commit (review finding F1). If
                # the row already left ASSIGNED, skip it. Clears a pending
                # preempt signal (M1) on the requeue; a pending user CANCEL is
                # honored — the job goes CANCELLED, not back to QUEUED (A2).
                outcome = _requeue_or_honor_cancel(
                    session,
                    j.id,
                    (JobState.ASSIGNED,),
                    now=now,
                    state=JobState.QUEUED,
                    worker=None,
                    started_at=None,
                )
                if outcome == "cancelled":
                    session.refresh(j)  # sync ORM state so the cascade fires
                    cascaded = _cascade_on_parent_terminal(session, j)
                    if cascaded:
                        cascade_records.append((j.id, j.state, cascaded))
                    cancelled_records.append((j.id, j.project, JobState.ASSIGNED.value))
                elif outcome == "requeued":
                    requeued_ids.append(j.id)

        # Pre-launch CRIT-2: reclaim RUNNING jobs whose worker has died.
        # A worker crash mid-run otherwise strands the job in RUNNING
        # forever — no /complete ever lands, dependents never unblock, and
        # /wait never returns. Idempotent jobs are safe to re-run, so we
        # requeue them like the ASSIGNED path above; non-idempotent jobs
        # already had side effects, so we transition them to ORPHANED (a
        # failed-side terminal state that cascades to dependents) rather
        # than silently re-running a job that may not be re-runnable.
        # (orphan_records / cascade_records declared at the top of the sweep
        # so the scheduling_timeout cascade shares them.)
        # H-1: suppressed after an unobserved gap. This loop holds the
        # wall_clock_exceeded branch, whose terminal resurrect will NOT undo —
        # the one place a false positive here is permanent.
        running = (
            []
            if reclaim_suppressed
            else session.execute(_current(select(Job).where(Job.state == JobState.RUNNING)))
            .scalars()
            .all()
        )
        for j in running:
            # Wall-clock backstop (independent of worker liveness). Worker-
            # side enforcement (job_worker.poll_signals SIGTERMs at
            # max_wall_s) lives only in the worker's per-job monitor; if the
            # worker crashed mid-run and restarted with no memory of the
            # job, that enforcement never lands and no /complete is ever
            # posted, so the job is stranded RUNNING forever even though the
            # worker is heartbeating again. A healthy worker would have
            # terminated + reported within seconds of max_wall_s, far inside
            # the grace, so this never races one. wall_clock_exceeded is a
            # terminal "ran too long" condition, so orphan regardless of
            # idempotency (re-running would just blow the same wall clock).
            # Regression: stranded job 1364 (desktop host-power crash 2026-06).
            if j.max_wall_s is not None and j.started_at is not None:
                grace = WALL_CLOCK_BACKSTOP_GRACE_SECONDS + (j.checkpoint_grace_s or 0)
                if (now - j.started_at).total_seconds() > j.max_wall_s + grace:
                    last_hb = None
                    if j.worker is not None:
                        wk = session.execute(
                            _current(select(Worker).where(Worker.host == j.worker))
                        ).scalar_one_or_none()
                        last_hb = wk.last_heartbeat if wk is not None else None
                    # CAS-guarded (WHERE state=RUNNING) so a concurrent
                    # /complete isn't clobbered back to ORPHANED (F1).
                    if not _cas_state(
                        session,
                        j.id,
                        (JobState.RUNNING,),
                        state=JobState.ORPHANED.value,
                        finished_at=now,
                        termination_reason="wall_clock_exceeded",
                        signal=None,
                    ):
                        continue
                    session.refresh(j)  # sync ORM state so the cascade sees ORPHANED
                    cascaded = _cascade_on_parent_terminal(session, j)
                    cascade_records.append((j.id, j.state, cascaded))
                    orphan_records.append(
                        (j.id, j.project, j.worker, last_hb, "wall_clock_exceeded")
                    )
                    continue
            idempotent = _job_requires_idempotent(j)
            reclaim_seconds = IDEMPOTENT_RECLAIM_SECONDS if idempotent else DEAD_WORKER_SECONDS
            cutoff = now - timedelta(seconds=reclaim_seconds)
            w = session.execute(
                _current(select(Worker).where(Worker.host == j.worker))
            ).scalar_one_or_none()
            if w is not None and w.last_heartbeat >= cutoff:
                continue  # worker still alive — leave the job running
            last_hb = w.last_heartbeat if w is not None else None
            # Both branches CAS-guard (WHERE state=RUNNING) so a /complete from
            # a briefly-revived worker isn't clobbered (F1). M1: clear the stale
            # preempt signal on the requeue; a pending user CANCEL is honored —
            # CANCELLED, not a silent re-run (A2).
            if idempotent:
                outcome = _requeue_or_honor_cancel(
                    session,
                    j.id,
                    (JobState.RUNNING,),
                    now=now,
                    state=JobState.QUEUED,
                    worker=None,
                    started_at=None,
                )
                if outcome == "cancelled":
                    session.refresh(j)  # sync ORM state so the cascade fires
                    cascaded = _cascade_on_parent_terminal(session, j)
                    if cascaded:
                        cascade_records.append((j.id, j.state, cascaded))
                    cancelled_records.append((j.id, j.project, JobState.RUNNING.value))
                elif outcome == "requeued":
                    requeued_ids.append(j.id)
            else:
                # A pending signal is deliberately PRESERVED (audit 2026-07-15
                # F1): a worker_died orphan is resurrectable, and the resurrect
                # path honors a pending cancel/preempt through the revived
                # worker's GET /signal poll. Erasing it here silently dropped a
                # user cancel across an orphan->resurrect round trip. Inert on
                # the terminal row if the worker never returns. (Contrast
                # wall_clock_exceeded above: a deliberate, non-resurrectable
                # terminal, which does clear it.)
                if not _cas_state(
                    session,
                    j.id,
                    (JobState.RUNNING,),
                    state=JobState.ORPHANED.value,
                    finished_at=now,
                    termination_reason="worker_died",
                ):
                    continue
                session.refresh(j)  # sync ORM state so the cascade sees ORPHANED
                cascaded = _cascade_on_parent_terminal(session, j)
                cascade_records.append((j.id, j.state, cascaded))
                orphan_records.append((j.id, j.project, j.worker, last_hb, "worker_died"))

        session.commit()
        # Reclaims/requeues and orphan cascades above may have made jobs
        # dispatchable — wake any long-polling workers.
        #
        # Only when something ACTUALLY changed, though. This used to fire on every
        # pass, i.e. unconditionally every SWEEP_INTERVAL_SECONDS, which broadcast a
        # wake to every parked /next-job long-poll; each then ran a full claim attempt
        # (queue scan + dependency reads + fit walk) and all but at most one returned
        # None. The overwhelmingly common sweep is a no-op, and a sweep that changed
        # no state cannot have made anything newly dispatchable, so there is nothing
        # to wake for.
        #
        # Safe by construction: a missed wake is not a stall. Parked workers re-attempt
        # every _LONGPOLL_RECHECK_S (10s) regardless of wakes, precisely as a backstop
        # for any wake site that doesn't fire — so the worst case if this predicate is
        # ever too narrow is up to 10s of extra queue latency, never a stuck job.
        if requeued_ids or cancelled_records or orphan_records or cascade_records:
            wake_dispatchers()
        for jid, proj, wkr, last_hb, reason in orphan_records:
            _emit_event(
                logs_dir,
                "job_orphaned",
                source="broker",
                job_id=jid,
                project=proj,
                worker=wkr,
                last_heartbeat=_as_utc_iso(last_hb),
                termination_reason=reason,
            )
        for parent_id, parent_state, cascaded in cascade_records:
            _emit_cascade_cancellations(logs_dir, cascaded, parent_id, parent_state)
        for jid, proj, prior_state in cancelled_records:
            _emit_event(
                logs_dir,
                "job_cancelled",
                source="broker",
                job_id=jid,
                project=proj,
                prior_state=prior_state,
                by="user",
                via="sweeper_reclaim",
            )
        for host, last_hb in going_offline_records:
            _emit_event(
                logs_dir,
                "worker_offline",
                source="broker",
                host=host,
                last_heartbeat=_as_utc_iso(last_hb),
            )
        # Audit 2026-05-18 (runtime-zombies S6): worker_stale event so
        # the operator can see the matcher-eligibility flip in the
        # broker event log alongside the existing worker_offline emit.
        for host, last_hb in going_stale_records:
            _emit_event(
                logs_dir,
                "worker_stale",
                source="broker",
                host=host,
                last_heartbeat=_as_utc_iso(last_hb),
            )
        for job_id, project, threshold_s in scheduling_timeout_records:
            _emit_event(
                logs_dir,
                "scheduling_timeout",
                source="broker",
                job_id=job_id,
                project=project,
                threshold_s=threshold_s,
            )

        # Soft unmatcheable warning: queued >60s + no online worker advertises caps
        stale_queued = (
            session.execute(
                _current(
                    select(Job).where(
                        Job.state == JobState.QUEUED,
                        Job.submitted_at < now - timedelta(seconds=UNMATCHEABLE_THRESHOLD_SECONDS),
                    )
                )
            )
            .scalars()
            .all()
        )
        workers = (
            session.execute(_current(select(Worker).where(Worker.state == "online")))
            .scalars()
            .all()
        )
        snapshots = _build_snapshots(list(workers))
        # Sorted: this list is rendered into the unmatcheable warning, which is
        # also its dedup key, and the SELECT above has no ORDER BY.
        host_list = sorted(w.host for w in workers)
        # Phase-2 events are collected here and emitted after the commit below —
        # same emit-after-commit invariant as phase 1 (M3): a failed commit must
        # not leave events.jsonl claiming a signal/warning the DB never recorded.
        auto_preempt_records: list[dict] = []
        sweep_warning_records: list[tuple[int, str, str]] = []
        # (job as read, warning to set; None clears it), written after the loop.
        warning_writes: list[tuple[Job, str | None]] = []
        # The starvation probe below acts for a job only if /next-job could
        # hand it out now: dependencies satisfied (one batched read, the
        # matcher's own policy) and any retry delay over. It used to ask only
        # "has it waited 5 min", so a child whose parent was still running
        # preempted that very parent (or flagged it as a `blocked:` holder to
        # preempt by hand), and a retry sitting out its retry_delay_s preempted
        # a job for a slot it could not take — again every few minutes, since
        # the freed worker went straight back to other work.
        dispatchable = _deps_satisfied_bulk(stale_queued, session)
        for j in stale_queued:
            sq_req: JobRequires | None = None
            if j.requires_json and j.requires_json != "{}":
                try:
                    sq_req = JobRequires.model_validate_json(j.requires_json)
                except Exception:
                    continue
            # Only the three fields selectors_only_match reads (selectors, the
            # any-gpu pin, the VRAM request); unread fields here were dead.
            shim = SimpleNamespace(host_pin=j.host_pin, vram_gb=j.vram_gb, requires=sq_req)
            # sq_req=None means job matches any worker by definition — an empty
            # fleet is a queueing delay, not a capability mismatch. Unless it asks
            # for VRAM: then a fleet of GPU-opted-out workers can never take it.
            matcheable = (sq_req is None and j.vram_gb <= 0) or any(
                selectors_only_match(shim, ws) for ws in snapshots
            )

            blocker_warning: str | None = None
            if (
                matcheable
                and j.id in dispatchable
                and (j.not_before is None or j.not_before.replace(tzinfo=None) <= now)
            ):
                age_s = (now - j.submitted_at).total_seconds()
                if age_s >= QUEUE_BLOCKED_THRESHOLD_SECONDS:
                    elig = eligible_workers(sq_req, j.host_pin, snapshots, vram_gb=j.vram_gb)
                    if elig:
                        candidate = _find_preemptible_candidate(elig, j, session, now)
                        if candidate is not None:
                            # CAS on the states the candidate was selected in: a
                            # /complete or reconcile-requeue landing between the
                            # SELECT and this write must not get a stale
                            # 'preempt' stamped over it — a requeued job would
                            # carry the signal into its next claim and be killed
                            # seconds into the fresh run (audit 2026-07-05 A1).
                            won = _cas_state(
                                session,
                                candidate.id,
                                (JobState.ASSIGNED, JobState.RUNNING),
                                signal="preempt",
                                warning=f"{_AUTO_PREEMPT_WARNING_PREFIX}{j.id}",
                                warning_at=now,
                            )
                            if won:
                                auto_preempt_records.append(
                                    dict(
                                        job_id=candidate.id,
                                        project=candidate.project,
                                        cause="sweeper",
                                        queued_job=j.id,
                                        worker=candidate.worker,
                                        queued_priority=j.priority,
                                        candidate_priority=candidate.priority,
                                        queue_age_s=int(age_s),
                                    )
                                )
                        else:
                            blocker = _find_nonpreemptible_blocker(elig, session)
                            if blocker is not None:
                                # Deliberately carries no queue age. This string is the
                                # dedup key (`if j.warning != blocker_warning` below), so
                                # embedding a value that ticks on its own makes the guard
                                # always fire: the old "queue-age {N}m: ..." re-emitted an
                                # event and rewrote the row every minute a job stayed
                                # blocked. Identity of the blocker is what changed or
                                # didn't; the age is derivable from submitted_at.
                                blocker_warning = (
                                    f"{_BLOCKED_WARNING_PREFIX}non-preemptible job "
                                    f"{blocker.id} on {blocker.worker} is holding the only "
                                    f"eligible worker; preempt with `job preempt {blocker.id}`"
                                )

            if not matcheable:
                new_w = (
                    f"{_UNMATCHEABLE_WARNING_PREFIX} none of {host_list} "
                    f"advertise required capabilities"
                )
                if j.warning != new_w:
                    warning_writes.append((j, new_w))
            elif blocker_warning is not None:
                if j.warning != blocker_warning:
                    warning_writes.append((j, blocker_warning))
            elif j.warning and (
                j.warning.startswith(_UNMATCHEABLE_WARNING_PREFIX)
                or j.warning.startswith(_BLOCKED_WARNING_PREFIX)
            ):
                # State improved — clear stale unmatcheable/blocked warnings.
                # "will queue behind" warnings set at submit are preserved
                # since they describe a different (predictive) signal.
                warning_writes.append((j, None))
        # Each warning was decided from the row as read above, so each write is
        # a compare-and-swap on that read: still QUEUED, and still carrying the
        # warning we read. These were plain ORM attribute sets, flushed here as
        # UPDATE ... WHERE id=? alone, so a cascade-cancel committing in between
        # had its `parent_failed:` stamp overwritten — the one key the
        # un-cascade and the env scrub's exclusion match on, so a resurrected
        # parent's child stayed cancelled. Applied together, just before the
        # commit, as the flush was: the write lock is taken no earlier.
        for j, to_write in warning_writes:
            read = Job.warning.is_(None) if j.warning is None else Job.warning == j.warning
            if (
                _cas_state(
                    session,
                    j.id,
                    (JobState.QUEUED,),
                    fence=(read,),
                    warning=to_write,
                    warning_at=now if to_write is not None else None,
                )
                and to_write is not None
            ):
                sweep_warning_records.append((j.id, j.project, to_write))
        session.commit()
        for rec in auto_preempt_records:
            _emit_event(logs_dir, "auto_preempt", source="broker", **rec)
        for jid, proj, text in sweep_warning_records:
            _emit_event(
                logs_dir,
                "sweep_warning",
                source="broker",
                job_id=jid,
                project=proj,
                warning_text=text,
            )

    # Retention prunes (own sessions). Rows first — that path deletes a row AND
    # its log together — then the log-only pass over whatever rows remain.
    # Separate clocks: JOBD_JOB_RETENTION_DAYS (rows, default off) and
    # JOBD_LOG_RETENTION_DAYS (logs, default 60d). See constants.py.
    prune_old_jobs(session_local, logs_dir, now)
    prune_old_logs(session_local, logs_dir, now)
    scrub_terminal_env(session_local, logs_dir, now)
    warn_version_drift(session_local, logs_dir, now)
