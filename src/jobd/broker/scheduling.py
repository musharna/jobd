"""Preemption / blocker probes and worker snapshot construction."""

from __future__ import annotations

import json
from datetime import datetime, timedelta

from sqlalchemy import select

from jobd.broker.constants import AUTO_PREEMPT_MIN_RUNTIME_SECONDS
from jobd.db import Job, Worker
from jobd.matcher import WorkerSnapshot, eligible_workers
from jobd.models import JobRequires, JobState


def _current(stmt):
    """`stmt`, set to load each row as committed NOW even if this session already
    holds the object.

    The sweep runs one session through several phases, and other requests commit
    between them: a worker claims a job, a heartbeat lands. A plain re-select
    returns the object an earlier phase loaded, attributes and all (the session's
    identity map; it never expires here: expire_on_commit=False, and the guarded
    writes are Core statements the ORM does not see). The 2026-12-05 case: a
    scheduling-timeout CAS correctly lost to a claim, and the ASSIGNED phase then
    read the job's pre-claim `worker=None` and orphaned a job a live worker was
    starting. A guarded write protects the row it writes, not the decisions read
    from stale copies, so every select in the sweep goes through here, the probes
    below included (they run in the sweep's session)."""
    return stmt.execution_options(populate_existing=True)


def _find_preemptible_candidate(
    elig: list[WorkerSnapshot],
    queued: Job,
    session,
    now: datetime,
) -> Job | None:
    """Find a preemptible job to displace in favor of a higher-priority queued
    job. Searches running/assigned jobs on eligible workers with priority
    strictly less than the queued job's priority, runtime above the
    AUTO_PREEMPT_MIN_RUNTIME_SECONDS floor, and no signal already set
    (don't double-fire).

    Returns the lowest-priority eligible candidate (most preemptable), or
    None if no candidate qualifies.
    """
    cutoff = now - timedelta(seconds=AUTO_PREEMPT_MIN_RUNTIME_SECONDS)
    hosts = [ws.host for ws in elig]
    if not hosts:
        return None
    return (
        session.execute(
            _current(
                select(Job)
                .where(
                    Job.worker.in_(hosts),
                    Job.state.in_([JobState.ASSIGNED.value, JobState.RUNNING.value]),
                    Job.preemptible.is_(True),
                    Job.priority < queued.priority,
                    Job.signal.is_(None),
                    Job.started_at.is_not(None),
                    Job.started_at <= cutoff,
                )
                .order_by(Job.priority.asc(), Job.started_at.asc())
                .limit(1)
            )
        )
        .scalars()
        .first()
    )


def _find_nonpreemptible_blocker(elig: list[WorkerSnapshot], session) -> Job | None:
    """If every eligible worker has a non-preemptible job in flight, return
    the first such blocker: on the first eligible worker, its oldest
    non-preemptible in-flight job. Returns None if at least one eligible worker
    is free or running only preemptible jobs (the matcher can preempt those).

    The order is part of the contract. The sweeper's blocked warning names this
    job and is its own dedup key, so the job must stay the same while the
    worker stays held. With no ORDER BY, SQLite read the rows through
    `ix_jobs_state`, ASSIGNED before RUNNING: on a multi-slot worker the
    blocker changed the moment a second held job started running, and the
    warning was rewritten and re-emitted for nothing.
    """
    blocker: Job | None = None
    for ws in elig:
        running = (
            session.execute(
                _current(
                    select(Job)
                    .where(
                        Job.worker == ws.host,
                        Job.state.in_([JobState.ASSIGNED.value, JobState.RUNNING.value]),
                        Job.preemptible.is_(False),
                    )
                    .order_by(Job.id)
                    .limit(1)
                )
            )
            .scalars()
            .first()
        )
        if running is None:
            return None
        if blocker is None:
            blocker = running
    return blocker


def _serialization_warning(
    requires: JobRequires | None,
    host_pin: str,
    snapshots: list[WorkerSnapshot],
    session,
    *,
    vram_gb: float,
) -> str | None:
    """At submit time: if exactly one online worker can route this job AND
    every slot that worker advertises (its heartbeat's `max_concurrent`,
    docs/concurrency.md) holds an in-flight job, return a 'will queue behind'
    string naming the oldest of them. Returns None otherwise.

    The slots are counted, not assumed to be one: a worker running one job of
    three takes the next on its next poll, and the line used to tell that
    submitter it would wait.
    """
    elig = eligible_workers(requires, host_pin, snapshots, vram_gb=vram_gb)
    if len(elig) != 1:
        return None
    only = elig[0]
    # One statement: the in-flight jobs on the host, each beside the host's
    # slot count. uq_worker_host makes the join one-to-one.
    in_flight = session.execute(
        select(Job.id, Worker.max_concurrent)
        .outerjoin(Worker, Worker.host == Job.worker)
        .where(
            Job.worker == only.host,
            Job.state.in_([JobState.ASSIGNED.value, JobState.RUNNING.value]),
        )
        .order_by(Job.id)
    ).all()
    if not in_flight:
        return None
    # A row migrated before the column existed, or a heartbeat that reported
    # no positive count, is one slot: the worker's own default.
    slots = max(1, in_flight[0].max_concurrent or 1)
    if len(in_flight) < slots:
        return None
    return f"will queue behind job {in_flight[0].id} on {only.host}"


def _build_snapshots(workers: list[Worker]) -> list[WorkerSnapshot]:
    return [
        WorkerSnapshot(
            host=w.host,
            host_aliases=json.loads(w.host_aliases_json or "[]"),
            free_vram_gb=w.free_vram_gb,
            unregistered_vram_gb=w.unregistered_vram_gb,
            free_ram_gb=w.free_ram_gb,
            idle_cpus=w.idle_cpus,
            arch=w.arch,
            os=w.os,
            gpu=w.gpu,
            tags=json.loads(w.tags_json or "[]"),
            mount_roots=json.loads(w.mount_roots_json or "[]"),
        )
        for w in workers
    ]
