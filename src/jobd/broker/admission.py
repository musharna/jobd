"""Admission refusal as a service: the broker's dispatch-time decision tree.

Extracted from the `/jobs/{job_id}/refuse-admission` route closure in `jobd.app`, which
held ~250 lines of the real admission engine inside a FastAPI handler.

A worker that sees live GPU contention at the moment of dispatch refuses the job it was
just assigned, and the broker decides what that means: requeue it, fail it terminally,
exclude this host for an unreachable cwd, or honor a cancel the user sent. Each branch carries
its own compare-and-swap, ORM refresh, dependency cascade and event teardown — and every
state write is CAS-guarded on `state=ASSIGNED`, so a refusal can never clobber a
`/complete` that lands in the same window (audit finding F1).

MONKEYPATCH TARGETS, since this module reads several patchable names:

`_cas_state` is patched by tests through the `jobd.app` namespace — but those tests
exercise `/cancel` and `/preempt-blockers`, which still live in jobd.app, so this move
does not touch them. Nothing currently patches _cas_state to reach admission. If you
ever need to, patch it HERE, in jobd.broker.admission: this is the module whose globals
these functions resolve from, and patching jobd.app instead would be a silent no-op.
See jobd/broker/submit.py's docstring for what that class of mistake has already cost.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from sqlalchemy import or_, select

from jobd.broker.events import _emit_event
from jobd.broker.jobinfo import _to_info
from jobd.broker.joblog import job_log_path
from jobd.broker.scheduling import _build_snapshots
from jobd.broker.state import (
    _cas_state,
    _cascade_on_parent_terminal,
    _emit_cascade_cancellations,
    _excluded_workers,
    _honor_pending_cancel,
    _reject_stale_worker,
    _requeue_or_honor_cancel,
    _same_claim,
)
from jobd.db import Job, Worker
from jobd.matcher import cwd_under_mount_roots, eligible_workers
from jobd.models import AdmissionRefusal, JobRequires, JobState

log = logging.getLogger("jobd")


def _finish_user_cancel(
    session: Any,
    job: Job,
    *,
    logs_dir: Path,
    wake_dispatchers: Callable[[], None],
    before: Callable[[], None] | None = None,
) -> Any:
    """Teardown after a guarded write turned the claim into CANCELLED: refresh,
    cascade, commit, then emit (`before` first, then `job_cancelled` by the user,
    then the cascade) and wake the dispatchers if any child was cancelled."""
    session.refresh(job)  # sync ORM state so the cascade fires
    cascaded = _cascade_on_parent_terminal(session, job)
    session.commit()
    if before is not None:
        before()
    _emit_event(
        logs_dir,
        "job_cancelled",
        source="broker",
        job_id=job.id,
        project=job.project,
        prior_state=JobState.ASSIGNED.value,
        by="user",
        via="refuse_admission",
    )
    _emit_cascade_cancellations(logs_dir, cascaded, job.id, JobState.CANCELLED.value)
    if cascaded:
        wake_dispatchers()
    session.refresh(job)
    return _to_info(job)


def refuse_admission(
    job_id: int,
    payload: AdmissionRefusal,
    x_jobd_worker: str | None,
    *,
    x_jobd_dispatch: int | None = None,
    session_factory: Callable[[], Any],
    logs_dir: Path,
    wake_dispatchers: Callable[[], None],
) -> Any:
    """Worker observed live GPU contention (free_vram < required) at the
    moment of dispatch and refuses an already-assigned job. Broker
    reverts state to QUEUED, clears `worker` and `started_at`, and emits
    an `admission_blocked` event. The next /next-job poll re-routes via
    the normal matcher — typically to a different host (the heartbeat
    will catch up within ~5s) or back here once contention clears.

    409 if the job isn't in ASSIGNED state (race with /complete or a
    cancel signal), or if the reporting worker isn't the current owner
    (M2: a stale worker whose reclaimed job was re-dispatched must not be
    able to requeue/exclude the job now running on a different worker).
    Every state write below is a compare-and-swap on `state=ASSIGNED` so a
    refusal can't clobber a concurrent /complete that lands in the window.
    """
    with session_factory() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"no such job: {job_id}")
        _reject_stale_worker(
            job.worker,
            x_jobd_worker,
            job_id,
            "admission refusal",
            job_seq=job.dispatch_seq,
            reporting_seq=x_jobd_dispatch,
        )
        if job.state != JobState.ASSIGNED:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"job {job_id} is in state {job.state}; "
                    "can't refuse-admission (must be 'assigned')"
                ),
            )
        prior_worker = job.worker
        # Every write below is fenced to the claim just validated: requeued and
        # re-claimed since, the job is ASSIGNED to another worker, and this
        # refusal must not requeue or fail THAT run (_same_claim).
        claim = _same_claim(job)

        # A pending user cancel makes the refusal disposition moot: the
        # user already asked to stop this job (and was told "cancelling"),
        # and the workload never started here. Honor it now — falling
        # through would either erase it on the requeue and re-run the job
        # elsewhere (audit 2026-07-05 A2), or mislabel a cancelled job as
        # failed/cwd_unreachable on the terminal branch. Signal-qualified
        # CAS; the per-branch teardowns below re-check for a cancel that
        # lands after this point.
        if _honor_pending_cancel(
            session, job_id, (JobState.ASSIGNED,), now=datetime.now(UTC), fence=claim
        ):
            return _finish_user_cancel(
                session, job, logs_dir=logs_dir, wake_dispatchers=wake_dispatchers
            )

        if payload.reason == "cwd_missing":
            # The worker found the job's cwd absent on its host (e.g. a git
            # worktree that lives only on another machine). Record this host in
            # the job's exclusion set so the matcher won't re-offer it here,
            # then re-route — or fail cwd_unreachable if no eligible worker is
            # left that could have the path (instead of looping forever).
            excluded = _excluded_workers(job)
            if prior_worker and prior_worker not in excluded:
                excluded.append(prior_worker)
            job.excluded_workers_json = json.dumps(excluded)
            req: JobRequires | None = None
            if job.requires_json and job.requires_json != "{}":
                try:
                    req = JobRequires.model_validate_json(job.requires_json)
                except Exception:
                    req = None
            # Eligibility for the re-route/terminal decision uses ONLINE
            # workers only: if the host that has the cwd is offline right now,
            # we fail fast (cwd_unreachable) rather than park the job QUEUED
            # waiting on a host that may never return — the user resubmits once
            # the host is back. (A momentarily-flapping host is the cost; the
            # alternative is the silent-queue this whole feature exists to kill.)
            online = session.execute(select(Worker).where(Worker.state == "online")).scalars().all()
            snapshots = _build_snapshots(list(online))
            # The same per-host filters /next-job applies before it offers this
            # job to a worker: the exclusion set, and the worker's mount_roots
            # (one that advertises roots, none of which prefixes the cwd, is
            # never offered it; one that advertises none is). Counting a worker
            # /next-job would skip requeued the job to nobody: QUEUED for good.
            elig = [
                w
                for w in eligible_workers(req, job.host_pin, snapshots, vram_gb=job.vram_gb)
                if w.host not in excluded
                and (not w.mount_roots or cwd_under_mount_roots(job.cwd, w.mount_roots))
            ]

            # cwd_refused is emitted AFTER the commit in each branch below,
            # never before — a failed commit must not leave events.jsonl
            # claiming a refusal the DB never recorded (M3: this was the only
            # violator of the emit-after-commit invariant).
            def _emit_cwd_refused() -> None:
                _emit_event(
                    logs_dir,
                    "cwd_refused",
                    source="broker",
                    job_id=job_id,
                    project=job.project,
                    worker=prior_worker,
                    cwd=payload.cwd,
                )

            if not elig:
                # Guarded terminal transition: if the job left ASSIGNED under
                # us (a concurrent /complete), don't clobber it. finished_at
                # is stamped like every other terminalizing write — without
                # it the row never ages out of retention pruning, which
                # filters on finished_at (audit 2026-07-05 F-3). A pending
                # preempt signal is cleared for the same reason /complete
                # clears it. A user CANCEL is not: like the requeue branches
                # (A2), the write is qualified on it, and a cancel that landed
                # after the check at the top is honored instead of erased under
                # a failed/cwd_unreachable label. Failing first and honoring
                # only on a miss leaves no window between the two writes.
                now = datetime.now(UTC)
                if not _cas_state(
                    session,
                    job_id,
                    (JobState.ASSIGNED,),
                    fence=(*claim, or_(Job.signal.is_(None), Job.signal != "cancel")),
                    state=JobState.FAILED,
                    worker=None,
                    finished_at=now,
                    signal=None,
                    termination_reason="cwd_unreachable",
                ):
                    if _honor_pending_cancel(
                        session, job_id, (JobState.ASSIGNED,), now=now, fence=claim
                    ):
                        return _finish_user_cancel(
                            session,
                            job,
                            logs_dir=logs_dir,
                            wake_dispatchers=wake_dispatchers,
                            before=_emit_cwd_refused,
                        )
                    session.refresh(job)
                    return _to_info(job)
                session.refresh(job)  # sync ORM state so the cascade sees FAILED
                # cwd_unreachable is a failed-side terminal: the job never
                # ran, so its default-policy dependents can't proceed and
                # must cascade-cancel (audit 2026-07-01 H2 — this path used
                # to strand them in QUEUED forever).
                cascaded = _cascade_on_parent_terminal(session, job)
                session.commit()
                job_log = job_log_path(logs_dir, job_id)
                try:
                    with job_log.open("a") as lf:
                        lf.write(
                            f"[broker] cwd {payload.cwd!r} exists on no eligible "
                            f"worker (excluded: {excluded}); failing "
                            f"cwd_unreachable\n"
                        )
                except OSError as e:
                    # The failure is committed and the cwd_refused event below
                    # records it, so the request stands; but `job logs` loses
                    # its explanation, so say that it did (it used to `pass`).
                    log.warning(
                        "job %s: could not append the cwd_unreachable line to %r: %s: %s",
                        job_id,
                        str(job_log),
                        type(e).__name__,
                        e,
                    )
                _emit_cwd_refused()
                _emit_cascade_cancellations(logs_dir, cascaded, job_id, JobState.FAILED.value)
                if cascaded:
                    wake_dispatchers()
                session.refresh(job)
                return _to_info(job)
            # Guarded requeue (clears a stale preempt signal, M1). If the
            # job left ASSIGNED under us (concurrent /complete), don't
            # clobber it. A pending user CANCEL is honored, not erased: the
            # user was already told "cancelling", and the workload never
            # started here — requeuing would run it elsewhere anyway
            # (audit 2026-07-05 A2).
            outcome = _requeue_or_honor_cancel(
                session,
                job_id,
                (JobState.ASSIGNED,),
                now=datetime.now(UTC),
                state=JobState.QUEUED,
                worker=None,
                started_at=None,
                # refuse-admission re-route: the job never ran here, so keep
                # its scheduling_timeout clock running (audit 2026-07-12 M-1).
                reset_queue_clock=False,
                fence=claim,
            )
            if outcome == "lost":
                session.refresh(job)
                return _to_info(job)
            if outcome == "cancelled":
                return _finish_user_cancel(
                    session,
                    job,
                    logs_dir=logs_dir,
                    wake_dispatchers=wake_dispatchers,
                    before=_emit_cwd_refused,
                )
            session.commit()
            _emit_cwd_refused()
            # Job is back in QUEUED, excluding the refusing host — re-route it.
            wake_dispatchers()
            session.refresh(job)
            return _to_info(job)

        # --- default: gpu_contention (unchanged) ---
        # Guarded requeue — same cancel-honoring teardown as the cwd branch.
        outcome = _requeue_or_honor_cancel(
            session,
            job_id,
            (JobState.ASSIGNED,),
            now=datetime.now(UTC),
            state=JobState.QUEUED,
            worker=None,
            started_at=None,
            # refuse-admission re-route: the job never ran here, so keep its
            # scheduling_timeout clock running (audit 2026-07-12 M-1).
            reset_queue_clock=False,
            fence=claim,
        )
        if outcome == "lost":
            session.refresh(job)
            return _to_info(job)
        if outcome == "cancelled":
            return _finish_user_cancel(
                session, job, logs_dir=logs_dir, wake_dispatchers=wake_dispatchers
            )
        session.commit()
        _emit_event(
            logs_dir,
            "admission_blocked",
            source="broker",
            job_id=job_id,
            project=job.project,
            worker=prior_worker,
            required_gb=payload.required_gb,
            free_gb=payload.free_gb,
            foreign_pids=list(payload.foreign_pids),
            foreign_vram_gb=payload.foreign_vram_gb,
        )
        # Job is back in QUEUED — wake another worker to re-route it.
        wake_dispatchers()
        session.refresh(job)
        return _to_info(job)
