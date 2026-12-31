"""Job ORM row -> JobInfo response model, with per-request ETA population."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from sqlalchemy import ColumnElement, and_, func, or_, select

from jobd.broker.constants import (
    _AUTO_PREEMPT_WARNING_PREFIX,
    _PARENT_FAILED_WARNING_PREFIX,
)
from jobd.ctest_eta import predict_ctest
from jobd.db import Job
from jobd.estimator import (
    QueueStartPricer,
    WallPrediction,
    cmd_head,
    make_predict_cache,
    remaining_for_running,
)
from jobd.models import JobInfo, JobRequires, JobState

# Placeholder that replaces env VALUES on observability read surfaces. Keys are
# preserved (operators can still see WHICH vars a job sets) but values are hidden.
ENV_REDACTED_PLACEHOLDER = "***"


def _redact_env(env: dict[str, str]) -> dict[str, str]:
    """Mask env values (keys preserved) for read surfaces that must not echo
    submitted secrets. Submitted `env` can carry tokens; `GET /jobs`,
    `GET /jobs/{id}`, submit/cancel/preempt responses, and the MCP
    status/get tools (which read through those endpoints) all flow through
    `_to_info` and would otherwise return the plaintext values. Only the
    worker-claim `/next-job` path passes ``redact_env=False`` so the job still
    runs with the real values (audit 2026-07-01, LOW-Sec `--env`)."""
    return {k: ENV_REDACTED_PLACEHOLDER for k in env}


# Warnings that still MEAN something once a job has left the queue, because
# they explain its state: why it is being or was PREEMPTED, or why it was
# CANCELLED with a failed parent (a plain cancel writes no warning). Everything else in the `warning` column describes a QUEUE
# condition — "will queue behind job N", "blocked: ...", "no matching
# worker —", the submit-time projects.yaml advisory — and those all describe a
# situation that resolved, by definition, when the job left the queue: at
# dispatch, not at the end of the run.
_DURABLE_WARNING_PREFIXES = (
    _PARENT_FAILED_WARNING_PREFIX,
    _AUTO_PREEMPT_WARNING_PREFIX,
)


def _presentable_warning(job: Job) -> str | None:
    """The warning as a READER should see it (audit 2026-07-25 O-1).

    `warning` is one column serving two purposes: durable explanations of a
    terminal state, and transient advisories about a queue the job is sitting
    in. Rendering both unconditionally meant `job list` showed
    "⚠ will queue behind job 3037 on laptop" on a job that had finished eleven
    hours earlier — a resolved prediction, stated in the present tense.

    Suppressed HERE rather than cleared at each terminal transition, or hidden
    in the CLI, because every read surface converges on `_to_info` — GET /jobs,
    GET /jobs/{id}, the submit/cancel/preempt responses and the MCP tools that
    read through them. Fixing one renderer would leave the others wrong, which
    is exactly today's symptom: `job status` already omits the warning while
    `job list` shows it, so the two disagree about the same row.

    The row keeps its history; only the presentation stops asserting a stale
    prediction as current.

    The cut is at dispatch, not at the terminal state: a RUNNING job showed
    "blocked: non-preemptible job N is holding the only eligible worker" for
    hours after it got that worker (2026-12-03, jobs 10017 and 10042). The
    sweeper clears queue warnings only on rows still QUEUED, so nothing ever
    cleared them on a job that had started. `presentable_warning_clause` is the
    same rule in SQL, for `GET /jobs?warnings_only=true`.
    """
    if not job.warning:
        return None
    if job.state == JobState.QUEUED.value:
        return job.warning
    if job.warning.startswith(_DURABLE_WARNING_PREFIXES):
        return job.warning
    return None


def presentable_warning_clause() -> ColumnElement[bool]:
    """`_presentable_warning(job) is not None`, as a SQL filter on Job.

    `job list --warnings` filtered on the raw column, so it listed finished and
    running jobs whose warning the same response then hid: rows with a blank
    ⚠ column, picked for a warning nobody is shown.

    The prefix test is an equality on a substring, not `LIKE`: SQLite's `LIKE`
    ignores ASCII case, where `str.startswith` does not.
    """
    return and_(
        Job.warning.is_not(None),
        Job.warning != "",
        or_(
            Job.state == JobState.QUEUED.value,
            *(func.substr(Job.warning, 1, len(p)) == p for p in _DURABLE_WARNING_PREFIXES),
        ),
    )


def _to_info(job: Job, eta_ctx: dict | None = None, *, redact_env: bool = True) -> JobInfo:
    req = None
    if job.requires_json and job.requires_json != "{}":
        try:
            req = JobRequires.model_validate_json(job.requires_json)
        except Exception:
            req = None
    env_dict = json.loads(job.env_json or "{}")
    info = JobInfo(
        id=job.id,
        project=job.project,
        project_label=job.project_label,
        profile=job.profile,
        host_pin=job.host_pin,
        priority=job.priority,
        state=JobState(job.state),
        cmd=json.loads(job.cmd_json),
        cwd=job.cwd,
        preemptible=job.preemptible,
        worker=job.worker,
        submitted_at=job.submitted_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        exit_code=job.exit_code,
        vram_gb=job.vram_gb,
        ram_gb=job.ram_gb,
        cpus=job.cpus,
        env=_redact_env(env_dict) if redact_env else env_dict,
        requires=req,
        warning=_presentable_warning(job),
        depends_on=json.loads(job.depends_on_json or "[]"),
        depends_on_any_exit=job.depends_on_any_exit,
        session_id=job.session_id,
        fast_path=bool(job.fast_path),
        max_wall_s=job.max_wall_s,
        idle_timeout_s=job.idle_timeout_s,
        checkpoint_grace_s=job.checkpoint_grace_s,
        scheduling_timeout_s=job.scheduling_timeout_s,
        attempt=job.attempt or 0,
        dispatch_seq=job.dispatch_seq or 0,
        max_retries=job.max_retries or 0,
        retry_delay_s=job.retry_delay_s or 0,
        # A retry's hold means something only while the job waits in the queue.
        # A claim clears the column, but a cancel or a scheduling timeout during
        # the hold leaves it, and `job status` then promised a next attempt.
        not_before=job.not_before if job.state == JobState.QUEUED.value else None,
        termination_reason=job.termination_reason,
        peak_vram_gb=job.peak_vram_gb,
        peak_vram_method=job.peak_vram_method,
        peak_ram_gb=job.peak_ram_gb,
        signal=job.signal,
        adopt_pid=job.adopt_pid,
        adopt_start_ticks=job.adopt_start_ticks,
        array_id=job.array_id,
        array_index=job.array_index,
        array_size=job.array_size,
        submitted_via=job.submitted_via if job.submitted_via in ("cli", "mcp") else None,  # type: ignore[arg-type]
    )
    if eta_ctx is not None and job.state in {
        JobState.QUEUED.value,
        JobState.ASSIGNED.value,
        JobState.RUNNING.value,
    }:
        _populate_eta(info, job, eta_ctx)
    return info


def _populate_eta(info: JobInfo, job: Job, eta_ctx: dict) -> None:
    """Fill in eta_* fields on a non-terminal JobInfo from a per-request cache.

    eta_ctx keys: "cache" (PredictCache), "queued" (list[Job]), "running"
    (list[Job]), "now" (datetime). Built by callers once per request so
    list endpoints don't re-query history per row. The first queued row adds
    "queue_start" (a `QueueStartPricer` over that snapshot), which the later
    rows share, so start ETAs for a listing cost O(Q log Q), not O(Q^2).
    """
    cache = eta_ctx["cache"]
    cmd = json.loads(job.cmd_json)
    head = cmd_head(cmd)
    ctest_pred = predict_ctest(cmd, job.cwd)
    if ctest_pred is not None:
        info.eta_basis = ctest_pred.basis
        info.eta_p50_s = ctest_pred.sum_cost_s
        info.eta_p90_s = ctest_pred.sum_cost_s
        return
    pred = cache.get(job.project, head)
    info.eta_basis = pred.basis
    if not isinstance(pred, WallPrediction):
        return
    info.eta_p50_s = pred.p50_s
    info.eta_p90_s = pred.p90_s
    info.eta_clipped = pred.clipped

    if job.state == JobState.RUNNING.value:
        rem_p50, rem_p90 = remaining_for_running(job, pred, eta_ctx["now"])
        info.eta_remaining_p50_s = rem_p50
        info.eta_remaining_p90_s = rem_p90
    elif job.state == JobState.QUEUED.value:
        pricer = eta_ctx.get("queue_start")
        if pricer is None:
            pricer = eta_ctx["queue_start"] = QueueStartPricer(
                eta_ctx["queued"], eta_ctx["running"], cache, eta_ctx["now"]
            )
        start = pricer.start_eta(job)
        if start is not None:
            # A retry waiting out its delay is not offered by /next-job before
            # `not_before`, however empty the queue, so the hold is a floor.
            # Naive rows are UTC, as `remaining_for_running` reads them; an
            # ended hold is negative and the never-negative `start` wins.
            # Inline, not a helper: the perf ratchet counts a call per row.
            not_before = job.not_before
            if not_before is not None:
                if not_before.tzinfo is None:
                    not_before = not_before.replace(tzinfo=UTC)
                start = max(start, (not_before - eta_ctx["now"]).total_seconds())
            info.eta_start_p50_s = start


def _build_eta_ctx(session) -> dict:
    """Per-request ETA context: prediction cache + active job snapshots."""
    queued = list(session.execute(select(Job).where(Job.state == JobState.QUEUED.value)).scalars())
    running = list(
        session.execute(select(Job).where(Job.state == JobState.RUNNING.value)).scalars()
    )
    return {
        "cache": make_predict_cache(session),
        "queued": queued,
        "running": running,
        "now": datetime.now(UTC),
    }
