"""GPU memory peaks the workers measure (issue #271), stored at /complete and read
back at submit time. Observe only: nothing here changes routing or admission."""

from __future__ import annotations

import logging
import math

from sqlalchemy import select

from jobd.db import Job
from jobd.estimator import _quantile
from jobd.matcher import effective_vram_request_gb

log = logging.getLogger("jobd")

PEAK_METHODS = ("process", "card")
# How many of the project's latest measured GPU jobs the submit line reads.
HISTORY_WINDOW = 20
# Most rows the line reads, GPU job or not: every job on an NVML worker records
# a peak (0.0 for a CPU job), so a mostly-CPU project would otherwise read its
# whole history on every submit. Past this many newer rows, older GPU jobs are
# not counted, and the line's "last N" says how many it found.
HISTORY_SCAN_MAX = 500


def _history_stmt(project: str):
    """The project's newest finished jobs with a recorded peak, at most
    HISTORY_SCAN_MAX, read off ix_jobs_project_finished_at with no sort."""
    return (
        select(Job)
        .where(
            Job.project == project,
            Job.peak_vram_gb.is_not(None),
            Job.finished_at.is_not(None),
        )
        .order_by(Job.finished_at.desc(), Job.id.desc())
        .limit(HISTORY_SCAN_MAX)
        .execution_options(yield_per=HISTORY_WINDOW * 4)
    )


def peak_fields(job_id: int, peak_vram_gb: float | None, method: str | None) -> dict:
    """The row values for a worker's reported peak, or {} when there is none.

    A malformed pair is logged and dropped rather than refused: refusing the
    /complete would lose the job's outcome, and a peak is only an observation."""
    if peak_vram_gb is None and method is None:
        return {}
    if method not in PEAK_METHODS or peak_vram_gb is None or not math.isfinite(peak_vram_gb):
        log.warning(
            "job %s: dropping malformed GPU memory peak %r (method %r)",
            job_id,
            peak_vram_gb,
            method,
        )
        return {}
    if peak_vram_gb < 0:
        log.warning("job %s: dropping negative GPU memory peak %r", job_id, peak_vram_gb)
        return {}
    return {"peak_vram_gb": peak_vram_gb, "peak_vram_method": method}


def vram_history_line(session, project: str, requested_gb: float) -> str | None:
    """One line on the project's recent measured GPU peaks, beside this request.

    Reads the last HISTORY_WINDOW finished jobs of `project` with a recorded peak
    that were GPU jobs: they requested GPU memory, or held some. None when there
    are none, so a project without history gets no line."""
    peaks: list[float] = []
    upper_bounds = 0
    for job in session.execute(_history_stmt(project)).scalars():
        if not (job.peak_vram_gb > 0 or effective_vram_request_gb(job) > 0):
            continue
        peaks.append(job.peak_vram_gb)
        upper_bounds += job.peak_vram_method == "card"
        if len(peaks) == HISTORY_WINDOW:
            break
    if not peaks:
        return None
    n = len(peaks)
    p90 = _quantile(sorted(peaks), 0.9)
    jobs = "GPU job" if n == 1 else "GPU jobs"
    line = f"project {project}: last {n} {jobs} peaked at {max(peaks):.1f} GB (p90 {p90:.1f})"
    if upper_bounds:
        line += f", {upper_bounds} of {n} whole-card upper bounds"
    asked = f"{requested_gb:g} GB" if requested_gb > 0 else "no GPU memory"
    return f"{line}; you asked {asked}"
