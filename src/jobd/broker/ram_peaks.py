"""RAM peaks the workers measure, stored at /complete and read back at submit
time. Observe only, like the GPU peaks in `vram_peaks`: nothing here changes
routing or admission."""

from __future__ import annotations

import logging
import math

from sqlalchemy import select

from jobd.db import Job
from jobd.estimator import _quantile
from jobd.matcher import SAFETY_MARGIN_RAM_GB

log = logging.getLogger("jobd")

# How many of the project's latest measured jobs the submit line reads.
HISTORY_WINDOW = 20


def ram_peak_fields(job_id: int, peak_ram_gb: float | None) -> dict:
    """The row values for a worker's reported RAM peak, or {} when there is none.

    A bad figure is logged and dropped rather than refused: refusing the
    /complete would lose the job's outcome."""
    if peak_ram_gb is None:
        return {}
    if not math.isfinite(peak_ram_gb) or peak_ram_gb < 0:
        log.warning("job %s: dropping malformed RAM peak %r", job_id, peak_ram_gb)
        return {}
    return {"peak_ram_gb": peak_ram_gb}


def ram_history_line(session, project: str, requested_gb: float) -> str | None:
    """One line on the RAM the project's recent jobs really held, beside this
    request, over its last HISTORY_WINDOW finished jobs with a recorded peak.

    None without history, and None when the job asks for nothing and none of
    those jobs held more than SAFETY_MARGIN_RAM_GB: a worker keeps that much
    free for every job, so there is nothing to ask for."""
    peaks = list(
        session.execute(
            select(Job.peak_ram_gb)
            .where(
                Job.project == project,
                Job.peak_ram_gb.is_not(None),
                Job.finished_at.is_not(None),
            )
            .order_by(Job.finished_at.desc(), Job.id.desc())
            .limit(HISTORY_WINDOW)
        ).scalars()
    )
    if not peaks or (requested_gb <= 0 and max(peaks) <= SAFETY_MARGIN_RAM_GB):
        return None
    n = len(peaks)
    p90 = _quantile(sorted(peaks), 0.9)
    jobs = "job" if n == 1 else "jobs"
    asked = f"{requested_gb:g} GB" if requested_gb > 0 else "no RAM"
    return (
        f"project {project}: last {n} {jobs} peaked at {max(peaks):.1f} GB of RAM "
        f"(p90 {p90:.1f}); you asked {asked}"
    )
