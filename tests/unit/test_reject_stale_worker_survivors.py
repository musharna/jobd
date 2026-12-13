"""`_reject_stale_worker`: every refusal compared whole, beside the report it lets through.

The two checks are independent: a hostname that is not the owner's, and a
dispatch number that is not the claim's (`None` on the job reads as 0). Each
refusal is a 409 whose detail names the job, both sides and the action; each
is paired with the same call carrying the owner's own values, which returns.
"""

from __future__ import annotations

import pytest
from fastapi import HTTPException

from jobd.broker.state import _reject_stale_worker


def _refusal(*args, **kwargs) -> tuple[int, str]:
    with pytest.raises(HTTPException) as exc:
        _reject_stale_worker(*args, **kwargs)
    return exc.value.status_code, exc.value.detail


def test_another_host_is_refused_and_the_owner_is_not():
    assert _refusal("gpu-a", "gpu-b", 7, "complete") == (
        409,
        "job 7 is owned by worker 'gpu-a', not 'gpu-b'; refusing stale complete",
    )
    # A job with no owner yet still refuses a named host.
    assert _refusal(None, "gpu-b", 8, "log") == (
        409,
        "job 8 is owned by worker None, not 'gpu-b'; refusing stale log",
    )
    # Positive control: the owner itself, and a pre-header worker (no name).
    assert _reject_stale_worker("gpu-a", "gpu-a", 7, "complete") is None
    assert _reject_stale_worker("gpu-a", None, 7, "complete") is None


def test_a_report_from_an_earlier_dispatch_is_refused_and_the_current_one_is_not():
    assert _refusal("gpu-a", "gpu-a", 7, "started", job_seq=3, reporting_seq=2) == (
        409,
        "job 7 is on dispatch 3, not 2; refusing stale started from an earlier claim",
    )
    # A job whose seq is unset is on dispatch 0.
    assert _refusal("gpu-a", "gpu-a", 9, "complete", job_seq=None, reporting_seq=1) == (
        409,
        "job 9 is on dispatch 0, not 1; refusing stale complete from an earlier claim",
    )
    # Positive controls: the matching seq, 0 against an unset seq, no seq header.
    assert _reject_stale_worker("gpu-a", "gpu-a", 7, "started", job_seq=3, reporting_seq=3) is None
    assert (
        _reject_stale_worker("gpu-a", "gpu-a", 7, "started", job_seq=None, reporting_seq=0) is None
    )
    assert (
        _reject_stale_worker("gpu-a", "gpu-a", 7, "started", job_seq=3, reporting_seq=None) is None
    )


def test_the_seq_is_checked_without_a_worker_header_and_the_host_first():
    # The seq check does not depend on the hostname check having run.
    assert _refusal("gpu-a", None, 4, "log", job_seq=5, reporting_seq=4) == (
        409,
        "job 4 is on dispatch 5, not 4; refusing stale log from an earlier claim",
    )
    # Both wrong: the hostname refusal is the one raised.
    assert _refusal("gpu-a", "gpu-b", 4, "log", job_seq=5, reporting_seq=4)[1].startswith(
        "job 4 is owned by worker 'gpu-a'"
    )
    assert _reject_stale_worker("gpu-a", None, 4, "log", job_seq=5, reporting_seq=5) is None
