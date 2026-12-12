"""`_WorkloadRun.final_state`: an unsignalled non-zero exit is `failed`.

A whole-module mutation sweep of `job_worker` (#189) left the text of that
answer alive (2 of 25): the tests that reach it compare a state the broker
stored, through a fake that took any string. Here each answer is compared
beside the others.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw


def _run(signal: str | None = None, reason: str | None = None) -> jw._WorkloadRun:
    run = jw._WorkloadRun(
        None,  # type: ignore[arg-type]
        {"id": 1},
        None,  # type: ignore[arg-type]
        None,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )
    run.got_signal = signal
    run.termination_reason = reason
    return run


def test_each_ending_has_its_state():
    assert _run().final_state(0) == "completed"
    assert _run().final_state(1) == "failed"
    assert _run().final_state(-9) == "failed"
    assert _run("preempt").final_state(0) == "preempted"
    assert _run("cancel").final_state(0) == "cancelled"
    assert _run("cancel", "idle_timeout").final_state(0) == "failed"
