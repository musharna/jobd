"""`_WorkloadRun.wait_with_grace`: how long a signalled workload is given,
the SIGKILL after it, and the bounded wait after that.

A whole-module mutation sweep of `job_worker` (#189) left 19 of its 21
mutants alive: the run_job tests replace the method or end their workloads
within the grace, so the grace each signal gets (a preempt's own
`checkpoint_grace_s` or 60, a cancel's 60, no limit unsignalled), the signal
sent when it runs out, and what is handed to the post-kill wait were
observed by nothing.

Here the process records each `wait` timeout and times out as scripted, and
`signal_workload` is recorded.
"""

from __future__ import annotations

import logging
import subprocess

import pytest

import jobd.worker.job_worker as jw

HUNG = "job %s: process unresponsive %ss after SIGKILL, abandoning wait (rc=-9)"


class _Proc:
    def __init__(self, answers: list) -> None:
        # Each wait() takes the next answer: an exit code, or None to time out.
        self.answers = list(answers)
        self.waits: list = []

    def wait(self, timeout=None):
        self.waits.append(timeout)
        rc = self.answers.pop(0)
        if rc is None:
            raise subprocess.TimeoutExpired("cmd", timeout)
        return rc


def _run(proc: _Proc, signal: str | None, grace: int | None):
    run = jw._WorkloadRun(
        None,  # type: ignore[arg-type]
        {"id": 23},
        proc,  # type: ignore[arg-type]
        None,
        checkpoint_grace_s=grace,
        max_wall_s=None,
        idle_timeout_s=None,
    )
    run.got_signal = signal
    sent: list[str] = []
    run.signal_workload = sent.append  # type: ignore[method-assign]
    return run, sent


@pytest.mark.parametrize(
    ("signal", "grace", "waited"),
    [
        (None, 30, None),
        ("preempt", 30, 30),
        ("preempt", None, 60),
        ("cancel", 30, 60),
        ("cancel", None, 60),
    ],
)
def test_each_signal_is_given_its_grace_and_an_exit_within_it_is_its_code(signal, grace, waited):
    proc = _Proc([3])
    run, sent = _run(proc, signal, grace)
    assert run.wait_with_grace() == 3
    assert proc.waits == [waited]
    assert sent == []
    assert run.kill_timers_closed is True


def test_a_workload_past_its_grace_is_killed_and_waited_for_30s(worker_records):
    proc = _Proc([None, -9])
    run, sent = _run(proc, "preempt", 5)
    assert run.wait_with_grace() == -9
    assert proc.waits == [5, 30]
    assert sent == ["KILL"]
    assert worker_records == []
    assert run.kill_timers_closed is True


def test_one_that_outlives_its_kill_is_abandoned_as_minus_9_and_logged(worker_records):
    proc = _Proc([None, None])
    run, sent = _run(proc, "cancel", None)
    assert run.wait_with_grace() == -9
    assert proc.waits == [60, 30]
    assert sent == ["KILL"]
    assert worker_records == [
        (
            logging.WARNING,
            HUNG,
            (23, 30),
            "job 23: process unresponsive 30s after SIGKILL, abandoning wait (rc=-9)",
        )
    ]
    assert run.kill_timers_closed is True
