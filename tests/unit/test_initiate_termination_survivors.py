"""`_WorkloadRun.initiate_termination`: SIGTERM now, SIGKILL after the grace
if the process is still there, and a line saying so.

A whole-module mutation sweep of `job_worker` (#189) left 8 of its 28
mutants alive: the tests that reach it read the final state or that a signal
went out, so the name of the first signal (`TERM`), and the warning the
escalation timer logs (its job id, kind and grace) were observed by nothing.

Here `signal_workload` is recorded and the timer's thread is joined (the state
the test waits for), with a grace of 0 so it fires at once.
"""

from __future__ import annotations

import logging

import jobd.worker.job_worker as jw

MSG = "job %s: %s grace %ss expired, sending SIGKILL"


class _Proc:
    def __init__(self, rc: int | None) -> None:
        self.rc = rc

    def poll(self):
        return self.rc


def _run(rc: int | None) -> tuple[jw._WorkloadRun, list[str]]:
    run = jw._WorkloadRun(
        None,  # type: ignore[arg-type]
        {"id": 17},
        _Proc(rc),  # type: ignore[arg-type]
        None,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )
    sent: list[str] = []
    run.signal_workload = sent.append  # type: ignore[method-assign]
    return run, sent


def _fire(run: jw._WorkloadRun) -> None:
    (timer,) = run.kill_timers
    timer.join()


def test_a_process_still_there_after_its_grace_is_killed_and_the_kill_logged(worker_records):
    run, sent = _run(None)
    run.initiate_termination("preempt", "worker_shutdown", 0)
    _fire(run)

    assert sent == ["TERM", "KILL"]
    assert (run.got_signal, run.termination_reason) == ("preempt", "worker_shutdown")
    assert worker_records == [
        (
            logging.WARNING,
            MSG,
            (17, "preempt", 0),
            "job 17: preempt grace 0s expired, sending SIGKILL",
        )
    ]


def test_a_process_gone_by_then_gets_the_term_only(worker_records):
    run, sent = _run(0)
    run.initiate_termination("cancel", None, 0)
    _fire(run)

    assert sent == ["TERM"]
    assert (run.got_signal, run.termination_reason) == ("cancel", None)
    assert worker_records == []
