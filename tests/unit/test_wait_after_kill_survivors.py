"""`_wait_after_kill`: a process that outlives its SIGKILL is logged and taken as -9.

A whole-module mutation sweep of `job_worker` (#189) left 3 of its 12 mutants
alive: `test_worker_reliability_fixes.py` looks for one phrase in the captured
text, so the timeout named in the warning and its exact wording went
unobserved. Here the record is compared whole, beside a wait that returns.
"""

from __future__ import annotations

import logging
import subprocess

import jobd.worker.job_worker as jw

MSG = "job %s: process unresponsive %ss after SIGKILL, abandoning wait (rc=-9)"


class _Proc:
    def __init__(self, rc: int | None) -> None:
        self.rc = rc
        self.waits: list[float] = []

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.rc is None:
            raise subprocess.TimeoutExpired("cmd", timeout)
        return self.rc


def test_a_hung_process_is_logged_with_its_timeout_and_one_that_exits_is_not(worker_records):
    exited = _Proc(-9)
    assert jw._wait_after_kill(exited, 3) == -9
    assert exited.waits == [30]
    assert worker_records == []

    hung = _Proc(None)
    assert jw._wait_after_kill(hung, 3, timeout=7) == -9
    assert hung.waits == [7]
    assert worker_records == [
        (
            logging.WARNING,
            MSG,
            (3, 7),
            "job 3: process unresponsive 7s after SIGKILL, abandoning wait (rc=-9)",
        )
    ]
