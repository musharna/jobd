"""`_sweep_reparented_orphans_if_solo`: a sweep that raises is logged for its job.

A whole-module mutation sweep of `job_worker` (#189) left 8 of its 25
mutants, every one on the error line, alive: no test made the `/proc` sweep
raise. Here it raises once and then succeeds, and both records are compared
whole.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import jobd.worker.job_worker as jw

ERR = "job %s: subreaper /proc-sweep error: %s"
REAPED = "job %s: subreaper /proc-sweep reaped %s reparented orphan PID(s): %s"


def test_a_failed_sweep_is_logged_and_a_working_one_reports_what_it_reaped(
    monkeypatch, worker_records
):
    err = PermissionError(13, "Permission denied")
    answers: list = [err, [301, 302]]
    seen: list[set] = []

    def sweep(known):
        seen.append(set(known))
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(jw, "_subreaper", SimpleNamespace(sweep_and_kill_reparented_orphans=sweep))
    monkeypatch.setattr(jw, "_in_flight", {4: {}})

    jw._sweep_reparented_orphans_if_solo(4, {40})
    jw._sweep_reparented_orphans_if_solo(4, {40})

    assert seen == [{40}, {40}]
    assert worker_records == [
        (
            logging.ERROR,
            ERR,
            (4, err),
            "job 4: subreaper /proc-sweep error: [Errno 13] Permission denied",
        ),
        (
            logging.INFO,
            REAPED,
            (4, 2, [301, 302]),
            "job 4: subreaper /proc-sweep reaped 2 reparented orphan PID(s): [301, 302]",
        ),
    ]
