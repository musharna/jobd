"""`_in_flight_pid_map`: a scope that cannot be read is logged, and the job
is still reported with its top-level pid.

A whole-module mutation sweep of `job_worker` (#189) left 6 of its 21
mutants, every one on the error line, alive: no test made a cgroup read fail.
Here one job's read raises and the next job's succeeds, and the map and the
record are compared whole.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import jobd.worker.job_worker as jw

MSG = "in-flight pid map: cgroup read failed for job %s: %s"


def test_a_failed_read_is_logged_and_both_jobs_are_reported(monkeypatch, worker_records):
    err = OSError(5, "Input/output error")
    scopes = {jw.scope_unit_name(1): err, jw.scope_unit_name(2): Path("/cg/2")}

    def resolve(unit):
        answer = scopes[unit]
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(
        jw,
        "_cgroup_walk",
        SimpleNamespace(
            resolve_user_scope_path=resolve,
            # The top-level pid is listed in its own scope too, and not repeated.
            list_scope_pids=lambda path: {Path("/cg/2"): [20, 201]}[path],
        ),
    )
    monkeypatch.setattr(jw, "_REAPER_OK", True)
    monkeypatch.setattr(jw, "_in_flight_pids", {1: 10, 2: 20})

    assert jw._in_flight_pid_map() == {"1": [10], "2": [20, 201]}
    assert worker_records == [
        (
            logging.ERROR,
            MSG,
            (1, err),
            "in-flight pid map: cgroup read failed for job 1: [Errno 5] Input/output error",
        )
    ]
