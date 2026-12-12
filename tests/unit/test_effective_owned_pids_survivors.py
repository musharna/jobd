"""`_effective_owned_pids`: a scope that cannot be read is logged, and the
other jobs' scopes are still read.

A whole-module mutation sweep of `job_worker` (#189) left 8 of its 20
mutants, every one on the error line, alive: no test made a cgroup read fail.
Here one job's read raises and the next job's succeeds, and the set and the
record are compared whole.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import jobd.worker.job_worker as jw

MSG = "cgroup-walk owned-pid resolve failed for job %s: %s"


def test_a_failed_read_is_logged_and_the_next_job_still_counts(monkeypatch, worker_records):
    err = PermissionError(13, "Permission denied")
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
            list_scope_pids=lambda path: {Path("/cg/2"): [201, 202]}[path],
        ),
    )
    monkeypatch.setattr(jw, "_REAPER_OK", True)
    monkeypatch.setattr(jw, "_adopted_roots", {})
    monkeypatch.setattr(jw, "_in_flight", {1: {}, 2: {}})

    assert jw._effective_owned_pids({50}) == {50, 201, 202}
    assert worker_records == [
        (
            logging.ERROR,
            MSG,
            (1, err),
            "cgroup-walk owned-pid resolve failed for job 1: [Errno 13] Permission denied",
        )
    ]
