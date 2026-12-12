"""`_WorkloadRun.drain_hook`: a drain preempts with the job's grace, capped.

A whole-module mutation sweep of `job_worker` (#189) left 2 of its 18 mutants
alive: the drain tests ran jobs without a checkpoint grace under a cap below
60, so the job's own grace (taken when set) and the 60 s default (when not)
were never the smaller of the two.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw


def _run(checkpoint_grace_s: int | None) -> tuple[jw._WorkloadRun, list[tuple]]:
    run = jw._WorkloadRun(
        None,  # type: ignore[arg-type]
        {"id": 1},
        None,  # type: ignore[arg-type]
        None,
        checkpoint_grace_s=checkpoint_grace_s,
        max_wall_s=None,
        idle_timeout_s=None,
    )
    calls: list[tuple] = []
    run.initiate_termination = lambda *a: calls.append(a)  # type: ignore[method-assign]
    return run, calls


def test_the_jobs_grace_or_60_is_used_when_under_the_cap():
    run, calls = _run(30)
    run.drain_hook("worker_shutdown", 100.0)
    run2, calls2 = _run(None)
    run2.drain_hook("worker_shutdown", 100.0)
    assert calls == [("preempt", "worker_shutdown", 30.0)]
    assert calls2 == [("preempt", "worker_shutdown", 60.0)]
    assert [type(c[2]) for c in calls + calls2] == [float, float]


def test_the_cap_wins_when_smaller():
    run, calls = _run(300)
    run.drain_hook("worker_shutdown", 45.0)
    assert calls == [("preempt", "worker_shutdown", 45.0)]
