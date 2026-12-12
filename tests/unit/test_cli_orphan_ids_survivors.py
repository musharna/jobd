"""`_orphan_ids`: which `job graph` nodes are drawn as orphaned.

The nightly mutation run (#189) left one of its 19 mutants alive: no test gave a
job a parent outside the window ahead of a failed parent inside it, so a
`break` in place of the `continue` that skips an unseen parent passed.
"""

from __future__ import annotations

from job_cli.cli import _orphan_ids


def j(job_id: int, state: str, depends_on: list[int] | None = None) -> dict:
    return {"id": job_id, "state": state, "depends_on": depends_on}


def test_a_parent_outside_the_window_is_skipped_and_the_next_one_still_read() -> None:
    jobs = [
        j(1, "failed"),
        j(2, "completed"),
        # 99 is not in the window; 1 failed, so 3 is orphaned.
        j(3, "queued", [99, 1]),
        # 99 is not in the window; 2 completed, so 4 is not.
        j(4, "queued", [99, 2]),
        j(5, "queued", [2, 1]),
        j(6, "queued", None),
        j(7, "queued", [98]),
    ]
    assert _orphan_ids(jobs) == {3, 5}


def test_every_failing_terminal_state_orphans_and_success_or_live_does_not() -> None:
    parents = ["failed", "cancelled", "preempted", "orphaned", "scheduling_timeout"]
    jobs = [j(i, s) for i, s in enumerate(parents, 1)]
    jobs += [j(10 + i, "queued", [i]) for i in range(1, 6)]
    jobs += [j(20, "completed"), j(21, "running"), j(22, "queued", [20]), j(23, "queued", [21])]
    assert _orphan_ids(jobs) == {11, 12, 13, 14, 15}
