"""`_render_ascii`: `job graph`'s default output, a DAG drawn as an indented tree.

The nightly mutation run (#189) left 18 of its 52 mutants alive: its tests read
a tree by substring, so the empty window's line, the indent per level, the
`orphaned` label, the fan-in stub a second parent draws, and the flat list of
jobs no root reaches (a cycle) were each observed by nothing. Every test here
compares the whole output.
"""

from __future__ import annotations

from job_cli.cli import _orphan_ids, _render_ascii


def j(job_id: int, state: str, depends_on: list[int] | None = None) -> dict:
    return {
        "id": job_id,
        "state": state,
        "project": "gamma",
        "cmd": [f"step{job_id}"],
        "depends_on": depends_on,
    }


def test_an_empty_window_says_so() -> None:
    assert _render_ascii([], set()) == "(no jobs in window)\n"


def test_a_dag_with_depth_fan_in_an_orphan_and_a_cycle() -> None:
    jobs = [
        j(11, "queued", [10]),
        j(4, "queued", [1, 2]),
        j(5, "queued", [3]),
        j(2, "failed"),
        j(3, "queued", [1]),
        j(10, "failed", [11]),
        j(1, "completed"),
    ]
    orphans = _orphan_ids(jobs)
    assert orphans == {4, 11}

    assert _render_ascii(jobs, orphans) == (
        "[1 ✓ completed gamma] step1\n"
        "  [3 ⧖ queued gamma] step3\n"
        "    [5 ⧖ queued gamma] step5\n"
        "  [4 ⧖ orphaned gamma] step4\n"
        "[2 ✗ failed gamma] step2\n"
        "  …4 (fan-in)\n"
        # Neither member of the cycle is a root: both are listed flat, in the
        # order the broker sent them, and the orphan among them is labelled.
        "[11 ⧖ orphaned gamma] step11\n"
        "[10 ✗ failed gamma] step10\n"
    )


def test_a_lone_root_is_one_line_with_its_newline() -> None:
    assert _render_ascii([j(7, "running")], set()) == "[7 → running gamma] step7\n"
    assert _render_ascii([j(7, "running")], {7}) == "[7 → orphaned gamma] step7\n"
