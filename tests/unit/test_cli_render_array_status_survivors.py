"""`_render_array_status`: the table `job status A<id>` prints.

The nightly mutation run (#189) left 11 of its 37 mutants alive: its tests
sent members already in index order and read the table by substring, so the
tally line's indent and separator, the sort by `array_index` (an index 0
must not sort as if it were missing), and each member's exit code were each
observed by nothing. Every test compares the whole table.
"""

from __future__ import annotations

from job_cli.cli import _render_array_status


def m(index: int | None, job_id: int, state: str, exit_code: int | None) -> dict:
    return {"array_index": index, "id": job_id, "state": state, "exit_code": exit_code}


def test_members_are_sorted_by_index_and_tallied_by_state() -> None:
    jobs = [
        m(2, 103, "running", None),
        m(1, 102, "failed", 3),
        m(0, 101, "completed", 0),
        m(3, 104, "failed", 1),
    ]
    assert _render_array_status(jobs, 7) == (
        "array A7  4 members  3/4 terminal\n"
        "  completed=1  failed=2  running=1\n"
        "  #  0     101   completed  exit=0\n"
        "  #  1     102      failed  exit=3\n"
        "  #  2     103     running  exit=None\n"
        "  #  3     104      failed  exit=1"
    )


def test_index_zero_sorts_before_index_one_whatever_order_they_arrive_in() -> None:
    jobs = [m(1, 12, "queued", None), m(0, 11, "queued", None)]
    assert _render_array_status(jobs, 9) == (
        "array A9  2 members  0/2 terminal\n"
        "  queued=2\n"
        "  #  0      11      queued  exit=None\n"
        "  #  1      12      queued  exit=None"
    )
