"""`exit_for`: the exit status of every `job` command that reports an outcome.

The nightly mutation run (#189) left one of its 18 mutants alive. Each case is
one (state, exit code) and the exact status; the refusal of a live state is
compared whole beside every terminal state, which is accepted.
"""

from __future__ import annotations

import pytest

from job_cli.cli import exit_for
from jobd.models import TERMINAL_STATES, JobState


@pytest.mark.parametrize(
    ("state", "exit_code", "status"),
    [
        ("completed", None, 0),
        ("completed", 0, 0),
        # A completed row that carries a failing code is not a success.
        ("completed", 3, 3),
        ("completed", 256, 1),
        ("completed", -15, 143),
        ("failed", None, 1),
        ("failed", 0, 1),
        ("failed", 1, 1),
        ("failed", 2, 2),
        ("failed", 255, 255),
        # sys.exit keeps the low 8 bits: 256 and 512 would read as success.
        ("failed", 256, 1),
        ("failed", 512, 1),
        ("failed", 257, 257),
        # A signal death is the shell's 128+N.
        ("failed", -15, 143),
        ("failed", -9, 137),
        ("failed", -1, 129),
        ("cancelled", None, 1),
        ("cancelled", 0, 1),
        ("cancelled", -15, 143),
        ("preempted", None, 1),
        ("orphaned", None, 1),
        ("scheduling_timeout", None, 1),
        (JobState.COMPLETED, None, 0),
        (JobState.FAILED, 7, 7),
    ],
)
def test_exit_for(state, exit_code, status) -> None:
    assert exit_for(state, exit_code) == status


@pytest.mark.parametrize("state", ["queued", "assigned", "running", "blocked", "bogus", ""])
def test_exit_for_refuses_a_live_state(state) -> None:
    with pytest.raises(ValueError) as e:
        exit_for(state, 0)
    assert str(e.value) == f"exit_for: {state!r} is not a terminal state"
    # Every terminal state is accepted.
    assert {s: exit_for(s, None) for s in sorted(TERMINAL_STATES)} == {
        "cancelled": 1,
        "completed": 0,
        "failed": 1,
        "orphaned": 1,
        "preempted": 1,
        "scheduling_timeout": 1,
    }
