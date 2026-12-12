"""`_job_one_liner`: one node of `job graph`'s ASCII DAG.

The nightly mutation run (#189) left 16 of its 30 mutants alive: its tests
read a node by substring, with a known state and a short command, so the glyph
of a state the table does not know, the separator joining the argv, the cut at
60 characters (where it starts, how much it keeps, the ellipsis) and the
`orphaned` label were each observed by nothing. Each case is the whole line.
"""

from __future__ import annotations

import pytest

from job_cli.cli import _job_one_liner


def job(state: str = "completed", cmd: list[str] | None = None) -> dict:
    return {"id": 42, "state": state, "project": "gamma", "cmd": cmd or ["python", "t.py"]}


@pytest.mark.parametrize(
    ("state", "glyph"),
    [
        ("completed", "✓"),
        ("running", "→"),
        ("assigned", "→"),
        ("queued", "⧖"),
        ("blocked", "⧖"),
        ("failed", "✗"),
        ("cancelled", "⊘"),
        ("preempted", "⊘"),
        ("orphaned", "⊘"),
        # A state this table does not know is marked, not dropped.
        ("scheduling_timeout", "?"),
        ("something_new", "?"),
    ],
)
def test_each_state_has_its_glyph(state: str, glyph: str) -> None:
    assert _job_one_liner(job(state), orphaned=False) == f"[42 {glyph} {state} gamma] python t.py"


def test_an_orphaned_job_is_labelled_orphaned_with_its_own_states_glyph() -> None:
    assert _job_one_liner(job("queued"), orphaned=True) == "[42 ⧖ orphaned gamma] python t.py"
    assert _job_one_liner(job("queued"), orphaned=False) == "[42 ⧖ queued gamma] python t.py"


@pytest.mark.parametrize(
    ("cmd", "shown"),
    [
        (["a"], "a"),
        (["a", "b", "c"], "a b c"),
        (["x" * 59], "x" * 59),
        # 60 characters fit; 61 are cut to 57 and an ellipsis (60 in all).
        (["x" * 60], "x" * 60),
        (["x" * 61], "x" * 57 + "..."),
        (["0123456789" * 7], "0123456789" * 5 + "0123456..."),
        (["a" * 30, "b" * 30], "a" * 30 + " " + "b" * 26 + "..."),
    ],
)
def test_the_command_is_cut_at_60_characters(cmd: list[str], shown: str) -> None:
    line = _job_one_liner(job(cmd=cmd), orphaned=False)
    assert line == f"[42 ✓ completed gamma] {shown}"
    assert len(shown) <= 60
