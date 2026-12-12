"""`_project_substitution_note`: the line `job submit` prints when the project it
scheduled under is not the one typed.

The nightly mutation run (#189) left one of its 8 mutants alive. Each case
below compares the whole line, or None, on both sides of each branch.
"""

from __future__ import annotations

import pytest

from job_cli.cli import _project_substitution_note


@pytest.mark.parametrize(
    ("label", "project", "note"),
    [
        (None, "gamma", None),
        ("", "gamma", None),
        ("gamma", None, None),
        ("gamma", "", None),
        (None, None, None),
        ("gamma", "gamma", None),
        (
            "GAMMA",
            "gamma",
            "project: GAMMA -> gamma  (same name once case and -/_ are folded)",
        ),
        (
            "leaf_assay",
            "leaf-assay",
            "project: leaf_assay -> leaf-assay  (same name once case and -/_ are folded)",
        ),
        ("scratch", "gamma", "project: scratch -> gamma  (identity from cwd)"),
        # A suffix is not a fold.
        ("gamma2", "gamma", "project: gamma2 -> gamma  (identity from cwd)"),
    ],
)
def test_project_substitution_note(label, project, note) -> None:
    assert _project_substitution_note(label, project) == note
