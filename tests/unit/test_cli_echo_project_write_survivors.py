"""`_echo_project_write`: what `job projects set` / `nudge` print after the write.

The nightly mutation run (#189) left one of its 22 mutants alive: no test sent
an older broker's bare table that holds a project named `project` or
`projects`, where an `or` in place of the `and` that recognises the new reply
reads that bare table as the new shape and dies on the missing key.
"""

from __future__ import annotations

import pytest

from job_cli.cli import _echo_project_write
from tests.unit.cli_rig import captured


def echoed(typed: str, body: dict) -> tuple[str, str]:
    with captured() as written:
        _echo_project_write(typed, body)
        return written()


@pytest.mark.parametrize(
    ("typed", "body", "line"),
    [
        # A broker older than 0.5.41 answers with the bare table.
        ("project", {"project": 50, "alpha": 10}, "project -> 50"),
        ("projects", {"projects": {"priority": 60}, "alpha": 10}, "projects -> 60"),
        ("alpha", {"alpha": 10}, "alpha -> 10"),
        # The current reply names the key it wrote.
        ("alpha", {"project": "alpha", "projects": {"alpha": {"priority": 70}}}, "alpha -> 70"),
        (
            "Alpha_x",
            {"project": "alpha-x", "projects": {"alpha-x": 20}},
            "Alpha_x -> alpha-x -> 20  (folded onto registered spelling)",
        ),
        (
            "ghost",
            {"ghost-2": 5},
            "ghost -> written, but this broker does not report which project it resolved "
            "to; run `job projects list` to confirm",
        ),
    ],
)
def test_each_reply_shape_prints_its_line(typed: str, body: dict, line: str) -> None:
    assert echoed(typed, body) == (line + "\n", "")
