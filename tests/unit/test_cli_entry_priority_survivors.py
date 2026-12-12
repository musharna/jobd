"""`_entry_priority`: a project's priority from either shape `GET /projects` has sent.

The nightly mutation run (#189) left 4 of its 9 mutants alive: no test passed
an entry without a priority, or one whose priority is a string.
"""

from __future__ import annotations

import pytest

from job_cli.cli import _entry_priority


@pytest.mark.parametrize(
    ("entry", "priority"),
    [
        (40, 40),
        ("55", 55),
        ({"priority": 70, "defaults": {}}, 70),
        ({"priority": "12"}, 12),
        # An entry without a priority is 0, not an error.
        ({"defaults": {"host_pin": "a"}}, 0),
        ({}, 0),
    ],
)
def test_entry_priority(entry, priority) -> None:
    got = _entry_priority(entry)
    assert (got, type(got)) == (priority, int)
