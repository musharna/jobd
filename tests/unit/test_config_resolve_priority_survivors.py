"""`resolve_priority`: a project's base priority plus the CLI delta, clamped to [0, 100].

The nightly mutation run (#189) left this function's fallbacks unobserved:
every test's `_default` row sat at 40, the same number as the hard-coded
fallback for a table with no `_default`, so a lookup of the wrong key (or of
no key) still answered 40. Each case below uses a `_default` that is not 40,
and the no-`_default` case is run on its own. Each clamp is hit exactly and
passed by one.
"""

from __future__ import annotations

import pytest

from jobd.config import ProjectEntry, resolve_priority


def _table() -> dict[str, ProjectEntry]:
    return {"_default": ProjectEntry(priority=25), "alpha": ProjectEntry(priority=70)}


def test_a_registered_project_uses_its_own_priority_not_the_defaults():
    assert resolve_priority(_table(), "alpha", 0) == 70
    assert resolve_priority(_table(), "alpha", 3) == 73


def test_an_unknown_project_falls_to_the_default_row_whatever_its_number():
    assert resolve_priority(_table(), "nobody", 0) == 25
    assert resolve_priority(_table(), "nobody", 5) == 30


def test_with_no_default_row_an_unknown_project_gets_forty():
    assert resolve_priority({"alpha": ProjectEntry(priority=70)}, "nobody", 0) == 40
    assert resolve_priority({}, "nobody", -1) == 39
    # Positive control: the table still answers for a name it has.
    assert resolve_priority({"alpha": ProjectEntry(priority=70)}, "alpha", 0) == 70


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        (-70, 0),  # lands exactly on the floor
        (-71, 0),  # one below it is clamped, not negative
        (-69, 1),  # one above it is untouched
        (30, 100),  # lands exactly on the ceiling
        (31, 100),  # one above it is clamped
        (29, 99),  # one below it is untouched
    ],
)
def test_the_sum_is_clamped_to_zero_and_one_hundred_inclusive(delta, expected):
    assert resolve_priority(_table(), "alpha", delta) == expected
