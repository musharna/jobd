"""jobd.timewindow's shared parsers: split_relative (the one spelling of `Nh|Nd|Nw`)
and parse_instant (ISO-8601, a date with an offset read at that offset).

The cross-surface regressions live in tests/test_audit_timelocale.py and
tests/test_audit_property.py; these pin the spellings each branch must tell
apart, each refusal beside a value that still parses.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from jobd.timewindow import parse_instant, split_relative

MIDNIGHT_PLUS_5 = datetime(2026, 4, 25, 19, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    "text",
    [
        "2026-04-26T00:00:00+05:00",  # the full form: the positive control
        "2026-04-26+05:00",
        "2026-04-26+0500",
        "2026-04-26+05",
        "20260426+05:00",
        "2026-04-26+05:00:00.000000",
    ],
)
def test_a_date_with_a_positive_offset_is_midnight_at_that_offset(text):
    got = parse_instant(text)
    assert got == MIDNIGHT_PLUS_5
    assert got.utcoffset() == timedelta(hours=5)


@pytest.mark.parametrize(
    ("text", "want"),
    [
        # A sign inside the date is not an offset: "-26" ends this value, but
        # "2026-04" before it is no date.
        ("2026-04-26", datetime(2026, 4, 26, tzinfo=UTC)),
        ("2026-04-26-05:00", datetime(2026, 4, 26, 5, 0, tzinfo=UTC)),
        ("2026-04-26T05:00+05:00", datetime(2026, 4, 26, 0, 0, tzinfo=UTC)),
        ("2026-04-26 05:00:00", datetime(2026, 4, 26, 5, 0, tzinfo=UTC)),
        ("2026-W17", datetime(2026, 4, 20, tzinfo=UTC)),
    ],
)
def test_other_iso_values_read_as_before_and_no_offset_is_utc(text, want):
    got = parse_instant(text)
    assert got == want
    assert got.utcoffset() is not None


def test_an_unusable_value_is_refused_naming_what_the_caller_passed():
    assert parse_instant("2026-04-26+14:00") == datetime(2026, 4, 25, 10, 0, tzinfo=UTC)
    with pytest.raises(ValueError, match=r"\AInvalid isoformat string: '2026-04-26\+99:00'\Z"):
        parse_instant("2026-04-26+99:00")
    with pytest.raises(ValueError, match=r"\AInvalid isoformat string: '26/04/2026'\Z"):
        parse_instant("26/04/2026")
    # A date with a bare Z stays fromisoformat's refusal; the callers that
    # read it as UTC rewrite Z to +00:00 first (broker since=, event ts).
    assert parse_instant("2026-04-26+00:00") == datetime(2026, 4, 26, tzinfo=UTC)
    with pytest.raises(ValueError, match=r"\AInvalid isoformat string: '2026-04-26Z'\Z"):
        parse_instant("2026-04-26Z")


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("24h", ("24", "h")),
        (" 7d\n", ("7", "d")),
        ("2 w", ("2", "w")),
        ("2\th", ("2", "h")),
        ("２４h", ("２４", "h")),  # Unicode digits: relative_window reads them
    ],
)
def test_split_relative_reads_a_window_with_or_without_whitespace(text, want):
    assert split_relative(text) == want


@pytest.mark.parametrize("text", ["2x", "h", "-2h", "2h2", "2hh", "2026-04-26", "", "2 h x"])
def test_split_relative_refuses_what_is_not_a_window(text):
    assert split_relative("2h") == ("2", "h")  # positive control
    assert split_relative(text) is None


def test_the_relative_pattern_is_anchored_in_itself():
    """#394's CodeQL run flagged `(\\d+)\\s*([hdw])` (py/polynomial-redos, high):
    the query does not read fullmatch as an anchor, so request text reaching
    it counted as an unanchored search. The anchors live in the pattern."""
    from jobd.timewindow import _RELATIVE

    assert split_relative(" 12 h ") == ("12", "h")  # positive control
    assert _RELATIVE.pattern.startswith("^") and _RELATIVE.pattern.endswith("\\Z")
    assert split_relative("0" * 10_000) is None
