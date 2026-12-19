"""Relative time windows ('24h', '7d', '2w') and ISO-8601 instants, shared by
the broker's `since=` filter, the event log, the MCP tools and the CLI so they
accept and refuse the same values and read each one as the same instant."""

from __future__ import annotations

import re
from datetime import MINYEAR, UTC, date, datetime, timedelta

_UNITS = {"h": "hours", "d": "days", "w": "weeks"}
_DIGITS = re.compile(r"\d+")  # any Unicode decimal digit: what int() reads as one
# The one spelling of a relative window: digits, then the unit, whitespace
# allowed between ('2 h', as the MCP tools have always read it). Anchored in
# the pattern, not only by the call: CodeQL's polynomial-ReDoS query does not
# read fullmatch as an anchor, and flagged this unanchored (#394).
_RELATIVE = re.compile(r"^(\d+)\s*([hdw])\Z")
# A UTC offset that ends the value, in the spellings fromisoformat reads (+05,
# +0500, +05:00, +05:00:00.5). It has no sign or Z after its first character,
# so its leftmost match starts at the value's last sign.
_TRAILING_OFFSET = re.compile(r"[+-][0-9]{2}(?::?[0-9]{2}(?::?[0-9]{2}(?:\.[0-9]{1,6})?)?)?\Z")


def split_relative(s: str) -> tuple[str, str] | None:
    """The (count, unit) of `s` when it is a relative window (`Nh`, `Nd`, `Nw`;
    whitespace around it or between count and unit ignored), else None.

    Every surface reads the form through this, then bounds it with
    relative_window, so `2 h` cannot be a window on one and an error on another.
    """
    m = _RELATIVE.match(s.strip())
    return (m.group(1), m.group(2)) if m else None


def parse_instant(s: str) -> datetime:
    """ISO-8601 `s` as an aware datetime; a value without an offset is UTC.

    A date with an offset and no time (`2026-04-26+05:00`) is midnight at that
    offset. fromisoformat alone takes any character after the date as the
    date/time separator, so it read that value as the naive time 05:00, which
    the UTC default then put ten hours after the instant it names.

    Raises ValueError when `s` is not an ISO-8601 date or date-time.
    """
    text = s
    m = _TRAILING_OFFSET.search(s)
    if m:
        # Inline, not a helper: benchmarks/perf counts Python calls per parse.
        try:
            date.fromisoformat(s[: m.start()])
        except ValueError:
            pass  # a time (or nothing) before the offset: fromisoformat's to read
        else:
            text = f"{s[: m.start()]}T00:00{m.group()}"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        # The message names what the caller passed, not the midnight rewrite
        # of a date with an offset out of range (+99:00).
        raise ValueError(f"Invalid isoformat string: {s!r}") from None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def relative_window(count: str, unit: str, now: datetime | None = None) -> timedelta:
    """`count` (digits) of `unit` (h, d or w) as a timedelta that `now` minus it can hold.

    Raises ValueError when the count is not digits or the unit not h, d or w, when
    the count is not positive, or when the window starts before the earliest
    datetime. The message completes "a window ...", for the caller to put its own
    argument name in front of.
    """
    # split_relative passes only (\d+)([hdw]), but the contract is this
    # function's: past this check int() fails only on length, and the unit
    # lookup cannot miss.
    if not (_DIGITS.fullmatch(count) and unit in _UNITS):
        raise ValueError("must be digits followed by h, d or w")
    too_large = ValueError(f"must not reach back before year {MINYEAR}")
    try:
        n = int(count)
    except ValueError:  # more digits than int() converts
        raise too_large from None
    if n <= 0:
        raise ValueError("must be positive")
    try:
        delta = timedelta(**{_UNITS[unit]: n})
        _ = (now or datetime.now(UTC)) - delta
    except OverflowError:
        raise too_large from None
    return delta
