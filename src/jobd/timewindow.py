"""Relative time windows ('24h', '7d', '2w'), shared by the broker's `since=`
filter, the MCP tools and the CLI so the three accept and refuse the same values."""

from __future__ import annotations

import re
from datetime import MINYEAR, UTC, datetime, timedelta

_UNITS = {"h": "hours", "d": "days", "w": "weeks"}
_DIGITS = re.compile(r"\d+")  # any Unicode decimal digit: what int() reads as one


def relative_window(count: str, unit: str, now: datetime | None = None) -> timedelta:
    """`count` (digits) of `unit` (h, d or w) as a timedelta that `now` minus it can hold.

    Raises ValueError when the count is not digits or the unit not h, d or w, when
    the count is not positive, or when the window starts before the earliest
    datetime. The message completes "a window ...", for the caller to put its own
    argument name in front of.
    """
    # The callers' regexes pass only (\d+)([hdw]), but the contract is this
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
