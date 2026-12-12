"""`_fmt_duration_short`: the ETA figures `job submit`, `job list` and `job status` print.

The nightly mutation run (#189) left 22 of its mutants alive: its callers'
tests read a banner with one figure in it, never a value at a unit boundary,
a negative or fractional input, or a day. Each case below is the exact string
for one input, and the inputs sit on both sides of every boundary.
"""

from __future__ import annotations

import pytest

from job_cli.cli import _fmt_duration_short


@pytest.mark.parametrize(
    ("seconds", "shown"),
    [
        (0, "0s"),
        (1, "1s"),
        (59, "59s"),
        (60, "1m"),
        (61, "1m"),
        (119, "1m"),
        (120, "2m"),
        (3599, "59m"),
        (3600, "1h00m"),
        (3659, "1h00m"),
        (3660, "1h01m"),
        (7265, "2h01m"),
        (36000, "10h00m"),
        (86399, "23h59m"),
        (86400, "1d0h"),
        (86400 + 3599, "1d0h"),
        (86400 + 3600, "1d1h"),
        (2 * 86400 + 3 * 3600 + 59 * 60, "2d3h"),
        (100 * 86400, "100d0h"),
        # Rounded to the nearest second, not truncated.
        (59.4, "59s"),
        (59.6, "1m"),
        (0.6, "1s"),
        (0.4, "0s"),
        # A negative ETA (a job past its estimate) is shown as zero, never "-5s".
        (-5, "0s"),
        (-0.4, "0s"),
        (-3600, "0s"),
    ],
)
def test_each_input_renders_exactly(seconds: float, shown: str) -> None:
    assert _fmt_duration_short(seconds) == shown


def test_none_is_none_and_zero_is_not() -> None:
    assert _fmt_duration_short(None) is None
    assert _fmt_duration_short(0) == "0s"
    assert _fmt_duration_short(0.0) == "0s"
