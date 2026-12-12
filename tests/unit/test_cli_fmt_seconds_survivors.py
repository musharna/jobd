"""`_fmt_seconds`: the seconds rows of `job submit --explain`.

The nightly mutation run (#189) left 2 of its 15 mutants alive. Each case is
the whole string, on both sides of each unit.
"""

from __future__ import annotations

import pytest

from job_cli.cli import _fmt_seconds


@pytest.mark.parametrize(
    ("seconds", "shown"),
    [
        (None, "null"),
        (0, "0 (0h0m0s)"),
        (59, "59 (0h0m59s)"),
        (60, "60 (0h1m0s)"),
        (3599, "3599 (0h59m59s)"),
        (3600, "3600 (1h0m0s)"),
        (3661, "3661 (1h1m1s)"),
        (90061, "90061 (25h1m1s)"),
    ],
)
def test_fmt_seconds(seconds, shown) -> None:
    assert _fmt_seconds(seconds) == shown
