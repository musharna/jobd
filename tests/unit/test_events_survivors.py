"""Exact-value tests for every function of `jobd.events` (#189).

A whole-module mutation sweep of `jobd.events` left survivors in each function
the existing tests in `tests/test_events.py` touch only on their happy path:
the rotation threshold was never set to 0 or 1, never hit to the byte; no row
carried a value JSON cannot encode; no `ts` was naive, offset or `Z`-suffixed;
no line held bytes that are not UTF-8, and no chunk boundary fell one byte from
the start of the file; and `read_events` never met a missing live file, a
blank line, an unparseable `ts` under a cutoff, or a cutoff crossed in the live
file while a backup sat beside it.
"""

from __future__ import annotations

import pytest

from jobd import events

# ---- max_bytes ----


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", 1),  # the smallest positive threshold is honoured
        (" 4096 ", 4096),  # surrounding whitespace is not an error
        ("0", events.DEFAULT_MAX_BYTES),  # zero is not positive: fail soft
        ("-1", events.DEFAULT_MAX_BYTES),
        ("1.5", events.DEFAULT_MAX_BYTES),  # unparseable as int
        ("", events.DEFAULT_MAX_BYTES),
        ("   ", events.DEFAULT_MAX_BYTES),
    ],
)
def test_max_bytes_reads_the_override_or_falls_back(monkeypatch, raw, expected):
    monkeypatch.setenv("JOBD_EVENTS_MAX_BYTES", raw)
    assert events.max_bytes() == expected


def test_max_bytes_unset_is_the_50_mb_default(monkeypatch):
    monkeypatch.delenv("JOBD_EVENTS_MAX_BYTES", raising=False)
    assert events.max_bytes() == events.DEFAULT_MAX_BYTES == 50 * 1024 * 1024
