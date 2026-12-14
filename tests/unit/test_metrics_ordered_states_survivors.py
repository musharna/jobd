"""`jobd.metrics._ordered_states`: the label order of the /metrics gauges (#189).

A whole-module mutation sweep left `x__ordered_states__mutmut_6` alive: the
filter that appends only the states the known list does not already hold was
turned round (`s in seen`), and no test fed a count for a state outside the
known list, so the forward-compat tail was never read. Here the result is
compared whole, with known and unknown states interleaved in the counts.
"""

from __future__ import annotations

from jobd.metrics import _ordered_states


def test_unknown_states_follow_the_known_ones_once_each_in_count_order():
    counts = {"zombie": 4, "online": 2, "draining": 1, "offline": 0}

    # Known states first, in their own order and each once, whether or not the
    # DB had them; then the unknown ones, in the order the counts hold them.
    assert _ordered_states(("online", "stale", "offline"), counts) == [
        "online",
        "stale",
        "offline",
        "zombie",
        "draining",
    ]


def test_counts_that_hold_only_known_states_add_nothing():
    known = ["queued", "running"]

    result = _ordered_states(known, {"running": 3, "queued": 1})

    assert result == ["queued", "running"]
    # A fresh list: the caller's known list is not the one handed back.
    assert result is not known
    assert known == ["queued", "running"]


def test_no_counts_gives_the_known_states_alone():
    assert _ordered_states(("online", "stale", "offline"), {}) == ["online", "stale", "offline"]
