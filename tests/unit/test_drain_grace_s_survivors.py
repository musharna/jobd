"""`_drain_grace_s`: a drain's per-job grace, from `JOBD_WORKER_DRAIN_GRACE_S`.

A whole-module mutation sweep of `job_worker` (#189) left 4 of its 15 mutants
alive. Three are the positive-only rule: no test set 0, a negative value or a
fraction of a second, so `v > 0` could become `>= 0`, `> 1` or always true.
A value that is not a number is refused, naming the variable (it used to read
as 60; see `test_worker_fails_loud.py`).
"""

from __future__ import annotations

import pytest

import jobd.worker.job_worker as jw

# Each refused value sits in one table with the values that are honoured, so
# the one test shows both.
CASES = [
    (None, 60.0),
    ("", 60.0),
    ("  ", 60.0),
    ("0", 60.0),
    ("-5", 60.0),
    ("0.5", 0.5),
    (" 1 ", 1.0),
    ("90", 90.0),
]


def test_only_a_positive_number_of_seconds_replaces_the_default(monkeypatch):
    got = []
    for raw, _ in CASES:
        if raw is None:
            monkeypatch.delenv("JOBD_WORKER_DRAIN_GRACE_S", raising=False)
        else:
            monkeypatch.setenv("JOBD_WORKER_DRAIN_GRACE_S", raw)
        got.append((raw, jw._drain_grace_s()))
    assert got == CASES


def test_a_value_that_is_not_a_number_is_refused(monkeypatch):
    monkeypatch.setenv("JOBD_WORKER_DRAIN_GRACE_S", "soon")
    with pytest.raises(ValueError, match="^JOBD_WORKER_DRAIN_GRACE_S='soon' is not a number"):
        jw._drain_grace_s()
