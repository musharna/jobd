"""`_env_int`: a positive integer from the environment, else None.

A whole-module mutation sweep of `job_worker` (#189) left 3 of its 13 mutants
alive. Two are the positive-only rule: no test set 0 or a negative number, so
`v > 0` could become `>= 0` or always true, and a 0 s idle timeout would kill
every job on its first poll. The third (an unset variable read as `"XXXX"`)
is equivalent: that text fails `int()` and gives the same None an empty value
gives.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw

NAME = "JOBD_TEST_ENV_INT"

CASES = [
    (None, None),
    ("", None),
    ("  ", None),
    ("ten", None),
    ("1.5", None),
    ("0", None),
    ("-3", None),
    ("1", 1),
    (" 600 ", 600),
]


def test_only_a_positive_integer_is_read(monkeypatch):
    got = []
    for raw, _ in CASES:
        if raw is None:
            monkeypatch.delenv(NAME, raising=False)
        else:
            monkeypatch.setenv(NAME, raw)
        got.append((raw, jw._env_int(NAME)))
    assert got == CASES
