"""`command_has_concurrent_ok` reads the marker across argv elements.

A whole-module mutation sweep of `job_worker` (#189) left joining the argv
with something other than one space alive: every test put the marker inside
one element (`bash -c "... # CONCURRENT_OK"`), never the direct argv form its
docstring names, where `#` and `CONCURRENT_OK` are separate elements.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw


def test_the_marker_split_across_argv_elements_is_found():
    assert jw.command_has_concurrent_ok(["python", "train.py", "#", "CONCURRENT_OK"]) is True
    assert jw.command_has_concurrent_ok(["python", "train.py", "#CONCURRENT_OK"]) is True


def test_a_command_without_it_is_not_bypassed():
    assert jw.command_has_concurrent_ok(["python", "train.py", "#", "CONCURRENT"]) is False
    assert jw.command_has_concurrent_ok(["python", "train.py"]) is False
