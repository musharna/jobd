"""`_JournalPriorityFormatter.format`: a level it has no priority for is 6.

A whole-module mutation sweep of `job_worker` (#189) left 3 of its 12 mutants
alive: every test logged at one of the five standard levels, so the fallback
priority for any other level (`<6>`, info) could become `<None>` or `<7>`.
"""

from __future__ import annotations

import logging

from jobd.worker.job_worker import _JournalPriorityFormatter


def _record(level: int, msg: str) -> logging.LogRecord:
    return logging.LogRecord("jobd.worker", level, __file__, 1, msg, None, None)


def test_a_level_between_the_standard_ones_is_journal_priority_6():
    f = _JournalPriorityFormatter(journal=True)
    assert (
        f.format(_record(25, "between info and warning")) == "<6>[worker] between info and warning"
    )
    assert f.format(_record(5, "below debug")) == "<6>[worker] below debug"
    assert f.format(_record(logging.DEBUG, "debug")) == "<7>[worker] debug"
