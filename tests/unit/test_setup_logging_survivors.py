"""Exact behaviour of `jobd.worker.job_worker._setup_logging`.

A whole-module mutation sweep of `job_worker` (#189) left 17 of its 31 mutants
alive: `tests/unit/test_worker_logging.py` reads only the level it ends on, so
the formatter it installs (and whether it reads `JOURNAL_STREAM`), the stream
the handler writes to, the warning for a level that is not one (and that no
warning is written when the variable is unset), and `propagate = False` were
each observed by nothing.

Here each test installs the handler on a clean `jobd.worker` logger with
`sys.stderr` replaced by a buffer, logs through it, and compares the bytes the
buffer holds, so the stream, the formatter and its journal prefix are all read
off what a journal would receive. The logger is put back as it was afterwards.
"""

from __future__ import annotations

import io
import logging
import sys
from collections.abc import Iterator

import pytest

import jobd.worker.job_worker as jw


@pytest.fixture
def clean_logger(monkeypatch) -> Iterator[tuple]:
    log = logging.getLogger("jobd.worker")
    saved = (log.handlers[:], log.level, log.propagate)
    log.handlers = []
    log.setLevel(logging.NOTSET)
    log.propagate = True
    buf = io.StringIO()
    monkeypatch.delenv("JOURNAL_STREAM", raising=False)
    monkeypatch.delenv("JOBD_LOG_LEVEL", raising=False)
    try:
        yield log, buf, lambda: monkeypatch.setattr(sys, "stderr", buf)
    finally:
        log.handlers, log.level, log.propagate = saved


def test_an_interactive_run_writes_plain_worker_lines_to_stderr_at_info(clean_logger):
    # pytest's capture puts its own sys.stderr back between setup and call,
    # so the buffer goes in here, in the test's own phase.
    log, buf, swap_stderr = clean_logger
    swap_stderr()
    jw._setup_logging()

    assert len(log.handlers) == 1
    (handler,) = log.handlers
    assert type(handler) is logging.StreamHandler
    assert handler.stream is buf
    assert type(handler.formatter) is jw._JournalPriorityFormatter
    assert log.level == logging.INFO
    assert log.propagate is False
    # Unset JOBD_LOG_LEVEL is INFO itself, not an unknown level: no warning.
    assert buf.getvalue() == ""

    log.debug("not shown")
    log.info("starting job 7")
    assert buf.getvalue() == "[worker] starting job 7\n"


def test_under_systemd_each_line_carries_its_journal_priority(clean_logger, monkeypatch):
    # pytest's capture puts its own sys.stderr back between setup and call,
    # so the buffer goes in here, in the test's own phase.
    log, buf, swap_stderr = clean_logger
    swap_stderr()
    monkeypatch.setenv("JOURNAL_STREAM", "8:12345")
    jw._setup_logging()

    log.info("starting job 7")
    log.error("heartbeat error")
    assert buf.getvalue() == "<6>[worker] starting job 7\n<3>[worker] heartbeat error\n"


def test_an_unknown_level_falls_back_to_info_with_one_warning_naming_it(clean_logger, monkeypatch):
    # pytest's capture puts its own sys.stderr back between setup and call,
    # so the buffer goes in here, in the test's own phase.
    log, buf, swap_stderr = clean_logger
    swap_stderr()
    monkeypatch.setenv("JOBD_LOG_LEVEL", "deubg")
    jw._setup_logging()

    assert log.level == logging.INFO
    assert log.propagate is False
    assert buf.getvalue() == ("[worker] JOBD_LOG_LEVEL='DEUBG' is not a log level; using INFO\n")


def test_a_known_level_in_any_case_is_honoured_without_a_warning(clean_logger, monkeypatch):
    # pytest's capture puts its own sys.stderr back between setup and call,
    # so the buffer goes in here, in the test's own phase.
    log, buf, swap_stderr = clean_logger
    swap_stderr()
    monkeypatch.setenv("JOBD_LOG_LEVEL", "debug")
    jw._setup_logging()

    assert log.level == logging.DEBUG
    assert log.propagate is False
    log.debug("polling")
    assert buf.getvalue() == "[worker] polling\n"


def test_a_second_call_adds_nothing(clean_logger, monkeypatch):
    # pytest's capture puts its own sys.stderr back between setup and call,
    # so the buffer goes in here, in the test's own phase.
    log, buf, swap_stderr = clean_logger
    swap_stderr()
    jw._setup_logging()
    first = log.handlers[:]
    monkeypatch.setenv("JOBD_LOG_LEVEL", "deubg")
    jw._setup_logging()

    assert log.handlers == first
    assert log.level == logging.INFO
    assert buf.getvalue() == ""
