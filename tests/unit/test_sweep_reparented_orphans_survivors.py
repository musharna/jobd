"""Exact behaviour of `jobd.subreaper.sweep_reparented_orphans`.

The nightly mutation run (#189) left 9 of its mutants alive. Its tests were a
synthetic `/proc` whose every skipped entry came AFTER the last orphan, so a
`continue` turned into `break` on any of them cut off nothing that counted, and
a real fork. Never observed: an entry `str.isdigit` accepts and `int` refuses
(`"²"`), a PID whose stat cannot be read, the `/proc` listing failing (its
warning and its `[]`), what the gates were asked (the path given to `isdir` and
`listdir`), and that a host with no `/proc` directory is not listed at all.

Here the four things the function asks of the system (`os.path.isdir`,
`os.listdir`, `os.getpid`, `_read_ppid`) are one recorder. The listing is
ordered so every entry the function must pass over comes BEFORE an orphan it
must keep, and the orphans are listed out of numeric order, so the sort is
seen. Each test compares the whole trace, the whole result and every log
record whole (logger, level, format string, arguments, formatted text), and
each test that makes the function return nothing also makes it find orphans
on the same rig. `test_subreaper.py` keeps the real-fork check.

Records are taken by a handler of this file's own on a logger that does not
propagate: pytest's capture handler would turn a broken log call into an error
raised inside the function, a kill for a reason no assertion states.
"""

from __future__ import annotations

import errno
import logging
from collections.abc import Iterator

import pytest

from jobd import subreaper

LOGGER = "jobd.subreaper"
LISTDIR_MSG = "sweep_reparented_orphans: /proc listdir failed: %s"

ME = 1000  # what the stand-in `os.getpid` answers


class _Proc:
    """A scripted /proc. `stat` maps pid -> ppid, or None for an unreadable stat."""

    def __init__(self, entries: list[str], stat: dict[int, int | None]) -> None:
        self.platform_dir = True
        self.entries = entries
        self.stat = stat
        self.listdir_error: OSError | None = None
        self.trace: list[tuple] = []

    def isdir(self, path):
        self.trace.append(("isdir", path))
        return self.platform_dir

    def listdir(self, path):
        self.trace.append(("listdir", path))
        if self.listdir_error is not None:
            raise self.listdir_error
        return list(self.entries)

    def getpid(self):
        self.trace.append(("getpid",))
        return ME

    def read_ppid(self, pid):
        self.trace.append(("read_ppid", pid))
        return self.stat[pid]


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)

    def whole(self) -> list[tuple]:
        return [(r.name, r.levelno, r.msg, r.args) for r in self.records]

    def text(self) -> list[str]:
        return [r.getMessage() for r in self.records]


@pytest.fixture
def logged(monkeypatch) -> Iterator[_Records]:
    # A LogRecord asks `os.getpid` for its `process` field; that call is the
    # logging module's, not the function's, so it is kept out of the trace.
    monkeypatch.setattr(logging, "logProcesses", False)
    handler = _Records()
    logger = logging.getLogger(LOGGER)
    level, before = logger.level, logger.propagate
    logger.setLevel(logging.DEBUG)
    logger.addHandler(handler)
    logger.propagate = False
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.propagate = before
        logger.setLevel(level)


# Every entry the function must pass over, each placed before an orphan:
#   "²"    isdigit() is True, int() raises ValueError
#   "self" not digits
#   "1000" this process
#   "1003" stat unreadable (exited between listdir and open)
#   "1001" a child of someone else
#   "1002" our child, but a known job PID
# and two orphans, listed larger first: 1005, then 1004.
ENTRIES = ["²", "self", "1000", "1003", "1001", "1002", "1005", "1004"]
STAT: dict[int, int | None] = {1003: None, 1001: 2, 1002: ME, 1005: ME, 1004: ME}
KNOWN = {1002}

# What a full pass asks: the gate, the listing, the PID, then each candidate's
# stat in listing order (never its own, never a non-number).
FULL_TRACE = [
    ("isdir", "/proc"),
    ("listdir", "/proc"),
    ("getpid",),
    ("read_ppid", 1003),
    ("read_ppid", 1001),
    ("read_ppid", 1002),
    ("read_ppid", 1005),
    ("read_ppid", 1004),
]


@pytest.fixture
def proc(monkeypatch) -> _Proc:
    p = _Proc(list(ENTRIES), dict(STAT))
    monkeypatch.setattr(subreaper, "_PLATFORM", "linux")
    monkeypatch.setattr(subreaper.os.path, "isdir", p.isdir)
    monkeypatch.setattr(subreaper.os, "listdir", p.listdir)
    monkeypatch.setattr(subreaper.os, "getpid", p.getpid)
    monkeypatch.setattr(subreaper, "_read_ppid", p.read_ppid)
    return p


def test_every_skipped_entry_precedes_an_orphan_and_the_orphans_come_back_sorted(proc, logged):
    assert subreaper.sweep_reparented_orphans(KNOWN) == [1004, 1005]
    assert proc.trace == FULL_TRACE
    assert logged.records == []


def test_with_nothing_known_every_child_of_ours_is_an_orphan(proc, logged):
    assert subreaper.sweep_reparented_orphans(set()) == [1002, 1004, 1005]
    assert proc.trace == FULL_TRACE
    assert logged.records == []


def test_with_every_child_known_there_is_nothing_to_return(proc, logged):
    # Control: the same /proc has orphans when they are not known.
    assert subreaper.sweep_reparented_orphans(KNOWN) == [1004, 1005]
    proc.trace.clear()

    assert subreaper.sweep_reparented_orphans({1002, 1004, 1005}) == []
    assert proc.trace == FULL_TRACE  # every candidate was still looked at
    assert logged.records == []


@pytest.mark.parametrize("platform", ["darwin", "win32", "linux2"])
def test_off_linux_nothing_is_looked_at(proc, logged, monkeypatch, platform):
    # Control: on linux, the same rig finds the orphans.
    assert subreaper.sweep_reparented_orphans(KNOWN) == [1004, 1005]
    proc.trace.clear()

    monkeypatch.setattr(subreaper, "_PLATFORM", platform)
    assert subreaper.sweep_reparented_orphans(KNOWN) == []
    assert proc.trace == []  # no isdir, no listdir, no stat
    assert logged.records == []


def test_a_linux_host_with_no_proc_directory_is_not_listed(proc, logged):
    assert subreaper.sweep_reparented_orphans(KNOWN) == [1004, 1005]  # control
    proc.trace.clear()

    proc.platform_dir = False
    assert subreaper.sweep_reparented_orphans(KNOWN) == []
    assert proc.trace == [("isdir", "/proc")]  # asked about /proc, then stopped
    assert logged.records == []

    proc.platform_dir = True  # and it was the directory alone
    proc.trace.clear()
    assert subreaper.sweep_reparented_orphans(KNOWN) == [1004, 1005]
    assert proc.trace == FULL_TRACE


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (
            PermissionError(errno.EACCES, "Permission denied"),
            "sweep_reparented_orphans: /proc listdir failed: [Errno 13] Permission denied",
        ),
        (
            OSError(errno.EIO, "Input/output error"),
            "sweep_reparented_orphans: /proc listdir failed: [Errno 5] Input/output error",
        ),
    ],
    ids=["EACCES", "EIO"],
)
def test_a_listing_that_fails_is_logged_and_returns_nothing(proc, logged, error, text):
    assert subreaper.sweep_reparented_orphans(KNOWN) == [1004, 1005]  # control
    assert logged.records == []
    proc.trace.clear()

    proc.listdir_error = error
    assert subreaper.sweep_reparented_orphans(KNOWN) == []
    assert proc.trace == [("isdir", "/proc"), ("listdir", "/proc")]  # no PID, no stat
    assert logged.whole() == [(LOGGER, logging.WARNING, LISTDIR_MSG, (error,))]
    assert logged.records[0].args[0] is error
    assert logged.text() == [text]

    proc.listdir_error = None  # the failure leaves nothing behind
    proc.trace.clear()
    assert subreaper.sweep_reparented_orphans(KNOWN) == [1004, 1005]
    assert proc.trace == FULL_TRACE
    assert len(logged.records) == 1


def test_an_empty_proc_returns_an_empty_list(proc, logged):
    assert subreaper.sweep_reparented_orphans(KNOWN) == [1004, 1005]  # control
    proc.trace.clear()

    proc.entries = []
    out = subreaper.sweep_reparented_orphans(KNOWN)
    assert out == []
    assert type(out) is list
    assert proc.trace == [("isdir", "/proc"), ("listdir", "/proc"), ("getpid",)]
    assert logged.records == []
