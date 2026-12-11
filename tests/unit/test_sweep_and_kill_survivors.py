"""Exact behaviour of `jobd.subreaper.sweep_and_kill_reparented_orphans`.

The nightly mutation run (#189) left all of its mutants alive (52 there, 53 in
a local run): no test called it. The worker's tests replace it with a stub, and
the function it calls, `sweep_reparented_orphans`, is the only one the subreaper
tests drove. So nothing observed which signal went to which PID, in what order,
how long it slept, what it returned, or either warning it logs.

`test_sweep_and_kill_reaps.py` drives it on the real kernel (real orphans,
real signals, real `waitpid`); that is where the bug it had was found. A real
kernel cannot make `kill` fail with EPERM or ESRCH on cue, nor make a PID stop
being our child between two calls, so this file replaces the four things the
function asks of the system (`sweep_reparented_orphans`, `os.waitpid`,
`os.kill`, `time.sleep`) with one recorder. Every test compares the whole trace
of calls in order, the return value, and every log record whole (logger, level,
format string, arguments, formatted text), and every test that makes a call
fail has another call in the same sweep succeed, after the failing one.

Records are taken by a handler of this file's own on a logger that does not
propagate: pytest's capture handler would turn a broken log call into an error
raised inside the function, a kill for a reason no assertion states.
"""

from __future__ import annotations

import errno
import logging
import os
import signal
from collections.abc import Iterator

import pytest

from jobd import subreaper

LOGGER = "jobd.subreaper"
TERM_MSG = "sweep_and_kill_reparented_orphans: kill(%d, %d) failed: %s"
KILL_MSG = "sweep_and_kill_reparented_orphans: SIGKILL pid=%d failed: %s"

LIVE = "live"  # waitpid(WNOHANG) answers (0, 0): a child still running
GONE = "gone"  # waitpid raises ChildProcessError: not our child any more
DEAD = "dead"  # waitpid answers (pid, status): it had exited, now reaped


def _err(code: int) -> OSError:
    return OSError(code, os.strerror(code))


class _Host:
    """Scripted answers for the system calls the sweep makes; one ordered trace."""

    def __init__(self, orphans: list[int]) -> None:
        self.orphans = orphans
        self.trace: list[tuple] = []
        # pid -> answers for successive waitpid calls on it
        self.waits: dict[int, list[str]] = {}
        # (pid, sig) -> the error that kill raises
        self.kill_errors: dict[tuple[int, int], OSError] = {}

    def sweep(self, known):
        self.trace.append(("sweep", known))
        return list(self.orphans)

    def waitpid(self, pid, options):
        self.trace.append(("waitpid", pid, options))
        answer = self.waits[pid].pop(0)
        if answer == GONE:
            raise ChildProcessError(errno.ECHILD, os.strerror(errno.ECHILD))
        if answer == DEAD:
            return pid, signal.SIGTERM  # a status: killed by SIGTERM
        assert answer == LIVE
        return 0, 0

    def kill(self, pid, sig):
        self.trace.append(("kill", pid, sig))
        err = self.kill_errors.get((pid, sig))
        if err is not None:
            raise err

    def sleep(self, seconds):
        self.trace.append(("sleep", seconds, type(seconds)))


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
def logged() -> Iterator[_Records]:
    handler = _Records()
    logger = logging.getLogger(LOGGER)
    before = logger.propagate
    logger.addHandler(handler)
    logger.propagate = False
    try:
        yield handler
    finally:
        logger.removeHandler(handler)
        logger.propagate = before


@pytest.fixture
def host(monkeypatch) -> Iterator[_Host]:
    h = _Host([])
    monkeypatch.setattr(subreaper, "sweep_reparented_orphans", h.sweep)
    monkeypatch.setattr(subreaper.os, "waitpid", h.waitpid)
    monkeypatch.setattr(subreaper.os, "kill", h.kill)
    monkeypatch.setattr(subreaper.time, "sleep", h.sleep)
    yield h


W = os.WNOHANG
TERM = signal.SIGTERM
KILL = signal.SIGKILL


def test_the_whole_sweep_with_defaults(host, logged):
    """TERM to each live orphan in order, one 5 s wait, then each is checked
    once: reaped if it died, SIGKILL if it lives, left alone if it is no longer
    our child (its PID may be someone else's by now)."""
    host.orphans = [101, 102, 103]
    host.waits = {101: [LIVE, DEAD], 102: [LIVE, LIVE], 103: [LIVE, GONE]}
    known = {7, 8}

    assert subreaper.sweep_and_kill_reparented_orphans(known) == [101, 102, 103]
    assert host.trace == [
        ("sweep", known),
        ("waitpid", 101, W),
        ("kill", 101, TERM),
        ("waitpid", 102, W),
        ("kill", 102, TERM),
        ("waitpid", 103, W),
        ("kill", 103, TERM),
        ("sleep", 5.0, float),
        ("waitpid", 101, W),
        ("waitpid", 102, W),
        ("kill", 102, KILL),
        ("waitpid", 103, W),
    ]
    assert host.trace[0][1] is known
    assert logged.records == []


def test_nothing_to_sweep_asks_nothing_else(host, logged):
    assert subreaper.sweep_and_kill_reparented_orphans({1}) == []
    assert host.trace == [("sweep", {1})]
    assert logged.records == []


def test_an_orphan_already_exited_or_gone_is_passed_over_and_the_rest_are_signalled(host, logged):
    """A zombie is reaped, not signalled; one that is no longer our child is
    not signalled either; the orphans after them are signalled as usual."""
    host.orphans = [201, 202, 203, 204]
    host.waits = {201: [LIVE, DEAD], 202: [DEAD], 203: [GONE], 204: [LIVE, DEAD]}

    assert subreaper.sweep_and_kill_reparented_orphans(
        set(), signal_first=signal.SIGINT, escalate_after_s=2
    ) == [
        201,
        204,
    ]
    assert host.trace == [
        ("sweep", set()),
        ("waitpid", 201, W),
        ("kill", 201, signal.SIGINT),
        ("waitpid", 202, W),
        ("waitpid", 203, W),
        ("waitpid", 204, W),
        ("kill", 204, signal.SIGINT),
        ("sleep", 2.0, float),
        ("waitpid", 201, W),
        ("waitpid", 204, W),
    ]
    assert logged.records == []


def test_only_dead_or_gone_orphans_means_no_signal_and_no_wait(host, logged):
    host.orphans = [211, 212]
    host.waits = {211: [DEAD], 212: [GONE]}
    assert subreaper.sweep_and_kill_reparented_orphans(set()) == []
    assert host.trace == [("sweep", set()), ("waitpid", 211, W), ("waitpid", 212, W)]
    assert logged.records == []


def test_a_first_signal_that_fails(host, logged):
    """ESRCH (it exited in between) is passed over in silence; any other error
    is logged whole and the PID is not counted; the orphans after both are
    still signalled and counted."""
    host.orphans = [301, 302, 303]
    host.waits = {301: [LIVE], 302: [LIVE], 303: [LIVE, DEAD]}
    esrch, eperm = _err(errno.ESRCH), _err(errno.EPERM)
    host.kill_errors = {(301, signal.SIGINT): esrch, (302, signal.SIGINT): eperm}

    assert subreaper.sweep_and_kill_reparented_orphans(
        set(), signal_first=signal.SIGINT, escalate_after_s=0.5
    ) == [303]
    assert host.trace == [
        ("sweep", set()),
        ("waitpid", 301, W),
        ("kill", 301, signal.SIGINT),
        ("waitpid", 302, W),
        ("kill", 302, signal.SIGINT),
        ("waitpid", 303, W),
        ("kill", 303, signal.SIGINT),
        ("sleep", 0.5, float),
        ("waitpid", 303, W),
    ]
    assert logged.whole() == [(LOGGER, logging.WARNING, TERM_MSG, (302, signal.SIGINT, eperm))]
    assert logged.records[0].args[2] is eperm
    assert logged.text() == [
        "sweep_and_kill_reparented_orphans: kill(302, 2) failed: [Errno 1] Operation not permitted"
    ]


def test_a_sigkill_that_fails(host, logged):
    """At the escalation, ESRCH is passed over in silence and any other error
    is logged whole; the orphans after both still get SIGKILL, and all three
    are counted, because all three were sent the first signal."""
    host.orphans = [401, 402, 403]
    host.waits = {401: [LIVE, LIVE], 402: [LIVE, LIVE], 403: [LIVE, LIVE]}
    esrch, eperm = _err(errno.ESRCH), _err(errno.EPERM)
    host.kill_errors = {(401, KILL): esrch, (402, KILL): eperm}

    assert subreaper.sweep_and_kill_reparented_orphans(set(), escalate_after_s=1) == [401, 402, 403]
    assert host.trace == [
        ("sweep", set()),
        ("waitpid", 401, W),
        ("kill", 401, TERM),
        ("waitpid", 402, W),
        ("kill", 402, TERM),
        ("waitpid", 403, W),
        ("kill", 403, TERM),
        ("sleep", 1.0, float),
        ("waitpid", 401, W),
        ("kill", 401, KILL),
        ("waitpid", 402, W),
        ("kill", 402, KILL),
        ("waitpid", 403, W),
        ("kill", 403, KILL),
    ]
    assert logged.whole() == [(LOGGER, logging.WARNING, KILL_MSG, (402, eperm))]
    assert logged.records[0].args[1] is eperm
    assert logged.text() == [
        "sweep_and_kill_reparented_orphans: SIGKILL pid=402 failed: [Errno 1] Operation not permitted"
    ]


@pytest.mark.parametrize(("given", "slept"), [(0, 0.0), (-3, 0.0), (2, 2.0), (0.25, 0.25)])
def test_the_escalation_wait_is_the_given_seconds_as_a_float_never_negative(host, given, slept):
    host.orphans = [501]
    host.waits = {501: [LIVE, DEAD]}
    assert subreaper.sweep_and_kill_reparented_orphans(set(), escalate_after_s=given) == [501]
    assert host.trace == [
        ("sweep", set()),
        ("waitpid", 501, W),
        ("kill", 501, TERM),
        ("sleep", slept, float),
        ("waitpid", 501, W),
    ]
