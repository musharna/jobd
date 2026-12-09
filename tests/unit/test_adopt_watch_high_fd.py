"""`adopt.watch` on a pidfd numbered FD_SETSIZE (1024) or higher.

A pidfd takes the lowest free fd number like any other fd, and `select.select`
refuses every fd at or above FD_SETSIZE ("filedescriptor out of range in
select()"). So a worker holding 1024 or more files open (which a host's
open-files limit may allow) crashed the watcher of every job it adopted on its
first wait, and `_watch_adopted_job` posted the job failed / worker_exec_error
while its process ran on, unwatched. First seen as the real cancel test in
test_watch_adopted_job_survivors.py failing late in the full suite, when the
test process held that many fds.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator

import pytest

from jobd.worker import adopt
from tests.test_adopt import _spawn_sleep, _ticks

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not hasattr(os, "pidfd_open"),
    reason="pidfd is Linux-only",
)

FD_SETSIZE = 1024  # the bound select.select checks every fd against


@contextlib.contextmanager
def _every_fd_below_fd_setsize_taken() -> Iterator[None]:
    """Hold fds open until the next one this process opens is numbered
    FD_SETSIZE or higher, as in a worker holding that many files; then let go."""
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    room = FD_SETSIZE + 64  # the pidfd and the watch's own /proc reads land above
    if hard != resource.RLIM_INFINITY and hard < room:
        pytest.skip(f"the hard open-files limit ({hard}) keeps every fd below {FD_SETSIZE}")
    if soft != resource.RLIM_INFINITY and soft < room:
        resource.setrlimit(resource.RLIMIT_NOFILE, (room, hard))
    held: list[int] = []
    try:
        held.append(os.open(os.devnull, os.O_RDONLY))
        while held[-1] < FD_SETSIZE - 1:  # a dup takes the lowest free number
            held.append(os.dup(held[0]))
        yield
    finally:
        for fd in held:
            os.close(fd)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


@pytest.fixture
def pidfds(monkeypatch: pytest.MonkeyPatch) -> list[int | None]:
    """The real `_open_pidfd`, with every fd it hands the watch recorded."""
    opened: list[int | None] = []
    real = adopt._open_pidfd

    def recording(pid: int) -> int | None:
        opened.append(real(pid))
        return opened[-1]

    monkeypatch.setattr(adopt, "_open_pidfd", recording)
    return opened


def _watch_to_a_cancel(proc: subprocess.Popen) -> tuple[adopt.AdoptOutcome | None, list]:
    """Watch `proc` as the worker does, the broker asking for a cancel on the
    first poll; return the outcome and what `proc.poll()` read at each poll."""
    polled: list[int | None] = []

    def poll_signal() -> str:
        polled.append(proc.poll())
        return "cancel"

    outcome = adopt.watch(
        proc.pid,
        _ticks(proc.pid),
        poll_signal=poll_signal,
        stop=threading.Event(),
        grace_s=30.0,
        interval_s=0.05,
    )
    return outcome, polled


def test_a_pidfd_numbered_past_fd_setsize_is_watched_to_its_cancel(pidfds):
    cancelled = adopt.AdoptOutcome("cancelled", None)
    procs: list[subprocess.Popen] = []
    try:
        # positive control: the same watch with no fds held by this test
        procs.append(_spawn_sleep())
        assert _watch_to_a_cancel(procs[0]) == (cancelled, [None])
        assert procs[0].wait(timeout=10) == -signal.SIGTERM

        # one wait timed out on the live process, the poll asked, SIGTERM went
        # through the pidfd and the next wait saw the exit
        procs.append(_spawn_sleep())
        with _every_fd_below_fd_setsize_taken():
            assert _watch_to_a_cancel(procs[1]) == (cancelled, [None])
        assert procs[1].wait(timeout=10) == -signal.SIGTERM
        assert len(pidfds) == 2 and pidfds[1] is not None and pidfds[1] >= FD_SETSIZE, pidfds
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=10)
