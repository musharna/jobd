"""`sweep_and_kill_reparented_orphans` reaps what it kills, on the real kernel.

The worker sets PR_SET_CHILD_SUBREAPER, so an orphaned descendant is
reparented to it, and when that orphan dies it stays a zombie of the worker
until the worker waits for it. Nothing in jobd waited: the sweep sent SIGTERM,
slept, probed with `kill(pid, 0)` (which succeeds on a zombie, so every orphan
it had just killed looked alive and got a SIGKILL too) and returned. The zombie
kept its ppid, so the next job's sweep found it again, signalled it again,
reported it as reaped again and slept the escalation time again, holding the
worker's `_in_flight_lock` for those five seconds at every job's end.
`tests/process_state.py` records the same thing in the test suite.

These tests make real orphans (a shell that starts `sleep` in the background
and exits, with this process a subreaper), run the real function on them and
look at the real outcome: what `waitpid` handed back, and what `/proc` shows.

Nothing here waits a fixed time. The function's escalation sleep is replaced by
a wait for the state it stands in for (the orphan that SIGTERM kills has died),
and every other wait is for a state in `/proc`, with a deadline only as a
backstop against a hang.
"""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator

import pytest

from jobd import subreaper
from tests.process_state import set_child_subreaper_bit

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="subreaper and /proc are Linux-only"
)

# A backstop for a wait on a state, never the wait itself.
_DEADLINE_S = 30.0


def _stat(pid: int) -> tuple[str, int] | None:
    """(state, ppid) of `pid` from /proc, or None once it is gone."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            raw = fh.read()
    except (FileNotFoundError, ProcessLookupError):
        return None
    rest = raw[raw.rfind(")") + 1 :].split()
    return rest[0], int(rest[1])


def _wait_for_state(pid: int, state: str) -> None:
    end = time.monotonic() + _DEADLINE_S
    while (got := _stat(pid)) is None or got[0] != state:
        assert time.monotonic() < end, f"pid {pid} never reached state {state}: {got}"
        os.sched_yield()


def _orphan(*, ignore_term: bool) -> int:
    """A `sleep` whose parent has exited, so it is reparented to this process."""
    trap = 'trap "" TERM; ' if ignore_term else ""
    sh = subprocess.Popen(
        # The shell exits a moment after closing stdout, so the wait below
        # finds it still running and has to poll for it.
        ["sh", "-c", f"{trap}sleep 60 >/dev/null 2>&1 </dev/null & echo $!; exec >&-; sleep 0.2"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    out, _ = sh.communicate(timeout=_DEADLINE_S)
    assert sh.returncode == 0
    pid = int(out)
    got = _stat(pid)
    assert got is not None and got[1] == os.getpid(), f"orphan {pid} not reparented here: {got}"
    return pid


@pytest.fixture
def orphans() -> Iterator[list[int]]:
    """Orphans made by the test; whatever is left of them is killed and reaped."""
    set_child_subreaper_bit(1)  # conftest's autouse fixture puts the bit back
    made: list[int] = []
    yield made
    for pid in made:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, 0)


def test_a_killed_orphan_is_reaped_and_not_found_again(orphans, monkeypatch):
    # Children this process already had (from other tests) are left alone.
    known = set(subreaper.sweep_reparented_orphans(set()))
    dies = _orphan(ignore_term=False)
    stays = _orphan(ignore_term=True)
    orphans += [dies, stays]

    reaped: dict[int, int] = {}
    real_waitpid = os.waitpid

    def waitpid(pid, options):
        done, status = real_waitpid(pid, options)
        if done:
            reaped[done] = status
        return done, status

    slept: list[float] = []

    def sleep(seconds):
        # What the escalation sleep is for: the orphan SIGTERM kills has died.
        slept.append(seconds)
        _wait_for_state(dies, "Z")

    monkeypatch.setattr(os, "waitpid", waitpid)

    # `subreaper.time` is the time module itself, so a stub there replaces
    # `time.sleep` for every caller, `subprocess`'s wait for a child included.
    # Each stub is in place for its sweep only.
    with monkeypatch.context() as mp:
        mp.setattr(subreaper.time, "sleep", sleep)
        swept = subreaper.sweep_and_kill_reparented_orphans(known, escalate_after_s=0.25)
    assert swept == sorted([dies, stays])
    assert slept == [0.25]
    # SIGTERM killed one and it was reaped; the other ignored SIGTERM, so it
    # was sent SIGKILL and has not been waited for yet.
    assert list(reaped) == [dies]
    assert os.WIFSIGNALED(reaped[dies]) and os.WTERMSIG(reaped[dies]) == signal.SIGTERM
    assert _stat(dies) is None

    # The next sweep must not find the dead orphan again, and must reap the one
    # SIGKILL ended without signalling it or sleeping.
    _wait_for_state(stays, "Z")
    with monkeypatch.context() as mp:
        mp.setattr(subreaper.time, "sleep", sleep)
        assert subreaper.sweep_and_kill_reparented_orphans(known, escalate_after_s=0.25) == []
    assert slept == [0.25]
    assert list(reaped) == [dies, stays]
    assert os.WIFSIGNALED(reaped[stays]) and os.WTERMSIG(reaped[stays]) == signal.SIGKILL
    assert _stat(stays) is None

    # Positive control: a live orphan made now is still found and killed.
    again = _orphan(ignore_term=False)
    orphans.append(again)

    def sleep_again(seconds):
        slept.append(seconds)
        _wait_for_state(again, "Z")

    with monkeypatch.context() as mp:
        mp.setattr(subreaper.time, "sleep", sleep_again)
        assert subreaper.sweep_and_kill_reparented_orphans(known, escalate_after_s=0.25) == [again]
    assert os.WTERMSIG(reaped[again]) == signal.SIGTERM
    assert _stat(again) is None
