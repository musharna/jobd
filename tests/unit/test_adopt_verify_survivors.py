"""Exact behaviour of `jobd.worker.adopt._verify`.

The nightly mutation run (#189) listed 14 surviving mutants of it (28 in all):
its tests checked each refusal's `reason` only, so the messages a user reads
went unobserved, and no test handed it a zombie, so the `"Z"` comparison and
the `or` in front of it did too.

It refuses three ways (gone, start-time mismatch, another user's process) and
otherwise returns None. The unit tests give the module a `procident` and an
`os` of its own (`adopt.procident` / `adopt.os` only), so each answer is set
on demand, every call is recorded, and each refusal's reason and full message
are compared, each beside the input one step away that is accepted.

The last test drives the real `/proc`: a running child, the same child as an
unreaped zombie (state `Z`), and the same PID once reaped.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from jobd import procident
from jobd.worker import adopt

PID = 4242
TICKS = 100
UID = 1000


class _World:
    """`procident` and `os` as `_verify` reads them, recording every call."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple] = []
        self.stat: procident.ProcStat | None = procident.ProcStat(start_ticks=TICKS, state="S")
        self.owner = UID
        self.uid = UID
        monkeypatch.setattr(
            adopt,
            "procident",
            SimpleNamespace(read_stat=self._read_stat, read_owner_uid=self._read_owner_uid),
        )
        monkeypatch.setattr(adopt, "os", SimpleNamespace(getuid=self._getuid))

    def _read_stat(self, *args, **kwargs):
        self.calls.append(("read_stat", args, kwargs))
        return self.stat

    def _read_owner_uid(self, *args, **kwargs):
        self.calls.append(("read_owner_uid", args, kwargs))
        return self.owner

    def _getuid(self, *args, **kwargs):
        self.calls.append(("getuid", args, kwargs))
        return self.uid

    def take(self) -> list[tuple]:
        out, self.calls = self.calls, []
        return out


ACCEPTED = [
    ("read_stat", (PID,), {}),
    ("read_owner_uid", (PID,), {}),
    ("getuid", (), {}),
]


@pytest.fixture
def world(monkeypatch) -> _World:
    return _World(monkeypatch)


def _refusal(pid: int = PID, ticks: int = TICKS) -> adopt.AdoptRefused:
    with pytest.raises(adopt.AdoptRefused) as ei:
        adopt._verify(pid, ticks)
    return ei.value


def test_the_process_named_is_accepted_after_reading_its_stat_and_owner(world):
    assert adopt._verify(PID, TICKS) is None
    assert world.take() == ACCEPTED


def test_no_process_at_all_is_gone_and_a_live_one_is_accepted(world):
    world.stat = None
    e = _refusal()
    assert (e.reason, str(e)) == (
        "adopt_pid_gone",
        "adopt_pid_gone: no live process with pid 4242 on this host",
    )
    assert world.take() == [("read_stat", (PID,), {})]

    world.stat = procident.ProcStat(start_ticks=TICKS, state="S")
    assert adopt._verify(PID, TICKS) is None
    assert world.take() == ACCEPTED


@pytest.mark.parametrize("live_state", ["S", "R", "D", "T", "I"])
def test_a_zombie_is_gone_and_every_other_state_is_accepted(world, live_state):
    world.stat = procident.ProcStat(start_ticks=TICKS, state="Z")
    e = _refusal()
    assert (e.reason, str(e)) == (
        "adopt_pid_gone",
        "adopt_pid_gone: no live process with pid 4242 on this host",
    )
    assert world.take() == [("read_stat", (PID,), {})]

    # /proc's states are single upper-case letters; only "Z" is an exited one
    world.stat = procident.ProcStat(start_ticks=TICKS, state=live_state)
    assert adopt._verify(PID, TICKS) is None
    assert world.take() == ACCEPTED


def test_another_start_time_is_a_mismatch_and_the_right_one_is_accepted(world):
    world.stat = procident.ProcStat(start_ticks=99, state="S")
    e = _refusal()
    assert (e.reason, str(e)) == (
        "adopt_pid_mismatch",
        "adopt_pid_mismatch: pid 4242 started at tick 99, not 100: "
        "a different process (PID reuse, or a PID from another host)",
    )
    # refused before the owner is read
    assert world.take() == [("read_stat", (PID,), {})]

    world.stat = procident.ProcStat(start_ticks=TICKS, state="S")
    assert adopt._verify(PID, TICKS) is None
    assert world.take() == ACCEPTED


def test_another_users_process_is_refused_and_our_own_is_accepted(world):
    world.owner = 0
    e = _refusal()
    assert (e.reason, str(e)) == (
        "adopt_uid_mismatch",
        "adopt_uid_mismatch: pid 4242 belongs to uid 0; this worker runs as uid 1000 "
        "and could not signal it",
    )
    assert world.take() == ACCEPTED + [("getuid", (), {})]

    world.owner = UID
    assert adopt._verify(PID, TICKS) is None
    assert world.take() == ACCEPTED


def _state(pid: int) -> str | None:
    st = procident.read_stat(pid)
    return None if st is None else st.state


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="adoption is Linux-only (/proc)")
def test_the_real_proc_a_running_child_its_zombie_and_its_reaped_pid():
    proc = subprocess.Popen(["sleep", "30"])
    try:
        st = procident.read_stat(proc.pid)
        assert st is not None
        ticks = st.start_ticks
        assert adopt._verify(proc.pid, ticks) is None

        mismatch = _refusal(proc.pid, ticks + 1)
        assert mismatch.reason == "adopt_pid_mismatch"

        proc.kill()
        # not waited on, so the kernel keeps it as a zombie until it is reaped
        deadline = time.monotonic() + 30
        while _state(proc.pid) != "Z":
            assert time.monotonic() < deadline, f"never a zombie: {_state(proc.pid)!r}"
            os.sched_yield()
        zombie = _refusal(proc.pid, ticks)
        assert (zombie.reason, str(zombie)) == (
            "adopt_pid_gone",
            f"adopt_pid_gone: no live process with pid {proc.pid} on this host",
        )
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)

    reaped = _refusal(proc.pid, ticks)
    assert reaped.reason == "adopt_pid_gone"
