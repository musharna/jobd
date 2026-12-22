"""A process whose name is not UTF-8 must not end the worker's orphan sweep.

`/proc/<pid>/stat` is a byte record. Its `comm` field is whatever bytes the
process was named with, cut at 15 (TASK_COMM_LEN - 1), and the cut does not
respect characters: an executable or thread named `aaaaaaaaaaaaaaé` (14 ASCII
bytes and a two-byte character) is listed as `aaaaaaaaaaaaaa\\xc3`. A name set
with `prctl(PR_SET_NAME)` or a write to `/proc/self/comm` can be any bytes.

`_read_ppid` opened the file in text mode and caught only `OSError`, so
decoding such a line raised `UnicodeDecodeError` (a `ValueError`) out of it.
`sweep_reparented_orphans` reads the stat of EVERY process in `/proc` before
it filters anything, so one such process anywhere on the host, not a child of
the worker and not part of any job, ended every sweep: the worker logged
"subreaper /proc-sweep error" at each job's end and reaped no orphan at all
for as long as that process ran.

These tests run on the real kernel: a child renamed to bytes that are not
UTF-8 (the kernel keeps them as written, which is checked), and a real orphan
beside it that the sweep must still find, kill and reap.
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

# (bytes written to /proc/self/comm, bytes the kernel keeps)
NAMES = {
    # 16 bytes of valid UTF-8; the kernel keeps 15, which end in half an "é"
    "half_a_character": (("a" * 14 + "é").encode(), b"a" * 14 + b"\xc3"),
    # bytes that are no encoding of anything
    "not_utf8_at_all": (b"\xff\xfejob", b"\xff\xfejob"),
}


def _state(pid: int) -> tuple[bytes, int] | None:
    """(state, ppid) of `pid` from /proc, or None once it is gone."""
    try:
        with open(f"/proc/{pid}/stat", "rb") as fh:
            raw = fh.read()
    except (FileNotFoundError, ProcessLookupError):
        return None
    rest = raw[raw.rfind(b")") + 1 :].split()
    return rest[0], int(rest[1])


def _wait_for_state(pid: int, state: bytes) -> None:
    end = time.monotonic() + _DEADLINE_S
    while (got := _state(pid)) is None or got[0] != state:
        assert time.monotonic() < end, f"pid {pid} never reached state {state!r}: {got}"
        os.sched_yield()


@contextlib.contextmanager
def _named_child(name: bytes) -> Iterator[int]:
    """A child of this process that has renamed itself to `name` and waits."""
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys\n"
            f"open('/proc/self/comm', 'wb').write({name!r})\n"
            "print('ready', flush=True)\n"
            "sys.stdin.read()\n"
            # Exit only a moment after closing stdout, so the parent's wait
            # finds this process still running and has to poll for it.
            "import os, time\n"
            "sys.stdout.flush()\n"
            "os.close(1)\n"
            "time.sleep(0.2)\n",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline() == "ready\n"  # renamed by now
        yield child.pid
    finally:
        child.communicate(input="", timeout=_DEADLINE_S)
    assert child.returncode == 0


def _orphan() -> int:
    """A `sleep` whose parent has exited, so it is reparented to this process."""
    sh = subprocess.Popen(
        ["sh", "-c", "sleep 60 >/dev/null 2>&1 </dev/null & echo $!"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    out, _ = sh.communicate(timeout=_DEADLINE_S)
    assert sh.returncode == 0
    pid = int(out)
    got = _state(pid)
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


@pytest.mark.parametrize(("written", "kept"), list(NAMES.values()), ids=list(NAMES))
def test_a_process_named_in_bytes_that_are_not_utf8_has_its_ppid_read(written, kept):
    with _named_child(written) as pid:
        with open(f"/proc/{pid}/comm", "rb") as fh:
            comm = fh.read()
        # The trap is armed: the kernel kept the bytes, and they do not decode.
        assert comm == kept + b"\n"
        with pytest.raises(UnicodeDecodeError):
            comm.decode()

        assert subreaper._read_ppid(pid) == os.getpid()
        # Control: this process's own line, with a plain comm, reads the same way.
        assert subreaper._read_ppid(os.getpid()) == os.getppid()


@pytest.mark.parametrize(("written", "kept"), list(NAMES.values()), ids=list(NAMES))
def test_a_bystander_with_such_a_name_does_not_stop_an_orphan_being_killed_and_reaped(
    orphans, monkeypatch, written, kept
):
    # Children this process already had (from other tests) are left alone.
    known = set(subreaper.sweep_reparented_orphans(set()))
    with _named_child(written) as bystander:
        # The bystander is accounted for, so the sweep must pass over it; its
        # stat is read all the same, as every process's is.
        known_now = known | {bystander}
        orphan = _orphan()
        orphans.append(orphan)

        assert subreaper.sweep_reparented_orphans(known_now) == [orphan]

        slept: list[float] = []

        def sleep(seconds):
            # What the escalation sleep is for: the orphan SIGTERM kills has died.
            slept.append(seconds)
            _wait_for_state(orphan, b"Z")

        # `subreaper.time` is the time module itself, so the stub replaces
        # `time.sleep` for every caller. It stays in place for the sweep and
        # no longer: `subprocess` polls a child that has not exited yet with
        # `time.sleep`, and the bystander's own wait below must not land here.
        with monkeypatch.context() as mp:
            mp.setattr(subreaper.time, "sleep", sleep)
            swept = subreaper.sweep_and_kill_reparented_orphans(known_now, escalate_after_s=0.25)
        assert swept == [orphan]
        assert slept == [0.25]
        assert _state(orphan) is None  # killed and reaped
        # The bystander was not signalled: it is still running, still ours.
        got = _state(bystander)
        assert got is not None and got[0] != b"Z" and got[1] == os.getpid()
