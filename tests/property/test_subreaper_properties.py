"""Properties of `jobd.subreaper`'s /proc parse, orphan filter and kill policy.

Three invariants, each over generated inputs rather than a table:

* `_read_ppid` on ANY bytes returns an int or None and never raises; on any
  line of the kernel's shape, whatever its `comm` bytes, it returns the ppid.
  The stat is read by the real `open` from a real file, so the mode the
  function asks for and the decoding it implies are the ones that run; only
  the path is redirected. (A text-mode read raised `UnicodeDecodeError` on a
  `comm` that is not UTF-8: `test_read_ppid_non_utf8_comm.py`.)
* `sweep_reparented_orphans` returns exactly this process's children that are
  not known, never itself, sorted, whatever order /proc lists them in and
  whatever entries it cannot read.
* `sweep_and_kill_reparented_orphans` never signals a PID that `waitpid` has
  reported exited or not ours (its number may already be another process's),
  sends SIGKILL only to a PID it sent the first signal to and found still
  running, sleeps once and only when it signalled something, never for a
  negative or NaN time, and returns exactly the PIDs the first signal reached.
"""

from __future__ import annotations

import builtins
import errno
import math
import os
import signal
import tempfile

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from jobd import subreaper

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=200,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

PID_MAX = 2**22  # the kernel's ceiling for pid_max on 64-bit

# --- _read_ppid: the real open on a real file --------------------------------


def _read_ppid_of(raw: bytes) -> int | None:
    """`_read_ppid` with its /proc/<pid>/stat served from a real file holding `raw`."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "stat")
        with builtins.open(path, "wb") as fh:
            fh.write(raw)
        asked: list[str] = []

        def redirected_open(file, *args, **kwargs):
            asked.append(file)
            return builtins.open(path, *args, **kwargs)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(subreaper, "open", redirected_open, raising=False)
            got = subreaper._read_ppid(4242)
        assert asked == ["/proc/4242/stat"]
        return got


# A comm as the kernel can hold it: up to 15 bytes, any but NUL. Longer runs are
# drawn too, since the parse must not depend on the cut.
COMM = st.binary(max_size=40).map(lambda b: b.replace(b"\0", b"?"))
STATE = st.sampled_from(list(b"RSDZTtXxIKWP"))
FIELD = st.integers(-(2**63), 2**64 - 1)


@PROPS
@given(raw=st.binary(max_size=200))
def test_any_bytes_give_an_int_or_none_and_never_raise(raw):
    got = _read_ppid_of(raw)
    assert got is None or type(got) is int


@PROPS
@given(
    pid=st.integers(1, PID_MAX),
    comm=COMM,
    state=STATE,
    ppid=st.integers(0, PID_MAX),
    tail=st.lists(FIELD, max_size=50),
    newline=st.booleans(),
)
def test_a_kernel_shaped_line_gives_its_ppid_whatever_the_comm(
    pid, comm, state, ppid, tail, newline
):
    raw = b"%d (%s) %c %d" % (pid, comm, state, ppid)
    raw += b"".join(b" %d" % f for f in tail)
    raw += b"\n" if newline else b""
    assert _read_ppid_of(raw) == ppid


def test_the_property_rig_reads_a_plain_line_and_refuses_a_line_with_no_ppid():
    # Controls for the rig itself: it parses, and it can return None.
    assert _read_ppid_of(b"4242 (python3) S 77 4242 4242 0 -1\n") == 77
    assert _read_ppid_of(b"4242 (x) S\n") is None
    assert _read_ppid_of(b"4242 (\xff) S 78 0\n") == 78


# --- sweep_reparented_orphans: a generated /proc -------------------------------

PROC = st.dictionaries(
    keys=st.integers(1, PID_MAX),
    # the ppid its stat holds, or None for one that cannot be read
    values=st.none() | st.integers(0, PID_MAX),
    max_size=40,
)
JUNK = st.lists(st.sampled_from(["self", "thread-self", "kmsg", "sys", "²", "1a", ""]), max_size=5)


@PROPS
@given(data=st.data(), proc=PROC, junk=JUNK)
def test_the_sweep_returns_exactly_our_unknown_children_sorted(data, proc, junk):
    me = data.draw(st.sampled_from(sorted(proc)) if proc else st.integers(1, PID_MAX), label="me")
    pids = sorted(proc)
    # Bias the generated /proc toward children of `me`, so there is something to find.
    for p in data.draw(st.lists(st.sampled_from(pids), unique=True), label="ours") if pids else []:
        proc[p] = me
    known = data.draw(
        st.sets(st.sampled_from(pids) if pids else st.integers(1, PID_MAX))
        | st.sets(st.integers(1, PID_MAX)),
        label="known",
    )
    entries = data.draw(st.permutations([str(p) for p in pids] + junk), label="listing")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subreaper, "_PLATFORM", "linux")
        mp.setattr(subreaper.os.path, "isdir", lambda path: path == "/proc")
        mp.setattr(subreaper.os, "listdir", lambda path: list(entries))
        mp.setattr(subreaper.os, "getpid", lambda: me)
        mp.setattr(subreaper, "_read_ppid", lambda pid: proc.get(pid))
        got = subreaper.sweep_reparented_orphans(set(known))

    assert got == sorted(p for p, pp in proc.items() if pp == me and p != me and p not in known)
    assert all(a < b for a, b in zip(got, got[1:], strict=False))  # sorted, no repeats
    assert me not in got
    assert not set(got) & set(known)


# --- sweep_and_kill_reparented_orphans: a generated set of orphan fates -------

# What `waitpid(pid, WNOHANG)` says: still running, exited, or not our child.
WAIT = st.sampled_from(["running", "exited", "not_ours"])
# What `kill` does: delivered, the process is gone, or not permitted.
KILL = st.sampled_from(["ok", "esrch", "eperm"])
FATE = st.fixed_dictionaries({"wait1": WAIT, "term": KILL, "wait2": WAIT, "kill": KILL})
ESCALATE = st.floats(allow_nan=True, allow_infinity=False) | st.sampled_from(
    [0.0, -0.0, -1.0, 5.0, math.nan]
)


@PROPS
@given(
    fates=st.dictionaries(st.integers(2, PID_MAX), FATE, max_size=12),
    first=st.sampled_from([signal.SIGTERM, signal.SIGINT, signal.SIGHUP]),
    escalate=ESCALATE,
)
def test_the_kill_policy_signals_only_live_children_and_escalates_only_survivors(
    fates, first, escalate
):
    orphans = sorted(fates)
    waits: dict[int, int] = {}
    calls: list[tuple] = []
    known_seen: list[set[int]] = []

    def sweep(known):
        known_seen.append(set(known))
        return list(orphans)

    def waitpid(pid, options):
        assert options == os.WNOHANG
        waits[pid] = waits.get(pid, 0) + 1
        calls.append(("waitpid", pid))
        answer = fates[pid]["wait1" if waits[pid] == 1 else "wait2"]
        if answer == "not_ours":
            raise ChildProcessError(errno.ECHILD, "No child processes")
        return (pid, 0) if answer == "exited" else (0, 0)

    def kill(pid, sig):
        calls.append(("kill", pid, sig))
        answer = fates[pid]["term" if sig == first else "kill"]
        if answer == "esrch":
            raise ProcessLookupError(errno.ESRCH, "No such process")
        if answer == "eperm":
            raise PermissionError(errno.EPERM, "Operation not permitted")

    def sleep(seconds):
        calls.append(("sleep", seconds))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subreaper, "sweep_reparented_orphans", sweep)
        mp.setattr(subreaper.os, "waitpid", waitpid)
        mp.setattr(subreaper.os, "kill", kill)
        mp.setattr(subreaper.time, "sleep", sleep)
        got = subreaper.sweep_and_kill_reparented_orphans(
            {1}, signal_first=first, escalate_after_s=escalate
        )

    assert known_seen == [{1}]
    alive_at_first = [p for p in orphans if fates[p]["wait1"] == "running"]
    reached = [p for p in alive_at_first if fates[p]["term"] == "ok"]
    alive_at_check = [p for p in reached if fates[p]["wait2"] == "running"]
    assert got == reached

    # The whole call sequence, in order.
    expected: list[tuple] = []
    for p in orphans:
        expected.append(("waitpid", p))
        if p in alive_at_first:
            expected.append(("kill", p, first))
    if reached:
        expected.append(("sleep", max(0.0, float(escalate))))
        for p in reached:
            expected.append(("waitpid", p))
            if p in alive_at_check:
                expected.append(("kill", p, signal.SIGKILL))
    assert calls == expected

    # The invariants the sequence stands for, stated on their own.
    signalled = [c[1] for c in calls if c[0] == "kill"]
    for p in orphans:
        if fates[p]["wait1"] != "running":
            assert p not in signalled  # exited or not ours: its PID may be reused
    sigkilled = [c[1] for c in calls if c[0] == "kill" and c[2] == signal.SIGKILL]
    assert set(sigkilled) <= set(reached)
    slept = [c[1] for c in calls if c[0] == "sleep"]
    assert len(slept) == (1 if reached else 0)
    assert all(s >= 0.0 and not math.isnan(s) for s in slept)
