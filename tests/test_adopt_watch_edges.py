"""Edge inputs and races for `jobd.worker.adopt.watch` (docs/adoption.md).

Like tests/test_adopt.py, these drive REAL processes and the real kernel
interfaces (pidfd_open, /proc): what a pid that no process can have, a thread
id, or a process that dies mid-check does to the watcher is a property of the
kernel, and a fixture would only restate a belief about it. Every refusal here
has its positive control in the same test: the same call, given a live process
it should adopt, watches it.
"""

from __future__ import annotations

import errno
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from jobd import procident
from jobd.models import INT64_MAX, INT64_MIN
from jobd.worker import adopt

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="adoption is Linux-only (/proc)"
)

PATHS = pytest.mark.parametrize("use_pidfd", [True, False], ids=["pidfd", "proc-poll"])

# Deterministic and bounded, as tests/property/ is: each example is one real
# pidfd_open + /proc read, so a hundred of them cost milliseconds.
PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=100,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def _has_pidfd() -> bool:
    opener = getattr(os, "pidfd_open", None)
    if opener is None:
        return False
    try:
        os.close(opener(os.getpid()))
    except OSError as e:
        if e.errno == errno.ENOSYS:
            return False
        raise
    return True


needs_pidfd = pytest.mark.skipif(not _has_pidfd(), reason="kernel/Python without pidfd_open")


def _until(pred, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return False


def _spawn_sleep() -> subprocess.Popen:
    proc = subprocess.Popen(["sleep", "30"])
    cmdline = Path(f"/proc/{proc.pid}/cmdline")
    assert _until(lambda: cmdline.read_bytes().startswith(b"sleep\0")), "never exec'd"
    return proc


def _reap(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)


@pytest.fixture
def sleeper():
    proc = _spawn_sleep()
    try:
        yield proc
    finally:
        _reap(proc)


def _ticks(pid: int) -> int:
    st_ = procident.read_stat(pid)
    assert st_ is not None
    return st_.start_ticks


def _kw(**over):
    base = dict(poll_signal=lambda: None, stop=threading.Event(), grace_s=30.0, interval_s=0.05)
    base.update(over)
    return base


def _watch_in_thread(pid, ticks, **kw):
    box: dict = {}

    def run():
        try:
            box["outcome"] = adopt.watch(pid, ticks, **kw)
        except Exception as e:  # surfaced to the asserting thread, not swallowed
            box["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, box


def _assert_adopts(proc: subprocess.Popen, use_pidfd: bool) -> None:
    """Positive control: `watch` takes on a live process of ours and holds it
    until it exits, then reports it orphaned (never completed)."""
    t, box = _watch_in_thread(proc.pid, _ticks(proc.pid), **_kw(use_pidfd=use_pidfd))
    time.sleep(0.3)
    assert t.is_alive() and not box, box
    proc.kill()
    t.join(timeout=10)
    assert box == {"outcome": adopt.AdoptOutcome("orphaned", adopt.EXIT_UNOBSERVED)}, box


# ------------------------------------------------------- pids nothing can have


@PATHS
@pytest.mark.parametrize("pid", [0, -1, 2**31 - 1, 2**31, 2**40, INT64_MAX])
def test_a_pid_no_process_can_have_is_refused_as_gone_on_both_paths(sleeper, pid, use_pidfd):
    """`POST /adopt` accepts any pid up to INT64_MAX; the kernel's pid_t is 32
    bits and 0 / negatives name no process. pidfd_open answers those with
    OverflowError / EINVAL rather than ESRCH, which used to escape `watch` as a
    crash (the job posted `worker_exec_error`) while the /proc path called the
    same pid `adopt_pid_gone`. Both paths now give the same refusal."""
    with pytest.raises(adopt.AdoptRefused) as ei:
        adopt.watch(pid, 1, **_kw(use_pidfd=use_pidfd))
    assert ei.value.reason == adopt.REFUSE_GONE, ei.value
    assert str(pid) in str(ei.value)
    _assert_adopts(sleeper, use_pidfd)


def _spawn_with_thread() -> tuple[subprocess.Popen, int]:
    """A python child running a second thread; returns (proc, that thread's tid)."""
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import threading,time\n"
            "e=threading.Event()\n"
            "t=threading.Thread(target=e.wait,daemon=True); t.start()\n"
            "print(t.native_id, flush=True)\n"
            "time.sleep(30)\n",
        ],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None
    tid = int(proc.stdout.readline())
    return proc, tid


@needs_pidfd
def test_a_thread_id_is_refused_as_gone_not_crashed():
    """A thread's tid has a readable /proc/<tid>/stat, so `job adopt --pid <tid>`
    records it. pidfd_open refuses a non-leader thread (ENOENT since Linux 6.9,
    EINVAL before); that errno used to escape `watch` as a crash. It is refused
    as no such process, and the thread's process is left alone."""
    proc, tid = _spawn_with_thread()
    try:
        assert tid != proc.pid
        st_ = procident.read_stat(tid)
        assert st_ is not None and st_.state != "Z", "the tid must look like a pid in /proc"
        with pytest.raises(adopt.AdoptRefused) as ei:
            adopt.watch(tid, st_.start_ticks, **_kw(use_pidfd=True))
        assert ei.value.reason == adopt.REFUSE_GONE, ei.value
        assert proc.poll() is None, "a refused adoption must not touch the process"
        # positive control: the thread group leader itself is adopted
        _assert_adopts(proc, True)
    finally:
        _reap(proc)


# ------------------------------------------------------------ check-then-act


@PATHS
def test_a_process_that_exits_between_the_stat_and_owner_reads_is_refused_as_gone(
    monkeypatch, use_pidfd
):
    """`_verify` reads /proc/<pid>/stat and then stats /proc/<pid> for the owner.
    A process that is reaped between the two made the second read raise
    FileNotFoundError out of `watch`, so a job whose process had simply gone was
    posted `worker_exec_error` with a traceback instead of `adopt_pid_gone`."""
    victim = _spawn_sleep()
    ticks = _ticks(victim.pid)  # before the patch: this read must not trigger the reap
    real = procident.read_stat

    def stat_then_reap(pid):
        out = real(pid)
        if pid == victim.pid and victim.poll() is None:
            victim.kill()
            victim.wait(timeout=10)  # reaped: /proc/<pid> is gone, pidfd or not
        return out

    try:
        monkeypatch.setattr(procident, "read_stat", stat_then_reap)
        with pytest.raises(adopt.AdoptRefused) as ei:
            adopt.watch(victim.pid, ticks, **_kw(use_pidfd=use_pidfd))
        assert ei.value.reason == adopt.REFUSE_GONE, ei.value
        assert victim.poll() is not None, "the race did not happen; the test proves nothing"
    finally:
        _reap(victim)
    # positive control: with the race in place but aimed elsewhere, a live
    # process is adopted through the same patched read
    other = _spawn_sleep()
    try:
        _assert_adopts(other, use_pidfd)
    finally:
        _reap(other)


# ------------------------------------------------------ a poll_signal that raises


@PATHS
def test_a_poll_signal_that_raises_keeps_watching_and_a_later_cancel_lands(
    sleeper, caplog, use_pidfd
):
    """The worker's `poll_signal` reads the broker's reply with `r.json()`: a 200
    whose body is not JSON (a proxy's error page) raises JSONDecodeError, and a
    JSON list raises AttributeError. Either escaped `watch`, so the worker posted
    the job `failed` / `worker_exec_error` while the process ran on with nothing
    watching it, and a later `job cancel` never reached it. A failed poll is now
    logged once, with its traceback, and the next poll tries again."""
    calls = {"n": 0}

    def flaky_then_cancel():
        calls["n"] += 1
        if calls["n"] <= 3:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return "cancel"

    caplog.set_level(logging.INFO, logger="jobd.worker")
    t, box = _watch_in_thread(
        sleeper.pid,
        _ticks(sleeper.pid),
        **_kw(poll_signal=flaky_then_cancel, use_pidfd=use_pidfd),
    )
    assert _until(lambda: sleeper.poll() is not None or not t.is_alive())
    assert "error" not in box, box  # the old code: the ValueError ended the watch here
    assert sleeper.wait(timeout=10) == -signal.SIGTERM
    t.join(timeout=10)
    assert box == {"outcome": adopt.AdoptOutcome("cancelled", None)}, box
    assert calls["n"] == 4
    failed = [r for r in caplog.records if "poll for a signal failed" in r.getMessage()]
    assert len(failed) == 1, [r.getMessage() for r in caplog.records]
    assert failed[0].exc_info is not None and failed[0].exc_info[0] is ValueError
    assert any("answered again after 3" in r.getMessage() for r in caplog.records)


def test_a_poll_signal_that_always_raises_never_signals_and_ends_orphaned(sleeper, caplog):
    """Control for the above: failures alone are never read as a cancel. The
    process is not signalled, and its own exit still ends the watch."""

    def broken():
        raise AttributeError("'list' object has no attribute 'get'")

    caplog.set_level(logging.INFO, logger="jobd.worker")
    t, box = _watch_in_thread(sleeper.pid, _ticks(sleeper.pid), **_kw(poll_signal=broken))
    time.sleep(0.4)
    assert t.is_alive() and not box, box
    assert sleeper.poll() is None, "a failed poll must not be read as a cancel"
    sleeper.kill()
    t.join(timeout=10)
    assert box == {"outcome": adopt.AdoptOutcome("orphaned", adopt.EXIT_UNOBSERVED)}, box
    assert len([r for r in caplog.records if "poll for a signal failed" in r.getMessage()]) == 1


# ------------------------------------------------------------- other branches


def test_a_zombie_is_refused_as_gone_on_both_paths():
    """An exited but unreaped child still has a /proc entry (state Z), and
    pidfd_open succeeds on it. It is not a live process: refused as gone."""
    proc = subprocess.Popen(["true"])
    try:
        stat_path = Path(f"/proc/{proc.pid}/stat")
        assert _until(lambda: procident.parse_stat(stat_path.read_text()).state == "Z")
        ticks = _ticks(proc.pid)
        for use_pidfd in (True, False):
            with pytest.raises(adopt.AdoptRefused) as ei:
                adopt.watch(proc.pid, ticks, **_kw(use_pidfd=use_pidfd))
            assert ei.value.reason == adopt.REFUSE_GONE
    finally:
        proc.wait(timeout=10)
    live = _spawn_sleep()
    try:
        _assert_adopts(live, False)
    finally:
        _reap(live)


def test_without_pidfd_support_the_proc_path_is_used(sleeper, monkeypatch):
    """A Python without `os.pidfd_open`, and a kernel answering ENOSYS, both
    fall back to /proc polling and still watch the process."""
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    assert adopt._open_pidfd(sleeper.pid) is None
    monkeypatch.undo()

    def enosys(pid):
        raise OSError(errno.ENOSYS, "Function not implemented")

    monkeypatch.setattr(os, "pidfd_open", enosys, raising=False)
    assert adopt._open_pidfd(sleeper.pid) is None
    _assert_adopts(sleeper, True)


def test_an_unexpected_pidfd_error_is_not_read_as_a_refusal(sleeper, monkeypatch):
    """EMFILE (the worker is out of fds) says nothing about the process: it is
    the worker's failure and must not be reported as `adopt_pid_gone`."""

    def emfile(pid):
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(os, "pidfd_open", emfile, raising=False)
    with pytest.raises(OSError) as ei:
        adopt.watch(sleeper.pid, _ticks(sleeper.pid), **_kw())
    assert not isinstance(ei.value, adopt.AdoptRefused) and ei.value.errno == errno.EMFILE
    monkeypatch.undo()
    _assert_adopts(sleeper, True)


def test_proc_path_cancel_after_the_process_is_gone_sends_nothing(monkeypatch):
    """On the /proc path the start time is re-read immediately before a signal:
    once the pid no longer names the adopted process, no signal is sent to it."""
    proc = _spawn_sleep()
    ticks = _ticks(proc.pid)
    sent: list = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append((pid, sig)))
    seen = {"n": 0}
    real = procident.is_same_live_process

    def first_alive_then_gone(pid, start):
        seen["n"] += 1
        if seen["n"] == 1:
            return real(pid, start)  # the loop's liveness look: alive
        return False  # the look right before the signal: gone (recycled)

    monkeypatch.setattr(procident, "is_same_live_process", first_alive_then_gone)
    try:
        out = adopt.watch(proc.pid, ticks, **_kw(poll_signal=lambda: "cancel", use_pidfd=False))
    finally:
        monkeypatch.undo()  # os.kill back before the reap, which uses it
        _reap(proc)
    assert out == adopt.AdoptOutcome("cancelled", None)
    assert sent == []
    # positive control: when the pid still names the process, the signal goes out
    live = _spawn_sleep()
    try:
        out = adopt.watch(
            live.pid, _ticks(live.pid), **_kw(poll_signal=lambda: "cancel", use_pidfd=False)
        )
        assert out == adopt.AdoptOutcome("cancelled", None)
        assert live.wait(timeout=10) == -signal.SIGTERM
    finally:
        _reap(live)


def test_a_signal_racing_the_exit_is_not_an_error(sleeper, monkeypatch):
    """ESRCH from the send itself (the process exited between the liveness
    look and the signal) is the expected race: the loop sees the exit next."""
    real_send = signal.pidfd_send_signal

    def exit_first(fd, sig, *a):
        sleeper.kill()
        sleeper.wait(timeout=10)
        return real_send(fd, sig, *a)  # the real kernel answer: ESRCH

    monkeypatch.setattr(signal, "pidfd_send_signal", exit_first)
    out = adopt.watch(sleeper.pid, _ticks(sleeper.pid), **_kw(poll_signal=lambda: "cancel"))
    assert out == adopt.AdoptOutcome("cancelled", None)


# --------------------------------------------------------------- properties


def _pid_max() -> int:
    return int(Path("/proc/sys/kernel/pid_max").read_text())


@PROPS
@given(
    pid=st.one_of(
        st.integers(min_value=INT64_MIN, max_value=0),
        st.integers(min_value=_pid_max() + 1, max_value=INT64_MAX),
    ),
    ticks=st.integers(min_value=0, max_value=INT64_MAX),
    use_pidfd=st.booleans(),
)
@example(pid=0, ticks=0, use_pidfd=True)
@example(pid=2**31, ticks=0, use_pidfd=True)
@example(pid=INT64_MIN, ticks=INT64_MAX, use_pidfd=True)
def test_property_a_pid_outside_the_kernels_range_is_always_gone(pid, ticks, use_pidfd):
    """Invariant: whatever pid the broker hands over, a pid no process can have
    is refused `adopt_pid_gone`, by either path, without a wait or a crash."""
    with pytest.raises(adopt.AdoptRefused) as ei:
        adopt.watch(pid, ticks, **_kw(use_pidfd=use_pidfd))
    assert ei.value.reason == adopt.REFUSE_GONE


@pytest.fixture(scope="module")
def module_sleeper():
    proc = _spawn_sleep()
    try:
        yield proc
    finally:
        _reap(proc)


@PROPS
@given(data=st.data(), use_pidfd=st.booleans())
def test_property_any_other_start_time_is_a_mismatch_and_the_process_is_untouched(
    module_sleeper, data, use_pidfd
):
    """Invariant: for a live process, every start time but its own is refused
    `adopt_pid_mismatch`, and the refusal never signals it."""
    true_ticks = _ticks(module_sleeper.pid)
    ticks = data.draw(
        st.integers(min_value=0, max_value=INT64_MAX).filter(lambda t: t != true_ticks)
        | st.sampled_from([true_ticks - 1, true_ticks + 1]).filter(lambda t: t >= 0)
    )
    with pytest.raises(adopt.AdoptRefused) as ei:
        adopt.watch(module_sleeper.pid, ticks, **_kw(use_pidfd=use_pidfd))
    assert ei.value.reason == adopt.REFUSE_MISMATCH
    assert str(true_ticks) in str(ei.value) and str(ticks) in str(ei.value)
    assert module_sleeper.poll() is None


def test_property_controls_the_true_start_time_is_adopted(module_sleeper):
    """Positive control for the property above, on the same process."""
    stop = threading.Event()
    for use_pidfd in (True, False):
        t, box = _watch_in_thread(
            module_sleeper.pid, _ticks(module_sleeper.pid), **_kw(stop=stop, use_pidfd=use_pidfd)
        )
        time.sleep(0.2)
        assert t.is_alive() and not box, box
        stop.set()
        t.join(timeout=10)
        assert box == {"outcome": None}, box
        stop.clear()
    assert module_sleeper.poll() is None


@settings(derandomize=True, database=None, deadline=None, max_examples=200)
@given(reason=st.text(), detail=st.text())
def test_property_adopt_refused_carries_its_reason(reason, detail):
    """Invariant the worker relies on: `.reason` is what is posted as the
    job's termination_reason, unchanged, and the message leads with it."""
    e = adopt.AdoptRefused(reason, detail)
    assert e.reason == reason
    assert str(e) == f"{reason}: {detail}"
