"""Exact behaviour of `jobd.worker.job_worker._WorkloadRun.signal_workload`.

The nightly mutation run (#189) listed 24 surviving mutants of it (24 of 40 in
a local run on main too). The tests that reach it drive cancel, preempt and the
watchdogs through `run_job` or `initiate_termination` and read what the job
became, so none read what `systemctl` was asked beyond its argv (its `timeout`,
its `check`), what a `systemctl` that exits non-zero leads to, or either ERROR
line: the one for a `systemctl` that cannot run and the one for a child that
cannot be signalled.

Here the function is called on its own. `subprocess.run` is a recorder that
does with its keywords what the real one does (`check` true and a non-zero
exit: CalledProcessError), the child is a recorder or a real process, and log
records are taken by a handler of this file's own with propagation to the root
off (pytest's capture handler re-raises a format error from inside the call,
which production's logging only prints) and compared whole: logger, level,
format string, arguments. The last three tests run the real `subprocess.run`:
against a stub `systemctl` on PATH (its argv, its exit status, a hang that the
5 s timeout ends), with no `systemctl` on PATH at all, and against the host's
own `systemctl` for a unit that cannot exist. Nothing here starts a systemd
unit; the only processes signalled are children this file starts.

Two of its 40 mutants cannot fail any test, because they do not change what
`subprocess.run` does: `check=False` -> `check=None` (3) and `check=False`
dropped (6). `run` reads `check` only for truth, and `False` is its default.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

import jobd.worker.job_worker as jw

LOGGER = "jobd.worker"
JOB_ID = 4242
UNIT = "jobd-signalprobe-4242.scope"

# The format strings the function logs, written out in full: they are the
# contract, so they are not rebuilt from the code under test.
SYSTEMCTL_FAILED_MSG = "systemctl kill %s %s error: %s"
SYSTEMCTL_REFUSED_MSG = "systemctl kill %s %s exited %s; signalling the workload directly"
SEND_FAILED_MSG = "job %s: proc.send_signal %s error: %s"
KILLPG_FAILED_MSG = "job %s: killpg %s error: %s"

# How long a `systemctl` call may take before the function gives up on it and
# signals the child itself. A hung user manager must not hang a cancel.
SYSTEMCTL_TIMEOUT_S = 5

# What the child is sent when there is no scope (or systemctl cannot run):
# KILL is SIGKILL, every other name SIGTERM.
DIRECT = [("TERM", signal.SIGTERM), ("KILL", signal.SIGKILL), ("HUP", signal.SIGTERM)]


def _argv(sig_name: str, unit: str = UNIT) -> list[str]:
    return ["systemctl", "--user", "kill", f"--signal={sig_name}", unit]


# --- rig -------------------------------------------------------------------


@pytest.fixture
def records() -> Iterator[list[logging.LogRecord]]:
    """Every record `jobd.worker` emits during the test, through a handler of
    this file's own with propagation to the root off (see the module doc)."""
    kept: list[logging.LogRecord] = []

    class _Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            kept.append(record)

    logger = logging.getLogger(LOGGER)
    handler = _Keep(level=logging.DEBUG)
    old_level, old_propagate = logger.level, logger.propagate
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        yield kept
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def _whole(records: list[logging.LogRecord]) -> list[tuple]:
    """(logger, level, format string, arguments) per record. Exceptions stay
    the objects they were, so the caller can compare them by identity."""
    return [(r.name, r.levelno, r.msg, r.args) for r in records]


class Systemctl:
    """Stands in for `subprocess.run`: records each call's argv and keywords,
    then does what the real one would with them. `raises` is raised as the
    real call raises when the tool cannot run; otherwise the tool "exits" with
    `returncode`, and `check` true with a non-zero exit raises
    CalledProcessError, as the real one does."""

    def __init__(self, returncode: int = 0, raises: BaseException | None = None) -> None:
        self.returncode = returncode
        self.raises = raises
        self.calls: list[tuple] = []

    def __call__(self, args, *, check=False, timeout=None, **other):
        self.calls.append((args, timeout, other))
        if self.raises is not None:
            raise self.raises
        if check and self.returncode != 0:
            raise subprocess.CalledProcessError(self.returncode, args)
        return subprocess.CompletedProcess(args, self.returncode)

    def asked(self, sig_name: str) -> tuple:
        """The one call the function must make for `sig_name`: the argv, the
        5 s timeout and no other keyword (check, read for truth, aside)."""
        return (_argv(sig_name), SYSTEMCTL_TIMEOUT_S, {})


class Child:
    """Stands in for the workload's Popen: records each signal it is sent, then
    raises `fails_with` if set, as `send_signal` on a vanished process can."""

    def __init__(self, fails_with: BaseException | None = None) -> None:
        self.fails_with = fails_with
        self.sent: list[int] = []

    def send_signal(self, sig: int) -> None:
        self.sent.append(sig)
        if self.fails_with is not None:
            raise self.fails_with


def _run(proc, scope_unit: str | None) -> jw._WorkloadRun:
    # The broker client is never used by signal_workload; None makes any use
    # of it an AttributeError, which the comparisons below would see.
    return jw._WorkloadRun(
        None,  # type: ignore[arg-type]
        {"id": JOB_ID},
        proc,
        scope_unit,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )


@pytest.fixture
def systemctl(monkeypatch: pytest.MonkeyPatch) -> Systemctl:
    fake = Systemctl()
    monkeypatch.setattr(jw.subprocess, "run", fake)
    return fake


@pytest.fixture
def sleeper() -> Iterator[subprocess.Popen]:
    """A real child that would sleep for a minute: the workload to signal."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        yield child
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=30)


class SubprocessClock:
    """The clock `subprocess` reads its deadlines from, made virtual.

    `subprocess` takes `_time` (`time.monotonic`, bound at import) for every
    deadline and waits with `time.sleep`. Before 3.13 the `TimeoutExpired` that
    `run(..., timeout=5)` raises does not carry the 5 it was given: with no
    pipes, `communicate` calls `wait(timeout=endtime - _time())` and `wait`
    raises with that recomputed value, a hair under 5 on a real clock (3.13
    puts the original back). Here time moves only when `subprocess` sleeps, so
    nothing passes between the deadline and that subtraction: the value is
    exactly 5.0 on every version, and the 5 s pass without a real wait.
    """

    START = 1000.0  # 1000.0 + 5 - 1000.0 is exactly 5.0 in binary floating point

    def __init__(self) -> None:
        self.now = self.START

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds
        time.sleep(0)  # yield the CPU; no real time has to pass

    def __getattr__(self, name: str):
        return getattr(time, name)  # anything else subprocess asks of `time`

    def install(self, patch: pytest.MonkeyPatch) -> None:
        patch.setattr(subprocess, "_time", self.monotonic)
        patch.setattr(subprocess, "time", self)


def _stub_systemctl(bin_dir: Path, body: str) -> None:
    bin_dir.mkdir(exist_ok=True)
    stub = bin_dir / "systemctl"
    stub.write_text("#!/bin/sh\n" + body)
    stub.chmod(0o755)


# --- a scope: systemctl ----------------------------------------------------


@pytest.mark.parametrize("sig_name", ["TERM", "KILL", "HUP"])
def test_a_scope_is_signalled_through_systemctl_and_nowhere_else(systemctl, records, sig_name):
    """With a scope the whole cgroup is signalled by one `systemctl --user
    kill`, with a 5 s timeout, and the child is not signalled as well."""
    child = Child()

    _run(child, UNIT).signal_workload(sig_name)

    assert systemctl.calls == [systemctl.asked(sig_name)]
    assert child.sent == []
    assert _whole(records) == []


def test_a_systemctl_that_exits_non_zero_is_logged_and_followed_by_a_direct_signal(
    systemctl, records
):
    """When `systemctl` runs and refuses (no user bus, the user manager
    restarting) the signal went nowhere: the function says so at ERROR, with
    the unit, the signal name and the exit status, and signals the child
    directly so the cancel still lands. A success beside it: no line, and the
    child is left alone. (It used to return on any exit status, as if every
    refusal had been delivered.)"""
    child = Child()
    run = _run(child, UNIT)

    run.signal_workload("TERM")  # 0 first: the success the refusals differ from
    assert (child.sent, _whole(records)) == ([], [])

    for returncode in (1, 5):
        systemctl.returncode = returncode
        run.signal_workload("TERM")

    assert systemctl.calls == [systemctl.asked("TERM")] * 3
    assert child.sent == [signal.SIGTERM, signal.SIGTERM]
    assert _whole(records) == [
        (LOGGER, logging.ERROR, SYSTEMCTL_REFUSED_MSG, (UNIT, "TERM", 1)),
        (LOGGER, logging.ERROR, SYSTEMCTL_REFUSED_MSG, (UNIT, "TERM", 5)),
    ]


@pytest.mark.parametrize(("sig_name", "direct"), DIRECT)
@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError(2, "No such file or directory", "systemctl"),
        PermissionError(13, "Permission denied", "systemctl"),
        subprocess.TimeoutExpired(_argv("TERM"), SYSTEMCTL_TIMEOUT_S),
    ],
    ids=["missing", "not-executable", "hung"],
)
def test_a_systemctl_that_cannot_run_is_logged_whole_and_the_child_signalled(
    systemctl, records, sig_name, direct, error
):
    """When `systemctl` cannot run at all the function says so at ERROR, with
    the unit, the signal name and the error, and signals the child directly so
    the cancel still lands. Beside it, the same rig with a `systemctl` that
    runs: no line and no direct signal."""
    working = Child()
    _run(working, UNIT).signal_workload(sig_name)
    assert systemctl.calls == [systemctl.asked(sig_name)]
    assert working.sent == []
    assert _whole(records) == []

    systemctl.raises = error
    child = Child()
    _run(child, UNIT).signal_workload(sig_name)

    assert systemctl.calls == [systemctl.asked(sig_name)] * 2
    assert _whole(records) == [
        (LOGGER, logging.ERROR, SYSTEMCTL_FAILED_MSG, (UNIT, sig_name, error))
    ]
    assert records[0].args[2] is error
    assert records[0].getMessage() == f"systemctl kill {UNIT} {sig_name} error: {error}"
    assert child.sent == [direct]


# --- no scope: the child ---------------------------------------------------


@pytest.mark.parametrize(("sig_name", "direct"), DIRECT)
def test_without_a_scope_the_child_itself_is_signalled(
    systemctl, records, sleeper, sig_name, direct
):
    """fast_path, or no systemd-run: a real child is sent SIGKILL for KILL
    and SIGTERM for anything else, and `systemctl` is not run."""
    _run(sleeper, None).signal_workload(sig_name)

    assert sleeper.wait(timeout=30) == -direct
    assert systemctl.calls == []
    assert _whole(records) == []


@pytest.mark.parametrize(("sig_name", "direct"), DIRECT)
def test_a_child_that_cannot_be_signalled_is_logged_whole(systemctl, records, sig_name, direct):
    """`send_signal` raising (the process vanished, a permission error) is
    caught and said at ERROR with the signal name and the error. Beside it a
    child that takes the signal: no line."""
    working = Child()
    _run(working, None).signal_workload(sig_name)
    assert working.sent == [direct]
    assert _whole(records) == []

    error = ProcessLookupError(3, "No such process")
    child = Child(fails_with=error)
    _run(child, None).signal_workload(sig_name)

    assert child.sent == [direct]
    assert _whole(records) == [(LOGGER, logging.ERROR, SEND_FAILED_MSG, (JOB_ID, sig_name, error))]
    assert records[0].args[2] is error
    assert records[0].getMessage() == f"job {JOB_ID}: proc.send_signal {sig_name} error: {error}"
    assert systemctl.calls == []


def test_a_scope_whose_systemctl_and_child_both_fail_logs_both_in_order(systemctl, records):
    """The fallback's own failure is said after the `systemctl` one, and the
    function still returns rather than raising into the cancel path."""
    unreachable = FileNotFoundError(2, "No such file or directory", "systemctl")
    gone = ProcessLookupError(3, "No such process")
    systemctl.raises = unreachable
    child = Child(fails_with=gone)

    _run(child, UNIT).signal_workload("KILL")

    assert systemctl.calls == [systemctl.asked("KILL")]
    assert child.sent == [signal.SIGKILL]
    assert _whole(records) == [
        (LOGGER, logging.ERROR, SYSTEMCTL_FAILED_MSG, (UNIT, "KILL", unreachable)),
        (LOGGER, logging.ERROR, SEND_FAILED_MSG, (JOB_ID, "KILL", gone)),
    ]


# --- the real subprocess.run -----------------------------------------------


def test_the_real_run_hands_a_stub_systemctl_the_argv_and_reads_its_exit_status(
    tmp_path, monkeypatch, records
):
    """The real `subprocess.run` against a `systemctl` stub on PATH that writes
    the argv it was given and exits with the status it is told: the argv the
    recorder above expects is the one a real exec receives, and a non-zero
    exit is, as with the recorder, logged and followed by a direct signal."""
    _stub_systemctl(
        tmp_path / "bin",
        'printf \'%s\\n\' "$@" > "$SIGNAL_PROBE_ARGV"\nexit "$SIGNAL_PROBE_RC"\n',
    )
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    argv_file = tmp_path / "argv"
    monkeypatch.setenv("SIGNAL_PROBE_ARGV", str(argv_file))

    for returncode, sent, logged in (
        ("0", [], []),
        (
            "3",
            [signal.SIGKILL],
            [(LOGGER, logging.ERROR, SYSTEMCTL_REFUSED_MSG, (UNIT, "KILL", 3))],
        ),
    ):
        monkeypatch.setenv("SIGNAL_PROBE_RC", returncode)
        argv_file.unlink(missing_ok=True)
        records.clear()
        child = Child()

        _run(child, UNIT).signal_workload("KILL")

        assert argv_file.read_text().splitlines() == _argv("KILL")[1:]
        assert child.sent == sent
        assert _whole(records) == logged


def test_the_real_run_without_systemctl_or_with_a_hung_one_signals_the_real_child(
    tmp_path, monkeypatch, records
):
    """No `systemctl` on PATH: the real FileNotFoundError is logged whole and
    the real child is sent SIGTERM. A `systemctl` that hangs: the real run
    gives up after exactly 5 s of `subprocess`'s own clock, made virtual for
    that call (`SubprocessClock`), the TimeoutExpired it raises carries that 5
    and the argv, and the child is still signalled. Beside them a
    `systemctl` that answers: no line, and the child is left running."""
    sleep = shutil.which("sleep")
    assert sleep is not None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    monkeypatch.setenv("PATH", str(bin_dir))
    children: list[subprocess.Popen] = []

    def child() -> subprocess.Popen:
        children.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]))
        return children[-1]

    try:
        missing = child()
        _run(missing, UNIT).signal_workload("TERM")
        assert missing.wait(timeout=30) == -signal.SIGTERM
        [record] = records
        error = record.args[2]
        assert (record.name, record.levelno, record.msg, record.args[:2]) == (
            LOGGER,
            logging.ERROR,
            SYSTEMCTL_FAILED_MSG,
            (UNIT, "TERM"),
        )
        assert type(error) is FileNotFoundError
        assert (error.errno, error.filename) == (2, "systemctl")
        assert record.getMessage() == (
            f"systemctl kill {UNIT} TERM error: [Errno 2] No such file or directory: 'systemctl'"
        )

        records.clear()
        _stub_systemctl(bin_dir, "exit 0\n")
        answered = child()
        _run(answered, UNIT).signal_workload("TERM")
        assert answered.poll() is None
        assert _whole(records) == []

        # exec: the stub becomes the sleep, so the run's kill on timeout ends it.
        _stub_systemctl(bin_dir, f"exec {sleep} 30\n")
        hung = child()
        clock = SubprocessClock()
        with monkeypatch.context() as during:
            # Only for this call: the children's own waits keep the real clock.
            clock.install(during)
            _run(hung, UNIT).signal_workload("TERM")
        assert hung.wait(timeout=30) == -signal.SIGTERM
        [record] = records
        error = record.args[2]
        assert type(error) is subprocess.TimeoutExpired
        assert (error.cmd, error.timeout) == (_argv("TERM"), SYSTEMCTL_TIMEOUT_S)
        # The deadline was the virtual one: the run waited on its own clock
        # until 5 s had passed there, and gave up no earlier.
        assert clock.now - SubprocessClock.START >= SYSTEMCTL_TIMEOUT_S
        # error.timeout's own text: `5` on 3.13+, `5.0` before (see the clock).
        assert record.getMessage() == (
            f"systemctl kill {UNIT} TERM error: "
            f"Command '{_argv('TERM')}' timed out after {error.timeout} seconds"
        )
    finally:
        for c in children:
            if c.poll() is None:
                c.kill()
            c.wait(timeout=30)


@pytest.mark.skipif(shutil.which("systemctl") is None, reason="no systemctl on this host")
def test_the_hosts_own_systemctl_refusing_a_unit_that_cannot_exist(monkeypatch, records):
    """The host's real `systemctl`, asked to kill a unit no host can have: it
    refuses (no user bus here, "not loaded" where there is one), and the
    function logs the refusal with its exit status and signals the child
    directly. A spy around the real `subprocess.run` shows the refusal was the
    real tool's, not a call that never ran."""
    real_run = subprocess.run
    results: list[subprocess.CompletedProcess] = []

    def spy(*args, **kwargs):
        results.append(real_run(*args, **kwargs))
        return results[-1]

    monkeypatch.setattr(jw.subprocess, "run", spy)
    unit = f"jobd-signalprobe-{os.getpid()}-does-not-exist.scope"
    child = Child()

    _run(child, unit).signal_workload("TERM")

    [result] = results
    assert result.args == _argv("TERM", unit)
    assert result.returncode != 0
    assert child.sent == [signal.SIGTERM]
    assert _whole(records) == [
        (LOGGER, logging.ERROR, SYSTEMCTL_REFUSED_MSG, (unit, "TERM", result.returncode))
    ]


# --- a workload in its own process group ----------------------------------


def test_a_group_is_signalled_while_its_leader_is_unreaped_and_never_after(monkeypatch, records):
    """A workload started as run_job starts it (its own process group) is
    signalled as a group, by the leader's pid. That number names the group
    only while the leader is unreaped: then no other process can hold it.

    Positive control: the leader has exited (a zombie nobody has waited for)
    and a background child it left still runs; the signal reaches that child.
    The check: once the leader is reaped the number is free for the kernel to
    hand to an unrelated process, so the function must not `killpg` it at all,
    as `Popen.send_signal` will not signal a reaped child."""
    from jobd import procident

    killpg_calls: list[tuple[int, int]] = []
    real_killpg = os.killpg

    def recording_killpg(pgid: int, sig: int) -> None:
        killpg_calls.append((pgid, sig))
        real_killpg(pgid, sig)

    monkeypatch.setattr(jw.os, "killpg", recording_killpg)
    leader = subprocess.Popen(
        ["bash", "-c", "sleep 30 >/dev/null 2>&1 & echo $!"],
        stdout=subprocess.PIPE,
        process_group=0,
    )
    assert leader.stdout is not None
    left_behind = int(leader.stdout.readline())
    leader.stdout.close()

    def state(pid: int) -> str | None:
        st = procident.read_stat(pid)
        return None if st is None else st.state

    try:
        run = _run(leader, None)
        assert run.own_group is True

        deadline = time.monotonic() + 30
        while state(leader.pid) != "Z":  # exited, not yet waited for
            assert time.monotonic() < deadline, "the leader never exited"
            time.sleep(0.02)

        run.signal_workload("TERM")
        assert killpg_calls == [(leader.pid, signal.SIGTERM)]
        deadline = time.monotonic() + 30
        while state(left_behind) not in (None, "Z"):
            assert time.monotonic() < deadline, "the group signal missed the child"
            time.sleep(0.02)

        assert leader.wait(timeout=30) == 0  # reaped: its pid is free now
        run.signal_workload("TERM")
        run.signal_workload("KILL")
        assert killpg_calls == [(leader.pid, signal.SIGTERM)]
        assert _whole(records) == []
    finally:
        if state(left_behind) not in (None, "Z"):
            os.kill(left_behind, signal.SIGKILL)
        if leader.poll() is None:
            leader.kill()
            leader.wait(timeout=30)


def test_a_group_that_cannot_be_signalled_is_logged_as_killpg(monkeypatch, records):
    """A group signal that fails is said as the `killpg` it was, not as a
    `send_signal` that never ran. Positive control: the same run, with the
    real `killpg`, ends the child and logs nothing."""
    group = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], process_group=0)
    try:
        run = _run(group, None)
        assert run.own_group is True
        error = PermissionError(1, "Operation not permitted")

        def refused(_pgid, _sig):
            raise error

        with monkeypatch.context() as during:
            during.setattr(jw.os, "killpg", refused)
            run.signal_workload("TERM")
        assert _whole(records) == [
            (LOGGER, logging.ERROR, KILLPG_FAILED_MSG, (JOB_ID, "TERM", error))
        ]
        assert group.poll() is None

        records.clear()
        run.signal_workload("TERM")
        assert group.wait(timeout=30) == -signal.SIGTERM
        assert _whole(records) == []
    finally:
        if group.poll() is None:
            group.kill()
        group.wait(timeout=30)
