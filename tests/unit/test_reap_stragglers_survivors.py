"""Exact behaviour of `jobd.worker.job_worker._WorkloadRun.reap_stragglers`.

The nightly mutation run (#189) listed 32 surviving mutants of it. Its one
caller in the suite, `test_run_job_survivors.py`, replaces the whole method
with a recorder, so no test ran it: not which scope it resolves, not what it
hands `kill_scope`, not the INFO line for a scope that still held processes or
the ERROR line for a walk that failed, not the gate on `_REAPER_OK` and on a
job with no scope, and not the `/proc` sweep it runs afterwards (with which job
id and which tracked-PID set).

So every test here runs the real method on a real `_WorkloadRun`. Its three
collaborators are recorders that append to ONE ordered trace, so the order of
the calls and each call's arguments are compared whole, as are the log
records: taken by a handler of this file's own on `jobd.worker`, with
propagation off so pytest's capture handler never formats them (a broken log
call must fail the comparison here, not die of pytest re-raising a format
error), and compared as (logger, level, format string, arguments, rendered
message).

Every test that makes the method skip or fail something also runs it on the
input one step away that does the thing, in the same test.

One more test drives the real thing at the process boundary: a real `sleep`
child named in a `cgroup.procs` file that the real `kill_scope` reads, and a
real orphan reparented to this process that the real `/proc` sweep finds, and
reads back how each one ended.
"""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest

import jobd.worker.job_worker as jw
from jobd import subreaper
from tests.process_state import set_child_subreaper_bit

LOGGER = "jobd.worker"
JOB_ID = 7
SCOPE = "jobd-test-7.scope"

# The format strings the method logs, written out in full: they are the
# contract, so they are not rebuilt from the code under test.
REAPED_MSG = "job %s: cgroup-walk reaped %s surviving PID(s) in %s: %s"
ERROR_MSG = "job %s: cgroup-walk error for %s: %s"
# Logged by `_sweep_reparented_orphans_if_solo`, read only by the real test.
SWEEP_MSG = "job %s: subreaper /proc-sweep reaped %s reparented orphan PID(s): %s"

# A backstop for a wait on a state, never the wait itself.
_DEADLINE_S = 30.0


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.seen: list[tuple] = []

    def emit(self, record: logging.LogRecord) -> None:
        # A format string that does not fit its arguments is recorded, not
        # raised, so the comparison is what fails on it.
        try:
            rendered = record.getMessage()
        except Exception as e:
            rendered = f"<unformattable: {e!r}>"
        self.seen.append((record.name, record.levelno, record.msg, record.args, rendered))


@pytest.fixture
def records() -> Iterator[list[tuple]]:
    logger = logging.getLogger(LOGGER)
    handler = _Records()
    level, propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    try:
        yield handler.seen
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate


class _Rig:
    """Recorders for the three collaborators, all writing to one trace."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.trace: list[tuple] = []
        self.scope_path: Path | None = tmp_path / SCOPE
        self.reaped: list[int] = []
        self.resolve_error: BaseException | None = None
        self.kill_error: BaseException | None = None
        monkeypatch.setattr(jw, "_REAPER_OK", True)
        monkeypatch.setattr(jw._cgroup_walk, "resolve_user_scope_path", self._resolve)
        monkeypatch.setattr(jw._cgroup_walk, "kill_scope", self._kill)
        monkeypatch.setattr(jw, "_sweep_reparented_orphans_if_solo", self._sweep)

    def _resolve(self, *args, **kwargs):
        self.trace.append(("resolve", args, kwargs))
        if self.resolve_error is not None:
            raise self.resolve_error
        return self.scope_path

    def _kill(self, *args, **kwargs):
        self.trace.append(("kill_scope", args, kwargs))
        if self.kill_error is not None:
            raise self.kill_error
        return list(self.reaped)

    def _sweep(self, *args, **kwargs):
        self.trace.append(("sweep", args, kwargs))

    def take(self) -> list[tuple]:
        out, self.trace = self.trace, []
        return out


@pytest.fixture
def rig(monkeypatch, tmp_path) -> _Rig:
    return _Rig(monkeypatch, tmp_path)


def _run(scope_unit: str | None = SCOPE) -> jw._WorkloadRun:
    return jw._WorkloadRun(
        None,  # type: ignore[arg-type]  # the method never touches the client
        {"id": JOB_ID},
        None,  # type: ignore[arg-type]  # nor the process
        scope_unit,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )


def _sweep_call(tracked: set[int]) -> tuple:
    return ("sweep", (JOB_ID, tracked), {})


def test_a_scope_with_survivors_is_killed_logged_and_then_swept(rig, records):
    rig.reaped = [41, 42, 43]
    tracked = {5, 6}
    _run().reap_stragglers(tracked)

    trace = rig.take()
    assert trace == [
        ("resolve", (SCOPE,), {}),
        ("kill_scope", (rig.scope_path,), {}),
        _sweep_call({5, 6}),
    ]
    # The sweep gets the caller's own set, not a copy: it snapshots it under
    # `_tracked_pids_lock` itself.
    assert trace[2][1][1] is tracked
    assert records == [
        (
            LOGGER,
            logging.INFO,
            REAPED_MSG,
            (JOB_ID, 3, SCOPE, [41, 42, 43]),
            f"job {JOB_ID}: cgroup-walk reaped 3 surviving PID(s) in {SCOPE}: [41, 42, 43]",
        )
    ]


def test_an_empty_scope_is_not_logged_and_one_with_a_survivor_is(rig, records):
    rig.reaped = []
    _run().reap_stragglers({5})
    assert rig.take() == [
        ("resolve", (SCOPE,), {}),
        ("kill_scope", (rig.scope_path,), {}),
        _sweep_call({5}),
    ]
    assert records == []

    # Positive control, one PID away: a single survivor is logged.
    rig.reaped = [99]
    _run().reap_stragglers({5})
    assert rig.take() == [
        ("resolve", (SCOPE,), {}),
        ("kill_scope", (rig.scope_path,), {}),
        _sweep_call({5}),
    ]
    assert records == [
        (
            LOGGER,
            logging.INFO,
            REAPED_MSG,
            (JOB_ID, 1, SCOPE, [99]),
            f"job {JOB_ID}: cgroup-walk reaped 1 surviving PID(s) in {SCOPE}: [99]",
        )
    ]


def test_a_scope_that_does_not_resolve_is_not_killed_but_the_sweep_still_runs(rig, records):
    rig.scope_path = None
    rig.reaped = [41]  # would be logged if kill_scope were reached
    _run().reap_stragglers({5})
    assert rig.take() == [("resolve", (SCOPE,), {}), _sweep_call({5})]
    assert records == []

    # Positive control: the same run with a resolved scope kills it.
    rig.scope_path = Path("/nonexistent/for-the-recorder") / SCOPE
    _run().reap_stragglers({5})
    assert rig.take() == [
        ("resolve", (SCOPE,), {}),
        ("kill_scope", (rig.scope_path,), {}),
        _sweep_call({5}),
    ]
    assert [r[3] for r in records] == [(JOB_ID, 1, SCOPE, [41])]


def test_a_job_without_a_scope_skips_the_walk_but_is_still_swept(rig, records):
    rig.reaped = [41]
    _run(scope_unit=None).reap_stragglers({5})
    assert rig.take() == [_sweep_call({5})]
    assert records == []

    # Positive control: the same job with a scope is walked.
    _run(scope_unit=SCOPE).reap_stragglers({5})
    assert rig.take() == [
        ("resolve", (SCOPE,), {}),
        ("kill_scope", (rig.scope_path,), {}),
        _sweep_call({5}),
    ]
    assert len(records) == 1


def test_without_the_reaper_nothing_is_walked_or_swept(rig, records, monkeypatch):
    rig.reaped = [41]
    monkeypatch.setattr(jw, "_REAPER_OK", False)
    _run().reap_stragglers({5})
    _run(scope_unit=None).reap_stragglers({5})
    assert rig.take() == []
    assert records == []

    # Positive control: the reaper back on, the same two runs walk and sweep.
    monkeypatch.setattr(jw, "_REAPER_OK", True)
    _run().reap_stragglers({5})
    _run(scope_unit=None).reap_stragglers({5})
    assert rig.take() == [
        ("resolve", (SCOPE,), {}),
        ("kill_scope", (rig.scope_path,), {}),
        _sweep_call({5}),
        _sweep_call({5}),
    ]
    assert len(records) == 1


@pytest.mark.parametrize("where", ["resolve", "kill_scope"])
def test_a_failing_walk_is_logged_and_the_sweep_still_runs(rig, records, where):
    err = OSError(13, "a cgroup walk refusal")
    if where == "resolve":
        rig.resolve_error = err
        expected = [("resolve", (SCOPE,), {}), _sweep_call({5})]
    else:
        rig.kill_error = err
        expected = [
            ("resolve", (SCOPE,), {}),
            ("kill_scope", (rig.scope_path,), {}),
            _sweep_call({5}),
        ]
    rig.reaped = [41]
    _run().reap_stragglers({5})

    assert rig.take() == expected
    # OSError compares by identity, so this is the very exception raised.
    assert records == [
        (
            LOGGER,
            logging.ERROR,
            ERROR_MSG,
            (JOB_ID, SCOPE, err),
            f"job {JOB_ID}: cgroup-walk error for {SCOPE}: [Errno 13] a cgroup walk refusal",
        )
    ]

    # Positive control: the same rig with the walk working logs the reap.
    records.clear()
    rig.resolve_error = rig.kill_error = None
    _run().reap_stragglers({5})
    assert rig.take() == [
        ("resolve", (SCOPE,), {}),
        ("kill_scope", (rig.scope_path,), {}),
        _sweep_call({5}),
    ]
    assert [r[:4] for r in records] == [
        (LOGGER, logging.INFO, REAPED_MSG, (JOB_ID, 1, SCOPE, [41]))
    ]


# --- the real thing ------------------------------------------------------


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
    got = _stat(pid)
    assert got is not None and got[1] == os.getpid(), f"orphan {pid} not reparented here: {got}"
    return pid


@pytest.mark.skipif(sys.platform != "linux", reason="subreaper and /proc are Linux-only")
def test_real_scope_kill_and_real_orphan_sweep(monkeypatch, tmp_path, records):
    """The real `kill_scope` and the real `/proc` sweep, on real processes.

    `/sys/fs/cgroup` is the kernel's and a test cannot make a scope there, so
    only `resolve_user_scope_path` is replaced, by a lookup that answers for
    this job's unit alone with a directory whose `cgroup.procs` names a real
    child. Everything after it is the real code: the read of that file, the
    SIGKILL, the `/proc` scan for this process's children, their SIGTERM and
    the `waitpid` that reaps them.
    """
    set_child_subreaper_bit(1)  # conftest's autouse fixture puts the bit back
    # Children this process already had (from other tests) are left alone:
    # they go in the tracked set, as a job's own PIDs would.
    already = set(subreaper.sweep_reparented_orphans(set()))

    in_scope = subprocess.Popen(["sleep", "60"], stdin=subprocess.DEVNULL)
    orphan = _orphan()
    try:
        scope_dir = tmp_path / SCOPE
        scope_dir.mkdir()
        (scope_dir / "cgroup.procs").write_text(f"{in_scope.pid}\n")
        asked: list[str] = []

        def resolve(unit: str) -> Path | None:
            asked.append(unit)
            return scope_dir if unit == SCOPE else None

        def sleep(seconds: float) -> None:
            # What the sweep's escalation sleep stands in for: the orphan
            # SIGTERM was sent to has died.
            slept.append(seconds)
            _wait_for_state(orphan, "Z")

        slept: list[float] = []
        monkeypatch.setattr(jw, "_REAPER_OK", True)
        monkeypatch.setattr(jw, "_in_flight", {JOB_ID: {}})
        monkeypatch.setattr(jw._cgroup_walk, "resolve_user_scope_path", resolve)
        # The sweep's own `time` only: patching `time.sleep` itself would also
        # replace the sleep `Popen.wait(timeout=...)` polls with.
        monkeypatch.setattr(subreaper, "time", SimpleNamespace(sleep=sleep))

        # The workload's own PID is tracked; the orphan is not.
        tracked = already | {in_scope.pid}
        _run().reap_stragglers(tracked)

        assert asked == [SCOPE]
        # The process in the scope got the SIGKILL (it is tracked, so the
        # sweep left it to its parent) ...
        _wait_for_state(in_scope.pid, "Z")
        assert in_scope.wait() == -signal.SIGKILL
        # ... and the untracked orphan was SIGTERMed and reaped by the sweep.
        assert slept == [5.0]
        assert _stat(orphan) is None
        assert records == [
            (
                LOGGER,
                logging.INFO,
                REAPED_MSG,
                (JOB_ID, 1, SCOPE, [in_scope.pid]),
                f"job {JOB_ID}: cgroup-walk reaped 1 surviving PID(s) in {SCOPE}: [{in_scope.pid}]",
            ),
            (
                LOGGER,
                logging.INFO,
                SWEEP_MSG,
                (JOB_ID, 1, [orphan]),
                f"job {JOB_ID}: subreaper /proc-sweep reaped 1 reparented orphan PID(s): [{orphan}]",
            ),
        ]
    finally:
        for pid in (in_scope.pid, orphan):
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
        in_scope.wait()  # SIGKILLed just above, so this returns
        with contextlib.suppress(ChildProcessError):
            os.waitpid(orphan, 0)
