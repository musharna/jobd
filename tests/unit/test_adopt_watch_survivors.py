"""Exact behaviour of `jobd.worker.adopt.watch`.

The nightly mutation run (#189) listed 21 surviving mutants of it. Its tests
(`tests/test_adopt.py`, `test_adopt_watch_high_fd.py`) drive real processes on
the real clock and read the outcome, so what each wait asks for (the 2 s
default interval, the milliseconds handed to `poll`), the defaults themselves,
the exact moment the cancel grace runs out, that SIGKILL is sent once, and
both log lines went unobserved.

So here the module gets a world of its own: `os`, `procident`, `select`,
`signal` and `time` are replaced on `adopt` only (never the real modules'
attributes), the adopted process is a model that lives until a set time or
until a signal it does not ignore reaches it, and the clock moves only when
the watch waits. Every call into that world goes onto ONE ordered trace that
is compared whole, as are the outcome and the log records (taken by a
handler of this file's own with propagation off, so a broken log call fails
the comparison, not pytest's capture handler). A step budget turns a mutant
that loops for ever into a failure instead of a hang.

The real thing (a real pidfd, a real `/proc` poll, real SIGTERM and SIGKILL
reaching real processes) is driven by `tests/test_adopt.py` and
`test_adopt_watch_high_fd.py`; the last test here runs the defaults once on a
real process too.
"""

from __future__ import annotations

import logging
import select
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator
from types import SimpleNamespace

import pytest

from jobd import procident
from jobd.worker import adopt

PID = 4242
TICKS = 100
UID = 1000
FD = 9
LOGGER = "jobd.worker"

# The two format strings `watch` logs, written out: they are the contract.
SIGTERM_MSG = "adopted pid %s: cancel requested, sending SIGTERM"
SIGKILL_MSG = "adopted pid %s: cancel grace %ss expired, SIGKILL"

ORPHANED = adopt.AdoptOutcome("orphaned", "adopted_exit_unobserved")
CANCELLED = adopt.AdoptOutcome("cancelled", None)

# what `_verify` reads before any watching
VERIFIED = [("read_stat", PID), ("read_owner_uid", PID), ("getuid",)]
PIDFD_SETUP = [("pidfd_open", PID), *VERIFIED, ("select.poll",), ("register", FD, select.POLLIN)]
PROC_SETUP = VERIFIED


class _Runaway(AssertionError):
    pass


class _World:
    """The adopted process, the clock and the stop event, as `watch` sees them."""

    BUDGET = 200

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.trace: list[tuple] = []
        self.now = 0.0
        self.dies_at: float | None = None  # a natural exit, at this clock reading
        self.dead = False
        self.ignores: set[signal.Signals] = set()
        self.vanish_on_signal = False  # exits just before a signal lands
        self.start_ticks = TICKS
        self.stop_at: float | None = None
        self.answers: list[str | None] = []  # what poll_signal returns, in turn
        self.queries = 0  # untraced reads (stop.is_set, time.monotonic), also budgeted
        self.stop = SimpleNamespace(is_set=self._stop_is_set, wait=self._wait)
        monkeypatch.setattr(
            adopt,
            "os",
            SimpleNamespace(
                pidfd_open=self._pidfd_open, getuid=self._getuid, kill=self._kill, close=self._close
            ),
        )
        monkeypatch.setattr(
            adopt,
            "procident",
            SimpleNamespace(
                read_stat=self._read_stat,
                read_owner_uid=self._read_owner_uid,
                is_same_live_process=self._is_same_live_process,
            ),
        )
        monkeypatch.setattr(
            adopt, "select", SimpleNamespace(poll=self._new_poll, POLLIN=select.POLLIN)
        )
        monkeypatch.setattr(
            adopt,
            "signal",
            SimpleNamespace(
                SIGTERM=signal.SIGTERM,
                SIGKILL=signal.SIGKILL,
                pidfd_send_signal=self._pidfd_send_signal,
            ),
        )
        monkeypatch.setattr(adopt, "time", SimpleNamespace(monotonic=self._monotonic))

    # ---------------------------------------------------------------- model

    def _step(self, *entry) -> None:
        self.trace.append(entry)
        if len(self.trace) > self.BUDGET:
            raise _Runaway(f"watch never returned: {self.trace[-6:]}")

    def _query(self) -> None:
        # a loop that reads the clock or the stop flag but calls nothing else
        # never reaches _step: it is cut off here
        self.queries += 1
        if self.queries > 10 * self.BUDGET:
            raise _Runaway(f"watch spins without waiting: {self.trace[-6:]}")

    def alive(self) -> bool:
        return not self.dead and (self.dies_at is None or self.now < self.dies_at)

    def _deliver(self, sig) -> None:
        if self.vanish_on_signal:
            self.dead = True
            raise ProcessLookupError(3, "No such process")
        if sig not in self.ignores:
            self.dead = True

    # ---------------------------------------------------------------- fakes

    def _pidfd_open(self, *args):
        self._step("pidfd_open", *args)
        return FD

    def _getuid(self, *args):
        self._step("getuid", *args)
        return UID

    def _read_stat(self, *args):
        self._step("read_stat", *args)
        return procident.ProcStat(start_ticks=self.start_ticks, state="S")

    def _read_owner_uid(self, *args):
        self._step("read_owner_uid", *args)
        return UID

    def _is_same_live_process(self, *args):
        self._step("is_same_live_process", *args)
        return self.alive()

    def _new_poll(self, *args):
        self._step("select.poll", *args)
        return SimpleNamespace(register=self._register, poll=self._poll)

    def _register(self, *args):
        self._step("register", *args)

    def _poll(self, *args):
        self._step("poll", *args)
        (ms,) = args
        self.now += ms / 1000
        return [] if self.alive() else [(FD, select.POLLIN)]

    def _is_set(self) -> bool:
        return self.stop_at is not None and self.now >= self.stop_at

    def _stop_is_set(self) -> bool:
        self._query()
        return self._is_set()

    def _monotonic(self) -> float:
        self._query()
        return self.now

    def _wait(self, *args):
        self._step("stop.wait", *args)
        if not self._is_set():
            (s,) = args
            self.now += s
        return self._is_set()

    def _pidfd_send_signal(self, *args):
        self._step("pidfd_send_signal", *args)
        self._deliver(args[1])

    def _kill(self, *args):
        self._step("kill", *args)
        self._deliver(args[1])

    def _close(self, *args):
        self._step("close", *args)

    def poll_signal(self, *args):
        self._step("poll_signal", *args)
        return self.answers.pop(0) if self.answers else None

    def watch(self, **kw):
        kw.setdefault("grace_s", 30.0)
        return adopt.watch(PID, TICKS, poll_signal=self.poll_signal, stop=self.stop, **kw)


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.seen: list[tuple] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            rendered = record.getMessage()
        except Exception as e:  # recorded, so the comparison is what fails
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


@pytest.fixture
def world(monkeypatch) -> _World:
    return _World(monkeypatch)


def _pidfd_look(answer: str | None = "poll_signal") -> list[tuple]:
    """One pass of the loop on a pidfd while the process lives: a 2 s wait,
    then (unless a cancel is already pending) the broker is asked."""
    return [("poll", 2000.0)] + ([("poll_signal",)] if answer else [])


def _proc_look(answer: str | None = "poll_signal") -> list[tuple]:
    """The same pass where there is no pidfd: a look at /proc, a 2 s wait."""
    return [("is_same_live_process", PID, TICKS), ("stop.wait", 2.0)] + (
        [("poll_signal",)] if answer else []
    )


SIGTERM_RECORD = (
    LOGGER,
    logging.INFO,
    SIGTERM_MSG,
    (PID,),
    "adopted pid 4242: cancel requested, sending SIGTERM",
)


def _sigkill_record(grace: float) -> tuple:
    return (
        LOGGER,
        logging.WARNING,
        SIGKILL_MSG,
        (PID, grace),
        f"adopted pid 4242: cancel grace {grace}s expired, SIGKILL",
    )


# ----------------------------------------------------------- a natural exit


def test_by_default_it_waits_on_a_pidfd_2s_at_a_time_and_reports_an_exit_as_orphaned(
    world, records
):
    world.dies_at = 5.0
    # neither interval_s nor use_pidfd given: the defaults are under test
    assert world.watch() == ORPHANED
    assert world.trace == [
        *PIDFD_SETUP,
        *_pidfd_look(),  # t=2
        *_pidfd_look(),  # t=4
        ("poll", 2000.0),  # t=6: exited
        ("close", FD),
    ]
    assert world.now == 6.0
    assert records == []


def test_without_a_pidfd_it_looks_at_proc_and_waits_on_stop_2s_at_a_time(world, records):
    world.dies_at = 5.0
    assert world.watch(use_pidfd=False) == ORPHANED
    assert world.trace == [
        *PROC_SETUP,
        *_proc_look(),  # t=0 alive, wait to 2
        *_proc_look(),  # t=2 alive, wait to 4
        *_proc_look(),  # t=4 alive, wait to 6
        ("is_same_live_process", PID, TICKS),  # t=6: gone
    ]
    assert records == []


@pytest.mark.parametrize("use_pidfd", [True, False], ids=["pidfd", "proc-poll"])
def test_the_interval_given_is_the_wait_each_pass_asks_for(world, use_pidfd):
    world.dies_at = 1.0
    assert world.watch(use_pidfd=use_pidfd, interval_s=0.25) == ORPHANED
    if use_pidfd:
        poll = [("poll", 250.0), ("poll_signal",)]
        assert world.trace == [*PIDFD_SETUP, *poll * 3, ("poll", 250.0), ("close", FD)]
    else:
        look = [("is_same_live_process", PID, TICKS), ("stop.wait", 0.25), ("poll_signal",)]
        assert world.trace == [*PROC_SETUP, *look * 4, ("is_same_live_process", PID, TICKS)]
    assert world.now == 1.0


# ----------------------------------------------------------------- cancel


@pytest.mark.parametrize("use_pidfd", [True, False], ids=["pidfd", "proc-poll"])
def test_only_cancel_sends_sigterm_and_the_exit_after_it_is_cancelled(world, records, use_pidfd):
    world.answers = [None, "preempt", "CANCEL", "cancel"]
    assert world.watch(use_pidfd=use_pidfd) == CANCELLED
    if use_pidfd:
        assert world.trace == [
            *PIDFD_SETUP,
            *_pidfd_look() * 4,  # None, preempt, CANCEL: nothing sent; then cancel
            ("pidfd_send_signal", FD, signal.SIGTERM),
            ("poll", 2000.0),  # exited
            ("close", FD),
        ]
    else:
        assert world.trace == [
            *PROC_SETUP,
            *_proc_look() * 4,
            ("is_same_live_process", PID, TICKS),  # the look right before the signal
            ("kill", PID, signal.SIGTERM),
            ("is_same_live_process", PID, TICKS),  # exited
        ]
    assert records == [SIGTERM_RECORD]


@pytest.mark.parametrize("use_pidfd", [True, False], ids=["pidfd", "proc-poll"])
def test_sigkill_goes_out_the_moment_the_grace_runs_out_and_not_before(world, records, use_pidfd):
    world.ignores = {signal.SIGTERM}
    world.answers = ["cancel"]
    # cancel at t=2, grace 4: kill_at = 6. The look at t=4 is inside the grace,
    # the one at exactly t=6 is not.
    assert world.watch(use_pidfd=use_pidfd, grace_s=4.0) == CANCELLED
    if use_pidfd:
        assert world.trace == [
            *PIDFD_SETUP,
            *_pidfd_look(),  # t=2: cancel
            ("pidfd_send_signal", FD, signal.SIGTERM),
            ("poll", 2000.0),  # t=4: inside the grace, the broker is not asked again
            ("poll", 2000.0),  # t=6: the grace is over
            ("pidfd_send_signal", FD, signal.SIGKILL),
            ("poll", 2000.0),  # t=8: exited
            ("close", FD),
        ]
    else:
        same = ("is_same_live_process", PID, TICKS)
        assert world.trace == [
            *PROC_SETUP,
            *_proc_look(),  # t=0 -> 2: cancel
            same,
            ("kill", PID, signal.SIGTERM),
            *_proc_look(answer=None),  # t=2 -> 4
            *_proc_look(answer=None),  # t=4 -> 6
            same,
            ("kill", PID, signal.SIGKILL),
            same,  # exited
        ]
    assert world.now == (8.0 if use_pidfd else 6.0)
    assert records == [SIGTERM_RECORD, _sigkill_record(4.0)]


def test_sigkill_is_sent_once_however_long_the_process_takes_to_go(world, records):
    # stuck in uninterruptible sleep: neither signal ends it before t=13
    world.ignores = {signal.SIGTERM, signal.SIGKILL}
    world.dies_at = 13.0
    world.answers = ["cancel"]
    assert world.watch(grace_s=3.0) == CANCELLED
    assert world.trace == [
        *PIDFD_SETUP,
        *_pidfd_look(),  # t=2: cancel, kill_at = 5
        ("pidfd_send_signal", FD, signal.SIGTERM),
        ("poll", 2000.0),  # t=4
        ("poll", 2000.0),  # t=6
        ("pidfd_send_signal", FD, signal.SIGKILL),
        ("poll", 2000.0),  # t=8
        ("poll", 2000.0),  # t=10
        ("poll", 2000.0),  # t=12
        ("poll", 2000.0),  # t=14: exited
        ("close", FD),
    ]
    assert records == [SIGTERM_RECORD, _sigkill_record(3.0)]


@pytest.mark.parametrize("use_pidfd", [True, False], ids=["pidfd", "proc-poll"])
def test_a_process_that_exits_just_before_the_signal_is_not_signalled_twice(
    world, records, use_pidfd
):
    """pidfd: the kernel answers ESRCH, which is swallowed. /proc: the look
    right before the signal finds it gone and nothing is sent at all."""
    if use_pidfd:
        world.vanish_on_signal = True
    else:
        world.dies_at = 2.0  # gone by the look that precedes the kill
    world.answers = ["cancel"]
    assert world.watch(use_pidfd=use_pidfd) == CANCELLED
    if use_pidfd:
        assert world.trace == [
            *PIDFD_SETUP,
            *_pidfd_look(),
            ("pidfd_send_signal", FD, signal.SIGTERM),
            ("poll", 2000.0),
            ("close", FD),
        ]
    else:
        same = ("is_same_live_process", PID, TICKS)
        assert world.trace == [*PROC_SETUP, *_proc_look(), same, same]
    assert records == [SIGTERM_RECORD]


# ------------------------------------------------------------------- stop


@pytest.mark.parametrize("use_pidfd", [True, False], ids=["pidfd", "proc-poll"])
def test_a_stopping_worker_ends_the_watch_with_nothing_sent_or_reported(world, records, use_pidfd):
    world.stop_at = 4.0  # the process itself lives on
    assert world.watch(use_pidfd=use_pidfd) is None
    if use_pidfd:
        # t=2 not stopping: the broker is asked; t=4 stopping: it is not
        assert world.trace == [*PIDFD_SETUP, *_pidfd_look(), ("poll", 2000.0), ("close", FD)]
    else:
        assert world.trace == [
            *PROC_SETUP,
            *_proc_look(),
            ("is_same_live_process", PID, TICKS),
            ("stop.wait", 2.0),
        ]
    assert world.alive() and records == []


# ---------------------------------------------------------------- refusal


@pytest.mark.parametrize("use_pidfd", [True, False], ids=["pidfd", "proc-poll"])
def test_a_refused_pid_is_never_watched_and_its_pidfd_is_closed(world, records, use_pidfd):
    world.start_ticks = TICKS + 1  # the PID now names another process
    with pytest.raises(adopt.AdoptRefused) as ei:
        world.watch(use_pidfd=use_pidfd)
    assert ei.value.reason == "adopt_pid_mismatch"
    assert world.trace == (
        [("pidfd_open", PID), ("read_stat", PID), ("close", FD)]
        if use_pidfd
        else [("read_stat", PID)]
    )

    # positive control: the process the user named is watched to its exit
    world.trace.clear()
    world.start_ticks = TICKS
    world.dies_at = 1.0
    assert world.watch(use_pidfd=use_pidfd) == ORPHANED
    assert world.trace == (
        [*PIDFD_SETUP, ("poll", 2000.0), ("close", FD)]
        if use_pidfd
        else [*PROC_SETUP, *_proc_look(), ("is_same_live_process", PID, TICKS)]
    )
    assert records == []


# ------------------------------------------------------------ real process


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="adoption is Linux-only (/proc)")
def test_the_defaults_on_a_real_process():
    """No fakes: watch() with only the required arguments on a real child,
    cancelled on its first look (after one default 2 s wait). It dies of the
    SIGTERM and is reported cancelled."""
    proc = subprocess.Popen(["sleep", "30"])
    try:
        st = procident.read_stat(proc.pid)
        assert st is not None
        asked = 0

        def poll_signal():
            nonlocal asked
            asked += 1
            return "cancel"

        box: dict = {}
        t = threading.Thread(
            target=lambda: box.update(
                outcome=adopt.watch(
                    proc.pid,
                    st.start_ticks,
                    poll_signal=poll_signal,
                    stop=threading.Event(),
                    grace_s=30.0,
                )
            ),
            daemon=True,
        )
        t.start()
        assert proc.wait(timeout=30) == -signal.SIGTERM
        t.join(timeout=30)
        assert box == {"outcome": CANCELLED} and asked == 1
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
