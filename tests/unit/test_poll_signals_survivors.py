"""Exact behaviour of `jobd.worker.job_worker._WorkloadRun.poll_signals`.

The nightly mutation run (#189) listed 23 surviving mutants of it. The tests
that reach it run it on a thread beside a real or stub workload and read the
outcome only coarsely (the job ended, a timer exists), on a real clock that
starts at an arbitrary instant, with the logger at its default. So nothing
observed:

- where each of the three watchdogs trips: `>` against `>=` at the threshold,
  `now - start` against `now + start` (a real monotonic clock is large, so
  every elapsed check looked like it passed);
- the threshold each watchdog hands `_watchdog_kill` (it reaches the broker as
  `threshold_s` in the `watchdog_fired` event), and the arguments of each
  WARNING line;
- the GET /signal's own timeout, and the grace a broker signal gets: 60 s for
  a cancel whatever the job's checkpoint grace, the checkpoint grace for a
  preempt, and 60 s for a preempt on a job without one.

So every test here drives the real method, one iteration at a time, on a rig
that records everything it touches: the clock is a script of instants, one per
iteration, and the stop event ends the loop when the script runs out, so the
number of iterations is decided by the test, not by a timer. The broker is a
recorder of every GET and POST, keyword arguments included. The workload is a
recorder of the signals it is sent, and `threading.Timer` a recorder of the
SIGKILL escalation it would arm (none is started). Log records are taken by a
handler of this file's own, with propagation to the root off, and compared
whole: pytest's capture handler re-raises a format error that production's
logging only prints, so a mutant that broke a log call would otherwise die of
that error instead of the comparison.

Each test that shows a watchdog or a signal NOT acting also runs the loop for
several iterations and shows that it went on polling, and each test of a
refusal (a signal that is not acted on, a broker error) ends with one that is
acted on in the same loop.

Two more tests run the method against the real broker app, in-process: a
cancel and a preempt set through its own routes and read back by the method,
and a watchdog event that lands in its events log.
"""

from __future__ import annotations

import json
import logging
import signal
import time
from collections.abc import Iterator
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

import jobd.worker.job_worker as jw

LOGGER = "jobd.worker"
JOB_ID = 3141
HOST = "poll-test-host"
PROJECT = "project-p"

# The broker clock: job start and the last log byte, chosen so that `now + x`
# and `now - x` are far apart.
START = 1000.0

# The format strings the method logs, written out in full: they are the
# contract, so they are not rebuilt from the code under test.
WALL_MSG = "job %s: max_wall_s=%ss exceeded, killing"
FIRST_MSG = "job %s: no output within first_output_timeout_s=%ss of start, killing"
IDLE_MSG = "job %s: no output for %.0fs (idle_timeout_s=%s), killing"
UNANSWERED_MSG = (
    "job %s: GET /signal got no answer (%s); polling on, and a cancel "
    "or preempt waits until it is answered"
)
ANSWERED_AGAIN_MSG = "job %s: GET /signal answered again after %d failed poll(s)"
UNREADABLE_MSG = (
    "job %s: GET /signal answered but its reply could not be acted on; "
    "a pending cancel or preempt may be going unheard"
)

SIGNAL_GET = (f"/jobs/{JOB_ID}/signal", {"timeout": 5.0})
# Not 60: a watchdog kill's grace is WATCHDOG_KILL_GRACE_S, a broker signal's
# is 60 or the checkpoint grace, and the test must tell them apart.
WATCHDOG_GRACE = 7.0


# --- rig -------------------------------------------------------------------


class _Resp:
    def __init__(self, status_code: int, body: object = None, *, bad_json: bool = False):
        self.status_code = status_code
        self._body = body
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise json.JSONDecodeError("Expecting value", "<html>", 0)
        return self._body


class _Broker:
    """Records every request whole; answers GET /signal from a script, one
    reply (or exception) per GET, and `{"signal": None}` once it runs out."""

    def __init__(self, replies: list | None = None):
        self.replies = list(replies or [])
        self.gets: list[tuple[str, dict]] = []
        self.posts: list[tuple[str, dict]] = []

    def get(self, path, **kw):
        self.gets.append((path, kw))
        reply = self.replies.pop(0) if self.replies else _Resp(200, {"signal": None})
        if isinstance(reply, BaseException):
            raise reply
        return reply

    def post(self, path, **kw):
        self.posts.append((path, kw))
        return _Resp(204)


class _Proc:
    pid = 424242

    def __init__(self):
        self.sent: list[int] = []

    def send_signal(self, sig):
        self.sent.append(sig)

    def poll(self):
        return None


class _Timer:
    """threading.Timer as initiate_termination uses it, recorded, not run."""

    made: list[_Timer] = []

    def __init__(self, interval, function):
        self.interval = interval
        self.function = function
        self.started = False
        _Timer.made.append(self)

    def start(self):
        self.started = True

    def cancel(self):
        pass


class _Loop:
    """The clock and the stop event together. `times[i]` is what
    time.monotonic() reads in iteration i; the wait at the end of iteration i
    moves to i + 1, and the stop event reads set once the script is used up.
    `on_wait` runs inside each wait (the real-broker tests change the broker
    there, as another session would while the worker sleeps)."""

    def __init__(self, times: list[float], on_wait=None):
        self.times = times
        self.i = 0
        self.waits: list[object] = []
        self.on_wait = on_wait

    def monotonic(self) -> float:
        return self.times[self.i]

    def is_set(self) -> bool:
        return self.i >= len(self.times)

    def wait(self, timeout=None):
        self.waits.append(timeout)
        if self.on_wait is not None:
            self.on_wait(self.i)
        self.i += 1
        return self.is_set()


@pytest.fixture
def records() -> Iterator[list[logging.LogRecord]]:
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
    return [(r.name, r.levelno, r.msg, r.args) for r in records]


@pytest.fixture(autouse=True)
def _rig(monkeypatch):
    monkeypatch.setenv("JOBD_WORKER_HOST", HOST)
    monkeypatch.delenv("JOBD_WORKER_FIRST_OUTPUT_TIMEOUT_S", raising=False)
    monkeypatch.setattr(jw, "WATCHDOG_KILL_GRACE_S", WATCHDOG_GRACE)
    monkeypatch.setattr(jw.threading, "Timer", _Timer)
    _Timer.made = []


def _run(
    monkeypatch,
    client,
    times: list[float],
    *,
    max_wall_s=None,
    idle_timeout_s=None,
    first_output_timeout_s=None,
    checkpoint_grace_s=None,
    stdout_closed=False,
    first_output_landed=False,
    last_log=START,
    on_wait=None,
    before=None,
):
    """Build a run, drive poll_signals over `times`, return (run, loop).
    `before(run)` runs on the built run just before the poll starts."""
    _Timer.made = []
    # A second run in one test is built on the real clock, not the last script.
    monkeypatch.setattr(jw, "time", time)
    proc = _Proc()
    run = jw._WorkloadRun(
        client,
        {"id": JOB_ID, "project": PROJECT},
        proc,
        None,
        checkpoint_grace_s=checkpoint_grace_s,
        max_wall_s=max_wall_s,
        idle_timeout_s=idle_timeout_s,
    )
    run.job_started = START
    run.last_log_monotonic = last_log
    run.first_output_timeout_s = first_output_timeout_s
    run.stdout_closed = stdout_closed
    run.first_output_landed = first_output_landed
    loop = _Loop(times, on_wait)
    run.stop_signal = loop
    monkeypatch.setattr(jw, "time", SimpleNamespace(monotonic=loop.monotonic))
    if before is not None:
        before(run)
    assert run.poll_signals() is None
    return run, loop


def _killed(run, kind, reason, grace) -> None:
    """The run went down the termination path once: SIGTERM, one timer."""
    assert run.got_signal == kind
    assert run.termination_reason == reason
    assert run.termination_initiated.is_set()
    assert run.proc.sent == [signal.SIGTERM]
    assert [(t.interval, t.started) for t in _Timer.made] == [(grace, True)]
    assert run.kill_timers == _Timer.made


def _untouched(run) -> None:
    assert run.got_signal is None
    assert run.termination_reason is None
    assert not run.termination_initiated.is_set()
    assert run.proc.sent == []
    assert _Timer.made == []


def _watchdog_post(reason: str, threshold) -> tuple[str, dict]:
    return (
        "/events",
        {
            "json": {
                "source": "worker",
                "event": "watchdog_fired",
                "payload": {"host": HOST, "reason": reason, "threshold_s": threshold},
                "job_id": JOB_ID,
                "project": PROJECT,
            },
            "timeout": 2.0,
        },
    )


# --- nothing armed ---------------------------------------------------------


def test_with_no_watchdog_armed_it_polls_the_signal_once_per_interval_until_stopped(
    monkeypatch, records
):
    broker = _Broker()
    run, loop = _run(monkeypatch, broker, [START, START + 1e6, START + 2e6])

    assert broker.gets == [SIGNAL_GET] * 3
    assert loop.waits == [jw.SIGNAL_POLL_INTERVAL_S] * 3 == [2.0] * 3
    assert broker.posts == []
    assert records == []
    _untouched(run)

    # The same rig with a cancel in the third reply: it is acted on.
    broker = _Broker([_Resp(200, {"signal": None})] * 2 + [_Resp(200, {"signal": "cancel"})])
    run, loop = _run(monkeypatch, broker, [START, START + 1e6, START + 2e6])

    assert broker.gets == [SIGNAL_GET] * 3
    assert loop.waits == [2.0] * 2
    _killed(run, "cancel", None, 60)


def test_a_stop_set_before_the_first_iteration_polls_nothing(monkeypatch, records):
    broker = _Broker([_Resp(200, {"signal": "cancel"})])
    run, loop = _run(monkeypatch, broker, [])

    assert broker.gets == []
    assert loop.waits == []
    _untouched(run)

    # One iteration on the same broker: the cancel it holds is read and acted on.
    run, loop = _run(monkeypatch, broker, [START])

    assert broker.gets == [SIGNAL_GET]
    _killed(run, "cancel", None, 60)


# --- wall clock ------------------------------------------------------------


def test_the_wall_cap_trips_strictly_after_max_wall_s(monkeypatch, records):
    broker = _Broker()
    # Exactly at the cap: not yet. Half a second past: killed.
    run, loop = _run(monkeypatch, broker, [START + 10, START + 10.5, START + 99], max_wall_s=10)

    assert broker.gets == [SIGNAL_GET]  # the first iteration only
    assert loop.waits == [2.0]  # and it returned instead of waiting again
    assert broker.posts == [_watchdog_post("wall_timeout", 10)]
    assert _whole(records) == [(LOGGER, logging.WARNING, WALL_MSG, (JOB_ID, 10))]
    _killed(run, "cancel", "wall_timeout", WATCHDOG_GRACE)


def test_the_wall_cap_trips_on_a_job_that_is_still_talking(monkeypatch, records):
    """Output does not hold the wall cap off: idle and first-output are both
    satisfied (the last byte is now), and the cap still trips."""
    broker = _Broker()
    run, _ = _run(
        monkeypatch,
        broker,
        [START + 600.25],
        max_wall_s=600,
        idle_timeout_s=30,
        first_output_timeout_s=30,
        first_output_landed=True,
        last_log=START + 600.25,
    )

    assert broker.gets == []
    assert broker.posts == [_watchdog_post("wall_timeout", 600)]
    assert _whole(records) == [(LOGGER, logging.WARNING, WALL_MSG, (JOB_ID, 600))]
    _killed(run, "cancel", "wall_timeout", WATCHDOG_GRACE)


def test_the_wall_cap_is_checked_first_when_every_watchdog_is_due(monkeypatch, records):
    broker = _Broker()
    run, _ = _run(
        monkeypatch,
        broker,
        [START + 500],
        max_wall_s=100,
        idle_timeout_s=100,
        first_output_timeout_s=100,
    )

    assert broker.posts == [_watchdog_post("wall_timeout", 100)]
    assert _whole(records) == [(LOGGER, logging.WARNING, WALL_MSG, (JOB_ID, 100))]
    _killed(run, "cancel", "wall_timeout", WATCHDOG_GRACE)


def test_the_wall_cap_still_trips_after_stdout_closes(monkeypatch, records):
    broker = _Broker()
    run, loop = _run(
        monkeypatch, broker, [START + 5, START + 11], max_wall_s=10, stdout_closed=True
    )

    assert broker.gets == [SIGNAL_GET]
    assert loop.waits == [2.0]
    assert broker.posts == [_watchdog_post("wall_timeout", 10)]
    _killed(run, "cancel", "wall_timeout", WATCHDOG_GRACE)


# --- first output ----------------------------------------------------------


def test_the_first_output_watchdog_trips_strictly_after_its_timeout(monkeypatch, records):
    broker = _Broker()
    run, loop = _run(
        monkeypatch, broker, [START + 30, START + 30.5, START + 99], first_output_timeout_s=30
    )

    assert broker.gets == [SIGNAL_GET]
    assert loop.waits == [2.0]
    assert broker.posts == [_watchdog_post("first_output_timeout", 30)]
    assert _whole(records) == [(LOGGER, logging.WARNING, FIRST_MSG, (JOB_ID, 30))]
    _killed(run, "cancel", "first_output_timeout", WATCHDOG_GRACE)


@pytest.mark.parametrize(
    ("closed", "landed"),
    [(True, False), (False, True), (True, True)],
    ids=["stdout-closed", "output-landed", "both"],
)
def test_the_first_output_watchdog_stands_down_once_output_landed_or_stdout_closed(
    monkeypatch, records, closed, landed
):
    """Long past the timeout, it keeps polling; the cancel that comes in the
    third reply is honoured, so the loop was alive the whole time."""
    broker = _Broker([_Resp(200, {"signal": None}), _Resp(200, {"signal": None})])
    broker.replies.append(_Resp(200, {"signal": "cancel"}))
    run, loop = _run(
        monkeypatch,
        broker,
        [START + 31, START + 1e4, START + 1e5, START + 1e6],
        first_output_timeout_s=30,
        stdout_closed=closed,
        first_output_landed=landed,
    )

    assert broker.gets == [SIGNAL_GET] * 3
    assert loop.waits == [2.0, 2.0]
    assert broker.posts == []
    assert records == []
    _killed(run, "cancel", None, 60)


def test_the_first_output_watchdog_on_its_own_trips_with_stdout_open_and_no_output(
    monkeypatch, records
):
    """The positive control for the stand-down test above, on its rig."""
    broker = _Broker()
    run, _ = _run(monkeypatch, broker, [START + 31], first_output_timeout_s=30)

    assert broker.posts == [_watchdog_post("first_output_timeout", 30)]
    _killed(run, "cancel", "first_output_timeout", WATCHDOG_GRACE)


# --- idle ------------------------------------------------------------------


def test_the_idle_watchdog_trips_strictly_after_idle_timeout_of_silence(monkeypatch, records):
    broker = _Broker()
    last = START + 5
    # 20 s of silence exactly: not yet. 20.5 s: killed.
    run, loop = _run(
        monkeypatch,
        broker,
        [last + 20, last + 20.5, last + 99],
        idle_timeout_s=20,
        last_log=last,
    )

    assert broker.gets == [SIGNAL_GET]
    assert loop.waits == [2.0]
    assert broker.posts == [_watchdog_post("idle_timeout", 20)]
    assert _whole(records) == [(LOGGER, logging.WARNING, IDLE_MSG, (JOB_ID, 20.5, 20))]
    assert (
        records[0].getMessage() == f"job {JOB_ID}: no output for 20s (idle_timeout_s=20), killing"
    )
    _killed(run, "cancel", "idle_timeout", WATCHDOG_GRACE)


def test_the_idle_watchdog_stands_down_once_stdout_closes(monkeypatch, records):
    broker = _Broker([_Resp(200, {"signal": None}), _Resp(200, {"signal": "cancel"})])
    run, loop = _run(
        monkeypatch,
        broker,
        [START + 1e4, START + 1e5, START + 1e6],
        idle_timeout_s=20,
        stdout_closed=True,
    )

    assert broker.gets == [SIGNAL_GET] * 2
    assert loop.waits == [2.0]
    assert broker.posts == []
    assert records == []
    _killed(run, "cancel", None, 60)


def test_the_idle_watchdog_measures_from_the_last_byte_not_from_the_start(monkeypatch, records):
    """1000 s since start, 10 s since the last byte: not idle. Then the clock
    moves on with no new byte and it trips."""
    broker = _Broker()
    run, loop = _run(
        monkeypatch,
        broker,
        [START + 1000, START + 1015],
        idle_timeout_s=12,
        last_log=START + 990,
    )

    assert broker.gets == [SIGNAL_GET]
    assert loop.waits == [2.0]
    assert broker.posts == [_watchdog_post("idle_timeout", 12)]
    assert _whole(records) == [(LOGGER, logging.WARNING, IDLE_MSG, (JOB_ID, 25.0, 12))]
    _killed(run, "cancel", "idle_timeout", WATCHDOG_GRACE)


# --- broker signals --------------------------------------------------------


def test_a_cancel_gets_60_s_of_grace_whatever_the_checkpoint_grace(monkeypatch, records):
    broker = _Broker([_Resp(200, {"signal": None}), _Resp(200, {"signal": "cancel"})])
    run, loop = _run(monkeypatch, broker, [START, START + 1, START + 2], checkpoint_grace_s=15)

    assert broker.gets == [SIGNAL_GET] * 2
    assert loop.waits == [2.0]  # returned at once, no wait after the cancel
    assert broker.posts == []
    assert records == []
    _killed(run, "cancel", None, 60)


def test_a_preempt_gets_the_jobs_checkpoint_grace(monkeypatch, records):
    broker = _Broker([_Resp(200, {"signal": "preempt"})])
    run, loop = _run(monkeypatch, broker, [START, START + 1], checkpoint_grace_s=15)

    assert broker.gets == [SIGNAL_GET]
    assert loop.waits == []
    _killed(run, "preempt", None, 15)


def test_a_preempt_on_a_job_without_a_checkpoint_grace_gets_60_s(monkeypatch, records):
    broker = _Broker([_Resp(200, {"signal": "preempt"})])
    run, loop = _run(monkeypatch, broker, [START, START + 1], checkpoint_grace_s=None)

    assert broker.gets == [SIGNAL_GET]
    assert loop.waits == []
    _killed(run, "preempt", None, 60)


def test_a_preempt_with_a_checkpoint_grace_of_zero_gets_zero(monkeypatch, records):
    """0 is a grace, not a missing one: `is not None`, not truthiness."""
    broker = _Broker([_Resp(200, {"signal": "preempt"})])
    run, _ = _run(monkeypatch, broker, [START], checkpoint_grace_s=0)

    _killed(run, "preempt", None, 0)


@pytest.mark.parametrize(
    "reply",
    [
        _Resp(200, {"signal": None}),
        _Resp(200, {}),
        _Resp(200, {"signal": "pause"}),
        _Resp(200, {"signal": "Cancel"}),
        _Resp(200, {"signal": "PREEMPT"}),
        _Resp(200, {"sig": "cancel"}),
        _Resp(201, {"signal": "cancel"}),
        _Resp(404, {"signal": "cancel"}),
        _Resp(500, {"signal": "preempt"}),
        _Resp(200, None, bad_json=True),
        _Resp(200, ["cancel"]),
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("no answer"),
    ],
    ids=[
        "none",
        "no-key",
        "unknown",
        "cancel-capitalised",
        "preempt-upper",
        "other-key",
        "201",
        "404",
        "500",
        "not-json",
        "not-a-dict",
        "connect-error",
        "timeout",
    ],
)
def test_a_reply_that_is_not_a_200_cancel_or_preempt_is_not_acted_on_and_polling_goes_on(
    monkeypatch, records, reply
):
    """The next reply is a cancel, and it is honoured: the loop survived.

    A 200 naming no signal is quiet. A poll that got no answer (no response,
    or not a 200) is logged as such, and its recovery too; a 200 that cannot
    be read is logged with its traceback. Both used to be silent."""
    broker = _Broker([reply, _Resp(200, {"signal": "cancel"})])
    run, loop = _run(monkeypatch, broker, [START, START + 2, START + 4])

    assert broker.gets == [SIGNAL_GET] * 2
    assert loop.waits == [2.0]
    assert broker.posts == []
    if isinstance(reply, httpx.TransportError) or reply.status_code != 200:
        failure = repr(reply) if isinstance(reply, Exception) else f"HTTP {reply.status_code}"
        assert _whole(records) == [
            (LOGGER, logging.WARNING, UNANSWERED_MSG, (JOB_ID, failure)),
            (LOGGER, logging.INFO, ANSWERED_AGAIN_MSG, (JOB_ID, 1)),
        ]
    elif reply._bad_json or not isinstance(reply._body, dict):
        assert _whole(records) == [(LOGGER, logging.ERROR, UNREADABLE_MSG, (JOB_ID,))]
        assert records[0].exc_info is not None
        expected = json.JSONDecodeError if reply._bad_json else AttributeError
        assert records[0].exc_info[0] is expected
    else:
        assert records == []
    _killed(run, "cancel", None, 60)


def test_a_signal_after_the_run_is_settled_is_declined_and_polling_stops(monkeypatch, records):
    """The timer list is closed (the workload exited): initiate_termination
    declines, and poll_signals still returns on the signal it read."""
    broker = _Broker([_Resp(200, {"signal": "cancel"})])
    run, loop = _run(
        monkeypatch, broker, [START, START + 2], before=lambda r: r.cancel_kill_timers()
    )

    assert broker.gets == [SIGNAL_GET]
    assert loop.waits == []
    _untouched(run)

    # The same cancel on a run that is still live is acted on.
    broker = _Broker([_Resp(200, {"signal": "cancel"})])
    run, loop = _run(monkeypatch, broker, [START, START + 2])

    assert broker.gets == [SIGNAL_GET]
    assert loop.waits == []
    _killed(run, "cancel", None, 60)


# --- the real broker -------------------------------------------------------


def _claim(client: TestClient, *, preemptible: bool) -> int:
    load = {
        "host": HOST,
        "free_vram_gb": 0.0,
        "unregistered_vram_gb": 0.0,
        "free_ram_gb": 8.0,
        "idle_cpus": 4,
    }
    body = {"cmd": ["true"], "cwd": "/", "project": "project-a", "host_pin": "any"}
    if preemptible:
        body["preemptible"] = True
    sub = client.post("/submit", json=body)
    assert sub.status_code == 200, sub.text
    assert client.post("/heartbeat", json=load).status_code == 200
    claim = client.post("/next-job", json=load)
    assert claim.status_code == 200, claim.text
    assert claim.json()["id"] == sub.json()["id"]
    return sub.json()["id"]


def _run_on(monkeypatch, client, job_id, times, *, checkpoint_grace_s=None, on_wait=None, **kw):
    run = jw._WorkloadRun(
        client,
        {"id": job_id, "project": "project-a"},
        _Proc(),
        None,
        checkpoint_grace_s=checkpoint_grace_s,
        max_wall_s=kw.get("max_wall_s"),
        idle_timeout_s=None,
    )
    run.job_started = START
    run.last_log_monotonic = START
    loop = _Loop(times, on_wait)
    run.stop_signal = loop
    monkeypatch.setattr(jw, "time", SimpleNamespace(monotonic=loop.monotonic))
    run.poll_signals()
    return run, loop


# poll_signals passes timeout=5.0, which Starlette's TestClient warns it ignores.
@pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")
@pytest.mark.parametrize(
    ("action", "grace", "kind", "want_grace"),
    [("cancel", 15, "cancel", 60), ("preempt", 15, "preempt", 15)],
)
def test_the_real_broker_signal_is_read_and_acted_on(
    monkeypatch, records, client, action, grace, kind, want_grace
):
    """The first poll finds no signal (nothing happens); while the worker
    sleeps, the job is cancelled or preempted through the broker's own route;
    the next poll reads it and terminates with the matching grace."""
    job_id = _claim(client, preemptible=True)
    assert client.get(f"/jobs/{job_id}/signal").json() == {"signal": None}

    def act(i):
        if i == 0:
            r = client.post(f"/jobs/{job_id}/{action}")
            assert r.status_code == 200, r.text

    run, loop = _run_on(
        monkeypatch,
        client,
        job_id,
        [START, START + 2, START + 4],
        checkpoint_grace_s=grace,
        on_wait=act,
    )

    assert client.get(f"/jobs/{job_id}/signal").json() == {"signal": action}
    assert loop.waits == [2.0]
    assert records == []
    _killed(run, kind, None, want_grace)


@pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")
def test_the_real_broker_records_the_wall_cap_watchdog_event(
    monkeypatch, records, client, tmp_path
):
    job_id = _claim(client, preemptible=False)

    run, loop = _run_on(monkeypatch, client, job_id, [START + 3, START + 3.5], max_wall_s=3)

    assert loop.waits == [2.0]
    _killed(run, "cancel", "wall_timeout", WATCHDOG_GRACE)
    lines = (tmp_path / "logs" / "events.jsonl").read_text().splitlines()
    fired = [json.loads(line) for line in lines if '"watchdog_fired"' in line]
    assert len(fired) == 1
    ev = fired[0]
    assert (ev["event"], ev["source"], ev["job_id"], ev["project"]) == (
        "watchdog_fired",
        "worker",
        job_id,
        "project-a",
    )
    assert ev["payload"] == {"host": HOST, "reason": "wall_timeout", "threshold_s": 3}
