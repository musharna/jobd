"""What `_watch_adopted_job` hands the watcher, reports to the broker, and
leaves in the worker's registries.

`tests/test_adopt.py` drives it through `_start_adopted_watchers` with real
processes, but each process ends (killed, refused, or the worker stopped)
inside the watcher's first 50 ms interval, so the signal poll never ran; no
watcher crashed; the registries were not read once the watch was over; and the
INFO lines were never even formatted, at the default WARNING level. The
nightly mutation run (#189) left 59 of the function's 121 mutants alive: the
poll's path, timeout, status gate, key and error log; the stop event, grace
and interval handed to `adopt.watch`; the crash outcome; the root and pid
entries; and every log line.

Here `adopt.watch` is a scripted fake that records its call and the
registries as they stood while it ran, and asks the poll once per scripted
broker answer, so each of those is compared exactly. Two tests drive the real
thing: a real refused port for the poll's error path, and the real watcher on
a real process against the real broker routes for a cancel.
"""

from __future__ import annotations

import logging
import signal
import socket
import sys
import threading

import httpx
import pytest
from starlette.testclient import TestClient

import jobd.worker.job_worker as jw
from jobd.worker import adopt
from tests.test_adopt import _heartbeat, _spawn_sleep, _ticks, _until

JOB = {"id": 7, "adopt_pid": 4242, "adopt_start_ticks": 1000}
# A second adopted job: the positive control beside a refusal, a crash or a stop.
JOB2 = {"id": 9, "adopt_pid": 4343, "adopt_start_ticks": 2000}
# A launched job in flight on the same (two-slot) worker: none of it may move.
LAUNCHED_ID, LAUNCHED_PID = 8, 5151

GRACE_S = 7.5
INTERVAL_S = 0.25
EXITED = adopt.AdoptOutcome("orphaned", "adopted_exit_unobserved")
EXITED_REPR = "AdoptOutcome(final_state='orphaned', termination_reason='adopted_exit_unobserved')"


def _reset() -> None:
    with jw._in_flight_lock:
        jw._in_flight.clear()
        jw._adopt_done.clear()
    with jw._in_flight_pids_lock:
        jw._in_flight_pids.clear()
        jw._adopted_roots.clear()


@pytest.fixture
def tracked(monkeypatch):
    """The worker's tracked-pid set, with a launched job in flight beside the
    adopted ones, and the module's grace and poll interval set to values no
    default has, so a test sees they are read from the module."""
    _reset()
    monkeypatch.setattr(jw, "WATCHDOG_KILL_GRACE_S", GRACE_S)
    monkeypatch.setattr(jw, "SIGNAL_POLL_INTERVAL_S", INTERVAL_S)
    jw._register_in_flight({"id": LAUNCHED_ID})
    jw._register_in_flight_pid(LAUNCHED_ID, LAUNCHED_PID)
    yield {LAUNCHED_PID}
    _reset()


def _registries(tracked: set[int]) -> dict:
    with jw._in_flight_lock:
        in_flight, done = sorted(jw._in_flight), set(jw._adopt_done)
    with jw._in_flight_pids_lock:
        pids, roots = dict(jw._in_flight_pids), dict(jw._adopted_roots)
    return {
        "tracked": jw._tracked_pids_snapshot(tracked),
        "in_flight": in_flight,
        "done": done,
        "pids": pids,
        "roots": roots,
    }


def _while_watching(job: dict, done: set[int] = frozenset()) -> dict:
    """The registries while `job` is watched: its pid tracked, mapped to it and
    registered as an adopted root, beside the launched job."""
    return {
        "tracked": {LAUNCHED_PID, job["adopt_pid"]},
        "in_flight": sorted({LAUNCHED_ID, job["id"]}),
        "done": set(done),
        "pids": {LAUNCHED_ID: LAUNCHED_PID, job["id"]: job["adopt_pid"]},
        "roots": {job["id"]: job["adopt_pid"]},
    }


def _released(done: set[int]) -> dict:
    """The registries once the adopted jobs have ended: the launched job alone
    is left, and `done` holds the jobs reported terminal."""
    return {
        "tracked": {LAUNCHED_PID},
        "in_flight": [LAUNCHED_ID],
        "done": set(done),
        "pids": {LAUNCHED_ID: LAUNCHED_PID},
        "roots": {},
    }


class _Client:
    """The worker's broker client. GETs are answered from a script, in order: a
    response, an exception to raise, or a callable that makes the request.
    Every request is recorded."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.gets: list[tuple[str, dict]] = []
        self.posts: list[tuple[str, dict]] = []

    def get(self, path, **kw):
        self.gets.append((path, kw))
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer(path, **kw) if callable(answer) else answer

    def post(self, path, **kw):
        self.posts.append((path, kw))
        return httpx.Response(200, json={})


class _Watch:
    """Stands in for `adopt.watch`. Records its call and the registries as they
    stood while it ran, asks `poll_signal` `polls` times, then returns
    `outcome` or raises `raises`."""

    def __init__(self, tracked, outcome=None, *, raises=None, polls=0):
        self.tracked, self.outcome, self.raises, self.polls = tracked, outcome, raises, polls
        self.calls: list[tuple[int, int, dict]] = []
        self.during: dict | None = None
        self.polled: list[str | None] = []

    def __call__(self, pid, start_ticks, **kw):
        self.calls.append((pid, start_ticks, kw))
        self.during = _registries(self.tracked)
        for _ in range(self.polls):
            self.polled.append(kw["poll_signal"]())
        if self.raises is not None:
            raise self.raises
        return self.outcome


def _watch(monkeypatch, tracked, job, watch, client=None):
    """Run `_watch_adopted_job` for `job` in this thread, after taking the
    in-flight reservation `_start_adopted_watchers` takes before its thread."""
    monkeypatch.setattr(jw._adopt, "watch", watch)
    client = client if client is not None else _Client()
    jw._register_in_flight(job)
    jw._watch_adopted_job(client, dict(job), tracked, threading.Event())
    return client


def _complete(job: dict, final_state: str, reason: str | None) -> tuple[str, dict]:
    payload = {"exit_code": None, "final_state": final_state, "termination_reason": reason}
    return (f"/jobs/{job['id']}/complete", {"json": payload, "timeout": 10.0})


def _logs(caplog) -> list[tuple[int, str]]:
    return [(r.levelno, r.getMessage()) for r in caplog.records if r.name == "jobd.worker"]


def _ended(job: dict, outcome: str) -> tuple[int, str]:
    return (logging.INFO, f"adopted job {job['id']} (pid {job['adopt_pid']}) ended: {outcome}")


# ------------------------------------------------------------------ the watch


def test_an_exit_is_posted_once_and_every_entry_made_for_it_is_released(
    tracked, monkeypatch, caplog
):
    watch, client, stop = _Watch(tracked, EXITED), _Client(), threading.Event()
    monkeypatch.setattr(jw._adopt, "watch", watch)
    jw._register_in_flight(JOB)
    with caplog.at_level(logging.INFO, logger="jobd.worker"):
        jw._watch_adopted_job(client, dict(JOB), tracked, stop)

    [(pid, start_ticks, kw)] = watch.calls
    assert (pid, start_ticks) == (4242, 1000)
    assert callable(kw.pop("poll_signal"))  # its answers: the next test
    # the worker's own stop event (an Event compares by identity), grace and interval
    assert kw == {"stop": stop, "grace_s": GRACE_S, "interval_s": INTERVAL_S}
    assert watch.during == _while_watching(JOB)
    assert _registries(tracked) == _released(done={7})
    assert client.posts == [_complete(JOB, "orphaned", "adopted_exit_unobserved")]
    assert client.gets == []
    assert _logs(caplog) == [_ended(JOB, EXITED_REPR)]


def test_the_signal_poll_asks_for_this_jobs_signal_and_reads_only_a_200(
    tracked, monkeypatch, caplog
):
    answers = [
        httpx.Response(200, json={"signal": "cancel"}),
        httpx.Response(200, json={"signal": None}),
        httpx.Response(404, json={"detail": "no such job: 7"}),
        # an error answer whose body reads like a signal is still not one
        httpx.Response(503, json={"signal": "cancel"}),
        httpx.Response(502, text="<html>bad gateway</html>"),
        httpx.ConnectError("connection refused"),
    ]
    watch = _Watch(tracked, EXITED, polls=len(answers))
    with caplog.at_level(logging.INFO, logger="jobd.worker"):
        client = _watch(monkeypatch, tracked, JOB, watch, _Client(*answers))

    assert watch.polled == ["cancel", None, None, None, None, None]
    assert client.gets == [("/jobs/7/signal", {"timeout": 5.0})] * len(answers)
    assert _logs(caplog) == [
        (logging.ERROR, "adopted job 7: GET /signal failed: connection refused"),
        _ended(JOB, EXITED_REPR),
    ]
    # an unanswered poll does not end the watch: the exit is still reported
    assert client.posts == [_complete(JOB, "orphaned", "adopted_exit_unobserved")]
    assert _registries(tracked) == _released(done={7})


def test_a_refused_adoption_is_posted_failed_with_the_refusal_reason(tracked, monkeypatch, caplog):
    refusal = adopt.AdoptRefused("adopt_pid_mismatch", "pid 4242 started at tick 999, not 1000")
    refused, accepted = _Watch(tracked, raises=refusal), _Watch(tracked, EXITED)
    with caplog.at_level(logging.INFO, logger="jobd.worker"):
        bad = _watch(monkeypatch, tracked, JOB, refused)
        good = _watch(monkeypatch, tracked, JOB2, accepted)

    assert bad.posts == [_complete(JOB, "failed", "adopt_pid_mismatch")]
    # positive control: the same harness, given a process that is the one named
    assert good.posts == [_complete(JOB2, "orphaned", "adopted_exit_unobserved")]
    assert refused.during == _while_watching(JOB)
    assert accepted.during == _while_watching(JOB2, done={7})
    assert _registries(tracked) == _released(done={7, 9})
    assert _logs(caplog) == [
        (
            logging.WARNING,
            "adopted job 7 refused: adopt_pid_mismatch: pid 4242 started at tick 999, not 1000",
        ),
        _ended(JOB, "AdoptOutcome(final_state='failed', termination_reason='adopt_pid_mismatch')"),
        _ended(JOB2, EXITED_REPR),
    ]


def test_a_crashed_watcher_is_posted_failed_and_logged_with_its_traceback(
    tracked, monkeypatch, caplog
):
    crash = OSError(24, "Too many open files")
    crashed, accepted = _Watch(tracked, raises=crash), _Watch(tracked, EXITED)
    with caplog.at_level(logging.INFO, logger="jobd.worker"):
        bad = _watch(monkeypatch, tracked, JOB, crashed)
        good = _watch(monkeypatch, tracked, JOB2, accepted)

    assert bad.posts == [_complete(JOB, "failed", "worker_exec_error")]
    # positive control: the same harness, a watch that ends normally
    assert good.posts == [_complete(JOB2, "orphaned", "adopted_exit_unobserved")]
    assert crashed.during == _while_watching(JOB)
    assert _registries(tracked) == _released(done={7, 9})
    assert _logs(caplog) == [
        (logging.ERROR, "adopted job 7: watcher crashed"),
        _ended(JOB, "AdoptOutcome(final_state='failed', termination_reason='worker_exec_error')"),
        _ended(JOB2, EXITED_REPR),
    ]
    [error] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert error.exc_info[1] is crash


def test_a_stopping_worker_reports_nothing_and_leaves_the_job_to_be_watched_again(
    tracked, monkeypatch, caplog
):
    stopped, accepted = _Watch(tracked, None), _Watch(tracked, EXITED)
    with caplog.at_level(logging.INFO, logger="jobd.worker"):
        quiet = _watch(monkeypatch, tracked, JOB, stopped)
        good = _watch(monkeypatch, tracked, JOB2, accepted)

    assert quiet.posts == []
    assert stopped.during == _while_watching(JOB)
    # job 7 is not marked done: a later heartbeat that lists it gets a new watcher
    assert _registries(tracked) == _released(done={9})
    # positive control: an outcome in the same harness is posted and marked done
    assert good.posts == [_complete(JOB2, "orphaned", "adopted_exit_unobserved")]
    assert _logs(caplog) == [_ended(JOB2, EXITED_REPR)]


# ------------------------------------------------------- real execution checks


@pytest.fixture
def refused_port():
    """A port that refuses: bound, never listening, and held until the test
    ends so nothing else can take it."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        yield s.getsockname()[1]


def test_a_broker_that_refuses_the_connection_is_logged_and_the_watch_goes_on(
    tracked, monkeypatch, caplog, refused_port
):
    raised: list[Exception] = []
    # trust_env=False: a proxy set on the host must not answer for the port
    real = httpx.Client(base_url=f"http://127.0.0.1:{refused_port}", trust_env=False)

    def real_get(path, **kw):
        try:
            return real.get(path, **kw)
        except Exception as e:
            raised.append(e)
            raise

    answers = (real_get, httpx.Response(200, json={"signal": "cancel"}))
    watch = _Watch(tracked, adopt.AdoptOutcome("cancelled", None), polls=len(answers))
    try:
        with caplog.at_level(logging.INFO, logger="jobd.worker"):
            client = _watch(monkeypatch, tracked, JOB, watch, _Client(*answers))
    finally:
        real.close()

    [err] = raised
    assert type(err) is httpx.ConnectError
    # the refusal is not a signal, and the answer after it that is one is read
    assert watch.polled == [None, "cancel"]
    assert _logs(caplog) == [
        (logging.ERROR, f"adopted job 7: GET /signal failed: {err}"),
        _ended(JOB, "AdoptOutcome(final_state='cancelled', termination_reason=None)"),
    ]
    assert client.posts == [_complete(JOB, "cancelled", None)]


class _WorkerClient(TestClient):
    """The worker's client on the real app (as `w1`), recording each `/signal`
    poll and `/complete` post with the timeout the worker gave it and the
    app's answer. The timeout is required here and not passed on: the
    in-process transport has no timeouts, and Starlette warns about one."""

    def __init__(self, app):
        super().__init__(app, headers={"X-Jobd-Worker": "w1"})
        self.signals: list[tuple[str, float, int, dict]] = []
        self.completes: list[tuple[str, dict, float, int]] = []

    def get(self, url, *, timeout, **kw):
        r = super().get(url, **kw)
        self.signals.append((url, timeout, r.status_code, r.json()))
        return r

    def post(self, url, *, json, timeout, **kw):
        r = super().post(url, json=json, **kw)
        self.completes.append((url, json, timeout, r.status_code))
        return r


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="adoption is Linux-only")
def test_a_cancel_from_the_broker_reaches_the_process_and_the_job_ends_cancelled(
    app, client, tracked
):
    """The real watcher, a real process and the real broker routes: the job is
    the heartbeat's own `adopted` entry, each poll reads the real `/signal`
    answer, and the real `/complete` takes the report."""
    worker, stop = _WorkerClient(app), threading.Event()
    _heartbeat(client)
    proc = _spawn_sleep()
    watcher = None
    try:
        adopted = client.post(
            "/adopt",
            json={
                "pid": proc.pid,
                "start_ticks": _ticks(proc.pid),
                "host": "w1",
                "project": "project-a",
                "cmd": ["sleep", "30"],
                "cwd": "/tmp",
            },
        )
        assert adopted.status_code == 200, adopted.text
        jid = adopted.json()["id"]
        [job] = _heartbeat(client)["adopted"]
        assert jw._start_adopted_watchers(worker, [job], tracked, stop) == [jid]
        [watcher] = [t for t in threading.enumerate() if t.name == f"adopt-{jid}"]

        # two polls answered with no signal: the process is watched and left alone
        assert _until(lambda: len(worker.signals) >= 2)
        assert proc.poll() is None
        assert _registries(tracked) == _while_watching(job)
        assert client.post(f"/jobs/{jid}/cancel").json()["state"] == "running"
        assert proc.wait(timeout=10) == -signal.SIGTERM
        watcher.join(timeout=10)
        assert not watcher.is_alive()

        *before, last = worker.signals
        assert before == [(f"/jobs/{jid}/signal", 5.0, 200, {"signal": None})] * len(before)
        assert last == (f"/jobs/{jid}/signal", 5.0, 200, {"signal": "cancel"})
        assert worker.completes == [
            (
                f"/jobs/{jid}/complete",
                {"exit_code": None, "final_state": "cancelled", "termination_reason": None},
                10.0,
                200,
            )
        ]
        ended = client.get(f"/jobs/{jid}").json()
        assert (ended["state"], ended["exit_code"], ended["termination_reason"]) == (
            "cancelled",
            None,
            None,
        )
        assert _registries(tracked) == _released(done={jid})
    finally:
        stop.set()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
        if watcher is not None:
            watcher.join(timeout=10)
