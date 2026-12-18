"""Regression tests from a correctness review of `jobd.worker.job_worker`.

Each test was run against the code before its fix and seen to fail for the
reason it names; each sits beside the valid path it must leave alone.

1. A job settled before it starts (launcher missing, Popen refused) reported
   its terminal state with one bare POST behind a best-effort log POST: a log
   POST that failed skipped the report, and a report that failed or got a 5xx
   was dropped. The broker's reconcile then requeued the job, or orphaned it as
   `worker_restarted`, instead of recording `launcher_missing` / 127.
2. A checkpoint directory that could not be made raised out of `run_job` before
   any terminal post, so the job sat `assigned` until the reconcile.
3. An adopted job's signal poll read a 200 whose body was not a JSON object as
   a crash of the watcher, and reported the still-running process `failed`.
4. A grace of `inf` passed the drain-grace check and then raised OverflowError
   from `Thread.join` in the middle of a drain; the same value for the
   watchdog's kill grace raised OverflowError inside the SIGKILL-escalation
   `threading.Timer`, so that thread died and the SIGKILL never came.
"""

from __future__ import annotations

import io
import logging
import sys
import threading

import httpx
import pytest

import jobd.worker.job_worker as jw
from jobd.worker import adopt

JOB_ID = 31


class _Broker:
    """A client whose POSTs are recorded as (path, kwargs). `script` maps a path
    to the outcomes its successive POSTs get: an exception is raised, an int is
    the status code; once a path's script is used up its POSTs get 200."""

    def __init__(self, script: dict[str, list] | None = None) -> None:
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.posts: list[tuple[str, dict]] = []
        # The /complete bodies the broker answered with a 2xx: recorded, not just tried.
        self.recorded: list[dict] = []

    def post(self, path, **kwargs):
        self.posts.append((path, kwargs))
        steps = self.script.get(path) or []
        outcome = steps.pop(0) if steps else 200
        if isinstance(outcome, BaseException):
            raise outcome
        if path.endswith("/complete") and outcome < 300:
            self.recorded.append(kwargs["json"])
        return httpx.Response(
            outcome, json={}, request=httpx.Request("POST", "http://broker.test" + path)
        )

    def paths(self) -> list[str]:
        return [p for p, _ in self.posts]

    def completes(self) -> list[dict]:
        return [kw["json"] for p, kw in self.posts if p.endswith("/complete")]


@pytest.fixture
def no_backoff(monkeypatch):
    """The terminal-post retry without its real sleeps."""
    monkeypatch.setattr(jw, "_COMPLETE_RETRY_BACKOFF_S", (0, 0, 0, 0))
    monkeypatch.setattr(jw, "_COMPLETE_RETRY_CAP_S", 0)


LAUNCHER_MISSING = {
    "exit_code": 127,
    "final_state": "failed",
    "termination_reason": "launcher_missing",
}
SPAWN_FAILED = {"exit_code": 127, "final_state": "failed"}


# --- 1. a job settled before it starts --------------------------------------


@pytest.mark.parametrize(
    "script",
    [
        {f"/jobs/{JOB_ID}/log": [httpx.ConnectError("refused")]},
        {f"/jobs/{JOB_ID}/complete": [httpx.ConnectError("refused")]},
        {f"/jobs/{JOB_ID}/complete": [503, 502]},
    ],
    ids=["log-post-fails", "complete-post-fails", "complete-gets-5xx"],
)
def test_a_missing_launcher_is_reported_even_when_a_post_fails(tmp_path, no_backoff, script):
    broker = _Broker(script)
    assert jw._launcher_admission(broker, JOB_ID, ["/nope/launch"], str(tmp_path)) is False
    # The verdict reaches the broker, however many tries it takes.
    assert broker.recorded == [LAUNCHER_MISSING]

    # Positive control: a launcher that is there posts nothing at all.
    launcher = tmp_path / "run.sh"
    launcher.write_text("#!/bin/sh\n")
    launcher.chmod(0o755)
    clean = _Broker(script)
    assert jw._launcher_admission(clean, JOB_ID, [str(launcher)], str(tmp_path)) is True
    assert clean.posts == []


@pytest.mark.parametrize(
    "script",
    [
        {f"/jobs/{JOB_ID}/log": [httpx.ConnectError("refused")]},
        {f"/jobs/{JOB_ID}/complete": [httpx.ReadTimeout("no answer")]},
        {f"/jobs/{JOB_ID}/complete": [500]},
    ],
    ids=["log-post-fails", "complete-post-fails", "complete-gets-5xx"],
)
def test_a_workload_popen_refused_is_reported_even_when_a_post_fails(tmp_path, no_backoff, script):
    broker = _Broker(script)
    missing = str(tmp_path / "no-such-launcher")
    assert jw._spawn_workload(broker, JOB_ID, [missing], str(tmp_path), {}) is None
    assert broker.recorded == [SPAWN_FAILED]

    # Positive control: a workload that starts posts nothing here.
    ok = _Broker(script)
    proc = jw._spawn_workload(ok, JOB_ID, [sys.executable, "-I", "-c", "pass"], str(tmp_path), {})
    assert proc is not None
    assert proc.stdout is not None
    proc.stdout.read()
    proc.stdout.close()
    assert proc.wait() == 0
    assert ok.posts == []


def test_a_pre_start_refusal_is_answered_by_the_first_4xx(tmp_path, no_backoff):
    # 409/404 mean another claim owns the job or it is gone: no retry changes that.
    broker = _Broker({f"/jobs/{JOB_ID}/complete": [409]})
    assert jw._launcher_admission(broker, JOB_ID, ["/nope/launch"], str(tmp_path)) is False
    assert broker.paths() == [f"/jobs/{JOB_ID}/log", f"/jobs/{JOB_ID}/complete"]


# --- 2. a checkpoint directory that cannot be made ---------------------------


def _run_job_spawn_recorded(monkeypatch, tmp_path):
    """run_job up to the spawn, with the spawn recorded and settling the job
    (returning None), so nothing is launched."""
    spawned: list[dict] = []

    def spawn(client, job_id, full_cmd, cwd, env):
        spawned.append(dict(env))
        return None

    monkeypatch.setattr(jw, "_spawn_workload", spawn)
    monkeypatch.setattr(jw, "_drain_event", threading.Event())
    for var in ("JOBD_WORKER_IDLE_TIMEOUT_S", "JOBD_WORKER_MAX_WALL_S"):
        monkeypatch.delenv(var, raising=False)
    return spawned


def test_a_checkpoint_dir_that_cannot_be_made_fails_the_job_not_the_thread(
    monkeypatch, tmp_path, no_backoff
):
    spawned = _run_job_spawn_recorded(monkeypatch, tmp_path)
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(blocker))
    job = {
        "id": JOB_ID,
        "cmd": [sys.executable, "-c", "pass"],
        "cwd": str(tmp_path),
        "fast_path": True,
    }

    broker = _Broker()
    jw.run_job(broker, job, set())  # used to raise NotADirectoryError

    assert spawned == []
    assert broker.recorded == [
        {"exit_code": None, "final_state": "failed", "termination_reason": "worker_exec_error"}
    ]
    log_bodies = [kw["content"] for p, kw in broker.posts if p.endswith("/log")]
    assert len(log_bodies) == 1
    assert log_bodies[0].startswith(b"[worker setup error] cannot make the checkpoint directory")
    assert str(blocker).encode() in log_bodies[0]

    # Positive control: a root that can hold the directory reaches the spawn
    # with JOBD_CHECKPOINT_DIR set, and run_job posts no terminal of its own.
    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(tmp_path / "ckpt"))
    ok = _Broker()
    jw.run_job(ok, job, set())
    assert [env["JOBD_CHECKPOINT_DIR"] for env in spawned] == [str(tmp_path / "ckpt" / str(JOB_ID))]
    assert ok.posts == []


# --- 3. an adopted job's signal poll ------------------------------------------


class _SignalClient:
    """GET /signal answers, in order; POSTs (the /complete) are recorded."""

    def __init__(self, answers: list[httpx.Response]) -> None:
        self.answers = list(answers)
        self.completes: list[dict] = []

    def get(self, path, **kwargs):
        return self.answers.pop(0)

    def post(self, path, **kwargs):
        self.completes.append(kwargs["json"])
        return httpx.Response(200, json={}, request=httpx.Request("POST", "http://b" + path))


def _answer(**kw) -> httpx.Response:
    return httpx.Response(request=httpx.Request("GET", "http://b/jobs/1/signal"), **kw)


def _reset_adopt_registries() -> None:
    with jw._in_flight_lock:
        jw._in_flight.pop(JOB_ID, None)
        jw._adopt_done.discard(JOB_ID)
    with jw._in_flight_pids_lock:
        jw._in_flight_pids.pop(JOB_ID, None)
        jw._adopted_roots.pop(JOB_ID, None)


class _RaisingJson(httpx.Response):
    """A 200 whose decoder raises something that is not a ValueError, as the
    JSON decoder does past the recursion limit (the next case drives that for
    real where the interpreter raises it; this one does on every version)."""

    def json(self, **kwargs):
        raise RecursionError("maximum recursion depth exceeded while decoding a JSON array")


class _TooDeepToRepr(httpx.Response):
    """A 200 that decodes to a list nested deeper than any stack can repr.

    Python 3.14 bounds recursion by the C stack, not a counter, so with a large
    enough `ulimit -s` the 100k-deep body below parses, and CI's 3.14.4 then
    overflowed in the poll's own error log, whose `%.200r` reprs the whole value
    before cutting it to 200 characters. Logging re-raises RecursionError, so the
    watch ended as a crash. Nested a million deep, the repr overflows on every
    interpreter and every stack size, so this case fails without the fix."""

    def json(self, **kwargs):
        value: list = []
        for _ in range(1_000_000):
            value = [value]
        return value


@pytest.mark.parametrize(
    "bad",
    [
        _answer(status_code=200, content=b"<html>proxy error</html>"),
        _answer(status_code=200, json=None),
        _answer(status_code=200, json=["cancel"]),
        # 3.11-3.13 raise RecursionError on this; an interpreter that parses it
        # returns a list, which is no signal either.
        _answer(status_code=200, content=b"[" * 100_000 + b"]" * 100_000),
        _RaisingJson(200, request=httpx.Request("GET", "http://b/jobs/1/signal")),
        _TooDeepToRepr(200, request=httpx.Request("GET", "http://b/jobs/1/signal")),
    ],
    ids=[
        "not-json",
        "json-null",
        "json-list",
        "json-too-deep",
        "decoder-raises-non-valueerror",
        "decoded-too-deep-to-repr",
    ],
)
def test_an_unreadable_signal_reply_does_not_end_an_adopted_watch(monkeypatch, bad):
    """The watch outlives an unreadable reply and still hears the cancel after it.

    The worker's own handler and formatter render every record, as they do in
    production, so a log line that cannot be rendered fails here too."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(jw._JournalPriorityFormatter(journal=False))
    jw.log.addHandler(handler)
    monkeypatch.setattr(jw.log, "level", logging.DEBUG)
    monkeypatch.setattr(jw.log, "propagate", False)
    monkeypatch.setattr(logging, "raiseExceptions", True)
    _reset_adopt_registries()
    heard: list[str | None] = []

    def fake_watch(pid, start_ticks, *, poll_signal, stop, grace_s, interval_s):
        heard.append(poll_signal())  # the unreadable one
        heard.append(poll_signal())  # the positive control: a real cancel
        return adopt.AdoptOutcome("cancelled", None) if heard[-1] == "cancel" else None

    monkeypatch.setattr(jw._adopt, "watch", fake_watch)
    client = _SignalClient([bad, _answer(status_code=200, json={"signal": "cancel"})])
    job = {"id": JOB_ID, "adopt_pid": 4242, "adopt_start_ticks": 1}
    with jw._in_flight_lock:
        jw._in_flight[JOB_ID] = jw._in_flight_entry(job)
    try:
        jw._watch_adopted_job(client, job, set(), threading.Event())
    finally:
        _reset_adopt_registries()

    finally_lines = stream.getvalue().splitlines()
    jw.log.removeHandler(handler)
    assert heard == [None, "cancel"]
    assert client.completes == [
        {"exit_code": None, "final_state": "cancelled", "termination_reason": None}
    ]
    # The unreadable reply is named in one bounded line.
    reply_lines = [line for line in finally_lines if "GET /signal reply" in line]
    assert len(reply_lines) == 1
    assert len(reply_lines[0]) < 400


# --- 4. a grace that is not a finite number of seconds ------------------------


@pytest.mark.parametrize("raw", ["inf", "Infinity", "nan", "-inf"])
def test_a_drain_grace_that_is_not_finite_is_refused_at_startup(monkeypatch, raw):
    monkeypatch.setenv("JOBD_WORKER_DRAIN_GRACE_S", raw)
    with pytest.raises(ValueError, match=r"^JOBD_WORKER_DRAIN_GRACE_S=.* is not a finite number"):
        jw._drain_grace_s()
    with pytest.raises(ValueError, match="JOBD_WORKER_DRAIN_GRACE_S"):
        jw._check_startup_config()
    # Positive control: a finite value is still honoured, and drives a drain.
    monkeypatch.setenv("JOBD_WORKER_DRAIN_GRACE_S", "1e3")
    assert jw._drain_grace_s() == 1000.0


@pytest.mark.parametrize("raw", ["inf", "nan", "-inf"])
def test_a_watchdog_kill_grace_that_is_not_finite_is_refused(monkeypatch, raw):
    monkeypatch.setenv("JOBD_WORKER_WATCHDOG_KILL_GRACE_S", raw)
    with pytest.raises(
        ValueError, match=r"^JOBD_WORKER_WATCHDOG_KILL_GRACE_S=.* is not a finite number"
    ):
        jw._watchdog_kill_grace_s()
    # Positive control: unset is 60, a number is that number.
    monkeypatch.delenv("JOBD_WORKER_WATCHDOG_KILL_GRACE_S")
    assert jw._watchdog_kill_grace_s() == 60.0
    monkeypatch.setenv("JOBD_WORKER_WATCHDOG_KILL_GRACE_S", "2.5")
    assert jw._watchdog_kill_grace_s() == 2.5


def test_log_records_name_the_failed_log_post(tmp_path, no_backoff, worker_records):
    broker = _Broker({f"/jobs/{JOB_ID}/log": [httpx.ConnectError("refused")]})
    jw._launcher_admission(broker, JOB_ID, ["/nope/launch"], str(tmp_path))
    errors = [r[3] for r in worker_records if r[0] == logging.ERROR]
    assert errors == [f"job {JOB_ID}: setup-error log POST failed: refused"]


# --- 5. a job thread that cannot be started -----------------------------------


# What `Thread.start` raises when the host is out of threads (the OS refuses
# one) and when it is out of memory (the allocation before that fails).
START_ERRORS = [RuntimeError("can't start new thread"), MemoryError()]
START_ERROR_IDS = ["no-thread", "no-memory"]


def _unstartable(error: BaseException) -> type[threading.Thread]:
    class _Unstartable(threading.Thread):
        """A thread the host will not start."""

        def start(self):
            raise error

    return _Unstartable


def _clear_in_flight() -> None:
    with jw._in_flight_lock:
        jw._in_flight.clear()
        jw._adopt_done.clear()


@pytest.mark.parametrize("error", START_ERRORS, ids=START_ERROR_IDS)
def test_a_dispatch_whose_thread_cannot_start_gives_its_slot_back(monkeypatch, error):
    """The reservation used to stay forever: the slot was gone and every
    heartbeat named the job in flight, so the broker never reclaimed it."""
    _clear_in_flight()
    threads: list[threading.Thread] = []
    monkeypatch.setattr(jw.threading, "Thread", _unstartable(error))
    try:
        with pytest.raises(type(error)) as raised:
            jw._reserve_and_dispatch({"id": 41}, job_threads=threads, run_in_thread=print)
        assert raised.value is error  # the start's own error, to the poll loop's log
        assert jw._in_flight_ids() == []
        assert threads == []

        # Positive control: a thread that starts keeps its reservation.
        monkeypatch.undo()
        done = threading.Event()
        jw._reserve_and_dispatch(
            {"id": 42}, job_threads=threads, run_in_thread=lambda job: done.set()
        )
        assert jw._in_flight_ids() == [42]
        assert done.wait(5)
        threads[0].join(5)
    finally:
        _clear_in_flight()


@pytest.mark.parametrize("error", START_ERRORS, ids=START_ERROR_IDS)
def test_an_adopted_watcher_that_cannot_start_does_not_strand_the_others(monkeypatch, error):
    """One adopted job whose watcher thread cannot start used to keep its
    reservation forever (so no later heartbeat would retry it) and raise out of
    the loop, so the jobs after it in the same list were never watched."""
    _clear_in_flight()
    started: list[str] = []

    class _FirstUnstartable(threading.Thread):
        def start(self):
            if self.name == "adopt-51":
                raise error
            started.append(self.name)  # recorded, not run: no real watch here

    monkeypatch.setattr(jw.threading, "Thread", _FirstUnstartable)
    adopted = [
        {"id": 51, "adopt_pid": 1, "adopt_start_ticks": 1},
        {"id": 52, "adopt_pid": 2, "adopt_start_ticks": 2},
    ]
    try:
        assert jw._start_adopted_watchers(None, adopted, set(), threading.Event()) == [52]
        assert started == ["adopt-52"]
        # 51 is not held: the next heartbeat that lists it tries again.
        assert jw._in_flight_ids() == [52]
        monkeypatch.setattr(jw.threading, "Thread", _recording_thread(started))
        assert jw._start_adopted_watchers(None, adopted, set(), threading.Event()) == [51]
        assert started == ["adopt-52", "adopt-51"]
    finally:
        _clear_in_flight()


def _recording_thread(started: list[str]) -> type[threading.Thread]:
    class _Recording(threading.Thread):
        def start(self):
            started.append(self.name)

    return _Recording


# --- 6. a grace longer than any wait can take ----------------------------------


class _LiveProc:
    pid = 78

    def poll(self):
        return None


@pytest.mark.parametrize("grace", [1e10, threading.TIMEOUT_MAX * 2])
def test_a_kill_timer_longer_than_any_wait_is_armed_not_crashed(monkeypatch, grace):
    """A finite grace above threading.TIMEOUT_MAX (about 9.2e9 s on Linux) made
    the SIGKILL timer's own wait raise OverflowError in its thread: the thread
    died at once and the SIGKILL never came. The timer must stay armed."""
    run = jw._WorkloadRun(
        None,  # type: ignore[arg-type]
        {"id": 73},
        _LiveProc(),  # type: ignore[arg-type]
        None,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )
    monkeypatch.setattr(run, "signal_workload", lambda sig: None)
    crashed: list[BaseException] = []
    monkeypatch.setattr(threading, "excepthook", lambda args: crashed.append(args.exc_value))
    try:
        run.initiate_termination("cancel", None, grace)
        timer = run.kill_timers[0]
        timer.join(0.5)  # a crashing timer is dead well within this
        assert crashed == []
        assert timer.is_alive()
    finally:
        run.cancel_kill_timers()
    # Positive control: cancelled, the armed timer ends without firing.
    timer.join(5)
    assert not timer.is_alive()
    assert crashed == []
