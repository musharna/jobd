"""`main`: the worker's start-up, its /next-job poll loop and its shutdown.

A whole-module mutation sweep of `job_worker` (#189) found no test that ran
`main`: all 311 of its mutants had no covering test. Its pieces are tested one
by one elsewhere, but not what `main` hands each of them: the broker URL and
headers of its client, the start-up order (subreaper, scope sweep, event), the
signal handlers, the long-poll request and its timeout, the live VRAM gate's
refusal and its cool-off, the 422 report's rate limit, the backoff after a
fast empty poll, the capacity gate, pruning finished job threads, and what the
dispatch thread releases when a job ends.

Here `main` runs in this process against stand-ins reached through the
module's own names (`jw.httpx`, `jw.signal`, `jw.time`, `jw.threading`,
`jw._subreaper`), so nothing process-wide is replaced: no real signal handler
is installed, no real client is made, no thread is started (the heartbeat
thread's target, arguments and daemon flag are recorded) and no clock is slept
on. A run that polls past its script or keeps sleeping raises a
`BaseException`, which `main`'s `except Exception` cannot swallow, so a mutant
that loops fails at once instead of timing out. The broker is a
script of /next-job answers; the shutdown is the handler `main` installed,
called by the script. Every call, sleep and log record lands in one ordered
trace that is compared whole.
"""

from __future__ import annotations

import logging
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest

import jobd.worker.job_worker as jw

HOST = "host-a"
URL = "http://broker.test:8765"
SNAP = {"host": HOST, "host_aliases": ["any"], "free_vram_gb": 8.0, "running": 0}
QUERY = {"host": HOST, "free_vram_gb": 8.0, "running": 0, "wait_s": 30.0}
POLL = ("post", "/next-job", {"json": QUERY, "timeout": 35.0})
REJECT_MSG = (
    "/next-job refused this worker: HTTP %s %s "
    "(%d since last report) — this worker is registered but "
    "CANNOT CLAIM JOBS; a 422 here usually means it is older "
    "than the broker's request schema"
)
REFUSE_MSG = "refusing job %s: required %.1f GB, free %.1f GB, foreign holders %s (%.1f GB)"


class _Resp:
    def __init__(self, status: int, body=None, text: str = "") -> None:
        self.status_code = status
        self.body = body
        self.text = text

    def json(self):
        return self.body


class _Runaway(BaseException):
    """Raised when `main` polls past its script or keeps sleeping: not an
    Exception, so `main`'s own `except Exception` cannot retry it forever."""


_SLEEP_CAP = 30


class _World:
    """Every collaborator of `main`, recording into one trace."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.trace: list[tuple] = []
        self.now = 1000.0
        self.script: list = []  # /next-job answers; see _next_job
        self.sleep_script: dict[int, object] = {}  # sleep number -> action
        self.sleeps = 0
        self.handlers: dict = {}
        self.admission = {"blocked": False}
        self.refuse_error: Exception | None = None
        self.snapshot_error: Exception | None = None
        self.swept: list[str] = []
        self.client = None
        self.dispatched: list[tuple] = []
        self.threads: list[dict] = []
        world = self

        class Thread:
            """Records what `main` would run on a thread; runs nothing."""

            def __init__(self, **kwargs) -> None:
                self.kwargs = kwargs

            def start(self) -> None:
                world.threads.append(self.kwargs)
                world.trace.append(("thread", self.kwargs["target"] is jw.heartbeat_loop))

        class Client:
            def __init__(self, **kwargs) -> None:
                world.trace.append(("client", kwargs))
                world.client = self

            def post(self, path, **kwargs):
                world.trace.append(("post", path, kwargs))
                if path == "/next-job":
                    return world._next_job()
                if world.refuse_error is not None:
                    raise world.refuse_error
                return _Resp(200, {})

        monkeypatch.setattr(
            jw,
            "httpx",
            SimpleNamespace(
                Client=Client,
                TransportError=httpx.TransportError,
                HTTPError=httpx.HTTPError,
            ),
        )
        monkeypatch.setattr(
            jw,
            "signal",
            SimpleNamespace(
                SIGTERM=15,
                SIGINT=2,
                SIGKILL=9,
                signal=lambda sig, handler: self._install(sig, handler),
            ),
        )
        monkeypatch.setattr(
            jw, "time", SimpleNamespace(monotonic=lambda: self.now, sleep=self._sleep)
        )
        monkeypatch.setattr(jw, "threading", SimpleNamespace(Event=threading.Event, Thread=Thread))
        monkeypatch.setattr(
            jw,
            "_subreaper",
            SimpleNamespace(set_child_subreaper=lambda: self.trace.append(("subreaper",))),
        )
        monkeypatch.setattr(jw, "_REAPER_OK", True)
        monkeypatch.setattr(jw, "_setup_logging", lambda: self.trace.append(("setup_logging",)))
        monkeypatch.setattr(jw, "_sweep_stale_scopes", self._sweep)
        monkeypatch.setattr(jw, "hostname", lambda: HOST)
        monkeypatch.setattr(
            jw,
            "_post_event",
            lambda client, event, **kw: self.trace.append(
                ("event", client is self.client, event, kw)
            ),
        )
        monkeypatch.setattr(jw, "heartbeat_loop", lambda *a: None)
        monkeypatch.setattr(jw, "resource_snapshot", self._snapshot)
        monkeypatch.setattr(jw, "_effective_owned_pids", lambda tracked: {"owned", id(tracked)})
        monkeypatch.setattr(jw, "gpu_admission_check", self._admit)
        monkeypatch.setattr(jw, "_reserve_and_dispatch", self._dispatch)
        monkeypatch.setattr(jw, "_graceful_shutdown", self._shutdown)
        monkeypatch.setattr(jw, "_in_flight", {})
        monkeypatch.setattr(sys, "argv", ["jobd-worker", "--jobd-url", URL])
        monkeypatch.setenv("JOBD_API_TOKEN", " tok ")
        monkeypatch.delenv("JOBD_URL", raising=False)
        monkeypatch.delenv("JOBD_WORKER_MAX_CONCURRENT_JOBS", raising=False)

    # -- collaborators ---------------------------------------------------
    def _install(self, sig, handler) -> None:
        self.handlers[sig] = handler
        self.trace.append(("signal", sig))

    def stop(self) -> None:
        """What SIGTERM does: call the handler `main` installed."""
        self.handlers[15](15, None)

    def _sleep(self, s) -> None:
        self.sleeps += 1
        if self.sleeps > _SLEEP_CAP:
            raise _Runaway(f"slept {self.sleeps} times")
        self.trace.append(("sleep", s))
        self.now += s
        action = self.sleep_script.get(self.sleeps)
        if action == "stop":
            self.stop()
        elif callable(action):
            action()

    def _sweep(self) -> list[str]:
        self.trace.append(("sweep",))
        return list(self.swept)

    @property
    def tracked(self):
        """The tracked-pid set main handed its heartbeat thread."""
        return self.threads[0]["args"][1]

    def _snapshot(self, tracked) -> dict:
        self.trace.append(("snapshot", tracked is self.tracked))
        if self.snapshot_error is not None:
            err, self.snapshot_error = self.snapshot_error, None
            raise err
        return dict(SNAP)

    def _admit(self, required, owned) -> dict:
        self.trace.append(("admit", required, owned == {"owned", id(self.tracked)}))
        return dict(self.admission)

    def _dispatch(self, job, *, job_threads, run_in_thread) -> None:
        self.trace.append(("dispatch", job["id"]))
        self.dispatched.append((job, job_threads, run_in_thread))

    def _shutdown(self, client, job_threads) -> dict:
        self.trace.append(("shutdown", client is self.client, list(job_threads)))
        return {"signaled": 2, "aborted": 1}

    def _next_job(self):
        """Pop the next answer: a response, an exception, "stop" (stop and
        answer an empty 200), or ("held", seconds, response) for a long poll
        the broker held for that long."""
        if not self.script:
            raise _Runaway("polled past the script")
        answer = self.script.pop(0)
        if answer == "stop":
            self.stop()
            return _Resp(200, None)
        if isinstance(answer, tuple):
            _, held, answer = answer
            self.now += held
        if isinstance(answer, Exception):
            raise answer
        return answer

    # -- running ---------------------------------------------------------
    def run(self) -> list[tuple]:
        jw.main()
        return self.trace


@pytest.fixture
def world(monkeypatch) -> _World:
    return _World(monkeypatch)


def _start(*, token: bool = True, url: str = URL, swept: list[str] | None = None, reaper=True):
    headers = (
        {"Authorization": "Bearer tok", "X-Jobd-Worker": HOST} if token else {"X-Jobd-Worker": HOST}
    )
    out: list[tuple] = [("setup_logging",)]
    if reaper:
        out.append(("subreaper",))
    out += [("sweep",), ("client", {"base_url": url, "timeout": 60.0, "headers": headers})]
    if swept:
        out.append(("event", True, "stale_scope_sweep", {"host": HOST, "units": swept}))
    out.append(("thread", True))
    return out


START_LOG = "starting on %s -> %s (max_concurrent_jobs=%s)"
STOP_LOG = "stop requested — draining in-flight jobs"
DRAIN_LOG = "drain complete: signaled=%s aborted=%s"


def _start_records(url: str = URL, max_concurrent: int = 1) -> list[tuple]:
    return [
        (
            logging.INFO,
            START_LOG,
            (HOST, url, max_concurrent),
            f"starting on {HOST} -> {url} (max_concurrent_jobs={max_concurrent})",
        )
    ]


END_RECORDS = [
    (logging.INFO, STOP_LOG, (), STOP_LOG),
    (logging.INFO, DRAIN_LOG, (2, 1), "drain complete: signaled=2 aborted=1"),
]


# -- start-up and shutdown -------------------------------------------------


def test_start_up_wires_the_client_handlers_and_heartbeat_then_drains_on_sigterm(
    world, worker_records
):
    world.swept = ["jobd-ns-1.scope", "jobd-ns-2.scope"]
    world.script = ["stop"]
    trace = world.run()

    assert trace == [
        *_start(swept=world.swept),
        ("signal", 15),
        ("signal", 2),
        ("snapshot", True),
        POLL,
        ("sleep", 2),
        ("shutdown", True, []),
    ]
    assert world.handlers[15] is world.handlers[2]
    (hb,) = world.threads
    client, tracked, stop_event = hb["args"]
    assert hb == {
        "target": jw.heartbeat_loop,
        "args": (client, tracked, stop_event),
        "daemon": True,
    }
    assert client is world.client
    assert tracked == set()
    assert stop_event.is_set() is True
    assert jw._scope_ns == jw.scope_namespace(URL)
    assert worker_records == _start_records() + END_RECORDS


@pytest.mark.parametrize("token", [None, "   "])
def test_without_a_token_or_a_swept_scope_or_the_reaper(world, monkeypatch, worker_records, token):
    if token is None:
        monkeypatch.delenv("JOBD_API_TOKEN")
    else:
        monkeypatch.setenv("JOBD_API_TOKEN", token)
    monkeypatch.setattr(jw, "_REAPER_OK", False)
    world.script = ["stop"]
    trace = world.run()

    assert trace == [
        *_start(token=False, reaper=False),
        ("signal", 15),
        ("signal", 2),
        ("snapshot", True),
        POLL,
        ("sleep", 2),
        ("shutdown", True, []),
    ]
    assert worker_records == _start_records() + END_RECORDS


def test_the_broker_url_comes_from_the_flag_else_jobd_url_else_the_default(world, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["jobd-worker"])
    monkeypatch.setenv("JOBD_URL", "http://from-env:1")
    world.script = ["stop"]
    trace = world.run()
    assert (
        "client",
        {
            "base_url": "http://from-env:1",
            "timeout": 60.0,
            "headers": {"Authorization": "Bearer tok", "X-Jobd-Worker": HOST},
        },
    ) in trace
    assert jw._scope_ns == jw.scope_namespace("http://from-env:1")


def test_with_nothing_set_the_broker_is_the_local_default(world, monkeypatch, worker_records):
    monkeypatch.setattr(sys, "argv", ["jobd-worker"])
    world.script = ["stop"]
    trace = world.run()
    default = "http://127.0.0.1:8765"
    assert trace[3] == (
        "client",
        {
            "base_url": default,
            "timeout": 60.0,
            "headers": {"Authorization": "Bearer tok", "X-Jobd-Worker": HOST},
        },
    )
    assert worker_records[0] == _start_records(default)[0]


# -- the poll ----------------------------------------------------------------


def test_a_job_that_passes_the_gate_is_dispatched_and_the_loop_polls_again_at_once(
    world, worker_records
):
    job = {"id": 7, "cmd": ["python", "t.py"], "vram_gb": 6}
    world.script = [_Resp(200, job), "stop"]
    trace = world.run()

    assert trace[len(_start()) + 2 :] == [
        ("snapshot", True),
        POLL,
        ("admit", 6.0, True),
        ("dispatch", 7),
        ("snapshot", True),
        POLL,
        ("sleep", 2),
        ("shutdown", True, []),
    ]
    assert worker_records == _start_records() + END_RECORDS


def test_concurrent_ok_skips_the_gate_and_says_so(world, worker_records):
    job = {"id": 8, "cmd": ["python", "t.py", "#", "CONCURRENT_OK"], "vram_gb": 6}
    world.admission = {"blocked": True}
    world.script = [_Resp(200, job), "stop"]
    trace = world.run()

    # No admission check, and the loop goes on to poll again.
    assert trace[len(_start()) + 2 :] == [
        ("snapshot", True),
        POLL,
        ("dispatch", 8),
        ("snapshot", True),
        POLL,
        ("sleep", 2),
        ("shutdown", True, []),
    ]
    assert (
        worker_records
        == _start_records()
        + [
            (
                logging.WARNING,
                "job %s: live admission gate bypassed via # CONCURRENT_OK marker",
                (8,),
                "job 8: live admission gate bypassed via # CONCURRENT_OK marker",
            )
        ]
        + END_RECORDS
    )


def _blocked(world) -> dict:
    world.admission = {
        "blocked": True,
        "required_gb": 12.0,
        "free_gb": 3.25,
        "foreign_pids": [41, 42],
        "foreign_vram_gb": 9.5,
    }
    return {"id": 9, "cmd": ["python", "t.py"], "vram_gb": 12, "dispatch_seq": 4}


REFUSE_POST = (
    "post",
    "/jobs/9/refuse-admission",
    {
        "headers": {"X-Jobd-Dispatch": "4"},
        "json": {
            "required_gb": 12.0,
            "free_gb": 3.25,
            "foreign_pids": [41, 42],
            "foreign_vram_gb": 9.5,
        },
        "timeout": 10.0,
    },
)
REFUSE_RECORD = (
    logging.INFO,
    REFUSE_MSG,
    (9, 12.0, 3.25, [41, 42], 9.5),
    "refusing job 9: required 12.0 GB, free 3.2 GB, foreign holders [41, 42] (9.5 GB)",
)


def test_a_job_the_gate_blocks_is_refused_back_and_the_loop_cools_off_5s(world, worker_records):
    job = _blocked(world)
    world.script = [_Resp(200, job), "stop"]
    trace = world.run()

    assert trace[len(_start()) + 2 :] == [
        ("snapshot", True),
        POLL,
        ("admit", 12.0, True),
        REFUSE_POST,
        ("sleep", 5),
        ("snapshot", True),
        POLL,
        ("sleep", 2),
        ("shutdown", True, []),
    ]
    assert worker_records == _start_records() + [REFUSE_RECORD] + END_RECORDS


def test_a_refusal_that_cannot_be_posted_is_logged_and_still_cools_off(world, worker_records):
    job = _blocked(world)
    err = httpx.ConnectError("refused")
    world.refuse_error = err
    world.script = [_Resp(200, job), "stop"]
    trace = world.run()

    assert trace[len(_start()) + 2 :] == [
        ("snapshot", True),
        POLL,
        ("admit", 12.0, True),
        REFUSE_POST,
        ("sleep", 5),
        ("snapshot", True),
        POLL,
        ("sleep", 2),
        ("shutdown", True, []),
    ]
    assert (
        worker_records
        == _start_records()
        + [
            REFUSE_RECORD,
            (
                logging.ERROR,
                "refuse-admission post failed for job %s: %s",
                (9, err),
                "refuse-admission post failed for job 9: refused",
            ),
        ]
        + END_RECORDS
    )


def test_a_poll_the_broker_held_is_followed_at_once_and_a_fast_one_waits_2s(world):
    # Held 15 s (half the long-poll): no backoff. Held 14.9 s: backoff.
    world.script = [("held", 15.0, _Resp(200, None)), ("held", 14.9, _Resp(200, None)), "stop"]
    trace = world.run()

    assert trace[len(_start()) + 2 :] == [
        ("snapshot", True),
        POLL,
        ("snapshot", True),
        POLL,
        ("sleep", 2),
        ("snapshot", True),
        POLL,
        ("sleep", 2),
        ("shutdown", True, []),
    ]


def test_a_refused_claim_is_reported_at_once_then_at_most_once_a_minute(world, worker_records):
    body = "bad\nschema " + "x" * 300
    shown = ("bad schema " + "x" * 300)[:200]
    # The clock starts at 1000 and each fast poll is followed by a 2 s sleep.
    world.script = [
        _Resp(422, None, body),  # at 1000: the first, reported
        _Resp(422, None, body),  # at 1002: counted
        ("held", 56.0, _Resp(422, None, body)),  # at 1060, exactly 60 s on: counted
        ("held", 0.5, _Resp(503, None, "down")),  # at 1060.5: reported, the third since
        "stop",
    ]
    trace = world.run()

    # The held poll is followed at once; the rest back off.
    assert [t for t in trace if t[0] == "sleep"] == [("sleep", 2)] * 4
    assert (
        worker_records
        == _start_records()
        + [
            (
                logging.WARNING,
                REJECT_MSG,
                (422, shown, 1),
                REJECT_MSG % (422, shown, 1),
            ),
            (
                logging.WARNING,
                REJECT_MSG,
                (503, "down", 3),
                REJECT_MSG % (503, "down", 3),
            ),
        ]
        + END_RECORDS
    )


def test_a_poll_that_raises_is_logged_and_the_loop_waits_5s(world, worker_records):
    err = OSError("no /proc")
    world.snapshot_error = err
    world.script = ["stop"]
    trace = world.run()

    assert trace[len(_start()) + 2 :] == [
        ("snapshot", True),
        ("sleep", 5),
        ("snapshot", True),
        POLL,
        ("sleep", 2),
        ("shutdown", True, []),
    ]
    assert (
        worker_records
        == _start_records()
        + [(logging.ERROR, "poll error: %s", (err,), "poll error: no /proc")]
        + END_RECORDS
    )


# -- capacity and job threads -------------------------------------------------


def test_a_full_worker_does_not_poll_until_a_slot_frees(world, monkeypatch, worker_records):
    monkeypatch.setenv("JOBD_WORKER_MAX_CONCURRENT_JOBS", "2")
    jw._in_flight.update({1: {}, 2: {}})
    world.sleep_script = {2: lambda: jw._in_flight.pop(2)}
    world.script = ["stop"]
    trace = world.run()

    assert trace[len(_start()) + 2 :] == [
        ("sleep", 1.0),
        ("sleep", 1.0),
        ("snapshot", True),
        POLL,
        ("sleep", 2),
        ("shutdown", True, []),
    ]
    assert worker_records == _start_records(max_concurrent=2) + END_RECORDS


class _JobThread:
    def __init__(self, name: str, alive: bool) -> None:
        self.name, self.alive = name, alive

    def is_alive(self) -> bool:
        return self.alive

    def __repr__(self) -> str:
        return self.name


def test_finished_job_threads_are_pruned_and_the_live_ones_are_drained(world, monkeypatch):
    a, b = {"id": 1, "cmd": ["x"]}, {"id": 2, "cmd": ["x"]}
    world.script = [_Resp(200, a), _Resp(200, b), "stop"]
    done, live = _JobThread("done", False), _JobThread("live", True)

    def dispatch(job, *, job_threads, run_in_thread):
        world.trace.append(("dispatch", job["id"]))
        job_threads.append(done if job["id"] == 1 else live)

    monkeypatch.setattr(jw, "_reserve_and_dispatch", dispatch)
    trace = world.run()
    assert trace[-1] == ("shutdown", True, [live])


def test_the_dispatch_thread_runs_the_job_then_releases_everything_it_held(
    world, monkeypatch, worker_records
):
    job = {"id": 11, "cmd": ["x"]}
    world.script = [_Resp(200, job), "stop"]
    world.run()
    ((got, job_threads, run_in_thread),) = world.dispatched
    assert got is job
    assert job_threads == []

    runs: list[tuple] = []
    err = RuntimeError("boom")
    monkeypatch.setattr(jw, "run_job", lambda client, j, tracked: runs.append((client, j, tracked)))
    for registry in ("_drain_hooks", "_in_flight_pids"):
        monkeypatch.setattr(jw, registry, {11: object(), 12: object()})
    jw._in_flight.update({11: {}, 12: {}})

    run_in_thread(job)
    assert runs == [(world.client, job, world.tracked)]
    assert list(jw._drain_hooks) == list(jw._in_flight_pids) == list(jw._in_flight) == [12]

    # A job whose run raises is logged and released all the same.
    def boom(client, j, tracked):
        raise err

    monkeypatch.setattr(jw, "run_job", boom)
    jw._drain_hooks[11] = jw._in_flight_pids[11] = jw._in_flight[11] = object()
    before = len(worker_records)
    run_in_thread(job)
    assert worker_records[before:] == [
        (logging.ERROR, "run_job error: %s", (err,), "run_job error: boom")
    ]
    assert list(jw._drain_hooks) == list(jw._in_flight_pids) == list(jw._in_flight) == [12]


def test_a_worker_started_within_a_minute_of_boot_reports_its_first_refused_claim(
    world, worker_records
):
    """`time.monotonic()` counts from boot (it equals /proc/uptime on Linux),
    so a worker systemd starts at boot polls for the first time with the
    clock well under 60. The first refused claim is reported at once there
    too, and the next one inside the minute is still only counted."""
    world.now = 20.0
    world.script = [_Resp(422, None, "schema"), _Resp(422, None, "schema"), "stop"]
    world.run()
    assert (
        worker_records
        == _start_records()
        + [
            (logging.WARNING, REJECT_MSG, (422, "schema", 1), REJECT_MSG % (422, "schema", 1)),
        ]
        + END_RECORDS
    )
