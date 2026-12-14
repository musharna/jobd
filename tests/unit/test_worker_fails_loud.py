"""The worker says what went wrong: bad settings stop it, loop errors carry tracebacks.

Three silences, each found by the 2026-12-14 fail-loud audit:

- A numeric env knob that did not parse read as its default:
  `JOBD_WORKER_MAX_WALL_S=4h` was no wall-clock cap at all,
  `JOBD_WORKER_MAX_CONCURRENT_JOBS=two` one slot, `JOBD_WORKER_DRAIN_GRACE_S=90s`
  60 s. Nothing was logged. Each now raises naming the variable and its value,
  and `main` checks them, and worker.yaml, before it does anything else.
- `poll_signals` wrapped its GET /signal in `except Exception: pass`, so a reply
  it could not read, or a raise while acting on a cancel, was passed over every
  2 s for the life of the job with nothing in the log.
- The heartbeat loop, the /next-job poll loop and the two run_job catch-alls
  logged `str(e)` alone: a KeyError read as "heartbeat error: 'adopted'", with
  no type and no traceback. A broker outage stays one line; anything else now
  carries its traceback.

Every test drives the real function in this process; nothing is started (no
worker, no thread, no scope, no subprocess).
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from types import SimpleNamespace

import httpx
import pytest

import jobd.worker.job_worker as jw
from tests.unit.test_main_survivors import _Resp as _MainResp
from tests.unit.test_main_survivors import _World

LOGGER = "jobd.worker"


@pytest.fixture
def records() -> Iterator[list[logging.LogRecord]]:
    """The raw records `jobd.worker` emits, exc_info included."""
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


def _exc_type(record: logging.LogRecord) -> type[BaseException] | None:
    return record.exc_info[0] if record.exc_info else None


# --- numeric env knobs ---------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "bad", "read", "good", "expected"),
    [
        ("JOBD_WORKER_MAX_WALL_S", "4h", lambda: jw._env_int("JOBD_WORKER_MAX_WALL_S"), "14400", 14400),
        ("JOBD_WORKER_IDLE_TIMEOUT_S", "10m", lambda: jw._env_int("JOBD_WORKER_IDLE_TIMEOUT_S"), "600", 600),
        ("JOBD_WORKER_FIRST_OUTPUT_TIMEOUT_S", "1.5", lambda: jw._env_int("JOBD_WORKER_FIRST_OUTPUT_TIMEOUT_S"), "90", 90),
        ("JOBD_WORKER_MAX_CONCURRENT_JOBS", "two", jw._max_concurrent_jobs, "3", 3),
        ("JOBD_WORKER_DRAIN_GRACE_S", "90s", jw._drain_grace_s, "90", 90.0),
    ],
    ids=["max-wall", "idle", "first-output", "max-concurrent", "drain-grace"],
)  # fmt: skip
def test_a_knob_that_does_not_parse_is_refused_naming_it_and_a_number_is_read(
    monkeypatch, name, bad, read, good, expected
):
    monkeypatch.setenv(name, bad)
    with pytest.raises(ValueError) as info:
        read()
    assert str(info.value).startswith(f"{name}={bad!r} is not "), info.value

    monkeypatch.setenv(name, good)
    assert read() == expected


def test_unset_blank_and_non_positive_knobs_keep_their_documented_meaning(monkeypatch):
    for raw in (None, "", "  ", "0", "-5"):
        for name in jw._ENV_INT_KNOBS:
            if raw is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, raw)
            assert jw._env_int(name) is None, (name, raw)  # unbounded
    monkeypatch.setenv("JOBD_WORKER_MAX_CONCURRENT_JOBS", "0")
    assert jw._max_concurrent_jobs() == 1
    monkeypatch.setenv("JOBD_WORKER_DRAIN_GRACE_S", "-1")
    assert jw._drain_grace_s() == jw.DRAIN_GRACE_DEFAULT_S


# --- main refuses to start ------------------------------------------------------


@pytest.fixture
def world(monkeypatch, tmp_path) -> _World:
    w = _World(monkeypatch)
    for name in (*jw._ENV_INT_KNOBS, "JOBD_WORKER_DRAIN_GRACE_S", "JOBD_WORKER_TAGS"):
        monkeypatch.delenv(name, raising=False)
    # Real capability detection, on a HOME with no worker.yaml; reset after.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("JOBD_WORKER_CONFIG", raising=False)
    monkeypatch.setattr(jw, "_CAPS", None)
    return w


@pytest.mark.parametrize(
    ("name", "value", "needle"),
    [
        ("JOBD_WORKER_MAX_WALL_S", "4h", "JOBD_WORKER_MAX_WALL_S='4h' is not a whole number"),
        ("JOBD_WORKER_MAX_CONCURRENT_JOBS", "two", "JOBD_WORKER_MAX_CONCURRENT_JOBS='two'"),
        ("JOBD_WORKER_DRAIN_GRACE_S", "90s", "JOBD_WORKER_DRAIN_GRACE_S='90s' is not a number"),
        ("JOBD_WORKER_CONFIG", "<missing>", "(JOBD_WORKER_CONFIG) cannot be read"),
    ],
    ids=["max-wall", "max-concurrent", "drain-grace", "worker-yaml"],
)
def test_main_refuses_a_setting_it_cannot_use_before_any_side_effect(
    world, monkeypatch, tmp_path, name, value, needle
):
    if value == "<missing>":
        value = str(tmp_path / "typo-worker.yaml")
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit) as info:
        world.run()
    assert str(info.value.code).startswith("jobd-worker: "), info.value.code
    assert needle in str(info.value.code), info.value.code
    # Only logging was set up: no subreaper, no scope sweep, no client, no thread.
    assert world.trace == [("setup_logging",)]


def test_main_with_usable_settings_starts_as_before(world, monkeypatch):
    """The control: the same knobs, written as numbers, start the worker."""
    monkeypatch.setenv("JOBD_WORKER_MAX_WALL_S", "14400")
    monkeypatch.setenv("JOBD_WORKER_MAX_CONCURRENT_JOBS", "2")
    monkeypatch.setenv("JOBD_WORKER_DRAIN_GRACE_S", "90")
    world.script = ["stop"]
    trace = world.run()
    assert trace[:3] == [("setup_logging",), ("subreaper",), ("sweep",)]
    assert ("thread", True) in trace


# --- loop errors carry their traceback; an outage stays one line ---------------


class _Stop:
    """A stop event that reads set after `n` waits."""

    def __init__(self, n: int) -> None:
        self.n = n

    def is_set(self) -> bool:
        return self.n <= 0

    def wait(self, timeout=None) -> bool:
        self.n -= 1
        return self.is_set()


class _HeartbeatClient:
    def __init__(self, answers: list) -> None:
        self.answers = answers

    def post(self, path, **kw):
        a = self.answers.pop(0)
        if isinstance(a, BaseException):
            raise a
        return a


def test_a_heartbeat_bug_is_logged_with_its_traceback_an_outage_without(monkeypatch, records):
    monkeypatch.setattr(jw, "resource_snapshot", lambda tracked: {"host": "h"})
    monkeypatch.setattr(jw, "_start_adopted_watchers", lambda *a: [])
    outage = httpx.ConnectError("refused")
    client = _HeartbeatClient([_MainResp(200, ["not", "a", "dict"]), outage, _MainResp(200, {})])

    jw.heartbeat_loop(client, set(), _Stop(3))  # type: ignore[arg-type]

    got = [(r.levelno, r.getMessage(), _exc_type(r)) for r in records]
    assert got == [
        (logging.ERROR, "heartbeat error: 'list' object has no attribute 'get'", AttributeError),
        (logging.ERROR, "heartbeat error: refused", None),
    ]


def test_a_poll_loop_bug_is_logged_with_its_traceback_an_outage_without(world, records):
    world.snapshot_error = KeyError("host_aliases")
    world.script = [httpx.ConnectError("refused"), "stop"]
    world.run()

    errors = [(r.getMessage(), _exc_type(r)) for r in records if r.levelno == logging.ERROR]
    assert errors == [
        ("poll error: 'host_aliases'", KeyError),
        ("poll error: refused", None),
    ]


def test_a_run_job_that_raises_is_logged_with_its_traceback(world, monkeypatch, records):
    world.script = [_MainResp(200, {"id": 11, "cmd": ["true"]}), "stop"]
    world.run()
    ((_job, _threads, run_in_thread),) = world.dispatched

    def boom(client, job, tracked):
        raise RuntimeError("boom")

    monkeypatch.setattr(jw, "run_job", boom)
    del records[:]
    run_in_thread({"id": 11})
    assert [(r.getMessage(), _exc_type(r)) for r in records] == [
        ("run_job error: boom", RuntimeError)
    ]


# --- poll_signals ---------------------------------------------------------------


class _SignalClient:
    def __init__(self, replies: list) -> None:
        self.replies = replies
        self.gets = 0

    def get(self, path, **kw):
        self.gets += 1
        r = self.replies.pop(0) if self.replies else _MainResp(200, {"signal": None})
        if isinstance(r, BaseException):
            raise r
        return r


class _Proc:
    pid = 424242

    def __init__(self) -> None:
        self.sent: list[int] = []

    def send_signal(self, sig) -> None:
        self.sent.append(sig)


def _poll(monkeypatch, replies: list, polls: int):
    """Run poll_signals for at most `polls` iterations; no timer is started."""
    monkeypatch.setattr(jw.threading, "Timer", _NoTimer)
    client = _SignalClient(replies)
    run = jw._WorkloadRun(
        client,  # type: ignore[arg-type]
        {"id": 7, "project": "p"},
        _Proc(),  # type: ignore[arg-type]
        None,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )
    run.first_output_timeout_s = None
    run.stop_signal = _Stop(polls)  # type: ignore[assignment]
    run.poll_signals()
    return run, client


class _NoTimer:
    def __init__(self, interval, fn) -> None:
        self.interval = interval

    def start(self) -> None:
        pass

    def cancel(self) -> None:
        pass


def test_a_signal_reply_it_cannot_read_is_logged_whole_then_a_cancel_is_honoured(
    monkeypatch, records
):
    replies = [_MainResp(200, ["cancel"]), _MainResp(200, {"signal": "cancel"})]
    run, client = _poll(monkeypatch, replies, polls=5)

    assert client.gets == 2
    assert run.got_signal == "cancel"  # the loop survived and acted on the next reply
    errors = [r for r in records if r.levelno == logging.ERROR]
    assert len(errors) == 1, [r.getMessage() for r in records]
    rec = errors[0]
    assert rec.getMessage() == (
        "job 7: GET /signal answered but its reply could not be acted on; "
        "a pending cancel or preempt may be going unheard"
    )
    assert _exc_type(rec) is AttributeError


def test_a_raise_while_acting_on_a_cancel_is_logged_not_passed_over(monkeypatch, records):
    boom = OSError("send_signal failed")
    calls: list[str] = []

    def initiate(self, kind, reason, grace_s):
        calls.append(kind)
        if len(calls) == 1:
            raise boom
        self.got_signal = kind

    monkeypatch.setattr(jw._WorkloadRun, "initiate_termination", initiate)
    run, _client = _poll(
        monkeypatch, [_MainResp(200, {"signal": "cancel"}), _MainResp(200, {"signal": "cancel"})], 5
    )
    assert calls == ["cancel", "cancel"]
    assert run.got_signal == "cancel"
    errors = [r for r in records if r.levelno == logging.ERROR]
    assert [(_exc_type(r), r.exc_info[1] if r.exc_info else None) for r in errors] == [
        (OSError, boom)
    ]


def test_an_unanswered_signal_poll_is_logged_once_per_outage(monkeypatch, records):
    replies = [
        httpx.ConnectError("refused"),
        httpx.ReadTimeout("slow"),
        _MainResp(503, {}),
        _MainResp(200, {"signal": None}),
        _MainResp(200, {"signal": "cancel"}),
    ]
    run, client = _poll(monkeypatch, replies, polls=9)

    assert client.gets == 5
    assert run.got_signal == "cancel"
    assert [(r.levelno, r.getMessage(), _exc_type(r)) for r in records] == [
        (
            logging.WARNING,
            "job 7: GET /signal got no answer (ConnectError('refused')); polling on, and a "
            "cancel or preempt waits until it is answered",
            None,
        ),
        (logging.INFO, "job 7: GET /signal answered again after 3 failed poll(s)", None),
    ]


def test_quiet_polls_still_log_nothing(monkeypatch, records):
    """The control: a broker answering 'no signal' every time is silent."""
    run, client = _poll(monkeypatch, [], polls=4)
    assert client.gets == 4
    assert run.got_signal is None
    assert records == []


# --- review round 2 ---------------------------------------------------------------
#
# poll_signals caught only httpx.TransportError around the GET, so any other
# exception from it (DecodingError and TooManyRedirects are httpx errors that
# are not transport errors) escaped and ended the signal thread for the rest
# of the job: no cancel, no preempt, no wall/idle/first-output watchdog.


@pytest.mark.parametrize(
    "error",
    [
        httpx.DecodingError("bad gzip body"),
        httpx.TooManyRedirects("redirect loop"),
        RuntimeError("unexpected"),
        httpx.ConnectError("refused"),  # the control: a transport error, as before
    ],
    ids=["decoding", "redirects", "runtime", "transport-control"],
)
def test_a_get_that_raises_anything_keeps_the_loop_polling_and_a_later_cancel_lands(
    monkeypatch, records, error
):
    replies = [error, error, _MainResp(200, {"signal": "cancel"})]
    run, client = _poll(monkeypatch, replies, polls=9)

    assert client.gets == 3  # it polled past both failures...
    assert run.got_signal == "cancel"  # ...and acted on the cancel after them
    traceback = None if isinstance(error, httpx.TransportError) else type(error)
    assert [(r.levelno, r.getMessage(), _exc_type(r)) for r in records] == [
        (
            logging.WARNING,
            f"job 7: GET /signal got no answer ({error!r}); polling on, and a "
            "cancel or preempt waits until it is answered",
            traceback,
        ),
        (logging.INFO, "job 7: GET /signal answered again after 2 failed poll(s)", None),
    ]


# main's start-up config check called _caps(), which runs capability detection
# and so NVML: nvmlInit() has no timeout, and on a host whose GPU driver is hung
# it blocks before the subreaper is set and stale scopes are swept.


def test_main_sets_the_subreaper_and_sweeps_scopes_before_any_nvml_probe(world, monkeypatch):
    def probe(name, result=None):
        def record(*args, **kwargs):
            world.trace.append(("nvml-probe", name))
            return result

        return record

    fake_nvml = SimpleNamespace(
        nvmlInit=probe("nvmlInit"),
        nvmlShutdown=probe("nvmlShutdown"),
        nvmlDeviceGetCount=probe("nvmlDeviceGetCount", 0),
        NVMLError=Exception,
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)
    monkeypatch.setattr(jw, "pynvml", fake_nvml)
    monkeypatch.setattr(jw, "_NVML_OK", None)
    monkeypatch.setattr(jw, "_detect_caps", probe("detect", jw.Capabilities()))
    world.script = ["stop"]

    trace = world.run()

    assert trace[:3] == [("setup_logging",), ("subreaper",), ("sweep",)]
    probes = [i for i, step in enumerate(trace) if step[0] == "nvml-probe"]
    assert probes == [], f"NVML probed during start-up: {[trace[i] for i in probes]}"

    # The control: the recorder sees a probe when one happens.
    jw._caps()
    assert world.trace[-1] == ("nvml-probe", "detect")


def test_main_still_refuses_an_unusable_worker_yaml_before_the_subreaper(
    world, monkeypatch, tmp_path
):
    """Validating worker.yaml without NVML keeps the refusal ahead of every side effect."""
    cfg = tmp_path / "worker.yaml"
    cfg.write_text("gpu: false\ntags: [a, b\n")
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(cfg))
    monkeypatch.setattr(jw, "_detect_caps", lambda: pytest.fail("start-up probed capabilities"))
    with pytest.raises(SystemExit, match="cannot be read: ParserError"):
        world.run()
    assert world.trace == [("setup_logging",)]

    cfg.write_text("gpu: false\n")  # the control: a usable file starts the worker
    world.script = ["stop"]
    started = len(world.trace)
    assert world.run()[started : started + 3] == [("setup_logging",), ("subreaper",), ("sweep",)]
