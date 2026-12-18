"""Logging and observability audit (2026-12-15): what is logged on success and
on failure, whether a failure line carries enough context to act on, and that
secrets never reach a log.

Three questions, asked of every path below:

1. Does the success path log what an operator needs (and nothing secret)?
2. Does the failure path log the failure, at the right level, naming the job
   it happened to? The worker runs up to ``max_concurrent_jobs`` jobs at once,
   all writing to one stderr/journal stream, so a per-job failure line that
   does not name its job cannot be attributed to one.
3. Does a secret handed to jobd (a job's submitted ``env``, the broker bearer
   token) stay out of every log line, events.jsonl, and the MCP call log?

Records are taken by a handler of this file's own with the logger at DEBUG and
propagation off for the test, so pytest's capture handler cannot re-raise a
format error and the INFO lines (dropped at the default WARNING) are seen.

Every test that asserts something is absent, or that a failure is logged, also
drives the legitimate path in the same test and checks it worked. Tests marked
``xfail(strict=True)`` reproduce a defect found by this audit; each one puts its
positive-control assertions first, so the assertion that fails is the one the
reason names.
"""

from __future__ import annotations

import json
import logging
import signal
import sqlite3
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event

import jobd.worker.job_worker as jw
from jobd.broker.events import _emit_event
from jobd.broker.routes.probes import _NOT_READY_REASON
from jobd.mcp import server as mcp_server

# A value that must never appear in any log, event row or call log. Distinctive
# enough that a substring hit cannot be a coincidence.
SECRET = "tok-9f8e7d6c5b4a-DO-NOT-LOG"

WORKER = "jobd.worker"
BROKER = "jobd"


# --- rig -------------------------------------------------------------------


@pytest.fixture
def capture() -> Iterator[Callable[[str], list[logging.LogRecord]]]:
    """capture(name) -> the live list of records logger `name` emits from now on."""
    attached: list[tuple[logging.Logger, logging.Handler, int, bool]] = []

    def _capture(name: str) -> list[logging.LogRecord]:
        logger = logging.getLogger(name)
        kept: list[logging.LogRecord] = []

        class _Keep(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                kept.append(record)

        handler = _Keep(level=logging.DEBUG)
        attached.append((logger, handler, logger.level, logger.propagate))
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        return kept

    yield _capture
    for logger, handler, level, propagate in reversed(attached):
        logger.removeHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate


def _lines(records: list[logging.LogRecord]) -> list[tuple[int, str]]:
    return [(r.levelno, r.getMessage()) for r in records]


def _rendered(records: list[logging.LogRecord]) -> str:
    """Every record as a handler would write it, traceback included."""
    fmt = logging.Formatter("%(levelname)s %(name)s %(message)s")
    return "\n".join(fmt.format(r) for r in records)


class _Broker:
    """A real httpx.Client on a MockTransport: records every request whole and
    raises the transport error named for a path. Thread-safe: run_job's signal
    poll and output stream call it from different threads."""

    def __init__(self, on_get: Callable[[str], dict] | None = None) -> None:
        self.requests: list[tuple[str, str, bytes]] = []
        self.fail_on: dict[str, Exception] = {}
        # A path here fails only this many times, then answers: for a caller
        # that retries until the broker answers, a standing failure never ends.
        self.fail_times: dict[str, int] = {}
        self.on_get = on_get
        self.lock = threading.Lock()
        self.client = httpx.Client(
            base_url="http://broker.test", transport=httpx.MockTransport(self._handle)
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        with self.lock:
            self.requests.append((request.method, path, request.content))
            exc = self.fail_on.get(path)
            if exc is not None and path in self.fail_times:
                self.fail_times[path] -= 1
                if self.fail_times[path] <= 0:
                    del self.fail_on[path], self.fail_times[path]
        if exc is not None:
            raise exc
        if request.method == "GET" and self.on_get is not None:
            return httpx.Response(200, json=self.on_get(path))
        return httpx.Response(200, json={})

    def posts(self, path: str) -> list[bytes]:
        with self.lock:
            return [body for m, p, body in self.requests if m == "POST" and p == path]

    def all_bytes(self) -> bytes:
        with self.lock:
            return b"\n".join(body for _, _, body in self.requests)


@pytest.fixture
def broker() -> Iterator[_Broker]:
    b = _Broker()
    yield b
    b.client.close()


def _child(code: str) -> list[str]:
    return [sys.executable, "-I", "-c", code]


CHILD_ENV_BASE = {"LC_ALL": "C.UTF-8"}
PRINT_TOKEN = "import os, sys; sys.stdout.write(os.environ['API_TOKEN'])"


def _spawn_ok_with_secret(b: _Broker, job_id: int, cwd: Path) -> None:
    """Positive control shared by the spawn tests: a workload handed a secret
    in its env starts, receives it, and nothing is posted for it."""
    cmd = _child(PRINT_TOKEN)
    proc = jw._spawn_workload(
        b.client, job_id, cmd, str(cwd), {**CHILD_ENV_BASE, "API_TOKEN": SECRET}
    )
    assert proc is not None
    out, _ = proc.communicate(timeout=60)
    assert (out, proc.returncode) == (SECRET.encode(), 0)
    assert b.requests == []


# --- worker: starting a workload --------------------------------------------


def test_job_start_logs_the_command_and_never_the_env_values(capture, broker, tmp_path):
    rec = capture(WORKER)
    cmd = _child(PRINT_TOKEN)
    env = {**CHILD_ENV_BASE, "API_TOKEN": SECRET}

    proc = jw._spawn_workload(broker.client, 31, cmd, str(tmp_path), env)

    assert proc is not None
    out, _ = proc.communicate(timeout=60)
    # The workload really received the secret: it was passed, just not logged.
    assert (out, proc.returncode) == (SECRET.encode(), 0)
    assert _lines(rec) == [(logging.INFO, f"starting job 31: {cmd}")]
    assert SECRET not in _rendered(rec)
    assert broker.requests == []


def test_a_spawn_failure_is_logged_and_settled_without_any_env_value(capture, broker, tmp_path):
    rec = capture(WORKER)
    _spawn_ok_with_secret(broker, 32, tmp_path)
    rec.clear()
    cmd = _child(PRINT_TOKEN)
    # A NUL byte makes Popen refuse the env before any process exists. The
    # refusal must not carry the value into the worker log or the job's log.
    env = {**CHILD_ENV_BASE, "API_TOKEN": SECRET + "\x00"}

    assert jw._spawn_workload(broker.client, 32, cmd, str(tmp_path), env) is None

    assert _lines(rec) == [
        (logging.INFO, f"starting job 32: {cmd}"),
        (logging.ERROR, "failed to start job 32: embedded null byte"),
    ]
    assert broker.posts("/jobs/32/log") == [b"[worker setup error] embedded null byte\n"]
    assert [json.loads(b) for b in broker.posts("/jobs/32/complete")] == [
        {"exit_code": 127, "final_state": "failed"}
    ]
    assert SECRET not in _rendered(rec)
    assert SECRET.encode() not in broker.all_bytes()


def test_a_failed_terminal_post_after_a_spawn_failure_names_the_job(
    capture, broker, tmp_path, monkeypatch
):
    # The terminal POST is retried until the broker answers (#307), as a finished
    # job's is: fail it once, without the real backoff sleeps. A standing failure
    # would retry for good, and only pytest-timeout would end the test.
    monkeypatch.setattr(jw, "_COMPLETE_RETRY_BACKOFF_S", (0, 0, 0, 0))
    rec = capture(WORKER)
    _spawn_ok_with_secret(broker, 33, tmp_path)
    missing = tmp_path / "gone"
    broker.fail_on["/jobs/7300033/complete"] = httpx.ReadTimeout("no answer")
    broker.fail_times["/jobs/7300033/complete"] = 1

    assert jw._spawn_workload(broker.client, 7300033, _child("pass"), str(missing), {}) is None

    assert [m for lvl, m in _lines(rec) if lvl == logging.ERROR] == [
        f"failed to start job 7300033: [Errno 2] No such file or directory: '{missing}'"
    ]
    # The defect: with several jobs in flight, this line belonged to none of them.
    assert [m for lvl, m in _lines(rec) if lvl == logging.WARNING] == [
        "complete POST error for job 7300033 (attempt 1): no answer"
    ]
    # The failed POST did not drop the verdict: the retry delivered it.
    assert [json.loads(b) for b in broker.posts("/jobs/7300033/complete")] == [
        {"exit_code": 127, "final_state": "failed"}
    ] * 2


def test_a_failed_setup_error_log_post_is_reported_as_that_post(capture, broker, tmp_path):
    rec = capture(WORKER)
    _spawn_ok_with_secret(broker, 34, tmp_path)
    missing = tmp_path / "gone"
    broker.fail_on["/jobs/7300034/log"] = httpx.ConnectError("broker unreachable")

    assert jw._spawn_workload(broker.client, 7300034, _child("pass"), str(missing), {}) is None

    errors = [m for lvl, m in _lines(rec) if lvl == logging.ERROR]
    assert (
        errors[0]
        == f"failed to start job 7300034: [Errno 2] No such file or directory: '{missing}'"
    )
    assert len(broker.posts("/jobs/7300034/log")) == 1
    # The defect: the line blamed /complete, a request this failure used to
    # skip. It names the /log POST that failed; the verdict is still sent (#307;
    # test_a_failed_setup_error_log_post_still_settles_the_job pins that).
    assert errors[1:] == ["job 7300034: setup-error log POST failed: broker unreachable"]
    assert [json.loads(b) for b in broker.posts("/jobs/7300034/complete")] == [
        {"exit_code": 127, "final_state": "failed"}
    ]


def test_a_failed_setup_error_log_post_still_settles_the_job(capture, broker, tmp_path):
    capture(WORKER)
    _spawn_ok_with_secret(broker, 35, tmp_path)
    missing = tmp_path / "gone"
    broker.fail_on["/jobs/7300035/log"] = httpx.ConnectError("broker unreachable")

    assert jw._spawn_workload(broker.client, 7300035, _child("pass"), str(missing), {}) is None

    assert len(broker.posts("/jobs/7300035/log")) == 1
    # The defect: the job's only failure report is the /complete, and a blip on
    # the cosmetic /log line before it means it is never sent at all.
    assert [json.loads(b) for b in broker.posts("/jobs/7300035/complete")] == [
        {"exit_code": 127, "final_state": "failed"}
    ]


# --- worker: a live workload --------------------------------------------------


def _workload_run(b: _Broker, job_id: int, proc) -> jw._WorkloadRun:
    return jw._WorkloadRun(
        b.client,
        {"id": job_id},
        proc,
        None,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )


@pytest.mark.xfail(
    strict=True,
    reason="stream_output logs a failed output POST as 'log POST error: <e>' with no job id",
)
def test_a_failed_output_post_names_the_job(capture, broker, tmp_path, monkeypatch):
    import subprocess

    monkeypatch.delenv("JOBD_WORKER_FIRST_OUTPUT_TIMEOUT_S", raising=False)
    rec = capture(WORKER)
    # Positive control: a healthy stream posts the output and logs nothing.
    ok = subprocess.Popen(_child("print('hello', flush=True)"), stdout=subprocess.PIPE)
    _workload_run(broker, 36, ok).stream_output()
    assert ok.wait(timeout=60) == 0
    assert b"".join(broker.posts("/jobs/36/log")) == b"hello\n"
    assert rec == []

    broker.fail_on["/jobs/7300037/log"] = httpx.ConnectError("refused")
    bad = subprocess.Popen(_child("print('hello', flush=True)"), stdout=subprocess.PIPE)
    run = _workload_run(broker, 7300037, bad)
    run.stream_output()
    assert bad.wait(timeout=60) == 0

    assert run.stdout_closed is True
    assert b"".join(broker.posts("/jobs/7300037/log")) == b"hello\n"
    errors = [m for lvl, m in _lines(rec) if lvl == logging.ERROR]
    assert len(errors) == 1 and "refused" in errors[0]
    # The defect: whose output was just lost?
    assert "7300037" in errors[0], errors[0]


class _NoSignalProc:
    """A process the worker may not signal (EPERM): the only way to reach the
    send_signal failure branch without a real process the test cannot own."""

    pid = 999_999

    def send_signal(self, sig):
        raise PermissionError(1, "Operation not permitted")


@pytest.mark.xfail(
    strict=True,
    reason="signal_workload logs a failed direct signal as 'proc.send_signal <sig> error: <e>' with no job id",
)
def test_a_failed_direct_signal_names_the_job(capture, broker):
    import subprocess

    rec = capture(WORKER)
    # Positive control: an unscoped (fast_path) workload really gets the signal.
    live = subprocess.Popen(_child("import time; time.sleep(60)"))
    try:
        _workload_run(broker, 38, live).signal_workload("TERM")
        assert live.wait(timeout=30) == -signal.SIGTERM
    finally:
        if live.poll() is None:  # pragma: no cover - only if the signal never landed
            live.kill()
    assert rec == []

    _workload_run(broker, 7300039, _NoSignalProc()).signal_workload("TERM")

    errors = [m for lvl, m in _lines(rec) if lvl == logging.ERROR]
    assert len(errors) == 1 and "[Errno 1] Operation not permitted" in errors[0]
    # The defect: a cancel that cannot land is the line an operator greps for
    # by job id, and this one has none.
    assert "7300039" in errors[0], errors[0]


# A workload that checkpoints on SIGTERM: says it is ready only once its
# handler is installed, so the preempt below can never beat the handler.
CHECKPOINTING_CHILD = (
    "import signal, sys, time\n"
    "def _on_term(*_):\n"
    "    print('jobd-checkpoint-complete', flush=True)\n"
    "    sys.exit(0)\n"
    "signal.signal(signal.SIGTERM, _on_term)\n"
    "print('ready', flush=True)\n"
    "time.sleep(60)\n"
)


@pytest.mark.timeout(120)
@pytest.mark.xfail(
    strict=True,
    reason="run_job logs a failed /checkpoint-complete POST with no job id",
)
def test_a_failed_checkpoint_complete_post_names_the_job(capture, tmp_path, monkeypatch):
    job_id = 7300040
    ready = threading.Event()

    def on_get(path: str) -> dict:
        # Preempt only once the workload has said it can checkpoint.
        if path == f"/jobs/{job_id}/signal" and ready.is_set():
            return {"signal": "preempt"}
        return {"signal": None}

    b = _Broker(on_get=on_get)
    real_handle = b._handle

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == f"/jobs/{job_id}/log" and b"ready" in request.content:
            ready.set()
        return real_handle(request)

    b.client = httpx.Client(base_url="http://broker.test", transport=httpx.MockTransport(handle))
    b.fail_on[f"/jobs/{job_id}/checkpoint-complete"] = httpx.ConnectError("broker away")
    monkeypatch.setattr(jw.shutil, "which", lambda _name: None)  # no systemd scope
    monkeypatch.setattr(jw, "_drain_event", threading.Event())
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.delenv("JOBD_WORKER_CHECKPOINT_ROOT", raising=False)
    for var in ("IDLE_TIMEOUT_S", "MAX_WALL_S", "FIRST_OUTPUT_TIMEOUT_S"):
        monkeypatch.delenv(f"JOBD_WORKER_{var}", raising=False)
    rec = capture(WORKER)

    jw.run_job(
        b.client,
        {
            "id": job_id,
            "cmd": _child(CHECKPOINTING_CHILD),
            "cwd": str(tmp_path),
            "checkpoint_grace_s": 30,
        },
        set(),
    )
    b.client.close()

    # Positive control: the preempt landed, the workload checkpointed, and the
    # job was still settled as preempted despite the failed POST.
    assert len(b.posts(f"/jobs/{job_id}/checkpoint-complete")) == 1
    completes = [json.loads(x) for x in b.posts(f"/jobs/{job_id}/complete")]
    assert [(c["exit_code"], c["final_state"]) for c in completes] == [(0, "preempted")]
    errors = [m for lvl, m in _lines(rec) if lvl == logging.ERROR]
    assert len(errors) == 1 and "broker away" in errors[0]
    # The defect: which job's checkpoint went unrecorded?
    assert str(job_id) in errors[0], errors[0]


@pytest.mark.xfail(
    strict=True,
    reason="_post_event logs a failed audit-event POST by event name only, dropping the job_id it was given",
)
def test_a_lost_worker_audit_event_names_its_job(capture, broker):
    rec = capture(WORKER)
    # Positive control: the event is posted with the job id in its envelope.
    jw._post_event(broker.client, "watchdog_fired", job_id=41, reason="idle_timeout")
    assert [json.loads(x) for x in broker.posts("/events")] == [
        {
            "source": "worker",
            "event": "watchdog_fired",
            "payload": {"reason": "idle_timeout"},
            "job_id": 41,
        }
    ]
    assert rec == []

    broker.fail_on["/events"] = httpx.ConnectError("broker away")
    jw._post_event(broker.client, "watchdog_fired", job_id=7300042, reason="idle_timeout")

    errors = [m for lvl, m in _lines(rec) if lvl == logging.ERROR]
    assert len(errors) == 1 and "watchdog_fired" in errors[0] and "broker away" in errors[0]
    # The defect: the job whose history now has a hole is not named.
    assert "7300042" in errors[0], errors[0]


# --- worker: the journal formatter ----------------------------------------------


def test_every_traceback_line_carries_the_error_priority_under_journald():
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        exc_info = sys.exc_info()
    record = logging.LogRecord(
        WORKER, logging.ERROR, __file__, 1, "run_job error: %s", ("boom",), exc_info
    )

    plain = jw._JournalPriorityFormatter(journal=False).format(record)
    # Positive control: off journald, the traceback is there, unprefixed.
    assert plain.startswith("[worker] run_job error: boom\nTraceback (most recent call last):")
    assert plain.splitlines()[-1] == "RuntimeError: boom"
    assert not any(line.startswith("<") for line in plain.splitlines())

    journal = jw._JournalPriorityFormatter(journal=True).format(record)
    lines = journal.splitlines()
    assert lines[0] == "<3>[worker] run_job error: boom"
    assert lines[-1] == "<3>RuntimeError: boom"
    assert len(lines) == len(plain.splitlines())
    assert all(line.startswith("<3>") for line in lines), lines


# --- broker -------------------------------------------------------------------

HB = {
    "host": "audit-w1",
    "free_vram_gb": 0,
    "unregistered_vram_gb": 0,
    "free_ram_gb": 8,
    "idle_cpus": 4,
    "arch": "x86_64",
    "os": "linux",
    "gpu": False,
    "tags": [],
    "host_aliases": [],
}
CLAIM = {
    k: HB[k] for k in ("host", "free_vram_gb", "unregistered_vram_gb", "free_ram_gb", "idle_cpus")
}


def _submit(client: TestClient, **extra) -> int:
    r = client.post(
        "/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a", **extra}
    )
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_submitted_env_values_never_reach_events_or_broker_logs(capture, client_logs):
    client, logs_dir = client_logs
    rec = capture(BROKER)
    assert client.post("/heartbeat", json=HB).status_code == 200
    job_id = _submit(client, env={"API_TOKEN": SECRET})

    claim = client.post("/next-job", json=CLAIM)
    # Positive control: the worker claim still carries the real value.
    assert claim.status_code == 200, claim.text
    assert (claim.json()["id"], claim.json()["env"]) == (job_id, {"API_TOKEN": SECRET})
    hdr = {"X-Jobd-Worker": "audit-w1", "X-Jobd-Dispatch": str(claim.json()["dispatch_seq"])}
    assert client.post(f"/jobs/{job_id}/started", headers=hdr).status_code == 200
    assert client.post(f"/jobs/{job_id}/log", content=b"out\n", headers=hdr).json() == {"bytes": 4}
    done = client.post(
        f"/jobs/{job_id}/complete", json={"exit_code": 0, "final_state": "completed"}, headers=hdr
    )
    assert done.status_code == 200, done.text

    events_text = (logs_dir / "events.jsonl").read_text()
    rows = [json.loads(line) for line in events_text.splitlines()]
    assert [r["event"] for r in rows if r["job_id"] == job_id] == [
        "job_submitted",
        "job_dispatched",
        "job_started",
        "job_completed",
    ]
    assert SECRET not in events_text
    assert (logs_dir / f"{job_id}.log").read_bytes() == b"out\n"
    assert SECRET not in _rendered(rec)
    assert client.get(f"/jobs/{job_id}").json()["env"] == {"API_TOKEN": "***"}


def test_a_rejected_bearer_token_is_never_echoed_or_logged(capture, app, monkeypatch):
    monkeypatch.delenv("JOBD_ALLOW_NO_AUTH", raising=False)
    monkeypatch.setenv("JOBD_API_TOKEN", "the-right-token")
    recs = [capture(BROKER), capture("jobd.auth")]
    client = TestClient(app)

    # Positive control: the configured token opens the API.
    ok = client.get("/jobs", headers={"Authorization": "Bearer the-right-token"})
    assert (ok.status_code, ok.json()) == (200, [])

    bad = client.get("/jobs", headers={"Authorization": f"Bearer {SECRET}"})
    assert (bad.status_code, bad.json()) == (401, {"detail": "bad token"})
    assert SECRET not in bad.text
    assert SECRET not in json.dumps(dict(bad.headers))
    assert all(SECRET not in _rendered(r) for r in recs)


def test_a_log_append_that_cannot_be_written_is_logged_with_job_and_size(capture, client_logs):
    client, logs_dir = client_logs
    rec = capture(BROKER)
    good, bad = _submit(client), _submit(client)

    # Positive control: an ordinary append lands, and logs nothing.
    assert client.post(f"/jobs/{good}/log", content=b"12345").json() == {"bytes": 5}
    assert (logs_dir / f"{good}.log").read_bytes() == b"12345"
    assert rec == []

    (logs_dir / f"{bad}.log").mkdir()  # the append's open() now fails, like a full disk
    r = client.post(f"/jobs/{bad}/log", content=b"12345")

    assert (r.status_code, r.json()) == (
        200,
        {"bytes": 0, "dropped": 5, "reason": "IsADirectoryError"},
    )
    assert _lines(rec) == [
        (
            logging.WARNING,
            f"job {bad}: log append failed ([Errno 21] Is a directory: "
            f"'{logs_dir / f'{bad}.log'}') — dropped 5 bytes",
        )
    ]


def test_a_failed_readiness_check_logs_the_cause_and_answers_without_it(capture, app):
    rec = capture(BROKER)
    client = TestClient(app)
    # Positive control: a reachable database is ready, silently.
    ok = client.get("/readyz")
    assert (ok.status_code, ok.json()) == (200, {"status": "ready"})
    assert rec == []

    def _locked(*_a, **_kw):
        raise sqlite3.OperationalError("database is locked")

    event.listen(app.state.engine, "before_cursor_execute", _locked)
    try:
        r = client.get("/readyz")
    finally:
        event.remove(app.state.engine, "before_cursor_execute", _locked)

    assert (r.status_code, r.json()) == (503, {"status": "not_ready", "reason": _NOT_READY_REASON})
    assert "locked" not in r.text  # the cause is for the operator's log, not the probe
    assert _lines(rec) == [
        (
            logging.WARNING,
            "readyz: database round-trip failed: OperationalError: database is locked",
        )
    ]


@pytest.mark.xfail(
    strict=True,
    reason="_emit_event logs a failed events.jsonl append by event name only, dropping its job_id",
)
def test_a_lost_broker_event_names_its_job(capture, tmp_path):
    rec = capture(BROKER)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    # Positive control: a writable logs dir gets the row, job id included.
    _emit_event(logs_dir, "job_submitted", source="broker", job_id=43, project="p")
    row = json.loads((logs_dir / "events.jsonl").read_text())
    assert {k: row[k] for k in ("event", "job_id", "project", "payload")} == {
        "event": "job_submitted",
        "job_id": 43,
        "project": "p",
        "payload": {},
    }
    assert rec == []

    blocked = tmp_path / "not-a-dir"
    blocked.write_text("")
    _emit_event(blocked, "job_submitted", source="broker", job_id=7300044, project="p")

    warnings = [m for lvl, m in _lines(rec) if lvl == logging.WARNING]
    assert len(warnings) == 1 and warnings[0].startswith("event emit failed (job_submitted): ")
    # The defect: which job's history is now missing its submit row?
    assert "7300044" in warnings[0], warnings[0]


# --- MCP server ----------------------------------------------------------------


def test_the_mcp_call_log_keeps_tool_job_and_timing_and_never_arguments(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(tmp_path))
    mcp_server._log_call("jobd_status", {"job_id": 42}, "not_found", 1.04)
    mcp_server._log_call(
        "jobd_submit",
        {"cmd": ["train.py", f"--key={SECRET}"], "extra": {"env": {"API_TOKEN": SECRET}}},
        None,
        12.34,
    )

    raw = (tmp_path / "calls.jsonl").read_text()
    entries = [json.loads(line) for line in raw.splitlines()]
    assert [isinstance(e.pop("ts"), float) for e in entries] == [True, True]
    # Positive control: the call log still says which tool ran, on which job,
    # how it failed and how long it took.
    assert entries == [
        {"tool": "jobd_status", "job_id": 42, "ms": 1.0, "error_kind": "not_found"},
        {"tool": "jobd_submit", "job_id": None, "ms": 12.3},
    ]
    assert SECRET not in raw
