"""Cancellation and interruption audit (2026-12-15).

What a cancel, a preempt, a closed pipe, Ctrl-C or a cancelled MCP request
leaves behind: which processes still run, what the broker is told, what the
caller sees. Every workload here is a short-lived child of this test process
(`sleep`, `bash`, `python`); no broker service, worker, systemd scope or GPU
process is started, and `systemctl` is never run.

Tests marked `xfail(strict=True)` reproduce a bug that is still in the code.
Each one was run against the current tree and seen to fail on the assertion
named in its reason; strict means it turns red the day the bug is fixed, so
the marker is removed with the fix. Every test carries a positive control: the
legitimate path checked in the same test, before the assertion that fails.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from mcp.client import Client

import job_cli.cli as cli
import jobd.worker.job_worker as jw
from jobd import procident
from jobd.client import JobdClient
from jobd.mcp.server import build_server

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="uses /proc and POSIX signals"
)


# --------------------------------------------------------------------- helpers


def _until(pred, timeout: float = 10.0) -> bool:
    """Poll `pred` for a state, not a duration: True as soon as it holds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.02)
    return False


def _gone(pid: int) -> bool:
    """True once `pid` is no longer a running process (absent or a zombie)."""
    st = procident.read_stat(pid)
    return st is None or st.state == "Z"


def _spawn_sleep() -> subprocess.Popen:
    """`sleep 30`, returned once it has exec'd (its /proc cmdline is sleep's)."""
    proc = subprocess.Popen(["sleep", "30"])
    cmdline = Path(f"/proc/{proc.pid}/cmdline")
    assert _until(lambda: cmdline.read_bytes().startswith(b"sleep\0")), "never exec'd"
    return proc


def _ticks(pid: int) -> int:
    st = procident.read_stat(pid)
    assert st is not None
    return st.start_ticks


def _reap(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=10)


class _RunClient:
    """The worker's broker client for one `run_job`. GET /signal answers
    `self.signal`; every POST is recorded and answered 200. `arm(log)` is
    called with the whole log received so far after each /log chunk and
    returns the signal to start answering, or None."""

    def __init__(self, arm=lambda _log: None, signal: str | None = None, when=lambda: True) -> None:
        self.arm = arm
        self.signal = signal
        self.when = when  # `signal` is answered only once this holds
        self.log = bytearray()
        self.posts: list[tuple[str, object]] = []
        self.lock = threading.Lock()

    def get(self, path, **_kw):
        assert path.endswith("/signal"), path
        with self.lock:
            return httpx.Response(200, json={"signal": self.signal if self.when() else None})

    def post(self, path, json=None, content=None, **_kw):
        with self.lock:
            self.posts.append((path, json if content is None else content))
            if path.endswith("/log"):
                self.log += content
                armed = self.arm(bytes(self.log))
                if armed is not None:
                    self.signal = armed
        return httpx.Response(200, json={})

    def completes(self) -> list[object]:
        return [body for path, body in self.posts if path.endswith("/complete")]


@pytest.fixture
def direct_child_worker(monkeypatch):
    """`run_job` on the no-scope path (no systemd-run on PATH, as in the
    Docker image and on macOS): the workload is the worker's direct child.

    The post-exit /proc orphan sweep is replaced by a recorder: it kills any
    child of THIS process that is not tracked, which here would be pytest's
    own children, not a worker's."""
    monkeypatch.setattr(jw.shutil, "which", lambda _name: None)
    monkeypatch.setattr(jw, "SIGNAL_POLL_INTERVAL_S", 0.05)
    swept: list[int] = []
    monkeypatch.setattr(
        jw, "_sweep_reparented_orphans_if_solo", lambda jid, _pids: swept.append(jid)
    )
    return swept


# ------------------------------------------- worker: cancel on the no-scope path


@pytest.mark.xfail(
    strict=True,
    reason=(
        "no-scope cancel SIGTERMs only proc.pid (job_worker.py:1580): a forked "
        "descendant holding stdout runs to completion and the job is reported "
        "cancelled after it"
    ),
)
def test_a_cancel_without_a_scope_stops_a_forked_descendant_that_holds_stdout(
    tmp_path, direct_child_worker
):
    """A cancel must stop the workload, not just its top process.

    The scope path does: `systemctl --user kill` signals every process in the
    job's cgroup. Without a scope, `signal_workload` signals `proc.pid` alone.
    `bash -c "a; (b)"` forks for the subshell, so bash dies on SIGTERM while the
    subshell, which inherited the stdout pipe, carries on. `stream_output`
    reads that pipe until it closes, so `run_job` waits for the subshell to
    finish on its own and then posts `cancelled`: the work the user cancelled
    ran to completion, and the slot was held while it did. The SIGKILL timer
    does not help: it checks `proc.poll()`, and bash has already exited.
    """
    marker = tmp_path / "outlived-the-cancel"
    script = (
        'echo ready; ( echo "gc $BASHPID"; sleep 3; echo OUTLIVED; '
        f"touch {marker} ); echo unreachable"
    )
    gc_re = re.compile(rb"gc (\d+)\n")
    client = _RunClient(arm=lambda log: "cancel" if gc_re.search(log) else None)
    tracked: set[int] = set()
    job = {"id": 9601, "cmd": ["bash", "-c", script], "cwd": str(tmp_path), "fast_path": True}
    gc_pid = None
    try:
        jw.run_job(client, job, tracked)
        match = gc_re.search(bytes(client.log))
        assert match is not None, bytes(client.log)
        gc_pid = int(match.group(1))

        # Positive control: the cancel reached the top process and was reported
        # exactly once as a user cancel, with bash's SIGTERM death as its rc.
        assert client.completes() == [{"exit_code": -15, "final_state": "cancelled"}]
        assert tracked == set()
        assert direct_child_worker == [9601]

        # The bug: the cancelled subshell finished its work after the cancel.
        assert b"OUTLIVED" not in bytes(client.log), bytes(client.log)
        assert not marker.exists(), "the subshell ran to completion after the cancel"
        assert _gone(gc_pid)
    finally:
        if gc_pid is not None and not _gone(gc_pid):
            os.kill(gc_pid, signal.SIGKILL)


def test_a_preempt_of_a_term_ignoring_workload_with_closed_stdout_ends_in_sigkill(
    tmp_path, direct_child_worker
):
    """The SIGKILL escalation timer is what bounds a preempt when the workload
    has closed its stdout (`exec >/dev/null`) and ignores SIGTERM: stream_output
    is already at EOF and wait_with_grace may have started an unbounded wait.

    Each run gets a preempt with a 1 s grace once the workload has set its
    signal disposition (it touches a file then; its stdout is gone). The one
    that honours SIGTERM dies of it (-15); the one that ignores it is SIGKILLed
    (-9) by the escalation. Both are reported preempted, once."""
    results = {}
    for name, trap in (("honours", ""), ("ignores", "trap '' TERM; ")):
        ready = tmp_path / f"{name}.ready"
        body = f"exec >/dev/null 2>&1; {trap}touch {ready}; exec sleep 30"
        client = _RunClient(signal="preempt", when=ready.exists)
        job = {
            "id": 9610 if name == "honours" else 9611,
            "cmd": ["bash", "-c", body],
            "cwd": str(tmp_path),
            "fast_path": True,
            "checkpoint_grace_s": 1,
        }
        jw.run_job(client, job, set())
        results[name] = client.completes()
        assert bytes(client.log) == b"", name

    assert results == {
        "honours": [{"exit_code": -15, "final_state": "preempted"}],
        "ignores": [{"exit_code": -9, "final_state": "preempted"}],
    }


# ------------------------------------------------------ worker: systemctl kill


def _scope_run(proc: subprocess.Popen) -> jw._WorkloadRun:
    return jw._WorkloadRun(
        object(),  # signal_workload never touches the broker client
        {"id": 9620},
        proc,
        "jobd-audit-9620.scope",
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "a non-zero exit from `systemctl --user kill` is treated as delivered "
        "(job_worker.py:1569-1574): no fallback to the child, nothing logged"
    ),
)
def test_a_failed_systemctl_kill_still_signals_the_workload(monkeypatch, caplog):
    """`signal_workload` on a scope-wrapped job asks systemctl to signal the
    scope and returns. When systemctl RAISES (it timed out) the except falls
    through to `proc.send_signal`. When it RUNS AND FAILS (exit 1, "Failed to
    connect to bus", the user manager restarting) `check=False` hides it and the
    function returns as if the signal landed: the cancel, the SIGKILL
    escalation and the drain all go nowhere, and the log says nothing.

    `proc.pid` is a valid target: systemd-run --scope exec's the command, so
    the Popen pid is the workload inside the scope (see run_job's comment).
    systemctl is replaced; the workload is a real `sleep`."""
    mode = {"systemctl": "times_out"}
    calls: list[list[str]] = []

    def fake_run(argv, **kw):
        calls.append(list(argv))
        if mode["systemctl"] == "times_out":
            raise subprocess.TimeoutExpired(argv, kw.get("timeout"))
        return subprocess.CompletedProcess(argv, 1, "", "Failed to connect to bus: No medium found")

    monkeypatch.setattr(jw.subprocess, "run", fake_run)

    # Positive control: systemctl timing out falls back to the direct child.
    proc = _spawn_sleep()
    try:
        _scope_run(proc).signal_workload("TERM")
        assert proc.wait(timeout=10) == -signal.SIGTERM
    finally:
        _reap(proc)

    mode["systemctl"] = "exits_1"
    proc = _spawn_sleep()
    try:
        with caplog.at_level("WARNING", logger="jobd.worker"):
            _scope_run(proc).signal_workload("TERM")
        expected = ["systemctl", "--user", "kill", "--signal=TERM", "jobd-audit-9620.scope"]
        assert calls == [expected, expected]
        try:
            rc = proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            rc = None
        assert rc == -signal.SIGTERM, "systemctl failed and the workload was never signalled"
    finally:
        _reap(proc)


# ------------------------------------------------------- worker: adopted jobs


def _reset_adopt_registries() -> None:
    with jw._in_flight_lock:
        jw._in_flight.clear()
        jw._adopt_done.clear()
    with jw._in_flight_pids_lock:
        jw._in_flight_pids.clear()
        jw._adopted_roots.clear()


class _SignalScript:
    """Answers GET /signal from a list of replies, then `cancel` forever.
    Records every /complete body."""

    def __init__(self, *replies: httpx.Response) -> None:
        self.replies = list(replies)
        self.completes: list[dict] = []

    def get(self, path, **_kw):
        assert path.endswith("/signal"), path
        if self.replies:
            return self.replies.pop(0)
        return httpx.Response(200, json={"signal": "cancel"})

    def post(self, path, json=None, **_kw):
        assert path.endswith("/complete"), path
        self.completes.append(json)
        return httpx.Response(200, json={})


def _watch_adopted(client: _SignalScript, job_id: int, proc: subprocess.Popen) -> None:
    job = {"id": job_id, "adopt_pid": proc.pid, "adopt_start_ticks": _ticks(proc.pid)}
    with jw._in_flight_lock:  # the reservation _start_adopted_watchers takes
        jw._in_flight[job_id] = jw._in_flight_entry(job)
    jw._watch_adopted_job(client, job, set(), threading.Event())


@pytest.mark.xfail(
    strict=True,
    reason=(
        "adopted-job signal poll does r.json().get() unguarded (job_worker.py:585): "
        "one non-JSON 200 ends the watch, posts failed/worker_exec_error, process runs on"
    ),
)
def test_a_malformed_signal_reply_does_not_end_an_adopted_watch(monkeypatch):
    """`_poll_signal` in `_watch_adopted_job` catches httpx.HTTPError only. A
    200 whose body is not a JSON object (an HTML error page from a proxy, a
    `null`) raises out of `adopt.watch` as a crash: the job is posted
    `failed`/`worker_exec_error`, the worker forgets it, and the process keeps
    running unwatched, so the user's later cancel reaches nothing. The launched
    job's poll (`_WorkloadRun.poll_signals`) logs such a reply and polls on."""
    monkeypatch.setattr(jw, "SIGNAL_POLL_INTERVAL_S", 0.05)
    monkeypatch.setattr(jw, "WATCHDOG_KILL_GRACE_S", 30.0)
    _reset_adopt_registries()
    good, bad = _spawn_sleep(), _spawn_sleep()
    try:
        # Positive control: well-formed replies, then a cancel. SIGTERM lands
        # and the job is reported cancelled.
        ok = _SignalScript(httpx.Response(200, json={"signal": None}))
        _watch_adopted(ok, 31, good)
        assert ok.completes == [
            {"exit_code": None, "final_state": "cancelled", "termination_reason": None}
        ]
        assert good.wait(timeout=10) == -signal.SIGTERM

        # One malformed reply, then the same cancel.
        script = _SignalScript(httpx.Response(200, text="<html>502 Bad Gateway</html>"))
        _watch_adopted(script, 32, bad)
        assert script.completes == [
            {"exit_code": None, "final_state": "cancelled", "termination_reason": None}
        ]
        assert bad.wait(timeout=10) == -signal.SIGTERM
    finally:
        _reap(good)
        _reap(bad)
        _reset_adopt_registries()


# ----------------------------------------------------- workload-side handler


_PREEMPT_SCRIPT = textwrap.dedent(
    """
    import os, sys, time
    from jobd.client import install_preemption_handler

    log = sys.argv[1]

    def checkpoint(_remaining):
        fd = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        os.write(fd, f"{os.getpid()}\\n".encode())
        os.close(fd)

    install_preemption_handler(checkpoint)
    if os.fork() == 0:  # a dataloader-style worker process
        os.write(1, f"child {os.getpid()}\\n".encode())
        while True:
            time.sleep(0.05)
    os.write(1, f"parent {os.getpid()}\\n".encode())
    while True:
        time.sleep(0.05)
    """
)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "install_preemption_handler (client.py:398) runs checkpoint_fn and prints "
        "the sentinel in every forked child that gets SIGTERM, not only the installer"
    ),
)
def test_only_the_installing_process_checkpoints_on_sigterm(tmp_path):
    """The worker preempts a scope-wrapped job with `systemctl --user kill
    --signal=TERM <scope>`, which signals every process in the scope (the
    default --kill-whom=all). A training script that forked workers (a
    DataLoader with num_workers>0 forks on Linux) hands each of them the
    Python SIGTERM handler, so each runs `checkpoint_fn` from its own stale
    fork-time copy of the state, into the same JOBD_CHECKPOINT_DIR, and prints
    `jobd-checkpoint-complete`. The worker takes the first sentinel it sees as
    "the checkpoint is durable", whichever process printed it.

    Real interpreter, real fork, real signals; the test sends the SIGTERMs
    that `systemctl kill` would."""
    script = tmp_path / "train.py"
    script.write_text(_PREEMPT_SCRIPT)
    ckpt_log = tmp_path / "checkpoints.log"
    proc = subprocess.Popen(
        [sys.executable, str(script), str(ckpt_log)],
        stdout=subprocess.PIPE,
        env={**os.environ, "JOBD_CHECKPOINT_GRACE_S": "5"},
    )
    pids: dict[str, int] = {}
    try:
        assert proc.stdout is not None
        for _ in range(2):
            role, pid = proc.stdout.readline().decode().split()
            pids[role] = int(pid)
        for pid in (pids["child"], pids["parent"]):
            os.kill(pid, signal.SIGTERM)
        out, _ = proc.communicate(timeout=10)
        assert _until(lambda: _gone(pids["child"]))
        ran_in = [int(x) for x in ckpt_log.read_text().split()]

        # Positive control: the installing process checkpointed, printed the
        # sentinel and exited 0.
        assert proc.returncode == 0
        assert pids["parent"] in ran_in
        assert b"jobd-checkpoint-complete\n" in out

        # The bug: the forked child checkpointed and announced it too.
        assert ran_in == [pids["parent"]]
        assert out.count(b"jobd-checkpoint-complete") == 1, out
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        child = pids.get("child")
        if child is not None and not _gone(child):
            os.kill(child, signal.SIGKILL)


# ------------------------------------------------------- MCP: a cancelled call


class _BlockingStatusClient(JobdClient):
    """A real client, except that job 8's status blocks until released."""

    def __init__(self) -> None:
        super().__init__(base_url="http://broker.test")
        self.entered = threading.Event()
        self.release = threading.Event()

    def status(self, job_id: int) -> dict:
        if job_id == 8:
            self.entered.set()
            self.release.wait(10)
        return {"id": job_id, "state": "running"}


@pytest.mark.xfail(
    strict=True,
    reason=(
        "a tool call the client cancels raises CancelledError past `except Exception` "
        "(mcp/server.py:323-394): calls.jsonl records it with no error_kind, as a success"
    ),
)
def test_a_cancelled_tool_call_is_not_logged_as_a_success(tmp_path, monkeypatch):
    """`_call`'s `finally` writes the call log with whatever `error_kind` the
    except clauses set. A request the MCP client cancels (an agent's own
    timeout, Ctrl-C in the host) surfaces in `_call` as asyncio.CancelledError,
    a BaseException none of them catch, so the line is written with no
    error_kind: the same record as a call that returned a result. The call log
    exists to tell those apart (audit 2026-09-22 M5 fixed the same mislabel for
    internal errors). Driven through the real MCP client and server."""
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(tmp_path))
    client = _BlockingStatusClient()
    server = build_server(client=client)
    seen: dict[str, object] = {}

    async def go():
        async with Client(server) as mcp:
            seen["good"] = await mcp.call_tool("jobd_status", {"job_id": 7})
            task = asyncio.create_task(mcp.call_tool("jobd_status", {"job_id": 8}))
            assert await asyncio.to_thread(client.entered.wait, 10)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                seen["cancelled"] = True
            client.release.set()
            # The server writes its line when the handler unwinds; wait for it.
            log = tmp_path / "calls.jsonl"
            ok = await asyncio.to_thread(
                _until, lambda: log.exists() and len(log.read_text().splitlines()) == 2
            )
            assert ok, log.read_text() if log.exists() else "no call log"

    asyncio.run(go())
    entries = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]

    # Positive control: the completed call is a result, logged with no error_kind.
    good = seen["good"]
    assert good.is_error is False
    assert json.loads(good.content[0].text)["state"] == "running"
    assert seen["cancelled"] is True
    assert [(e["tool"], e["job_id"], "error_kind" in e) for e in entries][0] == (
        "jobd_status",
        7,
        False,
    )

    # The bug: the cancelled call's line is indistinguishable from a success.
    assert (entries[1]["tool"], entries[1]["job_id"]) == ("jobd_status", 8)
    assert "error_kind" in entries[1], entries[1]


# ------------------------------------------------------------- CLI: job wait


def _sse(*events: tuple[str, str, str | None]) -> bytes:
    out = []
    for event, data, ev_id in events:
        out.append(f"event: {event}\n")
        if ev_id is not None:
            out.append(f"id: {ev_id}\n")
        out.append(f"data: {data}\n\n")
    return "".join(out).encode()


class _Stream(httpx.SyncByteStream):
    """A response body: the given bytes, then `then` raised (or a clean end)."""

    def __init__(self, body: bytes, then: BaseException | None = None) -> None:
        self.body, self.then = body, then

    def __iter__(self):
        yield self.body
        if self.then is not None:
            raise self.then


def _run_cli(monkeypatch, argv: list[str], streams: list[_Stream]) -> tuple[int, list[str]]:
    """`job <argv>` in-process through main(), against a broker whose /wait
    answers are `streams` in order. Returns (exit status, request paths)."""
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(f"{request.method} {request.url.path}?{request.url.query.decode()}")
        assert request.url.path.startswith("/wait/"), request.url.path
        return httpx.Response(200, stream=streams.pop(0))

    def factory() -> JobdClient:
        c = JobdClient(base_url="http://broker.test")
        c._client = httpx.Client(transport=httpx.MockTransport(handler))
        return c

    monkeypatch.setattr(cli, "_client", factory)
    monkeypatch.setattr(sys, "argv", ["job", *argv])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    return exc.value.code, paths


def test_ctrl_c_during_job_wait_exits_130_and_claims_no_outcome(monkeypatch, capsys):
    """main()'s documented map: 130 = interrupted. `job wait` and `job logs -f`
    otherwise exit with the JOB's status, so an interrupt that came out as 1
    would read as "the job failed" to `job wait N || on_failure`. Two places a
    Ctrl-C lands: inside the stream read, and inside the reconnect backoff
    sleep after a dropped stream. Neither may print a verdict on the job."""
    log1 = _sse(("log", "step 1", "7"))
    terminal = _sse(("terminal", json.dumps({"state": "completed", "exit_code": 0}), None))

    # Positive control: the stream reaches its terminal event -> the job's 0.
    code, paths = _run_cli(monkeypatch, ["wait", "5"], [_Stream(log1 + terminal)])
    out, err = capsys.readouterr()
    assert (code, paths) == (0, ["GET /wait/5?"])
    assert out == "step 1\n"
    assert err == "[terminal] {'state': 'completed', 'exit_code': 0}\n"

    # Ctrl-C inside the stream read.
    code, paths = _run_cli(monkeypatch, ["wait", "5"], [_Stream(log1, KeyboardInterrupt())])
    out, err = capsys.readouterr()
    assert (code, paths) == (130, ["GET /wait/5?"])
    assert out == "step 1\n"
    assert "terminal" not in err and "wait ended" not in err, err

    # Ctrl-C inside the reconnect backoff after the stream dropped.
    def interrupted_sleep(_s):
        raise KeyboardInterrupt

    # cli's own `time` only: patching time.sleep itself would reach every module.
    monkeypatch.setattr(
        cli, "time", SimpleNamespace(monotonic=time.monotonic, sleep=interrupted_sleep)
    )
    code, paths = _run_cli(
        monkeypatch, ["logs", "-f", "5"], [_Stream(log1, httpx.ReadError("connection reset"))]
    )
    out, err = capsys.readouterr()
    assert (code, paths) == (130, ["GET /wait/5?"])
    assert out == "step 1\n"
    assert "lost the broker (ReadError: connection reset)" in err, err
    assert "wait ended" not in err, err


_PIPE_DRIVER = textwrap.dedent(
    """
    import atexit, json, sys
    import httpx
    import job_cli.cli as cli
    from jobd.client import JobdClient

    requests = []
    record_to = sys.argv[1]  # read now: sys.argv is replaced below
    atexit.register(lambda: open(record_to, "w").write(json.dumps(requests)))

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            for i in range(1, 20001):
                yield f"event: log\\nid: {i}\\ndata: line {i}\\n\\n".encode()
            yield b'event: terminal\\ndata: {"state": "completed", "exit_code": 0}\\n\\n'

    def handler(request):
        requests.append(f"{request.method} {request.url.path}")
        return httpx.Response(200, stream=Body())

    def factory():
        c = JobdClient(base_url="http://broker.test")
        c._client = httpx.Client(transport=httpx.MockTransport(handler))
        return c

    cli._client = factory
    sys.argv = ["job", *sys.argv[2:]]
    cli.main()
    """
)


def test_a_closed_stdout_pipe_ends_job_logs_follow_quietly_and_leaves_the_job_alone(tmp_path):
    """`job logs -f 5 | head -1`: the reader goes away mid-stream. The command
    must stop without a traceback and without touching the job (no cancel is
    sent); it exits 1, Click's convention for EPIPE. Real interpreter, real
    pipe; the broker is a scripted transport inside the child.

    Positive control: the same command with its whole output read exits with
    the job's own status, 0."""
    driver = tmp_path / "driver.py"
    driver.write_text(_PIPE_DRIVER)

    full_reqs = tmp_path / "full.json"
    full = subprocess.run(
        [sys.executable, str(driver), str(full_reqs), "logs", "-f", "5"],
        capture_output=True,
        timeout=120,
    )
    assert full.returncode == 0, full.stderr
    assert full.stdout.count(b"\n") == 20000
    assert full.stdout.endswith(b"line 20000\n")
    assert json.loads(full_reqs.read_text()) == ["GET /wait/5"]

    closed_reqs = tmp_path / "closed.json"
    proc = subprocess.Popen(
        [sys.executable, str(driver), str(closed_reqs), "logs", "-f", "5"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    first = proc.stdout.readline()
    proc.stdout.close()  # 20000 lines overflow the pipe buffer: the next write hits EPIPE
    err = proc.stderr.read()
    rc = proc.wait(timeout=60)

    assert first == b"line 1\n"
    assert (rc, err) == (1, b"")
    assert json.loads(closed_reqs.read_text()) == ["GET /wait/5"]
