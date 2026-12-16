"""Warnings hygiene audit: the public paths, run with every warning recorded.

Each test drives a public path (the broker's HTTP surface, the `job` CLI, the
MCP dispatch, the client's network failure path, the worker's spawn path) inside
a window that records EVERY warning the process emits, from any thread, and
asserts the list is exactly empty. DeprecationWarning, PendingDeprecationWarning,
FutureWarning, ResourceWarning and RuntimeWarning (SQLAlchemy's SAWarning is
one) would all land in it. Each test also asserts the path did its job, so an
empty list cannot come from a path that never ran.

The garbage collector is off inside the window: an engine leaked by an earlier
test in this process would otherwise be finalised here and its "unclosed
database" warning charged to the wrong test. Leaks this file is ABOUT are
measured directly (open fds on the database file) or in a fresh interpreter.

Bugs found are kept as strict xfails; see the reason on each.
"""

from __future__ import annotations

import gc
import json
import os
import socket
import subprocess
import sys
import textwrap
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from jobd.client import BrokerUnreachable, JobdClient

_WORKER = {
    "host": "desktop",
    "free_vram_gb": 30.0,
    "unregistered_vram_gb": 0.0,
    "free_ram_gb": 28.0,
    "idle_cpus": 10,
}
_JOB = {
    "cmd": ["echo", "x"],
    "cwd": "/tmp",
    "project": "project-a",
    "profile": "small",
    "host_pin": "any",
}
_LOG = b"hello world\n"


@contextmanager
def _recorded_warnings() -> Iterator[list[warnings.WarningMessage]]:
    """Record every warning, every time, from every thread, with GC held off."""
    gc.collect()
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            yield rec
    finally:
        if was_enabled:
            gc.enable()


def _described(rec: list[warnings.WarningMessage]) -> list[str]:
    return [f"{w.category.__name__}: {w.message} ({w.filename}:{w.lineno})" for w in rec]


def _fds_to(target: Path) -> int:
    """How many of this process's fds are open on `target`."""
    n = 0
    for fd in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{fd}") == str(target):
                n += 1
        except OSError:
            continue  # the listing's own fd, or one closed since
    return n


def _socket_fds() -> int:
    n = 0
    for fd in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{fd}").startswith("socket:"):
                n += 1
        except OSError:
            continue
    return n


def _run_to_completion(tc: TestClient) -> int:
    """Submit, claim, start, log and complete one job; return its id."""
    sub = tc.post("/submit", json=_JOB)
    assert sub.status_code == 200
    assert sub.json()["state"] == "queued"
    job_id = sub.json()["id"]
    assert tc.post("/heartbeat", json=_WORKER).status_code == 200
    claim = tc.post("/next-job", json=_WORKER)
    assert claim.json()["id"] == job_id
    assert tc.post(f"/jobs/{job_id}/started").status_code == 200
    appended = tc.post(f"/jobs/{job_id}/log", content=_LOG)
    assert appended.json()["bytes"] == len(_LOG)
    done = tc.post(f"/jobs/{job_id}/complete", json={"exit_code": 0, "final_state": "completed"})
    assert done.json()["state"] == "completed"
    return job_id


def _sse_events(raw: str) -> list[tuple[str, str]]:
    """(event, data) for each SSE event in a /wait body."""
    out = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        event = None
        data: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data.append(line[len("data:") :].removeprefix(" "))
        if event is not None:
            out.append((event, "\n".join(data)))
    return out


@pytest.fixture
def broker(app):
    """The standard test app; its engine is disposed afterwards so the pooled
    connections it leaves open (see the xfails below) do not warn in a later
    test's window."""
    yield app
    app.state.engine.dispose()


def _client_on(app) -> JobdClient:
    """A real JobdClient whose transport is the in-process app."""
    jc = JobdClient(base_url="http://testserver")
    jc._client.close()
    jc._client = TestClient(app)
    return jc


# ---------------------------------------------------------------------------
# Public paths that are warning-free today (regression guards).
# ---------------------------------------------------------------------------


def test_broker_http_lifecycle_emits_no_warnings(broker, caplog):
    caplog.set_level("WARNING", logger="asyncio")
    with _recorded_warnings() as rec:
        with TestClient(broker) as tc:
            job_id = _run_to_completion(tc)
            out = tc.get(f"/jobs/{job_id}/output").json()
            listed = tc.get("/jobs")
            info = tc.get(f"/jobs/{job_id}").json()
            waited = tc.get(f"/wait/{job_id}")
            events = tc.get("/events")
            metrics = tc.get("/metrics")
            health = tc.get("/health")
            broker.state.sweep_once()
            broker.state.prune_old_jobs()
            broker.state.scrub_terminal_env()
            broker.state.warn_version_drift()

    assert _described(rec) == []
    # The asyncio loop the lifespan ran on reported nothing either (a task
    # destroyed while pending, a never-retrieved exception).
    assert [r.getMessage() for r in caplog.records if r.name == "asyncio"] == []
    # Positive controls: every call above did its job.
    assert (out["tail"], out["size_bytes"], out["truncated"]) == (_LOG.decode(), len(_LOG), False)
    assert [j["id"] for j in listed.json()] == [job_id]
    assert (info["state"], info["exit_code"]) == ("completed", 0)
    assert _sse_events(waited.text) == [
        ("log", _LOG.decode()),
        ("terminal", json.dumps({"state": "completed", "exit_code": 0})),
    ]
    assert [e["event"] for e in events.json() if e.get("job_id") == job_id] == [
        "job_submitted",
        "job_dispatched",
        "job_started",
        "job_completed",
    ]
    assert metrics.status_code == 200 and "jobd_" in metrics.text
    assert health.status_code == 200


def test_job_cli_read_paths_emit_no_warnings(broker, monkeypatch):
    with TestClient(broker) as tc:
        job_id = _run_to_completion(tc)
    monkeypatch.setattr(cli_mod, "_client", lambda: _client_on(broker))
    runner = CliRunner()

    with _recorded_warnings() as rec:
        status = runner.invoke(cli_mod.app, ["status", str(job_id)])
        logs = runner.invoke(cli_mod.app, ["logs", str(job_id)])
        listed = runner.invoke(cli_mod.app, ["list"])
        waited = runner.invoke(cli_mod.app, ["wait", str(job_id)])
        missing = runner.invoke(cli_mod.app, ["status", "999"])

    assert _described(rec) == []
    assert status.exit_code == 0
    assert f"job {job_id}  state=completed" in status.output
    assert "  exit_code=0\n" in status.output
    assert logs.exit_code == 0 and "hello world" in logs.output
    assert listed.exit_code == 0 and str(job_id) in listed.output
    assert waited.exit_code == 0 and "hello world" in waited.output
    # Negative control in the same window: a refused lookup is an error exit,
    # still with nothing warned.
    assert missing.exit_code == 1


def test_mcp_dispatch_emits_no_warnings(broker):
    from jobd.mcp.server import build_server

    with TestClient(broker) as tc:
        job_id = _run_to_completion(tc)
    jc = _client_on(broker)
    try:
        with _recorded_warnings() as rec:
            server = build_server(client=jc)
            dispatch = server._jobd_dispatch
            status = dispatch("jobd_status", {"job_id": job_id})
            logs = dispatch("jobd_logs", {"job_id": job_id})
            listed = dispatch("jobd_list", {"state": []})
            missing = dispatch("jobd_status", {"job_id": 999})
    finally:
        jc.__exit__(None, None, None)

    assert _described(rec) == []
    assert (status["job_id"], status["state"], status["exit_code"]) == (job_id, "completed", 0)
    assert logs["log_tail"] == _LOG.decode()
    assert [j["job_id"] for j in listed["jobs"]] == [job_id]
    assert missing["error"]["kind"] == "not_found"


def test_client_refused_connection_leaks_no_socket_and_warns_nothing(broker):
    # A port nothing listens on: bound, then released, so connect() is refused.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    before = _socket_fds()
    with _recorded_warnings() as rec:
        with JobdClient(base_url=f"http://127.0.0.1:{port}", timeout=(2.0, 2.0)) as jc:
            with pytest.raises(BrokerUnreachable) as exc:
                jc.status(1)
        # Positive control: the same client class, on a broker that answers.
        live = _client_on(broker)
        with live:
            submitted = live.submit(_JOB)
            fetched = live.status(submitted["id"])

    assert _described(rec) == []
    assert exc.value.kind == "refused"
    assert isinstance(exc.value.__cause__, httpx.ConnectError)
    assert (fetched["id"], fetched["state"]) == (submitted["id"], "queued")
    assert _socket_fds() == before


def test_worker_spawn_failure_closes_its_pipes_and_warns_nothing(tmp_path):
    from jobd.worker import job_worker

    class _Recorder:
        def __init__(self) -> None:
            self.posts: list[tuple[str, object]] = []

        def post(self, path, **kwargs):
            self.posts.append((path, kwargs.get("json", kwargs.get("content"))))
            return httpx.Response(200, json={})

    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    fds_before = len(os.listdir("/proc/self/fd"))
    with _recorded_warnings() as rec:
        client = _Recorder()
        refused = job_worker._spawn_workload(
            client, 41, ["true"], str(tmp_path / "no-such-dir"), env
        )
        # Positive control: the same call with a cwd that exists starts it.
        ok_client = _Recorder()
        proc = job_worker._spawn_workload(ok_client, 42, ["true"], str(tmp_path), env)
        assert proc is not None
        try:
            rc = proc.wait(timeout=30)
            leftover = proc.stdout.read()
        finally:
            proc.stdout.close()

    assert _described(rec) == []
    assert refused is None
    assert [p for p, _ in client.posts] == ["/jobs/41/log", "/jobs/41/complete"]
    assert client.posts[1][1] == {"exit_code": 127, "final_state": "failed"}
    assert (rc, leftover, ok_client.posts) == (0, b"", [])
    assert len(os.listdir("/proc/self/fd")) == fds_before


# ---------------------------------------------------------------------------
# Bug: the broker never disposes its engine.
#
# src/jobd/app.py:158 creates the engine; the lifespan (app.py:108-113) only
# cancels the sweep task on shutdown. Nothing ever calls engine.dispose(), so
# every pooled SQLite connection outlives the app: its fd stays open on the
# database file after shutdown, and a process that exits (or collects the
# engine) under -W error::ResourceWarning reports "unclosed database".
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="app lifespan shutdown never disposes the engine; pooled SQLite connections stay open",
)
def test_lifespan_shutdown_closes_every_database_connection(broker, tmp_path):
    db = tmp_path / "jobd.db"
    with TestClient(broker) as tc:
        # Positive control: the broker serves, and the probe sees its connections.
        assert tc.get("/jobs").json() == []
        assert _fds_to(db) >= 1
    assert (_fds_to(db), broker.state.engine.pool.checkedin()) == (0, 0)


_CHILD = textwrap.dedent(
    """
    import sys
    from pathlib import Path

    from fastapi.testclient import TestClient

    from jobd.app import build_app

    d = Path(sys.argv[1])
    (d / "projects.yaml").write_text("projects:\\n  _default: {priority: 40}\\n")
    (d / "profiles.yaml").write_text("profiles: {}\\n")
    (d / "classifier.yaml").write_text("rules: []\\n")
    app = build_app(
        db_url=f"sqlite:///{d}/jobd.db",
        projects_path=d / "projects.yaml",
        profiles_path=d / "profiles.yaml",
        classifier_path=d / "classifier.yaml",
        logs_path=d / "logs",
    )
    with TestClient(app) as c:
        print(c.get("/jobs").status_code)
    if sys.argv[2] == "dispose":
        app.state.engine.dispose()
    """
)


def _child(tmp_path: Path, mode: str) -> subprocess.CompletedProcess[str]:
    work = tmp_path / mode
    work.mkdir()
    script = tmp_path / f"child_{mode}.py"
    script.write_text(_CHILD)
    env = {
        **os.environ,
        "JOBD_ALLOW_NO_AUTH": "1",
        "JOBD_DISABLE_TAILNET_ACL": "1",
        "PYTHONWARNINGS": "error::ResourceWarning",
    }
    return subprocess.run(
        [sys.executable, str(script), str(work), mode],
        capture_output=True,
        text=True,
        env=env,
        cwd=work,
        timeout=120,
    )


@pytest.mark.xfail(
    strict=True,
    reason="a broker app that served and shut down leaves 'unclosed database' ResourceWarnings at exit",
)
def test_a_process_that_ran_the_broker_exits_without_resource_warnings(tmp_path):
    # Positive control: the same script, disposing the engine itself, exits
    # clean, so the check below can pass and the warnings come from the pool.
    disposed = _child(tmp_path, "dispose")
    assert (disposed.returncode, disposed.stdout.strip()) == (0, "200")
    assert "unclosed database" not in disposed.stderr

    plain = _child(tmp_path, "plain")
    assert (plain.returncode, plain.stdout.strip()) == (0, "200")
    assert plain.stderr.count("ResourceWarning: unclosed database") == 0
