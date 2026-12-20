"""Resource-leak audit: files, sockets, DB connections, subprocesses, threads and
temp files must be released on BOTH the success path and the error path.

Each test drives the real resource (a real child process, a real pidfd, a real
SQLite file, a real directory) and observes the release from outside the code
under test: the process table, /proc/self/fd, the file system, the connection
pool. Every test also runs the legitimate path in the same body, so a test that
"passes" because nothing was ever opened cannot pass.

Tests marked ``xfail(strict=True)`` reproduce a leak that exists today. Strict:
the day the leak is fixed the test XPASSes, fails the run, and the marker has
to come off, turning it into the regression test.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

import job_cli.cli as cli_mod
import jobd.app as app_module
import jobd.worker.adopt as adopt
import jobd.worker.job_worker as job_worker
from jobd import procident
from jobd.app import build_app
from jobd.client import BrokerRefusal, JobdClient

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="observes fds through /proc/self/fd"
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _fd_targets() -> list[str]:
    """What every fd of this process points at, read from /proc/self/fd."""
    out = []
    for name in os.listdir("/proc/self/fd"):
        try:
            out.append(os.readlink(f"/proc/self/fd/{name}"))
        except OSError:
            continue  # the listdir's own fd, closed by the time we read it
    return out


def _fds_under(directory: Path) -> list[str]:
    prefix = str(directory)
    return sorted(t for t in _fd_targets() if t.startswith(prefix))


def _pidfd_count() -> int:
    return sum(1 for t in _fd_targets() if t == "anon_inode:[pidfd]")


def _proc_state(pid: int) -> str | None:
    st = procident.read_stat(pid)
    return None if st is None else st.state


def _new_threads(before: set[threading.Thread]) -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t not in before]


def _join_all(threads: list[threading.Thread], timeout: float = 30.0) -> list[threading.Thread]:
    """Wait for each thread to finish (a wait on state, not a sleep); return the
    ones still alive after `timeout`."""
    for t in threads:
        t.join(timeout)
    return [t for t in threads if t.is_alive()]


def _worker_client() -> MagicMock:
    """A worker-side httpx stand-in: every POST answers 200, GET /signal says
    nothing is pending. A real status_code, so the conftest's terminal-post
    guard sees a delivered /complete."""
    client = MagicMock()
    client.post.return_value = MagicMock(status_code=200)
    client.get.return_value = MagicMock(status_code=200, **{"json.return_value": {"signal": None}})
    return client


def _completes(client: MagicMock) -> list[dict]:
    return [
        c.kwargs["json"] for c in client.post.call_args_list if str(c.args[0]).endswith("/complete")
    ]


@pytest.fixture
def spawned(monkeypatch, tmp_path):
    """Run run_job on the fast path (no systemd scope) with a real child, and
    keep a handle on every Popen it makes so the test can look at the child
    after run_job returns. Teardown kills, reaps and closes whatever the code
    under test left behind, so a leaking run cannot leak into the next test."""
    monkeypatch.setattr(job_worker.shutil, "which", lambda _name: None)
    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(tmp_path / "ckpt"))
    procs: list[subprocess.Popen] = []
    real_spawn = job_worker._spawn_workload

    def _spy(*args, **kwargs):
        proc = real_spawn(*args, **kwargs)
        if proc is not None:
            procs.append(proc)
        return proc

    monkeypatch.setattr(job_worker, "_spawn_workload", _spy)
    yield procs
    for proc in procs:
        if proc.returncode is None:
            proc.kill()
            proc.wait(timeout=30)
        if proc.stdout is not None and not proc.stdout.closed:
            proc.stdout.close()


# --------------------------------------------------------------------------- #
# worker: run_job's child process, its stdout pipe, its threads
# --------------------------------------------------------------------------- #


def test_run_job_success_path_reaps_child_and_closes_its_pipe(spawned, tmp_path):
    client = _worker_client()
    job = {"id": 9601, "cmd": ["echo", "hi"], "cwd": str(tmp_path), "fast_path": True}
    tracked: set[int] = set()

    job_worker.run_job(client, job, tracked)

    assert len(spawned) == 1
    proc = spawned[0]
    # Reaped: wait() collected the exit status and the pid is gone from /proc.
    assert proc.returncode == 0
    assert _proc_state(proc.pid) is None
    # The read end of the stdout pipe was closed by run_job, not by GC.
    assert proc.stdout is not None and proc.stdout.closed is True
    assert tracked == set()
    assert _completes(client) == [{"exit_code": 0, "final_state": "completed"}]


def test_run_job_error_path_reaps_child_and_closes_its_pipe(spawned, monkeypatch, tmp_path):
    # Positive control first: the same rig, no fault, releases everything.
    ok_client = _worker_client()
    ok_job = {"id": 9602, "cmd": ["echo", "ok"], "cwd": str(tmp_path), "fast_path": True}
    job_worker.run_job(ok_client, ok_job, set())
    assert spawned[0].returncode == 0
    assert spawned[0].stdout.closed is True

    # Fault: the post-Popen body raises before stream_output runs (the H-2
    # guard's own example: a thread/hook setup failure under load).
    def _hook_registry_broken(*_a, **_k):
        raise RuntimeError("hook registry broken")

    monkeypatch.setattr(job_worker, "_register_drain_hook", _hook_registry_broken)
    client = _worker_client()
    job = {"id": 9603, "cmd": ["sleep", "300"], "cwd": str(tmp_path), "fast_path": True}
    tracked: set[int] = set()

    job_worker.run_job(client, job, tracked)

    # The guard did its documented job: terminal posted, pid untracked.
    assert _completes(client) == [
        {"exit_code": None, "final_state": "failed", "termination_reason": "worker_exec_error"}
    ]
    assert tracked == set()
    proc = spawned[1]
    # ...and the child it killed must be gone, not a zombie, with its pipe shut.
    # Today: returncode is None, /proc shows state 'Z', stdout.closed is False.
    assert _proc_state(proc.pid) is None
    assert proc.returncode == -signal.SIGKILL
    assert proc.stdout.closed is True


def test_run_job_error_path_waits_only_on_a_child_it_killed(spawned, monkeypatch, tmp_path):
    """The error path's bounded wait follows a kill. With a scope but no
    cgroup reaper nothing is killed, so nothing is waited on: a wait there
    would hold the teardown up to its 30 s bound for a process that was never
    told to exit. Positive control: the fast path kills, then waits once."""
    waits: list[int] = []
    real_wait = job_worker._wait_after_kill

    def _spy_wait(proc, job_id, **kw):
        waits.append(job_id)
        return real_wait(proc, job_id, **kw)

    def _hook_registry_broken(*_a, **_k):
        raise RuntimeError("hook registry broken")

    monkeypatch.setattr(job_worker, "_wait_after_kill", _spy_wait)
    monkeypatch.setattr(job_worker, "_register_drain_hook", _hook_registry_broken)

    job = {"id": 9605, "cmd": ["sleep", "300"], "cwd": str(tmp_path), "fast_path": True}
    job_worker.run_job(_worker_client(), job, set())
    assert waits == [9605]
    assert spawned[0].returncode == -signal.SIGKILL

    monkeypatch.setattr(job_worker, "_REAPER_OK", False)
    monkeypatch.setattr(
        job_worker, "_wrap_in_scope", lambda cmd, _job, _jid: (cmd, "jobd-audit-9606.scope")
    )
    job = {"id": 9606, "cmd": ["sleep", "300"], "cwd": str(tmp_path)}
    job_worker.run_job(_worker_client(), job, set())
    assert waits == [9605]
    assert spawned[1].poll() is None  # never killed, so never waited on


def test_run_job_cancel_leaves_no_timer_or_poll_thread_behind(spawned, monkeypatch, tmp_path):
    """A cancelled job arms a SIGKILL-escalation Timer and runs a signal-poll
    thread; both must end once the workload is gone. The Timer would otherwise
    sleep out its 60 s grace holding the Popen."""
    armed: list[threading.Timer] = []
    real_cancel = job_worker._WorkloadRun.cancel_kill_timers

    def _snapshot_then_cancel(self):
        armed.extend(self.kill_timers)
        real_cancel(self)

    monkeypatch.setattr(job_worker._WorkloadRun, "cancel_kill_timers", _snapshot_then_cancel)

    class _CancelClient:
        def __init__(self):
            self.posts: list[tuple[str, object]] = []

        def get(self, path, **_kw):
            return MagicMock(status_code=200, **{"json.return_value": {"signal": "cancel"}})

        def post(self, path, json=None, **_kw):
            self.posts.append((path, json))
            return MagicMock(status_code=200)

    client = _CancelClient()
    job = {"id": 9604, "cmd": ["sleep", "300"], "cwd": str(tmp_path), "fast_path": True}
    before = set(threading.enumerate())

    job_worker.run_job(client, job, set())

    proc = spawned[0]
    assert proc.returncode == -signal.SIGTERM
    assert proc.stdout.closed is True
    completes = [j for p, j in client.posts if p.endswith("/complete")]
    assert completes == [{"exit_code": -signal.SIGTERM, "final_state": "cancelled"}]
    # The cancel really did arm one escalation Timer (else this checks nothing),
    # and it was cancelled rather than left to sleep out its 60 s grace.
    assert len(armed) == 1
    assert armed[0].finished.is_set() is True
    started = _new_threads(before)
    assert _join_all(started) == []
    assert all(not t.is_alive() for t in armed)


# --------------------------------------------------------------------------- #
# worker: adopt.watch's pidfd
# --------------------------------------------------------------------------- #


@pytest.fixture
def sleeper():
    proc = subprocess.Popen(["sleep", "300"])
    yield proc
    if proc.poll() is None:
        proc.kill()
    proc.wait(timeout=30)


@pytest.mark.skipif(not hasattr(os, "pidfd_open"), reason="needs os.pidfd_open")
def test_adopt_watch_closes_its_pidfd_on_exit_refusal_and_crash(sleeper):
    baseline = _pidfd_count()
    st = procident.read_stat(sleeper.pid)
    assert st is not None
    seen_open: list[int] = []

    # 1. Legitimate path: cancel -> SIGTERM -> exit observed through the pidfd.
    def _cancel():
        seen_open.append(_pidfd_count())
        return "cancel"

    outcome = adopt.watch(
        sleeper.pid,
        st.start_ticks,
        poll_signal=_cancel,
        stop=threading.Event(),
        grace_s=30.0,
        interval_s=0.05,
    )
    assert outcome == adopt.AdoptOutcome("cancelled", None)
    assert seen_open[0] == baseline + 1  # a pidfd really was held while watching
    assert _pidfd_count() == baseline
    assert sleeper.wait(timeout=30) == -signal.SIGTERM

    # 2. Refusal after the pidfd is opened: start time does not match.
    other = subprocess.Popen(["sleep", "300"])
    try:
        ost = procident.read_stat(other.pid)
        assert ost is not None
        with pytest.raises(adopt.AdoptRefused) as refused:
            adopt.watch(
                other.pid,
                ost.start_ticks + 1,
                poll_signal=lambda: None,
                stop=threading.Event(),
                grace_s=30.0,
            )
        assert refused.value.reason == adopt.REFUSE_MISMATCH
        assert _pidfd_count() == baseline

        # 3. The signal poll itself raises mid-watch. An ordinary error is logged
        #    and the poll asked again: the watch outlives it, pidfd held (see
        #    adopt.watch). A crash that does escape the loop still closes the pidfd.
        class _PollBroke(RuntimeError):
            pass

        class _Crash(BaseException):
            """Not an Exception: a poll failure the watch does not absorb."""

        polls: list[int] = []

        def _broken():
            polls.append(_pidfd_count())
            if len(polls) < 3:
                raise _PollBroke("broker reply unreadable")
            raise _Crash("worker torn down mid-poll")

        with pytest.raises(_Crash):
            adopt.watch(
                other.pid,
                ost.start_ticks,
                poll_signal=_broken,
                stop=threading.Event(),
                grace_s=30.0,
                interval_s=0.01,
            )
        # Watched on past both failed polls, holding its one pidfd throughout.
        assert polls == [baseline + 1] * 3
        assert _pidfd_count() == baseline
        assert other.poll() is None  # a crashed watch never signals the process
    finally:
        other.kill()
        other.wait(timeout=30)


# --------------------------------------------------------------------------- #
# client: the httpx client and streamed responses
# --------------------------------------------------------------------------- #


class _TrackedBody(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes]):
        self.chunks = chunks
        self.closed = False

    def __iter__(self):
        yield from self.chunks

    def close(self) -> None:
        self.closed = True


def _client_over(handler) -> JobdClient:
    c = JobdClient(base_url="http://broker.test")
    c._client.close()
    c._client = httpx.Client(transport=httpx.MockTransport(handler))
    return c


def test_jobd_client_context_closes_transport_on_success_and_on_error():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/jobs/1":
            return httpx.Response(200, json={"id": 1, "state": "queued"})
        return httpx.Response(404, json={"detail": "no such job: 2"})

    ok = _client_over(handler)
    with ok as c:
        assert c.status(1) == {"id": 1, "state": "queued"}
    assert ok._client.is_closed is True

    bad = _client_over(handler)
    with pytest.raises(BrokerRefusal) as refused, bad as c:
        c.status(2)
    assert refused.value.status_code == 404
    assert bad._client.is_closed is True


def test_jobd_client_stream_closes_response_when_caller_raises():
    bodies: list[_TrackedBody] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = _TrackedBody([b"event: log\n", b"data: hi\n\n"])
        bodies.append(body)
        return httpx.Response(200, stream=body)

    c = _client_over(handler)
    try:
        with c.stream("GET", "/wait/1") as r:
            assert b"".join(r.iter_bytes()) == b"event: log\ndata: hi\n\n"
        assert bodies[0].closed is True

        class _Abort(Exception):
            pass

        with pytest.raises(_Abort), c.stream("GET", "/wait/1") as r:
            assert next(r.iter_bytes()) == b"event: log\n"
            raise _Abort
        assert bodies[1].closed is True
    finally:
        c._client.close()


def test_cli_command_closes_its_client_when_the_broker_refuses(monkeypatch):
    from typer.testing import CliRunner

    made: list[JobdClient] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/jobs/7/cancel":
            return httpx.Response(200, json={"id": 7, "state": "cancelled"})
        return httpx.Response(404, json={"detail": "no such job: 8"})

    def _factory() -> JobdClient:
        c = _client_over(handler)
        made.append(c)
        return c

    monkeypatch.setattr(cli_mod, "_client", _factory)
    runner = CliRunner()

    ok = runner.invoke(cli_mod.app, ["cancel", "7"])
    assert ok.exit_code == 0, ok.output
    assert '"state": "cancelled"' in ok.output
    bad = runner.invoke(cli_mod.app, ["cancel", "8"])
    assert bad.exit_code != 0
    assert len(made) == 2
    assert [c._client.is_closed for c in made] == [True, True]


# --------------------------------------------------------------------------- #
# broker: SQLite engine, sessions, log files, the priority overlay
# --------------------------------------------------------------------------- #


@pytest.fixture
def broker(tmp_path, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml):
    """A broker app on its own SQLite file. Teardown disposes the engine, which
    the app itself never does (see the xfail below), so this file adds no
    connections to the suite's leak."""
    built: list = []

    def _build(**overrides):
        kwargs = dict(
            db_url=f"sqlite:///{tmp_path}/db/jobd.db",
            projects_path=sample_projects_yaml,
            profiles_path=sample_profiles_yaml,
            classifier_path=sample_classifier_yaml,
            logs_path=tmp_path / "logs",
        )
        kwargs.update(overrides)
        (tmp_path / "db").mkdir(exist_ok=True)
        app = build_app(**kwargs)
        built.append(app)
        return app

    yield _build
    for app in built:
        app.state.engine.dispose()


def _submit(c: TestClient) -> int:
    r = c.post("/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a"})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_broker_shutdown_closes_its_sqlite_connections(broker, tmp_path):
    app = broker()
    db_dir = tmp_path / "db"
    with TestClient(app) as c:
        job_id = _submit(c)
        assert c.get(f"/jobs/{job_id}").json()["state"] == "queued"
        assert c.get("/jobs").status_code == 200
        # Positive control: the broker really holds the database open while up.
        assert str(db_dir / "jobd.db") in _fds_under(db_dir)
    # Lifespan has exited (uvicorn's shutdown): nothing should point at the DB.
    # Today: [jobd.db, jobd.db, jobd.db-shm, jobd.db-wal, jobd.db-wal].
    assert _fds_under(db_dir) == []


def test_broker_requests_return_every_session_to_the_pool(broker, monkeypatch):
    # The lifespan's sweep loop runs its first pass at once, in a worker
    # thread, with a session of its own. On a slow runner that pass is still
    # inside its session when the requests below are done, and the count
    # raced it (CI on #396: 1 == 0, reproduced on main by a 1 s pass). Sweep
    # passes take a lock, and the count holds it: a pass in flight is waited
    # for, none starts during the count, and the pass's own session must be
    # back in the pool by then too.
    sweeping = threading.Lock()
    real_sweep = app_module.sweep_once

    def serialized_sweep(*args, **kwargs):
        with sweeping:
            return real_sweep(*args, **kwargs)

    monkeypatch.setattr(app_module, "sweep_once", serialized_sweep)
    app = broker()
    engine = app.state.engine
    with TestClient(app) as c:
        job_id = _submit(c)
        assert c.get(f"/jobs/{job_id}").status_code == 200
        # Error paths that raise inside an open session.
        assert c.get("/jobs/999999").status_code == 404
        assert c.post("/jobs/999999/cancel").status_code == 404
        assert c.get("/jobs/999999/output").status_code == 404
        assert c.post("/submit", json={"cmd": [], "cwd": "/tmp"}).status_code == 422
        assert c.post(f"/jobs/{job_id}/cancel").json()["state"] == "cancelled"
        assert c.post(f"/jobs/{job_id}/cancel").status_code in (200, 409)
        with sweeping:
            assert engine.pool.checkedout() == 0


def test_broker_log_routes_hold_no_log_fd_between_requests(broker, tmp_path):
    logs = tmp_path / "logs"
    app = broker()
    with TestClient(app) as c:
        job_id = _submit(c)
        for i in range(20):
            r = c.post(f"/jobs/{job_id}/log", content=f"line {i}\n".encode())
            assert r.json() == {"bytes": len(f"line {i}\n")}
        out = c.get(f"/jobs/{job_id}/output", params={"tail": 8})
        assert out.json()["tail"] == "line 19\n"
        assert c.post(f"/jobs/{job_id}/cancel").json()["state"] == "cancelled"
        with c.stream("GET", f"/wait/{job_id}") as r:
            text = r.read().decode()
        assert "line 0" in text and "line 19" in text
        assert "event: terminal" in text and '"state": "cancelled"' in text
        assert _fds_under(logs) == []


def test_failed_priority_write_leaves_no_temp_file(broker, tmp_path):
    # Positive control: a writable overlay is written whole and no temp remains.
    good_dir = tmp_path / "state-ok"
    good = broker(project_overrides_path=good_dir / "project-priorities.yaml")
    with TestClient(good) as c:
        r = c.post("/projects/project-a", json={"priority": 70})
        assert r.status_code == 200, r.text
    assert sorted(p.name for p in good_dir.iterdir()) == ["project-priorities.yaml"]
    assert (good_dir / "project-priorities.yaml").read_text() == "priorities:\n  project-a: 70\n"

    # Fault: the rename cannot land (here the target is a directory; on a host,
    # a single-file bind mount answers EBUSY the same way).
    # Made after the broker is up: build_app reads the overlay path at boot.
    bad_dir = tmp_path / "state-bad"
    target = bad_dir / "project-priorities.yaml"
    bad = broker(project_overrides_path=target)
    target.mkdir(parents=True)
    with TestClient(bad, raise_server_exceptions=False) as c:
        r = c.post("/projects/project-a", json={"priority": 70})
    assert r.status_code == 500
    # Before #335 the temp file stayed: ['project-priorities.yaml', 'project-priorities.yaml.tmp'].
    assert sorted(p.name for p in bad_dir.iterdir()) == ["project-priorities.yaml"]
