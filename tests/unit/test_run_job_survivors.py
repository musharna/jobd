"""What `run_job` hands to each step of a job's life, and what it does when
the body raises.

The worker tests drive `run_job` end to end and check outcomes (the job ran,
was killed, was completed), so the nightly mutation run (#189) left 61 of its
241 mutants alive: the job id or cwd passed to a step could become None, the
10 s timeout on `/started` could go, the failure-path cleanup could take the
wrong branch, and no test noticed. Here every collaborator is a recorder and a
fake `_WorkloadRun` stands in for the process, so each argument, payload,
timeout and log line is compared exactly.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import jobd.worker.job_worker as jw

JOB_ID = 7
CWD = "/work/dir"
CMD = ["python", "train.py"]
SCOPE = "jobd-job-7.scope"
SCOPE_PATH = Path("/sys/fs/cgroup/user.slice/jobd-job-7.scope")

COMPLETED = {"exit_code": 0, "final_state": "state-for-rc-0"}
FAILED_PAYLOAD = {
    "exit_code": None,
    "final_state": "failed",
    "termination_reason": "worker_exec_error",
}


class _Client:
    """Records every POST; raises for the paths listed in `fail`."""

    def __init__(self):
        self.posts: list[tuple[str, dict]] = []
        self.fail: dict[str, Exception] = {}

    def post(self, path, **kw):
        self.posts.append((path, kw))
        for suffix, exc in self.fail.items():
            if path.endswith(suffix):
                raise exc
        return SimpleNamespace(status_code=200)

    def get(self, path, **kw):  # pragma: no cover - the fake run never polls
        raise AssertionError(f"unexpected GET {path}")


class _Proc:
    def __init__(self, alive: bool = True):
        self.pid = 424242
        self.alive = alive
        self.killed = 0

    def poll(self):
        return None if self.alive else 0

    def kill(self):
        self.killed += 1


class _Harness:
    def __init__(self):
        self.calls: dict[str, list] = {}
        self.client = _Client()
        self.proc = _Proc()
        self.scope_unit: str | None = None
        self.rc = 0
        self.stream_raises: Exception | None = None
        self.cancel_raises: Exception | None = None
        self.resolve_raises: Exception | None = None
        self.resolved: Path | None = SCOPE_PATH
        self.complete_raises: Exception | None = None
        self.got_signal: str | None = None
        self.checkpoint_complete = False
        self.run: _FakeRun | None = None

    def rec(self, name, value):
        self.calls.setdefault(name, []).append(value)

    def get(self, name):
        return self.calls.get(name, [])


class _FakeRun:
    harness: _Harness

    def __init__(
        self, client, job, proc, scope_unit, *, checkpoint_grace_s, max_wall_s, idle_timeout_s
    ):
        h = self.harness
        h.run = self
        h.rec(
            "run",
            {
                "job_id": job["id"],
                "proc": proc,
                "scope_unit": scope_unit,
                "checkpoint_grace_s": checkpoint_grace_s,
                "max_wall_s": max_wall_s,
                "idle_timeout_s": idle_timeout_s,
            },
        )
        self.output = SimpleNamespace(
            wait=lambda s: h.rec("order", ("output.wait", s)),
            close=lambda s: h.rec("order", ("output.close", s)),
        )
        self.stop_signal = threading.Event()
        self.got_signal = h.got_signal
        self.checkpoint_complete = h.checkpoint_complete
        self.termination_reason = None
        self.poll_thread_daemon: bool | None = None
        self.poll_ran = threading.Event()

    def drain_hook(self, reason, grace_cap_s):  # pragma: no cover - drain not set
        self.harness.rec("drain_hook", reason)

    def poll_signals(self):
        self.poll_thread_daemon = threading.current_thread().daemon
        self.poll_ran.set()

    def stream_output(self):
        if self.harness.stream_raises is not None:
            raise self.harness.stream_raises

    def wait_with_grace(self):
        return self.harness.rc

    def reap_stragglers(self, tracked):
        self.harness.rec("reap", set(tracked))

    def note_oom_kill(self):
        self.harness.rec("oom_check", True)

    def final_state(self, rc):
        # A marker, not the real mapping (signal handling lives in
        # _WorkloadRun): it shows run_job passes rc in and posts what comes back.
        return f"state-for-rc-{rc}"

    def cancel_kill_timers(self):
        self.harness.rec("cancel_timers", True)
        if self.harness.cancel_raises is not None:
            raise self.harness.cancel_raises


@pytest.fixture
def h(monkeypatch, tmp_path):
    h = _Harness()
    _FakeRun.harness = h

    def complete(client, job_id, payload):
        h.rec("complete", (client, job_id, payload))
        h.rec("order", "complete")
        if h.complete_raises is not None:
            raise h.complete_raises

    def resolve(unit):
        h.rec("resolve", unit)
        if h.resolve_raises is not None:
            raise h.resolve_raises
        return h.resolved

    for var in ("JOBD_WORKER_IDLE_TIMEOUT_S", "JOBD_WORKER_MAX_WALL_S"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(jw, "_drain_event", threading.Event())
    monkeypatch.setattr(jw, "_drain_refuse", lambda c, jid: h.rec("drain_refuse", jid) or False)
    monkeypatch.setattr(jw, "_initial_workload_env", lambda job: {})
    monkeypatch.setattr(
        jw, "_cwd_admission", lambda c, jid, cwd: h.rec("cwd_admission", (jid, cwd)) or True
    )
    monkeypatch.setattr(
        jw,
        "_launcher_admission",
        lambda c, jid, cmd, cwd: h.rec("launcher_admission", (jid, cmd, cwd)) or True,
    )
    monkeypatch.setattr(jw, "_ensure_checkpoint_dir", lambda jid: tmp_path)
    monkeypatch.setattr(
        jw,
        "_wrap_in_scope",
        lambda cmd, job, jid: h.rec("wrap", (cmd, jid)) or (["wrapped", *cmd], h.scope_unit),
    )

    def spawn(client, jid, full_cmd, cwd, env):
        h.rec("spawn", (jid, full_cmd, cwd))
        h.rec("spawn_env", dict(env))
        return h.proc

    monkeypatch.setattr(jw, "_spawn_workload", spawn)
    monkeypatch.setattr(jw, "_register_in_flight_pid", lambda jid, pid: h.rec("reg_pid", jid))
    monkeypatch.setattr(jw, "_unregister_in_flight_pid", lambda jid: h.rec("unreg_pid", jid))
    monkeypatch.setattr(jw, "_register_drain_hook", lambda jid, hook: h.rec("reg_hook", jid))
    monkeypatch.setattr(jw, "_unregister_drain_hook", lambda jid: h.rec("unreg_hook", jid))
    monkeypatch.setattr(jw, "_post_complete_with_retry", complete)
    monkeypatch.setattr(jw, "_WorkloadRun", _FakeRun)
    monkeypatch.setattr(jw, "_REAPER_OK", True)
    monkeypatch.setattr(
        jw,
        "_cgroup_walk",
        SimpleNamespace(
            resolve_user_scope_path=resolve,
            kill_scope=lambda p: h.rec("kill_scope", p),
        ),
    )
    return h


def _job(**over) -> dict:
    j = {"id": JOB_ID, "cmd": CMD, "cwd": CWD}
    j.update(over)
    return j


def _errors(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]


# --- the normal path -------------------------------------------------------


def test_each_step_gets_this_jobs_id_cwd_and_command(h, tmp_path):
    other_job_pid = 111
    tracked: set[int] = {other_job_pid}
    jw.run_job(h.client, _job(), tracked)

    assert h.get("drain_refuse") == [JOB_ID]
    assert h.get("cwd_admission") == [(JOB_ID, CWD)]
    assert h.get("launcher_admission") == [(JOB_ID, CMD, CWD)]
    assert h.get("wrap") == [(CMD, JOB_ID)]
    assert h.get("spawn") == [(JOB_ID, ["wrapped", *CMD], CWD)]
    assert h.get("spawn_env") == [
        {"JOBD_CHECKPOINT_GRACE_S": "60", "JOBD_CHECKPOINT_DIR": str(tmp_path)}
    ]
    assert h.get("reg_pid") == [JOB_ID] and h.get("unreg_pid") == [JOB_ID]
    assert h.get("reg_hook") == [JOB_ID] and h.get("unreg_hook") == [JOB_ID]
    assert h.get("complete") == [(h.client, JOB_ID, COMPLETED)]
    # Its own pid is dropped before stragglers are reaped; other jobs' stay.
    assert h.get("reap") == [{other_job_pid}]
    assert tracked == {other_job_pid}


def test_complete_carries_the_exit_code_and_the_runs_final_state(h):
    h.rc = 3
    jw.run_job(h.client, _job(), set())
    assert h.get("complete") == [
        (h.client, JOB_ID, {"exit_code": 3, "final_state": "state-for-rc-3"})
    ]
    assert h.get("oom_check") == [True]


def test_a_job_that_exits_zero_is_not_checked_for_an_oom_kill(h):
    jw.run_job(h.client, _job(), set())
    assert h.get("complete") == [(h.client, JOB_ID, COMPLETED)]
    assert h.get("oom_check") == []


def test_a_jobs_checkpoint_grace_reaches_the_run_and_the_workload(h, tmp_path):
    jw.run_job(h.client, _job(checkpoint_grace_s=30), set())
    (run,) = h.get("run")
    assert run["checkpoint_grace_s"] == 30
    assert h.get("spawn_env") == [
        {"JOBD_CHECKPOINT_GRACE_S": "30", "JOBD_CHECKPOINT_DIR": str(tmp_path)}
    ]


def test_started_is_posted_once_with_a_10s_timeout(h):
    jw.run_job(h.client, _job(), set())
    assert h.client.posts == [(f"/jobs/{JOB_ID}/started", {"timeout": 10.0})]


def test_a_failed_started_post_is_logged_and_the_job_still_runs(h, caplog):
    h.client.fail["/started"] = ConnectionError("broker away")
    with caplog.at_level(logging.ERROR, logger="jobd.worker"):
        jw.run_job(h.client, _job(), set())
    assert _errors(caplog) == [f"/started POST error for job {JOB_ID}: broker away"]
    assert h.get("complete") == [(h.client, JOB_ID, COMPLETED)]


def test_the_signal_poll_runs_on_a_daemon_thread(h):
    jw.run_job(h.client, _job(), set())
    assert h.run is not None and h.run.poll_ran.wait(5)
    # A non-daemon poller would keep the worker process alive at shutdown.
    assert h.run.poll_thread_daemon is True


@pytest.mark.parametrize(
    ("job_over", "env", "want"),
    [
        ({}, {}, (None, None)),
        ({}, {"JOBD_WORKER_IDLE_TIMEOUT_S": "300", "JOBD_WORKER_MAX_WALL_S": "7200"}, (300, 7200)),
        (
            {"idle_timeout_s": 30, "max_wall_s": 60},
            {"JOBD_WORKER_IDLE_TIMEOUT_S": "300", "JOBD_WORKER_MAX_WALL_S": "7200"},
            (30, 60),
        ),
    ],
    ids=["unbounded", "worker-defaults", "job-wins"],
)
def test_timeouts_come_from_the_job_else_the_worker_env(h, monkeypatch, job_over, env, want):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    jw.run_job(h.client, _job(**job_over), set())
    (run,) = h.get("run")
    assert (run["idle_timeout_s"], run["max_wall_s"]) == want


def test_a_checkpointed_preempt_posts_checkpoint_complete_with_a_10s_timeout(h):
    h.got_signal, h.checkpoint_complete = "preempt", True
    jw.run_job(h.client, _job(), set())
    assert h.client.posts == [
        (f"/jobs/{JOB_ID}/started", {"timeout": 10.0}),
        (f"/jobs/{JOB_ID}/checkpoint-complete", {"timeout": 10.0}),
    ]


def test_a_failed_checkpoint_complete_post_is_logged(h, caplog):
    h.got_signal, h.checkpoint_complete = "preempt", True
    h.client.fail["/checkpoint-complete"] = ConnectionError("broker away")
    with caplog.at_level(logging.ERROR, logger="jobd.worker"):
        jw.run_job(h.client, _job(), set())
    assert _errors(caplog) == ["job 7: /checkpoint-complete POST error: broker away"]
    assert len(h.get("complete")) == 1


def test_held_output_is_waited_for_before_the_result_and_again_after_it(h):
    order = [("output.wait", 30.0), "complete", ("output.close", 30.0)]
    jw.run_job(h.client, _job(), set())
    assert h.get("order") == order

    # The same when the body raises and the cleanup reports the result.
    h.calls.clear()
    h.stream_raises = RuntimeError("pipe closed")
    jw.run_job(h.client, _job(), set())
    assert h.get("complete") == [(h.client, JOB_ID, FAILED_PAYLOAD)]
    assert h.get("order") == order


# --- the body raises -------------------------------------------------------


def test_a_raise_logs_it_and_posts_failed_for_this_job(h, caplog):
    h.stream_raises = RuntimeError("pipe closed")
    tracked: set[int] = set()
    with caplog.at_level(logging.ERROR, logger="jobd.worker"):
        jw.run_job(h.client, _job(), tracked)
    assert _errors(caplog) == [
        f"job {JOB_ID}: run_job raised after dispatch: RuntimeError('pipe closed')"
    ]
    assert h.get("complete") == [(h.client, JOB_ID, FAILED_PAYLOAD)]
    assert h.get("unreg_hook") == [JOB_ID] and h.get("unreg_pid") == [JOB_ID]
    assert h.proc.pid not in tracked


def test_a_raise_in_a_scoped_job_kills_its_scope_not_the_process(h):
    h.scope_unit = SCOPE
    h.stream_raises = RuntimeError("pipe closed")
    jw.run_job(h.client, _job(), set())
    assert h.get("resolve") == [SCOPE]
    assert h.get("kill_scope") == [SCOPE_PATH]
    assert h.proc.killed == 0
    assert h.get("complete") == [(h.client, JOB_ID, FAILED_PAYLOAD)]


def test_a_scope_that_no_longer_resolves_is_not_killed(h):
    h.scope_unit = SCOPE
    h.resolved = None
    h.stream_raises = RuntimeError("pipe closed")
    jw.run_job(h.client, _job(), set())
    assert h.get("resolve") == [SCOPE]
    assert h.get("kill_scope") == []
    assert h.proc.killed == 0
    assert h.get("complete") == [(h.client, JOB_ID, FAILED_PAYLOAD)]


def test_a_scoped_job_without_the_reaper_kills_neither(h, monkeypatch):
    monkeypatch.setattr(jw, "_REAPER_OK", False)
    h.scope_unit = SCOPE
    h.stream_raises = RuntimeError("pipe closed")
    jw.run_job(h.client, _job(), set())
    assert h.get("resolve") == [] and h.get("kill_scope") == []
    assert h.proc.killed == 0
    assert h.get("complete") == [(h.client, JOB_ID, FAILED_PAYLOAD)]


@pytest.mark.parametrize(("alive", "kills"), [(True, 1), (False, 0)])
def test_a_raise_in_an_unscoped_job_kills_the_process_only_if_alive(h, alive, kills):
    h.proc = _Proc(alive=alive)
    h.stream_raises = RuntimeError("pipe closed")
    jw.run_job(h.client, _job(), set())
    assert h.proc.killed == kills
    assert h.get("resolve") == [] and h.get("kill_scope") == []
    assert h.get("complete") == [(h.client, JOB_ID, FAILED_PAYLOAD)]


def test_cleanup_errors_do_not_stop_the_terminal_post(h):
    h.scope_unit = SCOPE
    h.stream_raises = RuntimeError("pipe closed")
    h.cancel_raises = RuntimeError("timer gone")
    h.resolve_raises = OSError("cgroupfs gone")
    jw.run_job(h.client, _job(), set())
    assert h.get("cancel_timers") == [True]
    assert h.get("resolve") == [SCOPE]
    assert h.get("complete") == [(h.client, JOB_ID, FAILED_PAYLOAD)]


def test_a_failed_terminal_post_after_a_raise_is_logged(h, caplog):
    h.stream_raises = RuntimeError("pipe closed")
    h.complete_raises = ConnectionError("broker away")
    with caplog.at_level(logging.ERROR, logger="jobd.worker"):
        jw.run_job(h.client, _job(), set())
    assert _errors(caplog) == [
        f"job {JOB_ID}: run_job raised after dispatch: RuntimeError('pipe closed')",
        f"job {JOB_ID}: failed to post terminal state after run_job error: broker away",
    ]
