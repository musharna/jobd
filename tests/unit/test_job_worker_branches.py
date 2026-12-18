"""Branches of `jobd.worker.job_worker` that no test reached.

Each test was seen to fail against the module with the branch it covers
mutated away (the reaper gate made always-on, the empty-pid guard dropped, an
unreadable mount root kept, the late timer-closed check removed), and each sits
beside the path that branch must leave alone.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw


def _forbid_cgroup_reads(monkeypatch) -> list[str]:
    calls: list[str] = []

    def resolve(unit):
        calls.append(unit)
        raise AssertionError("cgroup read with the reaper off")

    monkeypatch.setattr(jw._cgroup_walk, "resolve_user_scope_path", resolve)
    return calls


def test_without_the_reaper_owned_pids_are_the_tracked_ones_and_no_cgroup_is_read(monkeypatch):
    calls = _forbid_cgroup_reads(monkeypatch)
    monkeypatch.setattr(jw, "_in_flight_pids", {61: 6100})
    monkeypatch.setattr(jw, "_in_flight", {61: {}})
    monkeypatch.setattr(jw, "_adopted_roots", {})

    monkeypatch.setattr(jw, "_REAPER_OK", False)
    assert jw._in_flight_pid_map() == {"61": [6100]}
    assert jw._effective_owned_pids({6100, 6200}) == {6100, 6200}
    assert calls == []

    # Positive control: with the reaper, the job's scope pids join both.
    monkeypatch.setattr(jw, "_REAPER_OK", True)
    monkeypatch.setattr(jw._cgroup_walk, "resolve_user_scope_path", lambda unit: f"/cg/{unit}")
    monkeypatch.setattr(jw._cgroup_walk, "list_scope_pids", lambda path: [6100, 6101])
    assert jw._in_flight_pid_map() == {"61": [6100, 6101]}
    assert jw._effective_owned_pids({6100, 6200}) == {6100, 6101, 6200}


def test_a_job_with_no_pids_holds_no_gpu_pids(monkeypatch):
    def no_process(pid):
        raise AssertionError("a process lookup for a job with no pid")

    monkeypatch.setattr(jw.psutil, "Process", no_process)
    assert jw._job_gpu_pids([]) == set()


def test_a_mount_root_that_cannot_be_read_is_left_out_and_the_rest_kept(monkeypatch):
    monkeypatch.delenv("JOBD_WORKER_MOUNT_ROOTS", raising=False)
    monkeypatch.setattr(jw, "_ROOT_CANDIDATES", ["/broken", "/fine"])
    monkeypatch.setattr(jw.os.path, "expanduser", lambda p: "/fine/me")

    def isdir(path):
        if path == "/broken":
            raise OSError("stale NFS handle")
        return path in ("/fine", "/fine/me")

    monkeypatch.setattr(jw.os.path, "isdir", isdir)
    assert jw._detect_mount_roots() == ["/fine"]


class _Proc:
    pid = 77

    def poll(self):
        return None


def test_a_termination_that_races_the_exit_starts_no_kill_timer(monkeypatch):
    """The process exits while initiate_termination is in its SIGTERM (a 5 s
    systemctl call): the timers close in that window, and no SIGKILL timer may
    be started after them, or it outlives run_job by up to the grace."""
    run = jw._WorkloadRun(
        None,  # type: ignore[arg-type]
        {"id": 71},
        _Proc(),  # type: ignore[arg-type]
        None,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )
    sent: list[str] = []

    def exits_during_term(sig_name):
        sent.append(sig_name)
        run.cancel_kill_timers()  # what wait_with_grace does once the process is gone

    monkeypatch.setattr(run, "signal_workload", exits_during_term)
    run.initiate_termination("cancel", None, 30.0)
    assert sent == ["TERM"]
    assert run.kill_timers == []
    assert run.got_signal == "cancel"

    # Positive control: with the process still running, the timer is armed.
    live = jw._WorkloadRun(
        None,  # type: ignore[arg-type]
        {"id": 72},
        _Proc(),  # type: ignore[arg-type]
        None,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )
    monkeypatch.setattr(live, "signal_workload", sent.append)
    live.initiate_termination("cancel", None, 30.0)
    try:
        assert len(live.kill_timers) == 1
        assert live.kill_timers[0].is_alive()
    finally:
        live.cancel_kill_timers()
    assert live.kill_timers == []
