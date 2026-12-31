"""A job killed for memory says so, and jobd knows how much RAM jobs hold.

Worker half: real `run_job` threads and real systemd scopes with a small
MemoryMax, where the host has them; systemctl is scripted only for the states a
real scope will not hold still in. Broker half: the real app, routes, CLI and MCP
tool.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import threading
import time
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from typer.testing import CliRunner

import job_cli.cli as cli_mod
import jobd.worker.job_worker as jw
from jobd import cgroup_walk
from jobd.broker.ram_peaks import HISTORY_WINDOW, ram_history_line, ram_peak_fields
from jobd.client import JobdClient
from jobd.db import Job, migrate
from jobd.mcp.tools import jobd_submit

MIB = 1024 * 1024
GIB = 1024**3


# ---- worker, real scopes --------------------------------------------------


def _scopes_enforce_memory() -> bool:
    """A real scope is held to its MemoryMax and systemd (253+) says so after."""
    if sys.platform != "linux" or shutil.which("systemd-run") is None:
        return False
    unit = f"jobd-oom-probe-{uuid.uuid4().hex[:8]}.scope"
    try:
        subprocess.run(
            ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}"]
            + ["-p", "MemoryMax=40M", "-p", "MemorySwapMax=0", "--"]
            + [sys.executable, "-c", "b = bytearray(120 * 10**6)"],
            capture_output=True,
            timeout=20,
        )
        shown = jw._systemctl_user("show", unit, "-p", "Result", "--value").strip()
        if shown == "oom-kill":
            jw._systemctl_user("reset-failed", unit)
        return shown == "oom-kill"
    except (OSError, subprocess.SubprocessError):
        return False


real_scopes = pytest.mark.skipif(
    not _scopes_enforce_memory(), reason="needs systemd-run --user scopes with a memory limit"
)


class _Resp:
    status_code = 200
    text = "{}"

    def __init__(self, body: dict) -> None:
        self._body = body

    def json(self):
        return self._body


class _Client:
    def __init__(self) -> None:
        self.completed: list[dict] = []

    def get(self, _path, **_kw):
        return _Resp({"signal": None})

    def post(self, path, json=None, **_kw):
        if path.endswith("/complete"):
            self.completed.append(json)
        return _Resp({})


HOG = "b = [bytearray(10**7) for _ in range(40)]"  # 400 MB, against a 100 MB limit


@pytest.fixture
def small_scopes(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBD_WORKER_MEM_MAX", "100M")
    monkeypatch.setenv("JOBD_WORKER_SWAP_MAX", "0")
    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(tmp_path / "ck"))
    monkeypatch.setattr(jw, "SIGNAL_POLL_INTERVAL_S", 0.2)


def _run(job_id: int, cmd: list[str], cwd) -> dict:
    client = _Client()
    jw.run_job(client, {"id": job_id, "cmd": cmd, "cwd": str(cwd)}, set())  # type: ignore[arg-type]
    (body,) = client.completed
    return body


def _loaded(job_id: int) -> str:
    unit = jw.scope_unit_name(job_id)
    return jw._systemctl_user("show", unit, "-p", "LoadState", "--value").strip()


@real_scopes
def test_a_job_killed_for_memory_says_so_and_can_run_again(small_scopes, tmp_path):
    hog = [sys.executable, "-c", HOG]
    body = _run(9_100_001, hog, tmp_path)
    assert (body["final_state"], body["termination_reason"]) == ("failed", "oom_killed")
    assert body["exit_code"] == -9
    # The scope systemd kept as `failed` is gone, so the same job can run here again:
    # left loaded, systemd-run refused its name and this run was exit code 1, no reason.
    assert _loaded(9_100_001) == "not-found"
    again = _run(9_100_001, hog, tmp_path)
    assert (again["exit_code"], again["termination_reason"]) == (-9, "oom_killed")

    # A child killed for memory: systemd ends the shell around it with SIGTERM.
    shell = ["bash", "-c", f"{sys.executable} -c '{HOG}'; sleep 20"]
    body = _run(9_100_002, shell, tmp_path)
    assert (body["exit_code"], body["termination_reason"]) == (-15, "oom_killed")

    # The same exit codes from kills that had nothing to do with memory get no reason.
    for sig, rc in (("KILL", -9), ("TERM", -15)):
        body = _run(9_100_003, ["bash", "-c", f"kill -{sig} $$"], tmp_path)
        assert body == {"exit_code": rc, "final_state": "failed"}, sig


@real_scopes
def test_a_command_reaches_the_shell_as_submitted(small_scopes, tmp_path):
    """systemd-run 258 and later filled in `${i}` and `$$` before bash saw them."""
    out = tmp_path / "out"
    script = f"for i in 1 2; do echo ${{i}} >> {out}; done; test $$ -gt 1 && echo pid >> {out}"
    body = _run(9_100_005, ["bash", "-c", script], tmp_path)
    assert out.read_text().split() == ["1", "2", "pid"]
    assert body["final_state"] == "completed"


@real_scopes
def test_a_running_jobs_ram_is_reserved_until_held_and_its_peak_reported(small_scopes, tmp_path):
    stop, freed = tmp_path / "stop", tmp_path / "freed"
    code = (
        "import os, sys, time\n"
        "b = bytearray(60 * 2**20)\n"
        "time.sleep(1.5)\n"
        "del b\n"
        "open(sys.argv[1], 'w').close()\n"
        "while not os.path.exists(sys.argv[2]): time.sleep(0.05)\n"
    )
    job = {
        "id": 9_100_004,
        "cmd": [sys.executable, "-c", code, str(freed), str(stop)],
        "cwd": str(tmp_path),
        "ram_gb": 0.5,
    }
    client = _Client()
    jw._register_in_flight(job)
    try:
        # Nothing held yet: the whole request is reserved.
        assert jw._unheld_ram_gb() == 0.5
        t = threading.Thread(target=jw.run_job, args=(client, job, set()))
        t.start()
        deadline = time.monotonic() + 10
        while jw._unheld_ram_gb() > 0.5 - 60 / 1024 and time.monotonic() < deadline:
            time.sleep(0.05)
        # The 60 MiB it holds is out of the free RAM already, so only the rest is reserved.
        assert 0.40 < jw._unheld_ram_gb() <= 0.5 - 60 / 1024
        while not freed.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.5)  # samples of the job after it let the memory go
        assert jw._unheld_ram_gb() > 0.5 - 40 / 1024
        stop.touch()
        t.join(timeout=20)
    finally:
        stop.touch()
        jw._unregister_in_flight(9_100_004)
    (body,) = client.completed
    assert body["final_state"] == "completed" and "termination_reason" not in body
    # The most it held (60 MiB and the interpreter), not what it held last.
    assert 60 / 1024 <= body["peak_ram_gb"] < 0.09
    assert 9_100_004 not in jw._ram_use


# ---- worker, systemd scripted ---------------------------------------------


class _Systemctl:
    def __init__(self, *shows: tuple[str, str]) -> None:
        self.shows = list(shows)
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, *args: str) -> str:
        self.calls.append(args)
        if args[0] != "show":
            return ""
        result, active = self.shows.pop(0) if len(self.shows) > 1 else self.shows[0]
        return f"Result={result}\nActiveState={active}\n"


def _ended_run(got_signal: str | None = None, scope: str | None = "jobd-x-7.scope"):
    run = jw._WorkloadRun(
        _Client(),  # type: ignore[arg-type]
        {"id": 7},
        subprocess.Popen(["true"], stdout=subprocess.PIPE),
        scope,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )
    run.proc.communicate()
    run.got_signal = got_signal
    return run


RESET = ("reset-failed", "jobd-x-7.scope")


def test_the_verdict_waits_for_systemd_to_finish_with_the_scope(monkeypatch):
    ctl = _Systemctl(("success", "active"), ("oom-kill", "deactivating"), ("oom-kill", "failed"))
    monkeypatch.setattr(jw, "_systemctl_user", ctl)
    run = _ended_run()
    run.note_oom_kill()
    assert run.termination_reason == "oom_killed"
    assert [c[0] for c in ctl.calls] == ["show", "show", "show", "reset-failed"]
    assert ctl.calls[-1] == RESET


def test_a_scope_that_never_settles_is_read_as_it_stands(monkeypatch, caplog):
    monkeypatch.setattr(jw, "SCOPE_SETTLE_S", 0.3)
    ctl = _Systemctl(("success", "active"))
    monkeypatch.setattr(jw, "_systemctl_user", ctl)
    run = _ended_run()
    with caplog.at_level(logging.WARNING, logger="jobd.worker"):
        run.note_oom_kill()
    assert run.termination_reason is None and RESET not in ctl.calls
    assert "job 7: jobd-x-7.scope is still active 0.3s after the job exited" in caplog.text


def test_a_kill_jobd_ordered_keeps_its_own_reason_but_the_scope_is_cleared(monkeypatch):
    for signal, reason in (("cancel", "idle_timeout"), ("preempt", None)):
        ctl = _Systemctl(("oom-kill", "failed"))
        monkeypatch.setattr(jw, "_systemctl_user", ctl)
        run = _ended_run(got_signal=signal)
        run.termination_reason = reason
        run.note_oom_kill()
        assert run.termination_reason == reason
        assert ctl.calls[-1] == RESET


def test_a_systemctl_that_fails_costs_only_the_reason(monkeypatch, caplog):
    def down(*_args):
        raise subprocess.CalledProcessError(1, "systemctl")

    monkeypatch.setattr(jw, "_systemctl_user", down)
    run = _ended_run()
    with caplog.at_level(logging.ERROR, logger="jobd.worker"):
        run.note_oom_kill()
    assert run.termination_reason is None
    assert "job 7: cannot tell whether it was killed for memory" in caplog.text
    # Read, but not cleared: the reason stands and the log says what that costs.
    caplog.clear()
    ctl = _Systemctl(("oom-kill", "failed"))
    monkeypatch.setattr(jw, "_systemctl_user", lambda *a: ctl(*a) if a[0] == "show" else down(*a))
    run = _ended_run()
    run.note_oom_kill()
    assert run.termination_reason == "oom_killed"
    assert "job 7: cannot clear jobd-x-7.scope, so a retry here will not start" in caplog.text
    # A job with no scope never asks.
    caplog.clear()
    _ended_run(scope=None).note_oom_kill()
    assert caplog.text == ""


@pytest.fixture
def ram_use(monkeypatch):
    """`_sample_ram_use` over a scripted cgroup reading, in bytes."""
    reading: dict[str, object] = {"held": 0}

    def held(_path):
        if isinstance(reading["held"], Exception):
            raise reading["held"]
        return reading["held"]

    monkeypatch.setattr(jw._cgroup_walk, "resolve_user_scope_path", lambda unit: unit)
    monkeypatch.setattr(jw._cgroup_walk, "scope_ram_bytes", held)
    yield reading
    with jw._ram_use_lock:
        jw._ram_use.clear()


def _sample(ram_use, job_id: int, held, at_s: float) -> None:
    ram_use["held"] = held
    jw._ram_use[job_id].began = time.monotonic() - at_s
    jw._sample_ram_use(job_id)


def test_a_job_seen_only_in_its_first_second_has_no_peak(ram_use):
    jw._ram_use_begin(1)
    _sample(ram_use, 1, 5 * MIB, 0.1)
    assert jw._ram_use_end(1) == {}
    jw._ram_use_begin(1)
    _sample(ram_use, 1, 3 * GIB, 0.1)
    _sample(ram_use, 1, 2 * GIB, 2.0)
    _sample(ram_use, 1, None, 4.0)  # the scope is gone: not a reading of zero
    assert jw._ram_use_end(1) == {"peak_ram_gb": 3.0}
    assert jw._ram_use_end(1) == {}


def test_a_failed_reading_voids_the_peak_and_is_logged_once(ram_use, caplog):
    jw._ram_use_begin(1)
    _sample(ram_use, 1, 3 * GIB, 2.0)
    _sample(ram_use, 1, PermissionError("no"), 4.0)
    _sample(ram_use, 1, 3 * GIB, 6.0)
    assert jw._ram_use_end(1) == {}
    assert [r.getMessage() for r in caplog.records] == [
        "job 1: no RAM peak recorded, its cgroup could not be read: PermissionError('no')"
    ]


def test_a_job_over_its_request_does_not_release_another_jobs(ram_use, monkeypatch):
    monkeypatch.setattr(jw, "_in_flight", {1: {"ram_gb": 4.0}, 2: {"ram_gb": 6.0}, 3: {}})
    for job_id, held in ((1, 9), (2, 1), (3, 8)):
        jw._ram_use_begin(job_id)
        _sample(ram_use, job_id, held * GIB, 2.0)
    assert jw._unheld_ram_gb() == 5.0


def test_file_cache_is_not_ram_a_job_holds(tmp_path):
    scope = tmp_path / "jobd-x-1.scope"
    assert cgroup_walk.scope_ram_bytes(scope) is None  # gone
    scope.mkdir()
    (scope / "memory.stat").write_text("anon 1000\nfile 90000\nkernel 5\nshmem 200\n")
    assert cgroup_walk.scope_ram_bytes(scope) == 1200  # no swap accounting
    (scope / "memory.swap.current").write_text("30\n")
    assert cgroup_walk.scope_ram_bytes(scope) == 1230
    (scope / "memory.swap.current").unlink()
    (scope / "memory.swap.current").mkdir()
    with pytest.raises(IsADirectoryError):
        cgroup_walk.scope_ram_bytes(scope)


# ---- broker ---------------------------------------------------------------

_BOX = {
    "host": "box",
    "free_vram_gb": 0,
    "unregistered_vram_gb": 0,
    "free_ram_gb": 16,
    "idle_cpus": 8,
}


def _submit(client, project="proj", **body) -> dict:
    r = client.post("/submit", json={"cmd": ["x"], "cwd": "/tmp", "project": project, **body})
    assert r.status_code == 200, r.text
    return r.json()


def _finish(client, project="proj", exit_code=0, **payload) -> int:
    """Submit, claim and complete one job the way a worker does; return its id."""
    max_retries = payload.pop("max_retries", 0)
    jid = _submit(client, project, max_retries=max_retries)["id"]
    _claim_and_complete(client, jid, exit_code, payload)
    return jid


def _claim_and_complete(client, jid: int, exit_code: int, payload: dict) -> dict:
    got = client.post("/next-job", json=_BOX).json()
    assert got and got["id"] == jid, got
    r = client.post(
        f"/jobs/{jid}/complete",
        json={"exit_code": exit_code, **payload},
        headers={"X-Jobd-Worker": "box", "X-Jobd-Dispatch": str(got["dispatch_seq"])},
    )
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture
def client(app):
    c = TestClient(app)
    assert c.post("/heartbeat", json=_BOX).status_code == 200
    return c


def test_a_ram_request_decides_which_worker_may_take_the_job(client):
    assert _submit(client)["ram_gb"] == 0
    asked = _submit(client, ram_gb=12)
    assert asked["ram_gb"] == 12 and "RAM request" not in (asked["warning"] or "")
    # 16 GB free less the 1 GB margin is 15.
    over = _submit(client, ram_gb=15.5)
    assert (
        "RAM request 15.5 GB exceeds the usable free RAM (free minus 1 GB margin) of "
        in (over["warning"])
    )
    assert "box 15.0 GB; it will queue until one frees up" in over["warning"]
    plan = _submit(client, ram_gb=15.5, dry_run=True)
    assert plan["validation"]["effective_ram_gb"] == 15.5
    assert any(w.startswith("RAM request") for w in plan["validation"]["warnings"])

    tight = {**_BOX, "free_ram_gb": 8}
    assert client.post("/next-job", json=tight).json()["ram_gb"] == 0
    assert client.post("/next-job", json=tight).json() is None
    assert client.post("/next-job", json=_BOX).json()["id"] == asked["id"]


def test_an_explicit_ram_request_wins_over_the_profiles(client):
    of_profile = _submit(client, profile="small")["ram_gb"]
    assert of_profile > 0
    assert _submit(client, profile="small", ram_gb=of_profile + 1)["ram_gb"] == of_profile + 1


def test_the_peak_is_stored_and_a_malformed_one_costs_only_itself(client, caplog):
    def stored(**payload):
        j = client.get(f"/jobs/{_finish(client, **payload)}").json()
        return j["state"], j["peak_ram_gb"]

    assert stored(peak_ram_gb=9.31) == ("completed", 9.31)
    assert stored(peak_ram_gb=0.0) == ("completed", 0.0)
    assert stored() == ("completed", None)
    assert "RAM peak" not in caplog.text
    for bad in (-1.0, "inf", "nan"):
        assert stored(peak_ram_gb=bad) == ("completed", None)
    assert caplog.text.count("dropping malformed RAM peak") == 3
    assert ram_peak_fields(1, 2.5) == {"peak_ram_gb": 2.5}


def test_a_job_killed_for_memory_is_retried_and_a_timeout_is_not(client, tmp_path):
    oom = {"final_state": "failed", "termination_reason": "oom_killed"}
    jid = _finish(client, exit_code=-9, max_retries=1, **oom)
    j = client.get(f"/jobs/{jid}").json()
    assert (j["state"], j["attempt"], j["termination_reason"]) == ("queued", 1, None)
    # The row starts afresh; the event keeps why the attempt ended.
    rows = client.get("/events", params={"event": "job_retry_scheduled"}).json()
    assert "oom_killed" in json.dumps(rows)
    # Retries spent: it fails, with the reason.
    j = _claim_and_complete(client, jid, -9, oom)
    assert (j["state"], j["exit_code"], j["termination_reason"]) == ("failed", -9, "oom_killed")

    idle = {"final_state": "failed", "termination_reason": "idle_timeout"}
    jid = _finish(client, exit_code=-15, max_retries=1, **idle)
    j = client.get(f"/jobs/{jid}").json()
    assert (j["state"], j["attempt"]) == ("failed", 0)


def test_the_history_line_shows_only_when_there_is_something_to_ask_for(client, app):
    _finish(client, "small", peak_ram_gb=0.4)
    _finish(client, "small", peak_ram_gb=1.0)
    assert _submit(client, "small")["ram_history"] is None  # any worker has 1 GB free
    head = "project small: last 2 jobs peaked at 1.0 GB of RAM (p90 0.9)"
    assert _submit(client, "small", ram_gb=8)["ram_history"] == f"{head}; you asked 8 GB"
    client.post("/jobs/3/cancel")
    client.post("/jobs/4/cancel")

    _finish(client, "big", peak_ram_gb=99.0)  # pushed out of the window below
    for i in range(HISTORY_WINDOW):
        _finish(client, "big", peak_ram_gb=1 + i / 2)
    _finish(client, "big")  # not measured
    line = "project big: last 20 jobs peaked at 10.5 GB of RAM (p90 9.6); you asked no RAM"
    single = _submit(client, "big")
    assert single["ram_history"] == line
    assert _submit(client, "big", count=2)["ram_history"] == line
    assert _submit(client, "big", dry_run=True)["ram_history"] == line
    assert client.get(f"/jobs/{single['id']}").json()["ram_history"] is None
    assert _submit(client, "fresh")["ram_history"] is None


def test_the_cli_and_mcp_ask_for_ram_and_show_the_peak_and_the_reason(client, monkeypatch):
    big = _finish(client, "big", peak_ram_gb=9.6)
    oom = {"final_state": "failed", "termination_reason": "oom_killed"}
    killed = _finish(client, "big", exit_code=-9, peak_ram_gb=13.25, **oom)
    idle = _finish(client, exit_code=-15, final_state="failed", termination_reason="idle_timeout")

    class _Ctx:
        def __enter__(self):
            return client

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(cli_mod, "_client", lambda: _Ctx())

    def job(*args, rc=0):
        r = CliRunner().invoke(cli_mod.app, list(args))
        assert r.exit_code == rc, r.output
        return r

    line = "project big: last 2 jobs peaked at 13.2 GB of RAM (p90 12.9)"
    args = ["submit", "-p", "big", "--cwd", "/tmp", "--no-eta"]
    r = job(*args, "--ram-required", "7.5", "--", "true")
    assert f"{line}; you asked 7.5 GB" in r.stderr.splitlines()
    assert json.loads(r.stdout)["ram_gb"] == 7.5
    r = job(*args, "--count", "2", "--", "true")
    assert f"  {line}; you asked no RAM" in r.stderr.splitlines()
    r = job("submit", "-p", "fresh", "--cwd", "/tmp", "--no-eta", "--", "true")
    assert json.loads(r.stdout)["ram_gb"] == 0 and "RAM" not in r.stderr

    out = job("status", str(killed), rc=137).stdout.splitlines()
    assert "  peak_ram =13.25 GB" in out
    assert (
        "  reason   =oom_killed (out of memory: the job hit its limit or the machine ran out)"
        in out
    )
    assert "  reason   =idle_timeout" in job("status", str(idle), rc=143).stdout.splitlines()
    done = job("status", str(big)).stdout
    assert "peak_ram =9.6 GB" in done and "reason" not in done

    mcp = JobdClient(base_url="http://testserver")
    mcp._client = client
    ask = {"command": "true", "project": "big", "cwd": "/tmp", "extra": {"ram_gb": 7.5}}
    out = jobd_submit(mcp, ask)
    assert out["ram_history"] == f"{line}; you asked 7.5 GB"
    assert client.get(f"/jobs/{out['job_id']}").json()["ram_gb"] == 7.5
    ask["extra"] = {"ram_gb": 7.5, "count": 2}
    for wait in (False, True):
        reply = jobd_submit(mcp, {**ask, "wait": wait, "wait_timeout_s": 0})
        assert reply["ram_history"] == f"{line}; you asked 7.5 GB"
    out = jobd_submit(mcp, {"command": "true", "project": "fresh", "cwd": "/tmp"})
    assert out["job_id"] and "ram_history" not in out


def test_migrate_adds_the_peak_column_to_an_old_database(tmp_db_url):
    engine = create_engine(tmp_db_url)
    Job.metadata.create_all(engine)
    with engine.begin() as conn:  # back to the schema before this change
        conn.execute(text("ALTER TABLE jobs DROP COLUMN peak_ram_gb"))
    assert "peak_ram_gb" not in {c["name"] for c in inspect(engine).get_columns("jobs")}
    migrate(engine)
    (col,) = [c for c in inspect(engine).get_columns("jobs") if c["name"] == "peak_ram_gb"]
    assert col["nullable"]
    with engine.connect() as conn:
        assert ram_history_line(conn, "proj", 5) is None
