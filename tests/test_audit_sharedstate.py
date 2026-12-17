"""Audit: hidden shared state between calls, between app instances and between tests.

Each test drives one piece of module-level or process-wide state (a cache, a
registry, a dedup map, the process environment) through two calls or two
owners and asserts, with exact values, that the second sees what it should and
not what the first left behind. Each also carries a positive control: the
legitimate path still produces its exact expected value.

Tests marked `xfail(strict=True)` reproduce a real defect in the code as it
stands; they are expected to fail until the defect is fixed, and will turn the
suite red (XPASS) the moment it is, so the mark is removed with the fix.
"""

from __future__ import annotations

import copy
import json
import os
import platform
import subprocess
import sys
import textwrap
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

import jobd.worker.capabilities as caps_mod
import jobd.worker.job_worker as job_worker
from jobd import client as client_mod
from jobd.app import build_app
from jobd.config import load_projects
from jobd.db import Worker
from jobd.mcp import schemas
from jobd.mcp import server as mcp_server
from jobd.procident import ADOPT_WORKER_TAG

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _heartbeat(host: str) -> dict:
    return {
        "host": host,
        "host_aliases": [host, "any"],
        "free_vram_gb": 0,
        "unregistered_vram_gb": 0,
        "free_ram_gb": 32,
        "idle_cpus": 8,
        "arch": "x86_64",
        "os": "linux",
        "gpu": False,
        "tags": [],
        "mount_roots": ["/tmp"],  # nosec B108 - a routing prefix string; no file is made
    }


def _next_job(host: str) -> dict:
    return {
        "host": host,
        "free_vram_gb": 0,
        "unregistered_vram_gb": 0,
        "free_ram_gb": 32,
        "idle_cpus": 8,
        "arch": "x86_64",
        "os": "linux",
        "gpu": False,
        "tags": [],
        "mount_roots": ["/tmp"],  # nosec B108 - a routing prefix string; no file is made
    }


def _submit(c: TestClient, **extra) -> int:
    body = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a", **extra}  # nosec B108 - a cwd string the broker only stores
    r = c.post("/submit", json=body)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _gauge(metrics_text: str, name: str, label: str) -> float:
    """Value of `name{label}` in Prometheus text, e.g. ('jobd_jobs', 'state="queued"')."""
    prefix = f"{name}{{{label}}} "
    hits = [ln for ln in metrics_text.splitlines() if ln.startswith(prefix)]
    assert len(hits) == 1, (prefix, metrics_text)
    return float(hits[0][len(prefix) :])


def _make_app(root: Path, projects_yaml: Path, profiles_yaml: Path, classifier_yaml: Path):
    root.mkdir(parents=True, exist_ok=True)
    return build_app(
        db_url=f"sqlite:///{root}/jobd.db",
        projects_path=projects_yaml,
        profiles_path=profiles_yaml,
        classifier_path=classifier_yaml,
        logs_path=root / "logs",
        project_overrides_path=root / "project-priorities.yaml",
    )


# ---------------------------------------------------------------------------
# Broker: per-app state must stay per-app
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "dispatch_skip dedup entries are evicted only by the same host's next idle "
        "/next-job poll, so a deleted worker's entries (for jobs long cancelled) "
        "stay in the broker's memory forever"
    ),
)
def test_dispatch_skip_entries_of_a_deleted_worker_are_evicted(app):
    """routes/workers.py:409 says the eviction exists "so a job that ran or was
    cancelled doesn't leak memory". It runs only inside a poll from the SAME host
    that returned no job, so a host that never polls idle again — deleted,
    renamed, an ephemeral container hostname — leaks its keys for good, and
    DELETE /workers/{host} does not touch the map."""
    c = TestClient(app)
    skip_state = app.state.shared["dispatch_skip_state"]
    for host in ("w-a", "w-b"):
        assert c.post("/heartbeat", json=_heartbeat(host)).status_code == 200
    jid = _submit(c, requires={"needs": ["no-such-tag"]})
    for host in ("w-a", "w-b"):
        r = c.post("/next-job", json=_next_job(host))
        assert r.status_code == 200 and r.json() is None
    assert skip_state == {(jid, "w-a"): "tags", (jid, "w-b"): "tags"}

    assert c.post(f"/jobs/{jid}/cancel").json()["state"] == "cancelled"

    # Positive control: a host that polls idle again drops its stale key.
    r = c.post("/next-job", json=_next_job("w-b"))
    assert r.status_code == 200 and r.json() is None
    assert skip_state == {(jid, "w-a"): "tags"}

    # w-a goes away for good: offline, then deleted through the API.
    with app.state.SessionLocal() as s:
        s.execute(update(Worker).where(Worker.host == "w-a").values(state="offline"))
        s.commit()
    r = c.delete("/workers/w-a")
    assert r.status_code == 200 and r.json() == {"ok": True, "deleted": "w-a"}
    assert [w["host"] for w in c.get("/workers").json()] == ["w-b"]

    # The job is cancelled and the host no longer exists; nothing can ever
    # read or evict this key again.
    assert skip_state == {}


def test_two_apps_in_one_process_do_not_share_skip_dedup(
    tmp_path, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
):
    """The dedup map lives on app.state, not in a module: app B's first skip of
    its own job is emitted even though app A already skipped a job with the
    same id on a host of the same name."""
    apps = [
        _make_app(
            tmp_path / name, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
        )
        for name in ("a", "b")
    ]
    ids = []
    for app in apps:
        c = TestClient(app)
        assert c.post("/heartbeat", json=_heartbeat("w")).status_code == 200
        jid = _submit(c, requires={"needs": ["no-such-tag"]})
        ids.append(jid)
        assert c.post("/next-job", json=_next_job("w")).json() is None
    assert ids == [1, 1]
    # Each app emitted its own first skip (a shared map would have muted B's).
    for app in apps:
        rows = [
            json.loads(ln)
            for ln in (app.state.shared["logs_dir"] / "events.jsonl").read_text().splitlines()
        ]
        skips = [(r["job_id"], r["payload"]["worker"], r["payload"]["reason"])
                 for r in rows if r["event"] == "dispatch_skip"]  # fmt: skip
        assert skips == [(1, "w", "tags")]
    assert apps[0].state.shared["dispatch_skip_state"] == {(1, "w"): "tags"}
    assert apps[1].state.shared["dispatch_skip_state"] == {(1, "w"): "tags"}
    assert (
        apps[0].state.shared["dispatch_skip_state"]
        is not (apps[1].state.shared["dispatch_skip_state"])
    )


def test_metrics_count_cache_is_per_app(
    tmp_path, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
):
    """The /metrics TTL cache sits on each app's collector. A module-level cache
    would serve app A's counts on app B's endpoint for the whole TTL."""
    app_a = _make_app(
        tmp_path / "a", sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
    )
    app_b = _make_app(
        tmp_path / "b", sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
    )
    ca, cb = TestClient(app_a), TestClient(app_b)
    _submit(ca)
    _submit(ca)
    # Scrape A first so its counts are cached, then B inside the same TTL.
    text_a = ca.get("/metrics").text
    text_b = cb.get("/metrics").text
    assert _gauge(text_a, "jobd_jobs", 'state="queued"') == 2.0
    assert _gauge(text_b, "jobd_jobs", 'state="queued"') == 0.0
    # Positive control: B's own job shows on B (after its TTL, so build a new
    # app over the same DB rather than wait on a wall-clock window).
    _submit(cb)
    app_b2 = _make_app(
        tmp_path / "b", sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
    )
    assert _gauge(TestClient(app_b2).get("/metrics").text, "jobd_jobs", 'state="queued"') == 1.0


def test_project_priority_set_on_one_app_does_not_reach_another(
    tmp_path, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
):
    """Both apps load the SAME projects.yaml. A runtime `set` on A mutates A's
    ProjectEntry in place; if load_projects handed out shared objects (a module
    cache), B would see it too."""
    app_a = _make_app(
        tmp_path / "a", sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
    )
    app_b = _make_app(
        tmp_path / "b", sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
    )
    ca, cb = TestClient(app_a), TestClient(app_b)
    r = ca.post("/projects/project-a", json={"priority": 70})
    assert r.status_code == 200 and r.json()["project"] == "project-a"
    assert ca.get("/projects").json()["project-a"] == {"priority": 70}
    assert cb.get("/projects").json()["project-a"] == {"priority": 55}
    # The overlay landed in A's state dir only.
    assert (tmp_path / "a" / "project-priorities.yaml").read_text() == (
        "priorities:\n  project-a: 70\n"
    )
    assert not (tmp_path / "b" / "project-priorities.yaml").exists()
    # A reload of A keeps the runtime priority and re-reads the baseline.
    assert ca.post("/reload").json() == {"reloaded": True}
    assert ca.get("/projects").json()["project-a"] == {"priority": 70}
    assert app_a.state.shared["base_priorities"]["project-a"] == 55


def test_load_projects_returns_fresh_objects_each_call(tmp_path):
    path = tmp_path / "projects.yaml"
    path.write_text(
        "projects:\n"
        "  p:\n"
        "    priority: 60\n"
        "    defaults: {max_wall_s: 100, requires: {needs: [cuda]}}\n"
        "    roots: [/srv/p]\n"
    )
    first = load_projects(path)
    first["p"].priority = 99
    first["p"].defaults.max_wall_s = 5
    assert first["p"].defaults.requires is not None
    first["p"].defaults.requires.needs.append("leak")
    first["p"].roots.append("/leak")
    first["_default"].priority = 1

    second = load_projects(path)
    assert second["p"].priority == 60
    assert second["p"].defaults.max_wall_s == 100
    assert second["p"].defaults.requires is not None
    assert second["p"].defaults.requires.needs == ["cuda"]
    assert second["p"].roots == ["/srv/p"]
    assert second["_default"].priority == 40

    # The missing-file fallback must not hand out one shared `_default` either.
    missing = tmp_path / "absent.yaml"
    a = load_projects(missing)
    a["_default"].priority = 3
    assert load_projects(missing)["_default"].priority == 40


# ---------------------------------------------------------------------------
# Worker: module-level caches and registries
# ---------------------------------------------------------------------------


@pytest.fixture
def battery_host(tmp_path, monkeypatch):
    """A host whose only probe answers are a fake /sys power-supply tree (read
    by the real `_on_battery`), an empty PATH (the real `shutil.which`), no
    NVIDIA, no WSL and no worker.yaml. Returns the battery's status file."""
    ps = tmp_path / "power_supply"
    bat = ps / "BAT0"
    bat.mkdir(parents=True)
    (bat / "type").write_text("Battery\n")
    status = bat / "status"
    status.write_text("Charging\n")
    empty_bin = tmp_path / "bin"
    empty_bin.mkdir()
    monkeypatch.setattr(caps_mod, "_POWER_SUPPLY_ROOT", ps)
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setattr(caps_mod, "_has_nvidia", lambda: False)
    monkeypatch.setattr(caps_mod, "_wsl", lambda: False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("JOBD_WORKER_CONFIG", raising=False)
    monkeypatch.delenv("JOBD_WORKER_TAGS", raising=False)
    monkeypatch.setenv("JOBD_WORKER_MOUNT_ROOTS", "/srv")
    monkeypatch.setattr(job_worker, "_nvml_ok", lambda: False)
    monkeypatch.setattr(job_worker, "_CAPS", None)
    return status


def _py_tag() -> str:
    major, minor, _ = platform.python_version_tuple()
    return f"python{major}.{minor}"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "job_worker._caps() caches the battery-derived always-on/low-power tag for the "
        "worker's lifetime, so every heartbeat after an unplug still advertises always-on"
    ),
)
def test_heartbeat_tags_follow_the_battery_state(battery_host):
    """capabilities._auto_tags derives `always-on` / `low-power` from the live
    power-supply status, and the broker rewrites a worker's tags from every
    heartbeat (routes/workers.py heartbeat: tags_json = hb.tags). But
    job_worker._caps() (job_worker.py:100) detects once and keeps the answer,
    so a laptop worker started on AC routes `needs: [always-on]` jobs to
    itself for as long as it runs on battery."""
    snap = job_worker.resource_snapshot(set())
    assert snap["tags"] == [_py_tag(), "always-on", ADOPT_WORKER_TAG]

    battery_host.write_text("Discharging\n")
    # Positive control: detection itself sees the unplug.
    assert caps_mod.detect().tags == [_py_tag(), "low-power"]

    snap = job_worker.resource_snapshot(set())
    assert snap["tags"] == [_py_tag(), "low-power", ADOPT_WORKER_TAG]


def test_configured_aliases_reads_env_per_call_and_returns_fresh_lists(monkeypatch):
    monkeypatch.setattr(job_worker, "_nvml_ok", lambda: False)
    monkeypatch.setenv("JOBD_WORKER_ALIASES", " gpu-box , any, x ")
    first = job_worker._configured_aliases()
    assert first == ["any", "gpu-box", "x"]
    first.append("leak")

    monkeypatch.setenv("JOBD_WORKER_ALIASES", "y")
    assert job_worker._configured_aliases() == ["any", "y"]
    monkeypatch.delenv("JOBD_WORKER_ALIASES")
    assert job_worker._configured_aliases() == ["any"]
    # Positive control for the GPU branch, also fresh per call.
    monkeypatch.setattr(job_worker, "_nvml_ok", lambda: True)
    assert job_worker._configured_aliases() == ["any", "any-gpu"]


def test_mount_roots_override_is_read_per_call_and_candidates_stay_intact(monkeypatch, tmp_path):
    before = list(job_worker._ROOT_CANDIDATES)
    monkeypatch.setenv("JOBD_WORKER_MOUNT_ROOTS", "/a, /b,")
    roots = job_worker._detect_mount_roots()
    assert roots == ["/a", "/b"]
    roots.append("/leak")
    monkeypatch.setenv("JOBD_WORKER_MOUNT_ROOTS", "/c")
    assert job_worker._detect_mount_roots() == ["/c"]
    # Positive control: the auto-detect path returns the candidates that exist
    # (HOME is absent here, so it adds nothing) and does not grow the module list.
    monkeypatch.delenv("JOBD_WORKER_MOUNT_ROOTS")
    monkeypatch.setenv("HOME", str(tmp_path / "no-such-home"))
    detected = job_worker._detect_mount_roots()
    assert detected == [r for r in before if os.path.isdir(r)]
    detected.append("/leak2")
    assert before == job_worker._ROOT_CANDIDATES
    assert job_worker._detect_mount_roots() == [r for r in before if os.path.isdir(r)]


class _NoPostClient:
    def post(self, *a, **k):  # pragma: no cover - the spawn below must not fail
        raise AssertionError(f"unexpected POST {a!r}")


def test_workload_env_is_fresh_per_job_and_never_carries_the_worker_token(monkeypatch, tmp_path):
    """Job 1's submitted env must not reach job 2, the worker's own environment
    must not be mutated, and the worker's broker token must not reach either
    workload — checked on the dict and in a real spawned child."""
    monkeypatch.setenv("JOBD_API_TOKEN", "worker-secret")
    monkeypatch.delenv("FOO", raising=False)
    env1 = job_worker._initial_workload_env({"id": 1, "env": {"FOO": "one"}})
    env2 = job_worker._initial_workload_env({"id": 2, "env": {}})
    assert env1["FOO"] == "one"
    assert "FOO" not in env2
    assert "JOBD_API_TOKEN" not in env1 and "JOBD_API_TOKEN" not in env2
    assert env1 is not env2
    # The worker keeps its own token and gains nothing from the jobs.
    assert os.environ["JOBD_API_TOKEN"] == "worker-secret"
    assert "FOO" not in os.environ
    # Positive control: a job that asks for a token explicitly gets its own.
    env3 = job_worker._initial_workload_env({"id": 3, "env": {"JOBD_API_TOKEN": "job-own"}})
    assert env3["JOBD_API_TOKEN"] == "job-own"

    probe = "import os; print(os.environ.get('FOO'), os.environ.get('JOBD_API_TOKEN'))"
    outs = []
    for jid, env in ((1, env1), (2, env2), (3, env3)):
        proc = job_worker._spawn_workload(
            _NoPostClient(), jid, [sys.executable, "-c", probe], str(tmp_path), env
        )
        assert proc is not None
        out = proc.stdout.read()
        assert proc.wait(timeout=30) == 0
        outs.append(out)
    assert outs == [b"one None\n", b"None None\n", b"None job-own\n"]


# ---------------------------------------------------------------------------
# Client / MCP: state that crosses calls
# ---------------------------------------------------------------------------


def test_jobd_client_reads_url_and_token_per_instance(monkeypatch):
    """Each JobdClient snapshots JOBD_URL / JOBD_API_TOKEN at construction. A
    later change reaches later clients only, and an unset token sends no
    Authorization header at all (no carry-over from a previous instance)."""
    seen: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("authorization")))
        return httpx.Response(200, json=[])

    def _client() -> client_mod.JobdClient:
        c = client_mod.JobdClient()
        c._client._transport = httpx.MockTransport(handler)
        return c

    monkeypatch.setenv("JOBD_URL", "http://one.invalid:1/")
    monkeypatch.setenv("JOBD_API_TOKEN", " t1 \n")
    c1 = _client()
    monkeypatch.setenv("JOBD_URL", "http://two.invalid:2")
    monkeypatch.setenv("JOBD_API_TOKEN", "t2")
    c2 = _client()
    monkeypatch.delenv("JOBD_URL")
    monkeypatch.delenv("JOBD_API_TOKEN")
    c3 = _client()
    for c in (c1, c2, c3):
        assert c.workers() == []
    assert seen == [
        ("http://one.invalid:1/workers", "Bearer t1"),
        ("http://two.invalid:2/workers", "Bearer t2"),
        ("http://127.0.0.1:8765/workers", None),
    ]
    assert (c1.token, c2.token, c3.token) == ("t1", "t2", "")


class _RecordingBroker:
    """Stands in for JobdClient: records each submit body, answers like a broker."""

    def __init__(self) -> None:
        self.bodies: list[dict] = []

    def submit(self, body: dict) -> dict:
        self.bodies.append(copy.deepcopy(body))
        return {
            "id": len(self.bodies),
            "state": "queued",
            "project": body["project"],
            "host_pin": body["host_pin"],
            "submitted_at": "2026-12-15T00:00:00+00:00",
        }


def test_mcp_submit_carries_nothing_from_one_call_to_the_next():
    """Two jobd_submit calls through the real dispatch (schema validation
    included): the second body holds only its own fields, neither call's
    arguments are mutated, and the module-level schema the validator and
    tools/list share is unchanged."""
    broker = _RecordingBroker()
    dispatch = mcp_server.build_server(client=broker)._jobd_dispatch  # type: ignore[arg-type]
    schema_before = copy.deepcopy(schemas.SUBMIT_INPUT)
    args1 = {
        "command": "echo one",
        "project": "p1",
        "cwd": "/srv/one",
        "needs": ["cuda"],
        "gpu": True,
        "extra": {"env": {"A": "1"}, "depends_on": [7], "priority": 5},
    }
    args2 = {"command": "echo two", "project": "p2", "cwd": "/srv/two"}
    snap1, snap2 = copy.deepcopy(args1), copy.deepcopy(args2)

    r1 = dispatch("jobd_submit", args1)
    r2 = dispatch("jobd_submit", args2)

    assert broker.bodies == [
        {
            "cmd": ["bash", "-c", "echo one"],
            "cwd": "/srv/one",
            "project": "p1",
            "host_pin": "any",
            "requires": {"gpu": True, "needs": ["cuda"]},
            "env": {"A": "1"},
            "depends_on": [7],
            "submitted_via": "mcp",
            "priority_delta": 5,
        },
        {
            "cmd": ["bash", "-c", "echo two"],
            "cwd": "/srv/two",
            "project": "p2",
            "host_pin": "any",
            "submitted_via": "mcp",
        },
    ]
    assert (r1["job_id"], r1["project"]) == (1, "p1")
    assert (r2["job_id"], r2["project"]) == (2, "p2")
    assert args1 == snap1 and args2 == snap2
    assert schema_before == schemas.SUBMIT_INPUT


def test_mcp_call_log_dir_is_read_per_call(monkeypatch, tmp_path):
    d1, d2 = tmp_path / "one", tmp_path / "two"
    monkeypatch.setattr(mcp_server.time, "time", lambda: 1000.0)
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(d1))
    mcp_server._log_call("jobd_status", {"job_id": 4}, None, 1.26)
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(d2))
    mcp_server._log_call("jobd_cancel", {"job_id": 9}, "not_found", 2.0)
    assert (d1 / "calls.jsonl").read_text() == (
        '{"ts": 1000.0, "tool": "jobd_status", "job_id": 4, "ms": 1.3}\n'
    )
    assert (d2 / "calls.jsonl").read_text() == (
        '{"ts": 1000.0, "tool": "jobd_cancel", "job_id": 9, "ms": 2.0, "error_kind": "not_found"}\n'
    )


def test_reinstalled_preemption_handler_uses_only_the_latest_hook_and_grace(tmp_path):
    """A workload that installs the handler twice (a library and the script
    both opting in) must checkpoint with the LAST hook and the grace in force
    at the last install: `_preempt_state` and the SIGTERM handler are process
    globals. Driven in a real child that really receives SIGTERM."""
    script = tmp_path / "w.py"
    script.write_text(
        textwrap.dedent(
            """
            import os, signal, sys, time
            from jobd.client import install_preemption_handler, time_remaining

            def first(_rem):
                os.write(1, b"first\\n")

            def second(rem):
                os.write(1, f"second {int(rem)}\\n".encode())

            os.environ["JOBD_CHECKPOINT_GRACE_S"] = "30"
            install_preemption_handler(first)
            assert time_remaining() == 30.0, time_remaining()
            os.environ["JOBD_CHECKPOINT_GRACE_S"] = "90"
            install_preemption_handler(second)
            assert time_remaining() == 90.0, time_remaining()
            os.write(1, b"ready\\n")
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(30)
            sys.exit(3)
            """
        )
    )
    env = {k: v for k, v in os.environ.items() if k != "JOBD_CHECKPOINT_GRACE_S"}
    r = subprocess.run(
        [sys.executable, str(script)], capture_output=True, timeout=60, env=env, check=False
    )
    assert r.stderr == b""
    assert r.returncode == 0
    lines = r.stdout.decode().splitlines()
    assert lines[0] == "ready"
    # 90 s of grace minus the microseconds between SIGTERM and the hook.
    assert lines[1] in ("second 89", "second 90")
    assert lines[2:] == [client_mod.CHECKPOINT_COMPLETE_TOKEN]
