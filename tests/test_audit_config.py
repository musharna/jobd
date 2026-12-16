"""Audit, category `config`: configuration files and environment variables.

Every key of projects.yaml / projects.local.yaml / the runtime priority overlay /
profiles.yaml / classifier.yaml, and the JOBD_* variables the broker and worker
read: missing, blank, invalid and conflicting values, defaults, precedence and
the error a caller sees.

Unit tests only. No broker is served (uvicorn.run is replaced), no worker loop
runs, no systemd scope or GPU process is started. The one real-boundary check
binds an asyncio listener on an ephemeral port, in this process, to learn which
interfaces a host string really reaches.

Tests marked `xfail(strict=True)` reproduce a bug present on the code under
audit; each one's reason names it. They are written so that ANY reasonable fix
(refuse the value at start-up naming it, or handle it) turns them into a pass,
which strict mode then reports, so the marker must be removed with the fix.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

from jobd import config as C
from jobd import main as jobd_main
from jobd.app import _state_dir_for, build_app
from jobd.broker import sweeper
from jobd.broker.state import _unsettled_orphans
from jobd.db import Job
from jobd.envnum import env_number
from jobd.models import JobRequires, JobSubmit, ProfileSpec

REPO = Path(__file__).resolve().parents[1]

# Every numeric knob check_env reads, so no developer-shell export leaks in.
SWEEP_KNOBS = (
    "JOBD_JOB_RETENTION_DAYS",
    "JOBD_LOG_RETENTION_DAYS",
    "JOBD_ENV_SCRUB_HOURS",
    "JOBD_VERSION_DRIFT_WARN_HOURS",
    "JOBD_STALE_WORKER_THRESHOLD_S",
    "JOBD_ORPHAN_SETTLE_S",
)


@pytest.fixture
def no_sweep_env(monkeypatch):
    for name in SWEEP_KNOBS:
        monkeypatch.delenv(name, raising=False)


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def _app(tmp_path: Path, *, projects: str = "", profiles: str = "", classifier: str = ""):
    """A broker app on a file-backed SQLite DB under tmp_path. Not served."""
    cfg = tmp_path / "config"
    cfg.mkdir(exist_ok=True)
    _write(cfg / "projects.yaml", projects)
    _write(cfg / "profiles.yaml", profiles)
    _write(cfg / "classifier.yaml", classifier)
    app = build_app(
        db_url=f"sqlite:///{tmp_path / 'jobd.db'}",
        projects_path=cfg / "projects.yaml",
        profiles_path=cfg / "profiles.yaml",
        classifier_path=cfg / "classifier.yaml",
        logs_path=tmp_path / "logs",
        project_overrides_path=tmp_path / "project-priorities.yaml",
    )
    return app, cfg


def _submit(**kw) -> JobSubmit:
    base = {"cmd": ["./run.sh"], "cwd": "/srv/work", "project": "project-c"}
    base.update(kw)
    return JobSubmit(**base)


# ---------------------------------------------------------------------------
# 1. env_number: the one parser for numeric JOBD_* knobs
# ---------------------------------------------------------------------------


def test_env_number_unset_and_blank_are_default_and_a_set_value_wins(monkeypatch):
    name = "JOBD_AUDIT_KNOB"
    monkeypatch.delenv(name, raising=False)
    assert env_number(name, 7, int) == 7
    for blank in ("", " ", "\t\n"):
        monkeypatch.setenv(name, blank)
        assert env_number(name, 7, int) == 7
    # Positive control: a set value is read, whitespace around it ignored.
    monkeypatch.setenv(name, " 12 ")
    assert env_number(name, 7, int) == 12
    monkeypatch.setenv(name, "2.5")
    assert env_number(name, 1.0, float) == 2.5
    # Negative: a fraction is not a whole number, and the message names it.
    with pytest.raises(ValueError) as info:
        env_number(name, 7, int)
    assert str(info.value) == (
        "JOBD_AUDIT_KNOB='2.5' is not a whole number: write the bare number (a unit, "
        "where there is one, is in the name), or unset it for the default, 7"
    )


# ---------------------------------------------------------------------------
# 2. Sweep knobs that check_env lets through but the sweep cannot use
# ---------------------------------------------------------------------------

# Each value below parses (so check_env, whose job is "the broker refuses to
# start rather than fail every sweep", passes it) and then raises out of every
# sweep pass. The stale threshold one raises before the pass's single commit,
# so scheduling timeouts, offline marks and reclaims never land either.
_UNUSABLE_SWEEP_VALUES = [
    pytest.param(
        "JOBD_ENV_SCRUB_HOURS",
        "nan",
        marks=pytest.mark.xfail(
            strict=True,
            reason="env_number accepts 'nan'; check_env passes it and scrub_terminal_env "
            "raises ValueError (timedelta(hours=nan)) on every sweep pass",
        ),
        id="scrub-nan",
    ),
    pytest.param(
        "JOBD_ENV_SCRUB_HOURS",
        "inf",
        marks=pytest.mark.xfail(
            strict=True,
            reason="env_number accepts 'inf'; check_env passes it and scrub_terminal_env "
            "raises OverflowError on every sweep pass",
        ),
        id="scrub-inf",
    ),
    pytest.param(
        "JOBD_STALE_WORKER_THRESHOLD_S",
        "100000000000",
        marks=pytest.mark.xfail(
            strict=True,
            reason="check_env has no range check; a huge stale threshold makes sweep_once "
            "raise OverflowError before its commit on every pass",
        ),
        id="stale-huge",
    ),
    pytest.param(
        "JOBD_JOB_RETENTION_DAYS",
        "9999999999",
        marks=pytest.mark.xfail(
            strict=True,
            reason="check_env has no range check; a huge job retention makes prune_old_jobs "
            "raise OverflowError on every sweep pass",
        ),
        id="job-retention-huge",
    ),
    pytest.param(
        "JOBD_LOG_RETENTION_DAYS",
        "9999999999",
        marks=pytest.mark.xfail(
            strict=True,
            reason="check_env has no range check; a huge log retention makes prune_old_logs "
            "raise OverflowError on every sweep pass",
        ),
        id="log-retention-huge",
    ),
]


@pytest.mark.parametrize(("name", "value"), _UNUSABLE_SWEEP_VALUES)
def test_check_env_refuses_a_value_the_sweep_pass_cannot_run_with(
    tmp_path, monkeypatch, no_sweep_env, name, value
):
    sweeper.reset_observation_state()
    app, _ = _app(tmp_path)
    # Positive control: with the knob unset the same pass runs to the end.
    assert app.state.sweep_once() is None

    monkeypatch.setenv(name, value)
    try:
        sweeper.check_env()
    except ValueError as e:
        # Fixed by refusing at start-up: the refusal must name the variable.
        assert str(e).startswith(f"{name}={value!r}"), e
        return
    # Fixed by handling the value instead: the pass must still complete.
    assert app.state.sweep_once() is None


def _terminal_job_with_env(client: TestClient, hours_ago: float) -> int:
    r = client.post(
        "/submit",
        json={"project": "p", "cmd": ["true"], "cwd": "/tmp", "env": {"TOKEN": "s3cret"}},  # nosec B108 - a cwd string, nothing is written there
    )
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    finished = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=hours_ago)
    with client.app.state.engine.begin() as conn:
        conn.execute(
            update(Job).where(Job.id == jid).values(state="completed", finished_at=finished)
        )
    return jid


def test_check_env_still_passes_the_documented_disable_values(tmp_path, no_sweep_env, monkeypatch):
    """The negative/zero 'disable' spellings in docs/configuration.md must keep
    working, so a fix for the cases above cannot simply refuse <= 0."""
    sweeper.reset_observation_state()
    app, _ = _app(tmp_path)
    client = TestClient(app)
    _terminal_job_with_env(client, hours_ago=2)
    for name, value in (
        ("JOBD_ENV_SCRUB_HOURS", "-1"),
        ("JOBD_VERSION_DRIFT_WARN_HOURS", "-1"),
        ("JOBD_JOB_RETENTION_DAYS", "0"),
        ("JOBD_LOG_RETENTION_DAYS", "0"),
    ):
        monkeypatch.setenv(name, value)
    sweeper.check_env()
    assert app.state.sweep_once() is None
    # Disabled: the two-hour-old terminal row keeps its env and its row.
    assert app.state.scrub_terminal_env() == 0
    assert app.state.prune_old_jobs() == 0
    # Positive control: enabled, the same row is scrubbed exactly once.
    monkeypatch.setenv("JOBD_ENV_SCRUB_HOURS", "1")
    assert app.state.scrub_terminal_env() == 1
    # Negative control: a unit is still refused, naming the variable.
    monkeypatch.setenv("JOBD_ENV_SCRUB_HOURS", "1h")
    with pytest.raises(ValueError, match=r"^JOBD_ENV_SCRUB_HOURS='1h' is not a number: "):
        sweeper.check_env()


_LONG_AGO = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=10)
# (id, state, termination_reason, finished_at, worker). worker=None means no
# heartbeat lookup, so only the JOBD_ORPHAN_SETTLE_S clock can settle it.
_ORPHAN_ROW = (101, "orphaned", "worker_died", _LONG_AGO, None)


def test_orphan_settles_by_age_under_the_default_and_a_set_value(monkeypatch, no_sweep_env):
    assert _unsettled_orphans(None, [_ORPHAN_ROW]) == set()
    # A window a day longer than the orphan's ten-day age keeps it unsettled...
    monkeypatch.setenv("JOBD_ORPHAN_SETTLE_S", str(11 * 86400))
    assert _unsettled_orphans(None, [_ORPHAN_ROW]) == {101}
    # ...and one a day shorter settles it.
    monkeypatch.setenv("JOBD_ORPHAN_SETTLE_S", str(9 * 86400))
    assert _unsettled_orphans(None, [_ORPHAN_ROW]) == set()


@pytest.mark.xfail(
    strict=True,
    reason="JOBD_ORPHAN_SETTLE_S=nan passes check_env; `age >= nan` is never true, so a "
    "worker-gone orphan never settles and its any-exit child waits forever",
)
def test_orphan_settle_nan_is_refused_or_still_settles(monkeypatch, no_sweep_env):
    # Positive control: the default settles a ten-day-old orphan.
    assert _unsettled_orphans(None, [_ORPHAN_ROW]) == set()
    monkeypatch.setenv("JOBD_ORPHAN_SETTLE_S", "nan")
    try:
        sweeper.check_env()
    except ValueError as e:
        assert str(e).startswith("JOBD_ORPHAN_SETTLE_S='nan'"), e
        return
    assert _unsettled_orphans(None, [_ORPHAN_ROW]) == set()


# ---------------------------------------------------------------------------
# 3. Broker entry point: JOBD_HOST / JOBD_PORT / JOBD_CONFIG_DIR / JOBD_DB_URL
# ---------------------------------------------------------------------------


@pytest.fixture
def run_captured(monkeypatch, tmp_path):
    """Call jobd.main.run() with build_app and uvicorn.run replaced; return what
    they were given. Nothing is served."""
    captured: dict = {}

    def fake_build_app(**kw):
        captured["build_app"] = kw
        return "app"

    def fake_uvicorn_run(app, **kw):
        captured["uvicorn"] = kw

    monkeypatch.setattr(jobd_main, "build_app", fake_build_app)
    monkeypatch.setattr(jobd_main.uvicorn, "run", fake_uvicorn_run)
    monkeypatch.setattr(sys, "argv", ["jobd"])
    monkeypatch.setenv("JOBD_DB_URL", f"sqlite:///{tmp_path / 'db' / 'jobd.db'}")
    for name in ("JOBD_HOST", "JOBD_PORT", "JOBD_CONFIG_DIR", "JOBD_API_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    def run() -> dict:
        captured.clear()
        jobd_main.run()
        return captured

    return run


def _bound_addresses(host: str) -> set[str]:
    """The addresses a listener on `host` really binds, by asking the kernel.

    uvicorn's single-process path calls loop.create_server(host=config.host),
    so this is the same call, on an ephemeral port, closed at once."""

    async def bind() -> set[str]:
        server = await asyncio.get_running_loop().create_server(asyncio.Protocol, host=host, port=0)
        try:
            return {s.getsockname()[0] for s in server.sockets}
        finally:
            server.close()
            await server.wait_closed()

    return asyncio.run(bind())


def test_run_defaults_bind_loopback_8765_and_create_the_db_dir(run_captured, tmp_path):
    got = run_captured()
    assert got["uvicorn"] == {"host": "127.0.0.1", "port": 8765, "proxy_headers": False}
    assert got["build_app"] == {
        "db_url": f"sqlite:///{tmp_path / 'db' / 'jobd.db'}",
        "projects_path": "/app/config/projects.yaml",
        "profiles_path": "/app/config/profiles.yaml",
        "classifier_path": "/app/config/classifier.yaml",
    }
    assert (tmp_path / "db").is_dir()
    assert _bound_addresses(got["uvicorn"]["host"]) == {"127.0.0.1"}


def test_run_honours_set_host_port_and_config_dir(run_captured, monkeypatch):
    monkeypatch.setenv("JOBD_HOST", "127.0.0.2")
    monkeypatch.setenv("JOBD_PORT", "9123")
    monkeypatch.setenv("JOBD_CONFIG_DIR", "/etc/jobd")
    got = run_captured()
    assert got["uvicorn"]["host"] == "127.0.0.2"
    assert got["uvicorn"]["port"] == 9123
    assert got["build_app"]["projects_path"] == "/etc/jobd/projects.yaml"
    # Negative control: a non-loopback bind with no token and no ACL is refused.
    monkeypatch.setenv("JOBD_HOST", "0.0.0.0")  # nosec B104 - asserted refused, never bound
    with pytest.raises(RuntimeError, match="would expose an UNAUTHENTICATED broker"):
        run_captured()


@pytest.mark.xfail(
    strict=True,
    reason="JOBD_HOST='' is passed to uvicorn, which binds ALL interfaces, while "
    "assert_auth_configured classes '' as loopback: no-auth + no-ACL starts unrefused",
)
def test_blank_jobd_host_does_not_start_an_open_broker_on_every_interface(
    run_captured, monkeypatch
):
    # conftest exports JOBD_ALLOW_NO_AUTH=1 and JOBD_DISABLE_TAILNET_ACL=1: the
    # one combination assert_auth_configured must refuse off loopback.
    assert os.environ["JOBD_ALLOW_NO_AUTH"] == "1"
    assert os.environ["JOBD_DISABLE_TAILNET_ACL"] == "1"
    # Positive control: unset binds loopback only.
    assert _bound_addresses(run_captured()["uvicorn"]["host"]) == {"127.0.0.1"}

    monkeypatch.setenv("JOBD_HOST", "")
    try:
        got = run_captured()
    except RuntimeError:
        return  # refused at start-up: correct
    bound = _bound_addresses(got["uvicorn"]["host"])
    assert bound <= {"127.0.0.1", "::1"}, f"JOBD_HOST='' bound {bound}"


@pytest.mark.xfail(
    strict=True,
    reason="JOBD_CONFIG_DIR='' is not the default /app/config: run() reads "
    "/projects.yaml etc. at the filesystem root and boots with no config, silently",
)
def test_blank_config_dir_means_the_default_config_dir(run_captured, monkeypatch):
    # Positive control: unset is the documented default.
    assert run_captured()["build_app"]["projects_path"] == "/app/config/projects.yaml"
    monkeypatch.setenv("JOBD_CONFIG_DIR", "")
    assert run_captured()["build_app"]["projects_path"] == "/app/config/projects.yaml"


@pytest.mark.xfail(
    strict=True,
    reason="JOBD_PORT='' (or '87x') crashes run() with int()'s bare 'invalid literal' "
    "message, which does not name JOBD_PORT",
)
@pytest.mark.parametrize("value", ["", "87x"])
def test_unusable_jobd_port_is_default_or_refused_by_name(run_captured, monkeypatch, value):
    monkeypatch.setenv("JOBD_PORT", "9000")
    assert run_captured()["uvicorn"]["port"] == 9000  # positive control
    monkeypatch.setenv("JOBD_PORT", value)
    try:
        got = run_captured()
    except ValueError as e:
        assert "JOBD_PORT" in str(e), e
        return
    assert got["uvicorn"]["port"] == 8765


def test_blank_db_url_falls_back_to_xdg_then_home(run_captured, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("JOBD_DB_URL", "  ")
    got = run_captured()
    assert got["build_app"]["db_url"] == f"sqlite:///{tmp_path / 'xdg' / 'jobd' / 'jobd.db'}"
    assert (tmp_path / "xdg" / "jobd").is_dir()
    # Blank XDG_DATA_HOME is unset too: ~/.local/share.
    monkeypatch.setenv("XDG_DATA_HOME", " ")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert jobd_main.default_db_url() == (
        f"sqlite:///{tmp_path / 'home' / '.local' / 'share' / 'jobd' / 'jobd.db'}"
    )
    # Positive control: a set JOBD_DB_URL wins over both.
    monkeypatch.setenv("JOBD_DB_URL", f"sqlite:///{tmp_path / 'explicit.db'}")
    assert run_captured()["build_app"]["db_url"] == f"sqlite:///{tmp_path / 'explicit.db'}"


def test_state_dir_precedence(monkeypatch, tmp_path):
    logs = tmp_path / "logs"
    monkeypatch.setenv("JOBD_STATE_DIR", f"  {tmp_path / 'state'}  ")
    assert _state_dir_for("sqlite:////data/jobd.db", logs) == tmp_path / "state"
    monkeypatch.setenv("JOBD_STATE_DIR", "   ")
    # Blank: the file-backed SQLite DB's directory.
    assert _state_dir_for("sqlite:////data/jobd.db", logs) == Path("/data")
    # No usable DB directory: the logs dir, never the config dir.
    assert _state_dir_for("sqlite:///jobd.db", logs) == logs
    assert _state_dir_for("sqlite:///:memory:", logs) == logs
    assert _state_dir_for("postgresql://h/db", logs) == logs


# ---------------------------------------------------------------------------
# 4. Worker knobs read at import
# ---------------------------------------------------------------------------


def _import_worker_grace(value: str, tmp_path: Path) -> subprocess.CompletedProcess:
    """Import the worker module in a child interpreter with the knob set, print
    the grace it read, then run its start-up config check. Starts no worker."""
    empty_cfg = _write(tmp_path / "worker.yaml", "")
    env = {k: v for k, v in os.environ.items() if not k.startswith("JOBD_")}
    env.update(
        JOBD_WORKER_WATCHDOG_KILL_GRACE_S=value,
        JOBD_WORKER_CONFIG=str(empty_cfg),
        PYTHONPATH=str(REPO / "src"),
    )
    code = (
        "import jobd.worker.job_worker as w\n"
        "print(repr(w.WATCHDOG_KILL_GRACE_S))\n"
        "w._check_startup_config()\n"
    )
    return subprocess.run(  # nosec B603 - fixed argv, this interpreter
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_watchdog_kill_grace_reads_a_set_value(tmp_path):
    done = _import_worker_grace("5", tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout == "5.0\n"


@pytest.mark.xfail(
    strict=True,
    reason="JOBD_WORKER_WATCHDOG_KILL_GRACE_S is float()-parsed at import: blank "
    "crashes the worker instead of meaning 60, and '60s' raises without naming it",
)
@pytest.mark.parametrize("value", ["", "60s"])
def test_watchdog_kill_grace_blank_is_default_and_garbage_is_named(tmp_path, value):
    ok = _import_worker_grace("5", tmp_path)  # positive control
    assert (ok.returncode, ok.stdout) == (0, "5.0\n"), ok.stderr
    done = _import_worker_grace(value, tmp_path)
    if value == "":
        # docs/configuration.md: "unset or blank means the default".
        assert (done.returncode, done.stdout) == (0, "60.0\n"), done.stderr
    else:
        assert done.returncode != 0
        assert "JOBD_WORKER_WATCHDOG_KILL_GRACE_S='60s'" in done.stderr, done.stderr


# ---------------------------------------------------------------------------
# 5. projects.yaml
# ---------------------------------------------------------------------------


def test_defaults_bounds_and_types_are_enforced_at_the_edges(tmp_path, caplog):
    p = _write(
        tmp_path / "projects.yaml",
        """
projects:
  lo:
    priority: 10
    defaults: {max_wall_s: 1, idle_timeout_s: 1, checkpoint_grace_s: 1, priority: 0}
  hi:
    priority: 10
    defaults: {max_wall_s: 604800, idle_timeout_s: 86400, checkpoint_grace_s: 300, priority: 100}
  out:
    priority: 10
    defaults:
      max_wall_s: 604801
      idle_timeout_s: 0
      checkpoint_grace_s: 301
      priority: true
      host_pin: 7
      preemptible: "yes"
      escalate_to_arc: 1
      not_a_key: 3
  typed:
    priority: 10
    defaults: {host_pin: box, preemptible: false, escalate_to_arc: true, requires: {gpu: true, needs: [cuda]}}
""",
    )
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        got = C.load_projects(p)
    assert got["lo"].defaults == C.ProjectDefaults(
        max_wall_s=1, idle_timeout_s=1, checkpoint_grace_s=1, priority=0
    )
    assert got["hi"].defaults == C.ProjectDefaults(
        max_wall_s=604800, idle_timeout_s=86400, checkpoint_grace_s=300, priority=100
    )
    # Every out-of-range or mistyped value is dropped, each with its own warning.
    assert got["out"].defaults == C.ProjectDefaults()
    dropped = sorted(r.getMessage().split("=")[0] for r in caplog.records)
    assert dropped == [
        "projects.yaml defaults.checkpoint_grace_s",
        "projects.yaml defaults.escalate_to_arc",
        "projects.yaml defaults.host_pin",
        "projects.yaml defaults.idle_timeout_s",
        "projects.yaml defaults.max_wall_s",
        "projects.yaml defaults.preemptible",
        "projects.yaml defaults.priority",
    ]
    assert got["typed"].defaults == C.ProjectDefaults(
        host_pin="box",
        preemptible=False,
        escalate_to_arc=True,
        requires=JobRequires(gpu=True, needs=["cuda"]),
    )


@pytest.mark.xfail(
    strict=True,
    reason="load_projects int()s a null `priority:` and raises TypeError, not the "
    "ValueError its docstring promises for a wrong-shaped section",
)
def test_null_project_priority_is_a_value_error_naming_the_project(tmp_path):
    good = _write(tmp_path / "good.yaml", "projects:\n  alpha:\n    priority: 55\n")
    assert C.load_projects(good)["alpha"].priority == 55  # positive control
    bad = _write(tmp_path / "projects.yaml", "projects:\n  alpha:\n    priority:\n")
    with pytest.raises(ValueError, match="alpha"):
        C.load_projects(bad)


@pytest.mark.xfail(
    strict=True,
    reason="docs/projects-yaml.md says defaults.priority applies when the top-level "
    "priority is absent; load_projects instead drops the whole entry, defaults included",
)
def test_defaults_priority_stands_in_for_an_absent_top_level_priority(tmp_path):
    p = _write(
        tmp_path / "projects.yaml",
        """
projects:
  both: {priority: 55, defaults: {priority: 70}}
  only_defaults: {defaults: {priority: 70, max_wall_s: 3600}}
""",
    )
    got = C.load_projects(p)
    # Positive control: the top-level key is canonical when both are given.
    assert got["both"].priority == 55
    assert "only_defaults" in got
    assert got["only_defaults"].priority == 70
    assert got["only_defaults"].defaults.max_wall_s == 3600


def test_default_floor_is_inherited_and_overridden_one_key_at_a_time(tmp_path):
    p = _write(
        tmp_path / "projects.yaml",
        """
projects:
  _default:
    priority: 30
    defaults: {idle_timeout_s: 1800, max_wall_s: 86400, preemptible: true, escalate_to_arc: true}
  quiet: {priority: 60}
  loud: {priority: 60, defaults: {idle_timeout_s: 60, preemptible: false, escalate_to_arc: false}}
""",
    )
    projects = C.load_projects(p)
    assert C.resolve_project_defaults(projects, "quiet") == C.ProjectDefaults(
        idle_timeout_s=1800, max_wall_s=86400, preemptible=True, escalate_to_arc=True
    )
    # An explicit false beats a true floor; an unset key still inherits.
    assert C.resolve_project_defaults(projects, "loud") == C.ProjectDefaults(
        idle_timeout_s=60, max_wall_s=86400, preemptible=False, escalate_to_arc=False
    )
    # Unregistered: the floor itself.
    assert C.resolve_project_defaults(projects, "nobody") == projects["_default"].defaults
    eff = C.resolve_effective_config(_submit(project="loud"), projects, None)
    assert (eff.preemptible.value, eff.preemptible.source) == (False, "project_default")
    assert (eff.escalate_to_arc.value, eff.escalate_to_arc.source) == (False, "global")
    assert (eff.max_wall_s.value, eff.max_wall_s.source) == (86400, "project_default")


# ---------------------------------------------------------------------------
# 6. Layering: projects.yaml < projects.local.yaml < runtime overlay
# ---------------------------------------------------------------------------


def test_overlay_values_are_clamped_and_garbage_entries_dropped(tmp_path, caplog):
    p = _write(
        tmp_path / "project-priorities.yaml",
        "priorities: {a: 42, b: 150, c: -5, d: abc, e: null, 7: 20}\n",
    )
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        got = C.load_project_overrides(p)
    assert got == {"a": 42, "b": 100, "c": 0, "7": 20}
    assert sorted(r.getMessage().split(" in ")[0] for r in caplog.records) == [
        "ignoring non-int priority override for 'd'",
        "ignoring non-int priority override for 'e'",
    ]
    # Shapes the overlay cannot use read as no overlay, never as a crash.
    assert C.load_project_overrides(tmp_path / "missing.yaml") == {}
    assert C.load_project_overrides(_write(tmp_path / "l.yaml", "- a\n")) == {}
    assert C.load_project_overrides(_write(tmp_path / "m.yaml", "priorities: [a]\n")) == {}


@pytest.mark.xfail(
    strict=True,
    reason="load_project_overrides catches only TypeError/ValueError, so a `.inf` "
    "priority raises OverflowError and the broker cannot boot from its baseline",
)
def test_overlay_infinite_priority_is_ignored_not_fatal(tmp_path):
    ok = _write(tmp_path / "ok.yaml", "priorities: {a: 42}\n")
    assert C.load_project_overrides(ok) == {"a": 42}  # positive control
    bad = _write(tmp_path / "project-priorities.yaml", "priorities: {a: 42, b: .inf}\n")
    assert C.load_project_overrides(bad) == {"a": 42}


def test_effective_projects_layer_baseline_local_then_overlay(tmp_path):
    cfg = tmp_path / "config"
    cfg.mkdir()
    base = _write(
        cfg / "projects.yaml",
        """
projects:
  _default: {priority: 30}
  shared: {priority: 50, defaults: {max_wall_s: 100}}
  public_only: {priority: 20}
""",
    )
    _write(
        cfg / "projects.local.yaml",
        """
projects:
  shared: {priority: 65, roots: [//srv/shared/]}
  private: {priority: 80}
""",
    )
    overlay = _write(tmp_path / "overlay.yaml", "priorities: {private: 90, minted: 11}\n")
    effective, baseline = C.load_effective_projects(base, overlay)
    # The local file REPLACES `shared` wholesale: its defaults are gone.
    assert effective["shared"].priority == 65
    assert effective["shared"].defaults == C.ProjectDefaults()
    assert effective["shared"].roots == ["/srv/shared"]
    assert effective["public_only"].priority == 20
    # The overlay wins on priority; baseline_priorities records the pre-overlay
    # value, so only real deltas are persisted back.
    assert effective["private"].priority == 90
    assert effective["minted"] == C.ProjectEntry(priority=11)
    # The local file does not declare _default, so the one load_projects mints
    # for it (40) must not replace the baseline's 30.
    assert baseline == {"shared": 65, "public_only": 20, "private": 80, "_default": 30}
    # Positive control: with no local file and no overlay, the baseline stands.
    (cfg / "projects.local.yaml").unlink()
    effective, baseline = C.load_effective_projects(base, tmp_path / "absent.yaml")
    assert effective["shared"].priority == 50
    assert effective["shared"].defaults.max_wall_s == 100
    assert baseline == {"shared": 50, "public_only": 20, "_default": 30}


# ---------------------------------------------------------------------------
# 7. Precedence: CLI > project default > profile > global (docs §3)
# ---------------------------------------------------------------------------


def test_docs_walkthrough_resolves_to_the_documented_values_and_sources():
    projects = {
        "_default": C.ProjectEntry(priority=40),
        "project-c": C.ProjectEntry(
            priority=55,
            defaults=C.ProjectDefaults(
                max_wall_s=14400,
                idle_timeout_s=1800,
                host_pin="desktop",
                requires=JobRequires(gpu=True, needs=["cuda"]),
                preemptible=True,
            ),
        ),
    }
    eff = C.resolve_effective_config(_submit(), projects, None)
    got = {
        k: (getattr(eff, k).value, getattr(eff, k).source)
        for k in ("max_wall_s", "idle_timeout_s", "host_pin", "preemptible", "priority")
    }
    assert got == {
        "max_wall_s": (14400, "project_default"),
        "idle_timeout_s": (1800, "project_default"),
        "host_pin": ("desktop", "project_default"),
        "preemptible": (True, "project_default"),
        "priority": (55, "project_default"),
    }
    assert eff.requires.value.model_dump() == {
        "arch": "any",
        "os": "any",
        "gpu": True,
        "needs": ["cuda"],
        "idempotent": False,
    }
    assert eff.unknown_project_warning is None

    # Every CLI value wins over the project default, and is attributed to it.
    cli = C.resolve_effective_config(
        _submit(
            max_wall_s=60,
            idle_timeout_s=30,
            host_pin="laptop",
            preemptible=False,
            priority_delta=-60,
            requires=JobRequires(arch="arm64"),
        ),
        projects,
        None,
    )
    assert (cli.max_wall_s.value, cli.max_wall_s.source) == (60, "cli")
    assert (cli.idle_timeout_s.value, cli.idle_timeout_s.source) == (30, "cli")
    assert (cli.host_pin.value, cli.host_pin.source) == ("laptop", "cli")
    assert (cli.preemptible.value, cli.preemptible.source) == (False, "cli")
    # The delta is clamped to [-50, 50] at the model, so 55 + (-60) is 55 - 50.
    assert (cli.priority.value, cli.priority.source) == (5, "cli")
    assert cli.requires.value == JobRequires(arch="arm64")


def test_profile_sits_between_project_default_and_global():
    projects = {"_default": C.ProjectEntry(priority=40), "bare": C.ProjectEntry(priority=60)}
    prof = ProfileSpec(
        name="gpu", host_hint="desktop", preemptible=True, requires=JobRequires(gpu=True)
    )
    eff = C.resolve_effective_config(_submit(project="bare"), projects, prof)
    assert (eff.host_pin.value, eff.host_pin.source) == ("desktop", "profile")
    assert (eff.preemptible.value, eff.preemptible.source) == (True, "profile")
    assert (eff.requires.value, eff.requires.source) == (JobRequires(gpu=True), "profile")
    # A profile host_hint of "any" is not a pin and is not attributed to it.
    anyprof = ProfileSpec(name="cpu", host_hint="any")
    eff = C.resolve_effective_config(_submit(project="bare"), projects, anyprof)
    assert (eff.host_pin.value, eff.host_pin.source) == ("any", "global")
    assert (eff.preemptible.value, eff.preemptible.source) == (False, "global")
    assert (eff.requires.value, eff.requires.source) == (None, "global")
    # Unregistered project: priority is the _default row, attributed to global
    # even with a CLI delta, and the warning names the project.
    eff = C.resolve_effective_config(_submit(project="ghost", priority_delta=5), projects, None)
    assert (eff.priority.value, eff.priority.source) == (45, "global")
    assert eff.unknown_project_warning == (
        "project 'ghost' has no entry in projects.yaml; using global defaults"
    )


# ---------------------------------------------------------------------------
# 8. profiles.yaml and classifier.yaml
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="a profile whose body is null (`gpu:` with every field commented out) "
    "raises TypeError from ProfileSpec(**None), naming neither file nor profile",
)
def test_null_profile_body_is_named_or_reads_as_defaults(tmp_path):
    ok = _write(tmp_path / "ok.yaml", "profiles:\n  gpu: {vram_gb: 8}\n")
    assert C.load_profiles(ok) == {"gpu": ProfileSpec(name="gpu", vram_gb=8)}  # positive
    bad = _write(tmp_path / "profiles.yaml", "profiles:\n  gpu:\n")
    try:
        got = C.load_profiles(bad)
    except ValueError as e:
        assert "profiles.yaml" in str(e) and "gpu" in str(e), e
        return
    assert got == {"gpu": ProfileSpec(name="gpu")}


_RULE = (
    "{id: r1, match: [{command_regex: '^python train'}], suggest_profile: gpu, confidence: high}"
)


@pytest.mark.xfail(
    strict=True,
    reason="a classifier rule that is not a mapping raises AttributeError ('str' has "
    "no .get) instead of a ValueError naming classifier.yaml",
)
def test_classifier_rule_that_is_not_a_mapping_is_a_named_value_error(tmp_path):
    ok = _write(tmp_path / "ok.yaml", f"rules: [{_RULE}]\n")
    assert [r.id for r in C.load_classifier_rules(ok)] == ["r1"]  # positive control
    bad = _write(tmp_path / "classifier.yaml", f"rules: [{_RULE}, heavy-thing]\n")
    with pytest.raises(ValueError, match="classifier.yaml"):
        C.load_classifier_rules(bad)


@pytest.mark.xfail(
    strict=True,
    reason="load_classifier_rules does not validate a rule's regex or confidence; it "
    "loads, then every /classify that reaches the rule answers 500",
)
@pytest.mark.parametrize(
    "bad_rule",
    [
        "{id: bad, match: [{command_regex: 'train('}], suggest_profile: gpu, confidence: high}",
        "{id: bad, match: [{command_contains: train}], suggest_profile: gpu, confidence: hgih}",
    ],
    ids=["regex", "confidence"],
)
def test_invalid_classifier_rule_fails_at_load_not_per_request(tmp_path, bad_rule):
    app, cfg = _app(tmp_path, classifier=f"rules: [{_RULE}]\n")
    client = TestClient(app, raise_server_exceptions=False)
    # Positive control: a good rule classifies.
    r = client.post("/classify", json={"cmd": "python train.py"})
    assert r.status_code == 200
    assert r.json()["rule_id"] == "r1"

    _write(cfg / "classifier.yaml", f"rules: [{bad_rule}]\n")
    try:
        C.load_classifier_rules(cfg / "classifier.yaml")
    except ValueError as e:
        assert "bad" in str(e), e
        return
    client.post("/reload")
    r = client.post("/classify", json={"cmd": "python train.py"})
    assert r.status_code == 200, r.text


# ---------------------------------------------------------------------------
# 9. POST /reload
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="POST /reload swaps state['projects'] before loading profiles/classifier, "
    "so a bad profiles.yaml 500s yet leaves the new projects.yaml applied",
)
def test_failed_reload_leaves_every_config_untouched(tmp_path):
    app, cfg = _app(
        tmp_path,
        projects="projects:\n  alpha: {priority: 50}\n",
        profiles="profiles:\n  gpu: {vram_gb: 8}\n",
    )
    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/projects").json()["alpha"]["priority"] == 50

    # Positive control: a valid reload applies.
    _write(cfg / "projects.yaml", "projects:\n  alpha: {priority: 70}\n")
    assert client.post("/reload").json() == {"reloaded": True}
    assert client.get("/projects").json()["alpha"]["priority"] == 70

    # A reload whose profiles.yaml is wrong must fail as a whole.
    _write(cfg / "projects.yaml", "projects:\n  alpha: {priority: 90}\n")
    _write(cfg / "profiles.yaml", "profiles: [gpu]\n")
    assert client.post("/reload").status_code == 500
    assert client.get("/projects").json()["alpha"]["priority"] == 70
