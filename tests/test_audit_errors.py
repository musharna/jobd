"""Error-reporting audit (2026-12-15): every raise and error path reachable from
the public entry points (`job`, `jobd`, `jobd-worker` start-up, `jobd-mcp`).

Each test drives a public entry point with a bad input and checks three things:
the exception type (or exit status), that the message names the bad input, and
that nothing is swallowed. Each one also carries a positive control: the same
path with a good input succeeds, so a test cannot pass by everything failing.

The tests marked `xfail(strict=True)` reproduce a bug found by this audit; their
`reason` says what is wrong. Strict, so a fix turns them into failures until the
marker is removed. Source modules are deliberately untouched by this file.

Unit tests only. The broker runs in-process (`build_app` + TestClient) and the
one HTTP server started here is a stub on 127.0.0.1 inside the test, torn down
after it; no broker service, worker, systemd scope or GPU process is started.
"""

from __future__ import annotations

import http.server
import io
import json
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from jobd import main as main_mod
from jobd.app import build_app
from jobd.client import JobdClient
from jobd.config import load_classifier_rules, load_profiles, load_projects
from jobd.mcp.server import build_server
from jobd.worker import job_worker

BROKER = "http://broker.test"


# --------------------------------------------------------------------------- helpers


def _scripted_client(handler: Callable[[httpx.Request], httpx.Response]) -> JobdClient:
    """A real JobdClient (so `_request` turns a 4xx into BrokerRefusal exactly as
    in production) whose transport is `handler`."""
    c = JobdClient(base_url=BROKER)
    c._client.close()
    c._client = httpx.Client(transport=httpx.MockTransport(handler))
    return c


def _broker_client(app) -> JobdClient:
    """A real JobdClient talking to an in-process broker app."""
    c = JobdClient(base_url="http://testserver")
    c._client.close()
    c._client = TestClient(app)
    return c


def _run_job_main(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    args: list[str],
    stdin: str = "",
) -> tuple[int, str, str]:
    """Run the `job` console script (`job_cli.cli.main`, the broker-error
    boundary included) and return (exit status, stdout, stderr)."""
    monkeypatch.setattr(sys, "argv", ["job", *args])
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    with pytest.raises(SystemExit) as exited:
        cli_mod.main()
    out, err = capsys.readouterr()
    code = exited.value.code
    # SystemExit(None) is success; a string code is printed and exits 1.
    return (0 if code is None else code if isinstance(code, int) else 1), out, err


@pytest.fixture
def stub_health_server() -> Iterator[str]:
    """A real HTTP server on loopback answering GET /health like a healthy broker."""

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 — the stdlib's method name
            body = json.dumps({"status": "ok", "version": "9.9.9"}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


# ----------------------------------------------------------- job submit --stdin


class _BatchBroker:
    """Accepts the first `accept` submits with ids 101.., refuses the rest with
    a 400 whose detail names the project."""

    def __init__(self, accept: int) -> None:
        self.accept = accept
        self.posted: list[list[str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert (request.method, request.url.path) == ("POST", "/submit"), request.url
        self.posted.append(json.loads(request.content)["cmd"])
        if len(self.posted) <= self.accept:
            return httpx.Response(200, json={"id": 100 + len(self.posted)})
        return httpx.Response(400, json={"detail": "project 'proj' is not registered"})


@pytest.mark.xfail(
    strict=True,
    reason=(
        "job submit --stdin: JobdClient.post raises BrokerRefusal on a 4xx, so the "
        "mid-batch refusal branch (cli.py:349) is dead; the failing line, the "
        "submitted-ids summary and the not-submitted count are never printed"
    ),
)
def test_stdin_batch_refusal_through_the_real_client_names_the_line_and_the_remainder(
    monkeypatch, capsys
):
    stdin = "echo a\necho b\necho c\n"

    # Positive control: every line accepted.
    ok = _BatchBroker(accept=3)
    monkeypatch.setattr(cli_mod, "_client", lambda: _scripted_client(ok))
    code, out, err = _run_job_main(monkeypatch, capsys, ["submit", "-p", "proj", "--stdin"], stdin)
    assert code == 0, err
    assert out == "101\techo a\n102\techo b\n103\techo c\n"
    assert "Submitted 3 jobs from stdin (ids 101..103)" in err

    # The second line is refused: the batch stops there (this part holds today).
    refusing = _BatchBroker(accept=1)
    monkeypatch.setattr(cli_mod, "_client", lambda: _scripted_client(refusing))
    code, out, err = _run_job_main(monkeypatch, capsys, ["submit", "-p", "proj", "--stdin"], stdin)
    assert code == 1
    assert refusing.posted == [["bash", "-c", "echo a"], ["bash", "-c", "echo b"]]
    assert out == "101\techo a\n"
    assert "project 'proj' is not registered" in err

    # What the code documents (cli.py:330-371) and its fake-client test pins,
    # but the real client never reaches: which line failed, what landed, and
    # what was not sent.
    assert "submit failed for 'echo b': project 'proj' is not registered" in err
    assert "Submitted 1 jobs from stdin (ids 101)" in err
    assert "Stopped at a failing line; 1 later line(s) not submitted." in err


# ------------------------------------------------------------------- job ping


@pytest.mark.parametrize("bad", ["nan", "inf", "-1"])
@pytest.mark.xfail(
    strict=True,
    reason=(
        "job ping --timeout is a plain FLOAT: nan/inf/-1 reach httpx, the catch-all "
        "at cli.py:1343 reports a healthy broker as 'unreachable (network)' and the "
        "message never names --timeout"
    ),
)
def test_ping_refuses_an_unusable_timeout_instead_of_calling_the_broker_unreachable(
    monkeypatch, stub_health_server, bad
):
    monkeypatch.setattr(cli_mod, "BASE", stub_health_server)
    runner = CliRunner()

    # Positive control: the same live broker, a usable timeout.
    good = runner.invoke(cli_mod.app, ["ping", "--timeout", "5"])
    assert good.exit_code == 0, good.output
    assert "health:  ok" in good.output
    assert "version: 9.9.9" in good.output

    r = runner.invoke(cli_mod.app, ["ping", "--timeout", bad])
    # A usage error naming the option (Click's exit 2), not a network verdict.
    assert r.exit_code == 2
    assert "unreachable" not in r.output, r.output
    assert "--timeout" in r.output, r.output


# ------------------------------------------- broker start-up: float env knobs


def _app_kwargs(tmp_path: Path) -> dict:
    tmp_path.mkdir(parents=True, exist_ok=True)
    return {
        "db_url": f"sqlite:///{tmp_path}/jobd.db",
        "projects_path": tmp_path / "absent-projects.yaml",
        "profiles_path": tmp_path / "absent-profiles.yaml",
        "classifier_path": tmp_path / "absent-classifier.yaml",
        "logs_path": tmp_path / "logs",
    }


@pytest.mark.parametrize(
    ("var", "bad"),
    [
        ("JOBD_ENV_SCRUB_HOURS", "nan"),
        ("JOBD_ENV_SCRUB_HOURS", "inf"),
        ("JOBD_VERSION_DRIFT_WARN_HOURS", "nan"),
        ("JOBD_ORPHAN_SETTLE_S", "nan"),
    ],
)
@pytest.mark.xfail(
    strict=True,
    reason=(
        "envnum.env_number(kind=float) accepts 'nan'/'inf', so build_app's "
        "sweeper.check_env passes them; JOBD_ENV_SCRUB_HOURS=nan|inf then fails "
        "every sweep in timedelta() with a message that names no variable, the "
        "drift check fails the same way once a worker's version differs, and "
        "JOBD_ORPHAN_SETTLE_S=nan never lets a worker-gone orphan settle"
    ),
)
def test_broker_refuses_to_boot_on_a_non_finite_float_knob_naming_it(
    monkeypatch, tmp_path, var, bad
):
    # Positive control: a number boots.
    monkeypatch.setenv(var, "12")
    build_app(**_app_kwargs(tmp_path / "good"))
    # Control: a value with a unit is refused naming the variable (fixed in #298).
    monkeypatch.setenv(var, "12h")
    with pytest.raises(ValueError, match=var):
        build_app(**_app_kwargs(tmp_path / "unit"))

    monkeypatch.setenv(var, bad)
    with pytest.raises(ValueError) as refused:
        build_app(**_app_kwargs(tmp_path / "bad"))
    assert var in str(refused.value)
    assert repr(bad) in str(refused.value)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "JOBD_WORKER_DRAIN_GRACE_S=nan passes the worker's start-up check and "
        "_drain_grace_s (job_worker.py:284) silently reads it as the 60 s default"
    ),
)
def test_worker_startup_refuses_a_nan_drain_grace_naming_it(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))  # no ~/.config/jobd/worker.yaml
    monkeypatch.delenv("JOBD_WORKER_CONFIG", raising=False)

    # Positive control: a number is read as itself and the start-up check passes.
    monkeypatch.setenv("JOBD_WORKER_DRAIN_GRACE_S", "30")
    assert job_worker._drain_grace_s() == 30.0
    job_worker._check_startup_config()
    # Control: a non-number is refused naming the variable.
    monkeypatch.setenv("JOBD_WORKER_DRAIN_GRACE_S", "30s")
    with pytest.raises(ValueError, match="JOBD_WORKER_DRAIN_GRACE_S"):
        job_worker._check_startup_config()

    monkeypatch.setenv("JOBD_WORKER_DRAIN_GRACE_S", "nan")
    with pytest.raises(ValueError, match="JOBD_WORKER_DRAIN_GRACE_S"):
        job_worker._check_startup_config()


# ------------------------------------------------------------ jobd: JOBD_PORT


@pytest.mark.xfail(
    strict=True,
    reason=(
        "jobd.main.run reads JOBD_PORT with a bare int() (main.py:121): "
        'JOBD_PORT=8765x dies with "invalid literal for int() with base 10: '
        "'8765x'\", naming no variable"
    ),
)
def test_jobd_refuses_a_bad_port_naming_jobd_port(monkeypatch, tmp_path):
    for var in ("JOBD_CONFIG_DIR", "JOBD_HOST", "JOBD_PORT", "XDG_DATA_HOME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("JOBD_DB_URL", f"sqlite:///{tmp_path}/jobd.db")
    monkeypatch.setattr(sys, "argv", ["jobd"])
    served: list[dict] = []
    monkeypatch.setattr(main_mod, "build_app", lambda **kw: object())
    monkeypatch.setattr(main_mod.uvicorn, "run", lambda app, **kw: served.append(kw))

    # Positive control: a port number is what uvicorn is handed.
    monkeypatch.setenv("JOBD_PORT", "9123")
    main_mod.run()
    assert [kw["port"] for kw in served] == [9123]

    monkeypatch.setenv("JOBD_PORT", "8765x")
    with pytest.raises((ValueError, SystemExit)) as refused:
        main_mod.run()
    assert served == [served[0]], "uvicorn must not be started on a bad port"
    assert "JOBD_PORT" in str(refused.value)
    assert "8765x" in str(refused.value)


# --------------------------------------------------- jobd: config files at boot


@pytest.mark.parametrize("bad", ["high", ""])
@pytest.mark.xfail(
    strict=True,
    reason=(
        "projects.yaml: a non-integer `priority` (config.py:272 int()) raises a "
        "bare ValueError/TypeError naming neither the file nor the project"
    ),
)
def test_projects_yaml_bad_priority_is_refused_naming_file_and_project(tmp_path, bad):
    path = tmp_path / "projects.yaml"
    # Positive control.
    path.write_text("projects:\n  alpha: {priority: 70}\n")
    assert load_projects(path)["alpha"].priority == 70

    path.write_text(f"projects:\n  alpha: {{priority: {bad}}}\n")
    with pytest.raises((ValueError, TypeError)) as refused:
        load_projects(path)
    assert isinstance(refused.value, ValueError), repr(refused.value)
    assert "projects.yaml" in str(refused.value)
    assert "'alpha'" in str(refused.value)


@pytest.mark.parametrize("bad", ["4", "[gpu]", "yes"])
@pytest.mark.xfail(
    strict=True,
    reason=(
        "profiles.yaml: a profile that is not a mapping hits ProfileSpec(**cfg) "
        "(config.py:426) and raises TypeError naming neither the file nor the profile"
    ),
)
def test_profiles_yaml_non_mapping_profile_is_refused_naming_file_and_profile(tmp_path, bad):
    path = tmp_path / "profiles.yaml"
    # Positive control.
    path.write_text("profiles:\n  small: {cpus: 2}\n")
    assert load_profiles(path)["small"].cpus == 2

    path.write_text(f"profiles:\n  small: {bad}\n")
    with pytest.raises((ValueError, TypeError)) as refused:
        load_profiles(path)
    assert isinstance(refused.value, ValueError), repr(refused.value)
    assert "profiles.yaml" in str(refused.value)
    assert "'small'" in str(refused.value)


_GOOD_RULE = (
    "  - {id: r1, match: [{command_regex: '^train'}], suggest_profile: s, confidence: high}\n"
)


@pytest.mark.parametrize(
    ("rule", "names"),
    [
        # No `id`: KeyError('id') today.
        ("  - {match: [{command_regex: '^x'}], suggest_profile: s, confidence: high}\n", "id"),
        # No `suggest_profile`: KeyError('suggest_profile') today.
        ("  - {id: r2, match: [{command_regex: '^x'}], confidence: high}\n", "suggest_profile"),
        # A rule that is not a mapping: AttributeError today.
        ("  - just-a-string\n", "just-a-string"),
        # A regex that does not compile: loads, then every POST /classify is a 500.
        (
            "  - {id: r3, match: [{command_regex: '('}], suggest_profile: s, confidence: high}\n",
            "(",
        ),
    ],
)
@pytest.mark.xfail(
    strict=True,
    reason=(
        "classifier.yaml: a rule missing a key or not a mapping raises a bare "
        "KeyError/AttributeError (config.py:447-457) naming no file, and an invalid "
        "command_regex loads and turns every /classify into a 500 (classifier.py:15)"
    ),
)
def test_classifier_yaml_bad_rule_is_refused_naming_file_and_value(tmp_path, rule, names):
    path = tmp_path / "classifier.yaml"
    # Positive control.
    path.write_text("rules:\n" + _GOOD_RULE)
    assert [r.id for r in load_classifier_rules(path)] == ["r1"]

    path.write_text("rules:\n" + _GOOD_RULE + rule)
    with pytest.raises((ValueError, KeyError, AttributeError)) as refused:
        load_classifier_rules(path)
    assert isinstance(refused.value, ValueError), repr(refused.value)
    assert "classifier.yaml" in str(refused.value)
    assert names in str(refused.value)


# ------------------------------------------------------------------- jobd-mcp


@pytest.mark.xfail(
    strict=True,
    reason=(
        "jobd_submit with an unknown extra.profile: the broker's 404 'unknown "
        "profile' maps to the job-resource 404 hint (mcp/errors.py:74-82), telling "
        "the agent 'Job id does not exist. List recent jobs with jobd_list.'"
    ),
)
def test_mcp_submit_unknown_profile_hint_is_about_the_profile(app):
    dispatch = build_server(_broker_client(app))._jobd_dispatch
    submit = {"command": "true", "project": "project-a", "cwd": "/tmp"}

    # Positive control: a profile the broker has queues the job.
    ok = dispatch("jobd_submit", {**submit, "extra": {"profile": "small"}})
    assert "error" not in ok, ok
    assert ok["state"] == "queued"
    # Control: a 404 for a missing JOB keeps the job hint, which is right there.
    missing = dispatch("jobd_status", {"job_id": 999999})
    assert missing["error"]["kind"] == "not_found"
    assert missing["error"]["hint"] == "Job id does not exist. List recent jobs with jobd_list."

    refused = dispatch("jobd_submit", {**submit, "extra": {"profile": "nope"}})
    assert refused["error"]["message"] == "unknown profile: nope"
    assert "Job id" not in refused["error"]["hint"], refused["error"]
    assert "profile" in refused["error"]["hint"], refused["error"]


# --------------------------------------------------- guards that pass today


def test_cli_submit_unknown_profile_through_a_real_broker_names_it_and_exits_1(
    monkeypatch, capsys, app
):
    """`job submit --profile` against the real in-process broker: an unknown
    profile is a refusal (exit 1) whose message names the profile, and nothing
    is queued; a known one queues (positive control)."""
    monkeypatch.setattr(cli_mod, "_client", lambda: _broker_client(app))
    monkeypatch.setattr(cli_mod, "BASE", "http://testserver")
    probe = TestClient(app)

    code, out, err = _run_job_main(
        monkeypatch, capsys, ["submit", "-p", "project-a", "--profile", "nope", "--", "true"]
    )
    assert (code, out) == (1, "")
    assert err == "broker refused (404): unknown profile: nope\n"
    assert probe.get("/jobs").json() == []

    code, out, err = _run_job_main(
        monkeypatch,
        capsys,
        ["submit", "-p", "project-a", "--profile", "small", "--no-eta", "--", "true"],
    )
    assert code == 0, err
    job = json.loads(out)
    assert (job["profile"], job["state"]) == ("small", "queued")
    assert [j["id"] for j in probe.get("/jobs").json()] == [job["id"]]
