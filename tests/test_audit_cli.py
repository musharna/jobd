"""CLI audit: exit codes, stdout vs stderr, help-text accuracy, bad flags.

Every test drives the real Typer app through `tests/unit/cli_rig.py` (stdout
and stderr kept apart, colour on, the terminal pinned) against a scripted
broker that fails on any request it was not told to expect. Where the command
crosses a process or network boundary the boundary is real: `job ping` talks
to an HTTP server on 127.0.0.1, and `job fleet add` runs an `ssh` executable
found on PATH (a stub that reads its stdin and exits with a chosen status).

Each test holds a positive control: the legitimate path through the same code
succeeds, so a failure of the bug assertion cannot come from a broken rig.
Tests marked `xfail(strict=True)` reproduce a defect present when this file
was written; each one passes, and so fails the run, once the defect is fixed.
"""

from __future__ import annotations

import http.server
import json
import os
import re
import shlex
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
import typer

import job_cli.cli as cli_mod
from jobd.client import BrokerRefusal
from tests.unit.cli_rig import Broker, Request, ok, run, use

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


class _Looped(Exception):
    """Raised by the patched sleep once a polling loop has gone round too often."""


def _stop_after(monkeypatch: pytest.MonkeyPatch, n: int) -> list[float]:
    """Patch `time.sleep` in the CLI to record its argument and raise _Looped on call n."""
    slept: list[float] = []

    def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        if len(slept) >= n:
            raise _Looped(f"slept {len(slept)} times")

    monkeypatch.setattr(cli_mod.time, "sleep", fake_sleep)
    return slept


@pytest.fixture
def health_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """A real HTTP server on 127.0.0.1 answering /health as a healthy broker.

    Yields the list of request paths it served. `job ping` builds its own
    JobdClient from `cli_mod.BASE`, so the rig's scripted transport cannot
    stand in for it; this is the real socket path instead.
    """
    seen: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            seen.append(self.path)
            body = json.dumps({"status": "ok", "version": "9.9.9"}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    for var in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(cli_mod, "BASE", f"http://127.0.0.1:{server.server_address[1]}")
    try:
        yield seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _command(*path: str):
    """The Click command object behind `job <path...>`."""
    cmd = typer.main.get_command(cli_mod.app)
    for name in path:
        cmd = cmd.commands[name]  # type: ignore[attr-defined]
    return cmd


def _epilog_examples() -> list[list[str]]:
    """The `job ...` example command lines in `job --help`'s epilog, as argv (no `job`)."""
    epilog = cli_mod.app.info.epilog or ""
    out = []
    for line in epilog.splitlines():
        words = shlex.split(line.strip())
        if words[:1] == ["job"]:
            out.append(words[1:])
    return out


def _now() -> str:
    return datetime.now(UTC).isoformat()


# --------------------------------------------------------------------------
# help text
# --------------------------------------------------------------------------


def test_every_submit_example_in_job_help_runs_as_printed(monkeypatch):
    examples = [ex for ex in _epilog_examples() if ex[:1] == ["submit"]]
    # The epilog really does carry submit examples (else this test checks nothing).
    assert len(examples) == 2

    # Positive control: the same submit, with a project, reaches the broker once.
    broker = use(monkeypatch, Broker(routes={("POST", "/submit"): ok({"id": 1})}))
    r = run(["submit", "-p", "demo", "--no-eta", "--", "python", "train.py"])
    assert (r.exit_code, r.stdout, r.stderr) == (0, '{"id": 1}\n', "")
    assert [q.path for q in broker.requests] == ["/submit"]

    for argv in examples:
        broker = use(monkeypatch, Broker(routes={("POST", "/submit"): ok({"id": 1})}))
        r = run([*argv[:1], "--no-eta", *argv[1:]])
        assert r.exit_code == 0, f"`job {shlex.join(argv)}` exited {r.exit_code}: {r.stderr}"
        assert [q.path for q in broker.requests] == ["/submit"]


def test_job_help_prints_each_epilog_example_on_its_own_line():
    examples = _epilog_examples()
    assert len(examples) == 5  # control: the epilog has the examples to look for

    r = run(["--help"])
    # Positive control: help prints, on stdout, with the command table.
    assert r.exit_code == 0
    assert r.stderr == ""
    assert "Submit and monitor jobs on jobd." in r.stdout

    lines = [ln.strip() for ln in r.stdout.splitlines()]
    for argv in examples:
        assert f"job {shlex.join(argv)}" in lines, f"example not on its own line: {argv}"


def test_bare_projects_prints_help_like_bare_fleet():
    # Positive control: bare `job fleet` prints its help listing its subcommands.
    fleet = run(["fleet"])
    assert fleet.stderr == ""
    assert "Bootstrap and inspect fleet workers." in fleet.stdout
    assert re.search(r"│ add\s", fleet.stdout) and re.search(r"│ status\s", fleet.stdout)

    r = run(["projects"])
    assert "Missing command" not in r.stderr
    assert r.exit_code == fleet.exit_code
    assert "Manage project priorities." in r.stdout
    for sub in ("list", "set", "nudge"):
        assert re.search(rf"│ {sub}\s", r.stdout), sub


# --------------------------------------------------------------------------
# bad flags: values the help text rules out
# --------------------------------------------------------------------------


@pytest.mark.parametrize("count", ["0", "-4"])
def test_submit_count_below_one_is_a_usage_error(monkeypatch, count):
    # Positive control: --count 3 sends an array request of 3.
    broker = use(
        monkeypatch,
        Broker(
            routes={
                ("POST", "/submit"): ok(
                    {"array_id": 9, "count": 3, "job_ids": [10, 11, 12], "warnings": []}
                )
            }
        ),
    )
    r = run(["submit", "-p", "demo", "--count", "3", "--", "echo", "{i}"])
    assert r.exit_code == 0
    assert [q.body["count"] for q in broker.requests] == [3]
    assert "Submitted array A9: 3 jobs (ids 10..12)" in r.stderr

    broker = use(monkeypatch, Broker(routes={("POST", "/submit"): ok({"id": 1})}))
    r = run(["submit", "-p", "demo", "--count", count, "--no-eta", "--", "echo", "hi"])
    assert broker.requests == [], "an out-of-range --count was submitted anyway"
    assert r.exit_code == 2
    assert "--count" in r.stderr


@pytest.mark.parametrize("timeout", ["-1", "nan", "inf"])
def test_ping_rejects_an_unusable_timeout_instead_of_blaming_the_broker(health_server, timeout):
    # Positive control: the same real broker, a sane timeout, is healthy.
    r = run(["ping", "--timeout", "5"])
    assert r.exit_code == 0
    assert "health:  ok\nversion: 9.9.9\n" in r.stdout
    assert r.stderr == ""
    assert health_server == ["/health"]

    r = run(["ping", f"--timeout={timeout}"])
    assert "unreachable" not in r.stdout + r.stderr, r.stderr
    assert r.exit_code == 2
    assert "Invalid value for '--timeout'" in r.stderr
    assert health_server == ["/health"], "a rejected flag must not reach the broker"


# --------------------------------------------------------------------------
# exit codes
# --------------------------------------------------------------------------


@pytest.mark.timeout(30)
@pytest.mark.xfail(
    strict=True,
    reason="`job status A<id> --watch` for an array the broker does not have polls "
    "forever; without --watch the same call exits 1 'no such array'",
)
def test_status_watch_on_unknown_array_exits_1_like_without_watch(monkeypatch):
    # Positive control 1: without --watch, an unknown array is exit 1 on stderr.
    use(monkeypatch, Broker(routes={("GET", "/jobs"): ok([])}))
    r = run(["status", "A9"])
    assert (r.exit_code, r.stdout, r.stderr) == (1, "", "\x1b[31mno such array: A9\x1b[0m\n")

    # Positive control 2: --watch on a real, finished array exits with its verdict.
    done = [{"id": 5, "state": "completed", "exit_code": 0, "array_index": 0}]
    use(monkeypatch, Broker(routes={("GET", "/jobs"): ok(done)}))
    r = run(["status", "A9", "--watch"])
    assert r.exit_code == 0
    assert "array A9  1 members  1/1 terminal" in r.stdout

    slept = _stop_after(monkeypatch, 3)
    broker = use(monkeypatch, Broker(routes={("GET", "/jobs"): ok([])}))
    try:
        r = run(["status", "A9", "--watch"])
    except _Looped:
        pytest.fail(
            f"--watch kept polling an array the broker says does not exist "
            f"({len(broker.requests)} fetches, slept {slept})"
        )
    assert r.exit_code == 1
    assert "no such array: A9" in r.stderr


def test_preempt_blockers_with_nothing_to_signal_exits_3_not_2(monkeypatch):
    """3 is the documented 'nothing to preempt'; 2 means the broker is down."""
    routes = {("POST", "/jobs/4/preempt-blockers"): ok({"signaled": None, "reason": "none"})}
    broker = use(monkeypatch, Broker(routes=routes))
    r = run(["preempt-blockers", "4"])
    assert r.exit_code == 3
    assert r.stdout == "\x1b[33mno blocker signaled: none\x1b[0m\n"
    assert broker.requests == [Request("POST", "/jobs/4/preempt-blockers", (("force", "false"),))]

    # Positive control: a signalled blocker is exit 0 with the body on stdout.
    signaled = {"signaled": 2, "reason": "lower priority"}
    use(monkeypatch, Broker(routes={("POST", "/jobs/4/preempt-blockers"): ok(signaled)}))
    r = run(["preempt-blockers", "4", "--force"])
    assert (r.exit_code, r.stdout, r.stderr) == (0, json.dumps(signaled) + "\n", "")


# --------------------------------------------------------------------------
# flag combinations refused before any request
# --------------------------------------------------------------------------


def test_retry_delay_without_retries_is_refused_before_submitting(monkeypatch):
    broker = use(monkeypatch, Broker(routes={("POST", "/submit"): ok({"id": 1})}))
    r = run(["submit", "-p", "demo", "--retry-delay", "5", "--", "true"])
    assert r.exit_code == 2
    assert "--retry-delay does nothing without --retries" in r.stderr
    assert r.stdout == ""
    assert broker.requests == []

    # Positive control: with --retries both reach the broker.
    r = run(
        ["submit", "-p", "demo", "--no-eta", "--retries", "2", "--retry-delay", "5", "--", "true"]
    )
    assert r.exit_code == 0
    assert [(q.body["max_retries"], q.body["retry_delay_s"]) for q in broker.requests] == [(2, 5)]


@pytest.mark.parametrize("flag", ["--wait", "--explain"])
def test_stdin_mode_refuses_wait_and_explain_before_reading_or_submitting(monkeypatch, flag):
    broker = use(
        monkeypatch, Broker(routes={("POST", "/submit"): [ok({"id": 21}), ok({"id": 22})]})
    )
    r = run(["submit", "-p", "demo", "--stdin", flag], input="echo a\n")
    assert (r.exit_code, r.stdout) == (2, "")
    assert r.stderr == "\x1b[31m--stdin doesn't support --wait/--explain\x1b[0m\n"
    assert broker.requests == []

    # Positive control: plain --stdin submits each non-comment line, ids on stdout.
    r = run(["submit", "-p", "demo", "--stdin"], input="echo a\n# skip\n\necho b\n")
    assert r.exit_code == 0
    assert r.stdout == "21\techo a\n22\techo b\n"
    assert "Submitted 2 jobs from stdin (ids 21..22)" in r.stderr
    assert [q.body["cmd"] for q in broker.requests] == [
        ["bash", "-c", "echo a"],
        ["bash", "-c", "echo b"],
    ]


@pytest.mark.parametrize(
    ("argv", "good", "message"),
    [
        (["graph", "--format", "svg"], ["graph", "--format", "dot"], "'ascii' or 'dot'"),
        (["audit", "--format", "xml"], ["audit", "--format", "json"], "'ascii' or 'json'"),
    ],
    ids=["graph", "audit"],
)
def test_unknown_format_is_a_usage_error_with_no_request(monkeypatch, argv, good, message):
    rows = {"/jobs": [], "/events": [{"event": "x", "ts": _now()}]}
    broker = use(
        monkeypatch,
        Broker(
            routes={("GET", "/jobs"): ok(rows["/jobs"]), ("GET", "/events"): ok(rows["/events"])}
        ),
    )
    r = run(argv)
    assert r.exit_code == 2
    assert r.stdout == ""
    assert message in r.stderr
    assert broker.requests == []

    # Positive control: a supported format renders on stdout, one request.
    r = run(good)
    assert r.exit_code == 0
    assert r.stderr == ""
    assert len(broker.requests) == 1
    if good[0] == "graph":
        assert r.stdout == "digraph jobs {\n" + '  node [shape=box, style="rounded,filled"];\n}\n'
    else:
        assert [json.loads(ln) for ln in r.stdout.splitlines()] == rows["/events"]


# --------------------------------------------------------------------------
# user-facing output
# --------------------------------------------------------------------------


def test_graph_draws_scheduling_timeout_as_a_failure(monkeypatch):
    jobs = [
        {"id": 1, "state": "failed", "project": "p", "cmd": ["a"], "submitted_at": _now()},
        {
            "id": 2,
            "state": "scheduling_timeout",
            "project": "p",
            "cmd": ["b"],
            "submitted_at": _now(),
        },
    ]
    use(monkeypatch, Broker(routes={("GET", "/jobs"): [ok(jobs), ok(jobs)]}))

    r = run(["graph"])
    assert r.exit_code == 0
    lines = r.stdout.splitlines()
    # Positive control: an ordinary failure gets the failure glyph.
    assert lines[0] == "[1 ✗ failed p] a"
    assert lines[1] != "[2 ? scheduling_timeout p] b", "drawn as an unknown state"
    assert lines[1] in {"[2 ✗ scheduling_timeout p] b", "[2 ⊘ scheduling_timeout p] b"}

    r = run(["graph", "--format", "dot"])
    colors = dict(re.findall(r"^  (\d+) \[label=.*, color=(\w+)\];$", r.stdout, re.M))
    assert colors["1"] == "red"  # positive control
    assert colors["2"] in {"red", "magenta"}


def test_list_marks_an_off_page_parent_from_its_own_state(monkeypatch):
    child = {
        "id": 5,
        "state": "queued",
        "project": "p",
        "cmd": ["c"],
        "depends_on": [4, 2, 3, 1],
    }
    on_page = {"id": 4, "state": "running", "project": "p", "cmd": ["r"], "depends_on": [2]}
    broker = use(
        monkeypatch,
        Broker(
            routes={
                ("GET", "/workers"): ok([{"host": "laptop", "state": "online"}]),
                ("GET", "/jobs"): ok([child, on_page]),
                ("GET", "/jobs/2"): ok({"id": 2, "state": "completed"}),
                ("GET", "/jobs/3"): ok({"id": 3, "state": "scheduling_timeout"}),
                ("GET", "/jobs/1"): ok({"detail": "no such job: 1"}, status=404),
            }
        ),
    )
    r = run(["list", "--state", "queued"])
    assert (r.exit_code, r.stderr) == (0, "")
    # On-page parent 4 from the page; 2 (shared by both rows) and 3 read once
    # each; 1 is gone (pruned).
    assert r.stdout.splitlines()[1:4] == [
        "  deps: 4⧖ 2✓ 3✗ 1?",
        "    4     running                     p  r",
        "  deps: 2✓",
    ]
    assert [q.path for q in broker.requests] == [
        "/workers",
        "/jobs",
        "/jobs/2",
        "/jobs/3",
        "/jobs/1",
    ]

    # A refusal other than 404 is not swallowed into a '?': it reaches main()'s
    # broker-error boundary like any other refused read.
    use(
        monkeypatch,
        Broker(
            routes={
                ("GET", "/workers"): ok([{"host": "laptop", "state": "online"}]),
                ("GET", "/jobs"): ok([{**child, "depends_on": [1]}]),
                ("GET", "/jobs/1"): ok({"detail": "bad token"}, status=401),
            }
        ),
    )
    with pytest.raises(BrokerRefusal) as refused:
        run(["list"])
    assert (refused.value.status_code, refused.value.detail) == (401, "bad token")


@pytest.mark.xfail(
    strict=True,
    reason="`job fleet status` against a broker whose /health has no version exits 2 as a "
    "usage error telling the user to 'pass --version', an option fleet status does not have",
)
def test_fleet_status_advice_names_only_options_fleet_status_accepts(monkeypatch):
    worker = {
        "host": "h1",
        "version": "0.5.70",
        "state": "online",
        "running": 0,
        "max_concurrent": 1,
    }
    routes = {("GET", "/health"): ok({"version": "0.5.70"}), ("GET", "/workers"): ok([worker])}
    use(monkeypatch, Broker(routes=routes))
    # Positive control: with a version, status prints the fleet and exits 0.
    r = run(["fleet", "status"])
    assert (r.exit_code, r.stderr) == (0, "")
    assert r.stdout == "broker: 0.5.70\nh1: 0.5.70  state=online  running=0/1\n"

    broker = use(monkeypatch, Broker(routes={("GET", "/health"): ok({"status": "ok"})}))
    r = run(["fleet", "status"])
    assert r.exit_code != 0  # a broker that will not say its version is still a failure
    assert broker.requests == [Request("GET", "/health")]
    # --help is Click's own option, added outside `params`; "Try ... --help" is fine.
    accepted = {opt for p in _command("fleet", "status").params for opt in p.opts} | {"--help"}
    named = set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", r.stdout + r.stderr))
    assert named <= accepted, (
        f"advice names {sorted(named - accepted)}; accepted: {sorted(accepted)}"
    )


_FAKE_SSH = """#!/bin/sh
printf '%s\\n' "$@" > "$(dirname "$0")/argv"
cat > /dev/null
exit "$FAKE_SSH_RC"
"""


@pytest.fixture
def fake_ssh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An `ssh` on PATH that records its argv, drains stdin and exits $FAKE_SSH_RC."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    ssh = bindir / "ssh"
    ssh.write_text(_FAKE_SSH)
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("JOBD_API_TOKEN", raising=False)
    return bindir / "argv"


@pytest.mark.xfail(
    strict=True,
    reason="`job fleet add` prints 'bootstrap on <target> failed (ssh exit N)' on stdout, "
    "not stderr, so `job fleet add h > log` hides the failure",
)
def test_fleet_add_reports_an_ssh_failure_on_stderr(monkeypatch, fake_ssh):
    routes = {("GET", "/health"): [ok({"version": "0.5.70"}), ok({"version": "0.5.70"})]}
    use(monkeypatch, Broker(routes=routes))

    # Positive control: ssh succeeds; the --no-systemd hint is ordinary stdout.
    monkeypatch.setenv("FAKE_SSH_RC", "0")
    r = run(["fleet", "add", "me@box", "--no-systemd"])
    assert r.exit_code == 0
    assert fake_ssh.read_text() == "me@box\nbash -s\n"
    assert "fleet add: installed without systemd units." in r.stdout
    assert r.stderr == ""

    monkeypatch.setenv("FAKE_SSH_RC", "255")
    r = run(["fleet", "add", "me@box", "--no-systemd"])
    assert r.exit_code == 1
    assert "fleet add: bootstrap on me@box failed (ssh exit 255)" in r.stderr
    assert "failed" not in r.stdout
