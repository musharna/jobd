"""Command paths of `job_cli/cli.py` that no test drove: what each one sends to
the broker and what it prints, compared whole.

Every command runs through Typer against a real `JobdClient` over a scripted
transport (tests/unit/cli_rig.py): a request the script does not name fails the
test, so each test also pins the exact request. Where a command can refuse or
fail, the same test runs the path that succeeds.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import httpx
import pytest

import job_cli.cli as cli_mod
from tests.unit.cli_rig import (
    BROKER,
    Broker,
    Request,
    cyan,
    ok,
    red,
    run,
    use,
    yellow,
)

RESET = "\x1b[0m"


def plain(text: str) -> str:
    return f"{text}{RESET}"


HEALTHY = {("GET", "/workers"): ok([{"host": "a", "state": "online"}])}


def sse(*events: tuple[str, str]) -> httpx.Response:
    # One `data:` line per line of the data, as sse-starlette writes it.
    body = "".join(
        f"event: {name}\n" + "".join(f"data: {part}\n" for part in data.split("\n")) + "\n"
        for name, data in events
    )
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


# --- job submit -----------------------------------------------------------------


def test_submit_sends_every_option_it_was_given_and_nothing_it_was_not(monkeypatch) -> None:
    broker = use(monkeypatch, Broker({("POST", "/submit"): [ok({"id": 5}), ok({"id": 6})]}))
    monkeypatch.delenv("CLAUDE_SESSION_ID", raising=False)
    r = run(["submit", "-p", "p", "--cwd", "/tmp", "--no-eta", "--", "python", "t.py"])
    assert (r.exit_code, r.stdout, r.stderr) == (0, '{"id": 5}\n', "")

    monkeypatch.setenv("CLAUDE_SESSION_ID", "sess-1")
    r = run(
        [
            "submit", "-p", "p", "--cwd", "/tmp", "--no-eta",
            "--profile", "big", "--host", "h1", "--priority-delta", "-3", "--no-preemptible",
            "--needs", "cuda-8gb", "--needs", "nvme", "--arch", "x86_64", "--os", "linux",
            "--gpu", "--idempotent", "--depends-on", "4", "--depends-on", "5",
            "--depends-on-any-exit", "--max-wall", "3600", "--idle-timeout", "600",
            "--checkpoint-grace", "30", "--scheduling-timeout-s", "120",
            "--retries", "2", "--retry-delay", "10", "--vram-required", "7.5",
            "--", "python", "t.py",
        ]
    )  # fmt: skip
    assert (r.exit_code, r.stdout, r.stderr) == (0, '{"id": 6}\n', "")
    bare = {
        "cmd": ["python", "t.py"],
        "cwd": "/tmp",
        "project": "p",
        "profile": None,
        "host_pin": "any",
        "priority_delta": 0,
        "session_id": None,
        "submitted_via": "cli",
    }
    assert [q.body for q in broker.requests] == [
        bare,
        {
            **bare,
            "profile": "big",
            "host_pin": "h1",
            "priority_delta": -3,
            "session_id": "sess-1",
            "preemptible": False,
            "requires": {
                "arch": "x86_64",
                "os": "linux",
                "gpu": True,
                "needs": ["cuda-8gb", "nvme"],
                "idempotent": True,
            },
            "depends_on": [4, 5],
            "depends_on_any_exit": True,
            "max_wall_s": 3600,
            "idle_timeout_s": 600,
            "checkpoint_grace_s": 30,
            "scheduling_timeout_s": 120,
            "max_retries": 2,
            "retry_delay_s": 10,
            "vram_gb": 7.5,
        },
    ]


def test_a_retry_delay_without_retries_is_refused_before_anything_is_sent(monkeypatch) -> None:
    broker = use(monkeypatch, Broker({("POST", "/submit"): ok({"id": 5})}))
    base = ["submit", "-p", "p", "--cwd", "/tmp", "--no-eta", "--retry-delay", "5"]
    r = run([*base, "--", "true"])
    assert r.exit_code == 2
    assert "--retry-delay does nothing without --retries" in r.stderr
    assert broker.requests == []
    r = run([*base, "--retries", "1", "--", "true"])
    assert r.exit_code == 0, r.stderr
    assert (broker.requests[0].body["max_retries"], broker.requests[0].body["retry_delay_s"]) == (
        1,
        5,
    )


def test_an_array_submit_prints_its_summary_warnings_and_vram_history(monkeypatch) -> None:
    resp = {
        "array_id": 3,
        "count": 2,
        "job_ids": [8, 9],
        "warnings": ["no worker has cuda-24gb"],
        "vram_history": "project p: last 2 GPU jobs peaked at 9 GB",
    }
    use(monkeypatch, Broker({("POST", "/submit"): ok(resp)}))
    r = run(["submit", "-p", "p", "--cwd", "/tmp", "-n", "2", "--", "echo", "{i}"])
    assert (r.exit_code, r.stdout) == (0, json.dumps(resp) + "\n")
    assert r.stderr == (
        plain("Submitted array A3: 2 jobs (ids 8..9)")
        + "\n"
        + yellow("  ⚠ no worker has cuda-24gb")
        + "\n"
        + "  project p: last 2 GPU jobs peaked at 9 GB\n"
    )


@pytest.mark.parametrize(
    ("terminal", "status"),
    [({"state": "completed", "exit_code": 0}, 0), ({"state": "failed", "exit_code": 3}, 3)],
)
def test_submit_wait_streams_the_log_and_exits_with_the_jobs_status(
    monkeypatch, terminal, status
) -> None:
    broker = use(
        monkeypatch,
        Broker(
            {
                ("POST", "/submit"): ok({"id": 5}),
                ("GET", "/wait/5"): sse(("log", "hello\n"), ("terminal", json.dumps(terminal))),
            }
        ),
    )
    r = run(["submit", "-p", "p", "--cwd", "/tmp", "--no-eta", "--wait", "--", "true"])
    assert (r.exit_code, r.stdout) == (status, '{"id": 5}\nhello\n')
    assert r.stderr == f"[terminal] {terminal}\n"
    assert [(q.method, q.path) for q in broker.requests] == [
        ("POST", "/submit"),
        ("GET", "/wait/5"),
    ]


# --- job list -------------------------------------------------------------------


def test_list_forwards_its_filters_and_prints_warnings_and_etas(monkeypatch) -> None:
    job = {
        "id": 12,
        "state": "queued",
        "project": "p",
        "cmd": ["python", "t.py"],
        "warning": "no eligible worker",
        "eta_p50_s": 600,
        "eta_p90_s": 900,
        "eta_start_p50_s": 60,
        "eta_basis": "history-N=7",
    }
    # A total the broker garbled is not a number: fall back to what came back.
    broker = use(
        monkeypatch,
        Broker({**HEALTHY, ("GET", "/jobs"): ok([job], headers={"X-Total-Count": "lots"})}),
    )
    r = run(["list", "--state", "queued", "--project", "p", "--warnings", "-n", "5"])
    assert (r.exit_code, r.stderr) == (0, "")
    assert r.stdout == (
        "   12      queued                     p  python t.py\n"
        + yellow("  ⚠ no eligible worker")
        + "\n"
        + "  eta: start in ~1m · projected wall ~10m (p90 ~15m) · finish in ~11m\n"
        + "  eta_basis: history-N=7\n"
    )
    assert broker.requests[-1] == Request(
        "GET",
        "/jobs",
        (("state_filter", "queued"), ("project", "p"), ("warnings_only", "true"), ("limit", "5")),
    )


def test_list_says_how_many_it_withheld_when_the_total_is_larger(monkeypatch) -> None:
    job = {"id": 1, "state": "completed", "project": "p", "cmd": ["true"]}
    use(
        monkeypatch,
        Broker({**HEALTHY, ("GET", "/jobs"): ok([job], headers={"X-Total-Count": "9"})}),
    )
    r = run(["list", "-n", "1"])
    assert r.stdout.endswith(
        cyan("… showing 1 of 9 — use --limit N, or --all for everything") + "\n"
    )
    # Positive control: an exact total withholds nothing and says nothing.
    use(
        monkeypatch,
        Broker({**HEALTHY, ("GET", "/jobs"): ok([job], headers={"X-Total-Count": "1"})}),
    )
    assert "showing" not in run(["list", "-n", "1"]).stdout


# --- job status -----------------------------------------------------------------


def test_status_of_an_array_token_reads_the_array(monkeypatch) -> None:
    member = {"id": 8, "state": "completed", "exit_code": 0, "array_index": 0}
    broker = use(monkeypatch, Broker({("GET", "/jobs"): ok([member])}))
    r = run(["status", "A7"])
    assert (r.exit_code, r.stderr) == (0, "")
    assert r.stdout.startswith("array A7  1 members  1/1 terminal\n")
    assert broker.requests == [Request("GET", "/jobs", (("array_id", "7"),))]


def test_ctrl_c_during_a_single_job_watch_exits_130(monkeypatch) -> None:
    job = {
        "id": 5, "state": "running", "project": "p", "priority": 50, "host_pin": "any",
        "cmd": ["true"],
    }  # fmt: skip
    use(monkeypatch, Broker({("GET", "/jobs/5"): ok(job)}))

    def interrupted(seconds: float) -> None:
        assert seconds == 2.0
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_mod.time, "sleep", interrupted)
    r = run(["status", "5", "--watch"])
    assert r.exit_code == 130
    assert "job 5  state=running" in r.stdout


# --- job preempt-blockers -------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (ok({"detail": "job 5 is not queued"}, 409), (1, "", red("refused (409): job 5 is not queued") + "\n")),
        (ok({"signaled": None, "reason": "no candidate"}), (3, yellow("no blocker signaled: no candidate") + "\n", "")),
        (ok({"signaled": 9, "reason": "lower priority"}), (0, '{"signaled": 9, "reason": "lower priority"}\n', "")),
    ],
)  # fmt: skip
def test_preempt_blockers_tells_a_refusal_from_nothing_to_do_from_a_signal(
    monkeypatch, reply, expected
) -> None:
    broker = use(monkeypatch, Broker({("POST", "/jobs/5/preempt-blockers"): reply}))
    r = run(["preempt-blockers", "5", "--force"])
    assert (r.exit_code, r.stdout, r.stderr) == expected
    assert broker.requests[0].query == (("force", "true"),)


# --- job logs -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "stdout", "stderr"),
    [
        (
            {"size_bytes": 0, "pruned": True, "pruned_at": "2026-12-01T10:00:00Z"},
            yellow("[log for job 5 was pruned by retention on 2026-12-01; the job record is "
                   "still available via `job status 5`]") + "\n",
            "",
        ),
        (
            {"size_bytes": 0, "pruned": True, "pruned_at": None},
            yellow("[log for job 5 was pruned by retention; the job record is still "
                   "available via `job status 5`]") + "\n",
            "",
        ),
        ({"size_bytes": 0, "pruned": False}, yellow("[no log captured for job 5]") + "\n", ""),
        (
            {"size_bytes": 10, "returned_bytes": 3, "truncated": True, "tail": "abc"},
            "abc",
            yellow("[truncated: showing last 3 of 10 bytes]") + "\n",
        ),
        ({"size_bytes": 3, "returned_bytes": 3, "truncated": False, "tail": "abc"}, "abc", ""),
    ],
)  # fmt: skip
def test_logs_tells_a_pruned_log_from_an_empty_one_and_marks_a_cut(
    monkeypatch, body, stdout, stderr
) -> None:
    broker = use(monkeypatch, Broker({("GET", "/jobs/5/output"): ok(body)}))
    r = run(["logs", "5", "--tail", "3"])
    assert (r.exit_code, r.stdout, r.stderr) == (0, stdout, stderr)
    assert broker.requests[0].query == (("tail", "3"),)


# --- job gpu-holders / classify / projects list ----------------------------------


def test_gpu_holders_only_unknown_drops_the_holders_the_broker_knows(monkeypatch) -> None:
    rows = [{"pid": 1, "known": True}, {"pid": 2, "known": False}, {"pid": 3}]
    use(monkeypatch, Broker({("GET", "/gpu-holders"): ok(rows)}))
    assert run(["gpu-holders"]).stdout == json.dumps(rows) + "\n"
    assert run(["gpu-holders", "--only-unknown"]).stdout == json.dumps(rows[1:]) + "\n"


def test_classify_prints_the_brokers_verdict_indented(monkeypatch) -> None:
    verdict = {"rule": "train", "profile": "gpu-large"}
    broker = use(monkeypatch, Broker({("POST", "/classify"): ok(verdict)}))
    r = run(["classify", "python train.py"])
    assert (r.exit_code, r.stdout) == (0, json.dumps(verdict, indent=2) + "\n")
    assert broker.requests[0].body == {"cmd": "python train.py"}


def test_projects_list_prints_defaults_and_roots_highest_priority_first(monkeypatch) -> None:
    projects = {
        "beta": 40,
        "gamma": {"priority": 50, "defaults": {"requires": {"gpu": False, "needs": []}}},
        "delta": {"priority": 60, "defaults": {"requires": {"gpu": False, "needs": ["nvme"]}}},
        "alpha": {
            "priority": 70,
            "defaults": {
                "host_pin": "gpu1",
                "max_wall_s": 3600,
                "idle_timeout_s": 60,
                "checkpoint_grace_s": 30,
                "preemptible": False,
                "requires": {"gpu": True, "needs": ["cuda-8gb"]},
            },
            "roots": ["/srv/a", "/srv/b"],
        },
    }
    use(monkeypatch, Broker({("GET", "/projects"): ok(projects)}))
    r = run(["projects", "list"])
    assert (r.exit_code, r.stderr) == (0, "")
    assert r.stdout.splitlines() == [
        f"{'alpha':>30}   70  defaults: host=gpu1 max_wall=3600s idle=60s ckpt_grace=30s "
        "preemptible=false gpu needs=['cuda-8gb']  roots=/srv/a,/srv/b",
        f"{'delta':>30}   60  defaults: needs=['nvme']",
        f"{'gamma':>30}   50",
        f"{'beta':>30}   40",
    ]


# --- job ping -------------------------------------------------------------------


def _ping_json(monkeypatch, reply) -> tuple[int, dict]:
    broker = Broker({("GET", "/health"): reply})
    monkeypatch.setattr(cli_mod, "JobdClient", lambda **kw: broker.client())
    monkeypatch.setattr(cli_mod, "BASE", BROKER)
    r = run(["ping", "--json"])
    result = json.loads(r.stdout)
    del result["latency_ms"]
    return r.exit_code, result


@pytest.mark.parametrize(
    ("reply", "kind", "hint", "error"),
    [
        (
            ok({"detail": "boom"}, 503),
            "server_error",
            "the broker answered, so the network path and the process are both fine — "
            "this is a fault inside the broker; check its logs",
            'broker error: broker 503: {"detail":"boom"}',
        ),
        (
            ok({"detail": "bad token"}, 401),
            "refusal",
            "the broker answered and rejected the credential, so it is running and "
            "reachable — set JOBD_API_TOKEN to the token the broker was started with",
            "broker error: broker 401",
        ),
        (
            ok({"detail": "not found"}, 404),
            "refusal",
            "the broker answered and refused the request",
            "broker error: broker 404",
        ),
        (
            httpx.Response(200, text="<html>hi</html>"),
            None,
            None,
            "JSONDecodeError: Expecting value: line 1 column 1 (char 0)",
        ),
    ],
)
def test_ping_says_the_broker_answered_whenever_it_did(monkeypatch, reply, kind, hint, error):
    code, result = _ping_json(monkeypatch, reply)
    assert (code, result) == (
        2,
        {
            "broker": BROKER,
            "reachable": True,
            "healthy": False,
            "version": None,
            "error": error,
            "kind": kind,
            "hint": hint,
        },
    )
    # Positive control: the broker's own answer is healthy.
    code, result = _ping_json(monkeypatch, ok({"status": "ok", "version": "1.2"}))
    assert (code, result["healthy"], result["version"], result["error"]) == (0, True, "1.2", None)


# --- job graph ------------------------------------------------------------------


def test_graph_refuses_an_unknown_format_and_forwards_its_filters(monkeypatch) -> None:
    broker = use(monkeypatch, Broker({("GET", "/jobs"): ok([])}))
    r = run(["graph", "--format", "svg"])
    assert r.exit_code == 2
    assert "--format must be 'ascii' or 'dot'" in r.stderr
    assert broker.requests == []
    r = run(["graph", "--project", "p", "--state", "failed"])
    assert (r.exit_code, r.stdout) == (0, "(no jobs in window)\n")
    assert broker.requests == [
        Request("GET", "/jobs", (("project", "p"), ("state_filter", "failed")))
    ]


# --- the module as a program ------------------------------------------------------


def test_the_module_runs_as_a_program() -> None:
    """`python -m job_cli.cli`, a real interpreter: the `__main__` guard calls
    main(), which needs no broker for --version."""
    env = {k: v for k, v in os.environ.items() if k != "JOBD_URL"}
    done = subprocess.run(  # noqa: S603 - fixed argv, this interpreter
        [sys.executable, "-m", "job_cli.cli", "--version"],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
        check=False,
    )
    assert (done.returncode, done.stdout, done.stderr) == (
        0,
        f"job (jobd) {cli_mod.__version__}\n",
        "",
    )
