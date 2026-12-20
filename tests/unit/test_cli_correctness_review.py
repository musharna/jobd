"""Regressions from a correctness review of `job_cli/cli.py`.

Each test drives the real `JobdClient` over a scripted transport
(tests/unit/cli_rig.py), because two of these bugs lived in the gap between
what a hand-written fake client returned and what the real one does: the real
client RAISES on a 4xx or 5xx, where the fake returned the response.

- `job submit --stdin`: a broker refusal or outage part-way through a batch
  escaped the loop as an exception, so the account of what had landed and what
  was skipped, which the loop exists to print, was never printed.
- `job submit -n 0` (or any count below 1) submitted one ordinary job: the
  count was dropped instead of being refused.
- `job graph`: a dependency chain deeper than Python's recursion limit died
  with RecursionError.
- `exit_for`: a negative exit code whose shell status is a multiple of 256
  (-128, -384, ...) mapped a failed job to exit 0.
- `job ping`: a /health answer that is JSON but not an object (a list, a
  number) escaped as AttributeError; `--timeout nan|inf|-1|0` reported the
  broker unreachable without asking it anything.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager

import httpx
import pytest
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from jobd.client import _UNREACHABLE_HINTS, JobdClient
from jobd.models import TERMINAL_STATES
from tests.unit.cli_rig import (
    BROKER,
    RED,
    TERMINAL,
    Broker,
    ok,
    pinned_terminal,
    red,
    run,
    use,
    yellow,
)

RESET = "\x1b[0m"


def plain(text: str) -> str:
    """What `typer.secho` writes for an unstyled line with colour on."""
    return f"{text}{RESET}"


@contextmanager
def _isolated(stdin: str) -> Iterator:
    with pinned_terminal(), CliRunner().isolation(input=stdin, color=True, env=TERMINAL) as io:
        yield io


def main_with_stdin(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], stdin: str
) -> tuple[int, str, str]:
    """The real entry point, `main()`, so its broker-error boundary runs too."""
    monkeypatch.setattr(sys, "argv", ["job", *argv])
    with _isolated(stdin) as (out, err, _):
        with pytest.raises(SystemExit) as e:
            cli_mod.main()
        return e.value.code, out.getvalue().decode(), err.getvalue().decode()


# --- job submit --stdin ------------------------------------------------------

STDIN = "echo a\necho b\necho c\n"
BATCH = ["submit", "-p", "proj", "--cwd", "/tmp", "--stdin"]


def _batch(monkeypatch: pytest.MonkeyPatch, *replies) -> tuple[int, str, str, list[str]]:
    broker = use(monkeypatch, Broker({("POST", "/submit"): list(replies)}))
    code, out, err = main_with_stdin(monkeypatch, BATCH, STDIN)
    sent = [r.body["cmd"][2] for r in broker.requests]
    return code, out, err, sent


def test_a_stdin_batch_that_lands_whole_reports_its_ids(monkeypatch) -> None:
    # Positive control for the three below: the same batch, every line accepted.
    got = _batch(monkeypatch, ok({"id": 101}), ok({"id": 102}), ok({"id": 103}))
    assert got == (
        0,
        "101\techo a\n102\techo b\n103\techo c\n",
        plain("Submitted 3 jobs from stdin (ids 101..103)") + "\n",
        ["echo a", "echo b", "echo c"],
    )


def test_a_refusal_mid_batch_says_what_landed_and_what_was_skipped(monkeypatch) -> None:
    got = _batch(monkeypatch, ok({"id": 101}), ok({"detail": "project not registered"}, 400))
    assert got == (
        1,
        "101\techo a\n",
        # The broker's reason is on the line it refused; the batch is a 4xx's exit 1.
        red("submit failed for 'echo b': project not registered")
        + "\n"
        + plain("Submitted 1 jobs from stdin (ids 101)")
        + "\n"
        + red("Stopped at a failing line; 1 later line(s) not submitted.")
        + "\n",
        # It stopped: the third line was never sent.
        ["echo a", "echo b"],
    )


def test_a_server_error_mid_batch_is_accounted_for_and_exits_2(monkeypatch) -> None:
    got = _batch(monkeypatch, ok({"id": 101}), ok({"detail": "db locked"}, 503))
    assert got == (
        2,
        "101\techo a\n",
        red("submit failed for 'echo b'")
        + "\n"
        + plain("Submitted 1 jobs from stdin (ids 101)")
        + "\n"
        + red("Stopped at a failing line; 1 later line(s) not submitted.")
        + "\n"
        + red(f'broker error (503) at {BROKER}: broker 503: {{"detail":"db locked"}}')
        + "\n",
        ["echo a", "echo b"],
    )


def test_a_broker_lost_mid_batch_is_accounted_for_and_keeps_its_hint(monkeypatch) -> None:
    lost = httpx.ConnectError("[Errno 111] Connection refused")
    got = _batch(monkeypatch, ok({"id": 101}), ok({"id": 102}), lost)
    assert got == (
        2,
        "101\techo a\n102\techo b\n",
        red("submit failed for 'echo c'")
        + "\n"
        + plain("Submitted 2 jobs from stdin (ids 101..102)")
        + "\n"
        + red("Stopped at a failing line; 0 later line(s) not submitted.")
        + "\n"
        + red(
            f"broker unreachable at {BROKER}: ConnectError: [Errno 111] Connection refused "
            f"(JOBD_URL={BROKER})"
        )
        + "\n"
        + red("  " + _UNREACHABLE_HINTS["refused"])
        + "\n",
        ["echo a", "echo b", "echo c"],
    )


def test_a_refusal_of_the_first_line_says_nothing_landed(monkeypatch) -> None:
    got = _batch(monkeypatch, ok({"detail": "admission blocked"}, 409))
    assert got == (
        1,
        "",
        red("submit failed for 'echo a': admission blocked")
        + "\n"
        + red("Stopped at a failing line; 2 later line(s) not submitted.")
        + "\n",
        ["echo a"],
    )


def test_a_real_broker_refusing_a_line_mid_batch_is_accounted_for(client, monkeypatch) -> None:
    """The in-process broker (tests/conftest.py), not a script: its own validator
    refuses a command holding a NUL byte with a 422, raised by the real client."""

    class _Shared(JobdClient):
        def __exit__(self, *a) -> None:  # the TestClient outlives the command
            pass

    def make() -> JobdClient:
        c = _Shared(base_url="http://testserver")
        c._client = client
        return c

    monkeypatch.setattr(cli_mod, "_client", make)
    argv = ["submit", "-p", "project-a", "--cwd", "/tmp", "--stdin"]
    code, out, err = main_with_stdin(monkeypatch, argv, "echo a\necho \x00b\necho c\n")

    [landed] = client.get("/jobs").json()
    assert landed["cmd"] == ["bash", "-c", "echo a"]
    assert code == 1
    assert out == f"{landed['id']}\techo a\n"
    failed, reason = err.split("\n", 1)[0], RED + "submit failed for 'echo \\x00b': "
    assert failed.startswith(reason) and "NUL" in failed, failed
    assert err == failed + "\n" + (
        plain(f"Submitted 1 jobs from stdin (ids {landed['id']})")
        + "\n"
        + red("Stopped at a failing line; 1 later line(s) not submitted.")
        + "\n"
    )
    # Positive control: the same broker takes a clean batch whole.
    code, out, err = main_with_stdin(monkeypatch, argv, "echo d\necho e\n")
    assert code == 0, err
    assert [j["cmd"][2] for j in client.get("/jobs").json()] == ["echo e", "echo d", "echo a"]


def test_a_2xx_with_no_job_id_still_stops_the_batch_with_exit_1(monkeypatch) -> None:
    # A JSON answer that is not an object (a proxy's list) is not a job id either.
    got = _batch(monkeypatch, ok({"id": 101}), ok(["not", "a", "job"]))
    assert got == (
        1,
        "101\techo a\n",
        red("""submit failed for 'echo b': ["not","a","job"]""")
        + "\n"
        + plain("Submitted 1 jobs from stdin (ids 101)")
        + "\n"
        + red("Stopped at a failing line; 1 later line(s) not submitted.")
        + "\n",
        ["echo a", "echo b"],
    )


# --- job submit --count -------------------------------------------------------

SUBMIT = ["submit", "-p", "p", "--cwd", "/tmp", "--no-eta"]


@pytest.mark.parametrize("count", ["0", "-1", "-1000"])
def test_a_count_below_one_is_refused_not_submitted_as_one_job(monkeypatch, count) -> None:
    broker = use(monkeypatch, Broker({("POST", "/submit"): ok({"id": 7})}))
    r = run([*SUBMIT, "--count", count, "--", "echo", "{i}"])
    assert r.exit_code == 2, (r.stdout, r.stderr)
    assert "Invalid value for '--count'" in r.stderr
    assert broker.requests == []
    # Positive controls: 1 is an ordinary job (no count sent), 2 is an array.
    r = run([*SUBMIT, "--count", "1", "--", "echo", "{i}"])
    assert r.exit_code == 0, (r.stdout, r.stderr)
    assert "count" not in broker.requests[-1].body
    broker.routes[("POST", "/submit")] = ok(
        {"array_id": 3, "count": 2, "job_ids": [8, 9], "warnings": []}
    )
    r = run([*SUBMIT, "--count", "2", "--", "echo", "{i}"])
    assert r.exit_code == 0, (r.stdout, r.stderr)
    assert broker.requests[-1].body["count"] == 2


# --- job submit from a deleted directory ---------------------------------------


@pytest.mark.parametrize("extra", [[], ["--stdin"]])
def test_submit_from_a_deleted_directory_says_so_instead_of_a_traceback(
    monkeypatch, tmp_path, extra
) -> None:
    broker = use(monkeypatch, Broker({("POST", "/submit"): ok({"id": 7})}))
    gone = tmp_path / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()  # a real directory removed from under the process, as `rm -rf .` does
    cmd = [] if extra else ["--", "true"]
    stdin = "true\n" if extra else None
    r = run(["submit", "-p", "p", "--no-eta", *extra, *cmd], input=stdin)
    assert (r.exit_code, r.stdout, r.stderr) == (
        2,
        "",
        red("the current directory no longer exists; cd to one that does, or pass --cwd") + "\n",
    )
    assert broker.requests == []
    # Positive control: an explicit --cwd needs no current directory.
    r = run(["submit", "-p", "p", "--no-eta", "--cwd", "/tmp", *extra, *cmd], input=stdin)
    assert r.exit_code == 0, r.stderr
    assert broker.requests[0].body["cwd"] == "/tmp"


def test_submit_defaults_cwd_to_the_current_directory(monkeypatch, tmp_path) -> None:
    broker = use(monkeypatch, Broker({("POST", "/submit"): ok({"id": 7})}))
    monkeypatch.chdir(tmp_path)
    assert run(["submit", "-p", "p", "--no-eta", "--", "true"]).exit_code == 0
    assert broker.requests[0].body["cwd"] == str(tmp_path)


# --- job graph ----------------------------------------------------------------


def _chain(n: int) -> list[dict]:
    return [
        {
            "id": i,
            "state": "completed",
            "project": "p",
            "cmd": ["step", str(i)],
            "depends_on": [i - 1] if i > 1 else [],
        }
        for i in range(1, n + 1)
    ]


def test_a_dependency_chain_deeper_than_the_recursion_limit_is_drawn() -> None:
    n = sys.getrecursionlimit() + 500
    out = cli_mod._render_ascii(_chain(n), set())
    lines = out.splitlines()
    assert len(lines) == n
    for depth, line in enumerate(lines):
        i = depth + 1
        assert line == "  " * depth + f"[{i} ✓ completed p] step {i}"
    # Positive control: a short chain is the same shape.
    assert cli_mod._render_ascii(_chain(2), set()) == (
        "[1 ✓ completed p] step 1\n  [2 ✓ completed p] step 2\n"
    )


# --- exit_for -----------------------------------------------------------------


@pytest.mark.parametrize("exit_code", [-128, -384, -128 - 256 * 1000])
@pytest.mark.parametrize("state", sorted(TERMINAL_STATES))
def test_a_negative_code_whose_shell_status_wraps_to_zero_is_not_success(state, exit_code):
    status = cli_mod.exit_for(state, exit_code)
    assert status % 256 != 0, (state, exit_code, status)
    # Positive control: a real signal death keeps the shell's 128+N.
    assert cli_mod.exit_for(state, -15) == 143


# --- job ping -----------------------------------------------------------------


def _ping(monkeypatch, reply, *args: str) -> tuple[int, str, str, list]:
    broker = Broker({("GET", "/health"): reply})
    made: list[dict] = []

    def client(**kwargs):
        made.append(kwargs)
        return broker.client()

    monkeypatch.setattr(cli_mod, "JobdClient", client)
    monkeypatch.setattr(cli_mod, "BASE", BROKER)
    r = run(["ping", *args])
    return r.exit_code, r.stdout, r.stderr, made


@pytest.mark.parametrize("payload", [["ok"], 5, "ok", True])
def test_a_health_answer_that_is_not_an_object_is_unhealthy_not_a_crash(monkeypatch, payload):
    code, out, err, _ = _ping(monkeypatch, ok(payload))
    assert code == 2
    assert out.startswith(f"broker:  {BROKER}\nlatency: ")
    assert err.startswith(yellow("health:  reachable, but not healthy") + "\n")
    assert f"error:   /health answered {json.dumps(payload)}, not a JSON object" in err
    code, out, err, _ = _ping(monkeypatch, ok(payload), "--json")
    result = json.loads(out)
    assert code == 2
    assert (result["reachable"], result["healthy"], result["version"]) == (True, False, None)
    # Positive control: the object a broker sends is healthy.
    code, out, err, _ = _ping(monkeypatch, ok({"status": "ok", "version": "9.9"}))
    assert (code, err) == (0, "")
    assert "health:  ok\nversion: 9.9\n" in out


@pytest.mark.parametrize("timeout", ["nan", "inf", "-1", "0"])
def test_a_ping_timeout_that_is_not_a_positive_number_is_a_usage_error(monkeypatch, timeout):
    code, out, err, made = _ping(monkeypatch, ok({"status": "ok"}), f"--timeout={timeout}")
    assert code == 2
    assert "Invalid value for '--timeout'" in err
    assert "unreachable" not in out + err
    assert made == []  # no client was built, so nothing was asked
    # Positive control: a positive timeout is the client's connect and read timeout.
    code, out, err, made = _ping(monkeypatch, ok({"status": "ok"}), "--timeout=0.5")
    assert code == 0, err
    assert made == [{"base_url": BROKER, "timeout": (0.5, 0.5)}]
