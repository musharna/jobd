"""The CLI's number options take finite numbers, and --interval no negative one.

Click reads `inf`, `nan` and `-1` as floats, so before this each reached code
that could not use it and escaped as a traceback (found by
tests/property/test_entrypoint_fuzz.py):

- `job submit --vram-required inf` and `job adopt --vram-gb nan`: the request
  body could not be written as JSON (`ValueError: Out of range float values`);
- `job status N --watch --interval nan|-1|inf`: `time.sleep` raised after the
  first redraw (`ValueError` / `OverflowError`).

The client is real (a `JobdClient` over an httpx mock transport), so the body
is encoded exactly as it is against a broker. The terminal is pinned as the
other CLI tests pin it (tests/unit/cli_rig.py): on a GitHub runner Typer forces
a colour terminal at import, which splits the usage error with ANSI codes.
"""

from __future__ import annotations

import json
import os

import httpx
import pytest
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from jobd.client import JobdClient
from tests.unit.cli_rig import TERMINAL, pinned_terminal


def invoke(args: list[str]):
    with pinned_terminal():
        return CliRunner().invoke(cli_mod.app, args, env=TERMINAL)


@pytest.fixture
def sent(monkeypatch) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/jobs/5":
            # Running at the first poll, so --watch sleeps once before the next.
            polls = sum(r.url.path == "/jobs/5" for r in requests)
            state = "running" if polls == 1 else "completed"
            return httpx.Response(200, json={"id": 5, "state": state, "exit_code": 0})
        return httpx.Response(200, json={"id": 1, "state": "queued"})

    def client() -> JobdClient:
        c = JobdClient(base_url="http://broker.test")
        c._client = httpx.Client(transport=httpx.MockTransport(handler))
        return c

    monkeypatch.setattr(cli_mod, "_client", client)
    monkeypatch.setattr(cli_mod, "_render_status", lambda j: f"job {j['id']} {j['state']}")
    return requests


def _usage_error(r, option: str, value: str) -> None:
    assert r.exit_code == 2, r.output
    assert r.exception is None or isinstance(r.exception, SystemExit), r.exception
    assert f"Invalid value for '{option}'" in r.stderr
    assert f"{value!r}" in r.stderr


SUBMIT = ["submit", "--project", "p", "--cwd", "/tmp"]
ADOPT = ["adopt", "--pid", str(os.getpid()), "--project", "p"]


@pytest.mark.parametrize("value", ["inf", "-inf", "nan"])
def test_submit_refuses_a_vram_request_that_is_not_a_finite_number(sent, value):
    r = invoke([*SUBMIT, "--vram-required", value, "--", "true"])
    _usage_error(r, "--vram-required", value)
    assert sent == []
    # Positive control: a finite request is sent as a number.
    r = invoke([*SUBMIT, "--vram-required", "7.5", "--", "true"])
    assert r.exit_code == 0, r.output
    [req] = sent
    assert json.loads(req.content)["vram_gb"] == 7.5


@pytest.mark.parametrize("value", ["inf", "nan"])
def test_adopt_refuses_a_vram_figure_that_is_not_a_finite_number(sent, value):
    r = invoke([*ADOPT, "--vram-gb", value])
    _usage_error(r, "--vram-gb", value)
    assert sent == []
    r = invoke([*ADOPT, "--vram-gb", "3"])
    assert r.exit_code == 0, r.output
    [req] = sent
    assert (req.url.path, json.loads(req.content)["vram_gb"]) == ("/adopt", 3.0)


@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_status_watch_refuses_an_interval_it_cannot_sleep(sent, value):
    r = invoke(["status", "5", "--watch", "--interval", value])
    _usage_error(r, "--interval", value)
    assert sent == []
    r = invoke(["status", "5", "--watch", "--interval", "0"])
    assert r.exit_code == 0, r.output
    assert ("job 5 running" in r.stdout, "job 5 completed" in r.stdout) == (True, True)
