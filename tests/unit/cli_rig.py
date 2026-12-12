"""A recording broker for the `job` CLI's survivor tests (#189).

The CLI is driven through Typer's runner, stdout and stderr kept apart and
colour kept on, so a line that moves to the other stream, or loses its colour,
reads as a different result. Its `_client()` is a real `JobdClient` whose
transport is a script: each request the CLI makes is written down whole
(method, path, query pairs in order, JSON body), and a request the script does
not name fails the test, so a mutant that asks for something else cannot be
answered by accident.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest
from typer import rich_utils
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from jobd.client import JobdClient

BROKER = "http://broker.test"

RED = "\x1b[31m"
YELLOW = "\x1b[33m"
CYAN = "\x1b[36m"
RESET = "\x1b[0m"


def red(text: str) -> str:
    return f"{RED}{text}{RESET}"


def yellow(text: str) -> str:
    return f"{YELLOW}{text}{RESET}"


def cyan(text: str) -> str:
    return f"{CYAN}{text}{RESET}"


@dataclass(frozen=True)
class Request:
    method: str
    path: str
    query: tuple[tuple[str, str], ...] = ()
    body: Any = None


Reply = httpx.Response | Callable[[httpx.Request], httpx.Response] | BaseException


@dataclass
class Broker:
    """Answers (method, path) from `routes`; anything else is a test failure."""

    routes: dict[tuple[str, str], Reply | list[Reply]] = field(default_factory=dict)
    requests: list[Request] = field(default_factory=list)
    clients: list[JobdClient] = field(default_factory=list)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.requests.append(
            Request(
                request.method,
                request.url.path,
                tuple(request.url.params.multi_items()),
                body,
            )
        )
        key = (request.method, request.url.path)
        if key not in self.routes:
            raise AssertionError(f"unscripted request {key}")
        reply = self.routes[key]
        if isinstance(reply, list):
            if not reply:
                raise AssertionError(f"{key} asked once more than scripted")
            reply = reply.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            return reply(request)
        return reply

    def client(self) -> JobdClient:
        c = JobdClient(base_url=BROKER)
        c._client.close()
        c._client = httpx.Client(transport=httpx.MockTransport(self), timeout=c._client.timeout)
        self.clients.append(c)
        return c


def ok(payload: Any, status: int = 200, headers: dict[str, str] | None = None) -> httpx.Response:
    return httpx.Response(status, json=payload, headers=headers)


@dataclass(frozen=True)
class Result:
    exit_code: int
    stdout: str
    stderr: str


def use(monkeypatch: pytest.MonkeyPatch, broker: Broker) -> Broker:
    monkeypatch.setattr(cli_mod, "_client", broker.client)
    monkeypatch.setattr(cli_mod, "BASE", BROKER)
    return broker


# The terminal every CLI test runs in, whatever the host's. Click's own colour is
# forced on by `color=True` and reads none of these; rich, which Typer uses for a
# usage error, reads them all when it builds its console. On CI `GITHUB_ACTIONS`
# makes Typer force a terminal, so rich drew the panel in colour there and wrapped
# it to the runner's width, and a test that passed here failed there (#266).
# `TERM=dumb` turns rich's colour off even on a forced terminal, `COLUMNS` fixes
# its width, and the rest are removed so that none of them can turn it back on.
TERMINAL: dict[str, str | None] = {
    "TERM": "dumb",
    "COLUMNS": "200",
    "LINES": "50",
    "NO_COLOR": None,
    "FORCE_COLOR": None,
    "PY_COLORS": None,
    "CLICOLOR_FORCE": None,
    "COLORTERM": None,
    "TTY_COMPATIBLE": None,
    "TTY_INTERACTIVE": None,
    "JUPYTER_COLUMNS": None,
    "JUPYTER_LINES": None,
}


@contextmanager
def pinned_terminal() -> Iterator[None]:
    """Typer reads `FORCE_TERMINAL` and `MAX_WIDTH` from the environment once, at
    import, so the environment a test sets comes too late for them: they are held
    at their unset values while a command runs. A Typer that renames them fails
    here (`raising=True`) rather than quietly reading the host again."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rich_utils, "FORCE_TERMINAL", None, raising=True)
        mp.setattr(rich_utils, "MAX_WIDTH", None, raising=True)
        yield


def run(args: list[str], *, input: str | None = None) -> Result:
    with pinned_terminal():
        r = CliRunner().invoke(cli_mod.app, args, input=input, color=True, env=TERMINAL)
    if r.exception is not None and not isinstance(r.exception, SystemExit):
        raise r.exception
    return Result(r.exit_code, r.stdout, r.stderr)


@contextmanager
def captured() -> Iterator[Callable[[], tuple[str, str]]]:
    """Run a CLI helper outside a command, its stdout and stderr kept apart, colour on.

    Yields a function that returns (stdout, stderr) as written so far.
    """
    with pinned_terminal(), CliRunner().isolation(color=True, env=TERMINAL) as (out, err, _):
        yield lambda: (out.getvalue().decode(), err.getvalue().decode())
