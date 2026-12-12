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


def run(args: list[str], *, input: str | None = None) -> Result:
    r = CliRunner().invoke(cli_mod.app, args, input=input, color=True)
    if r.exception is not None and not isinstance(r.exception, SystemExit):
        raise r.exception
    return Result(r.exit_code, r.stdout, r.stderr)


@contextmanager
def captured() -> Iterator[Callable[[], tuple[str, str]]]:
    """Run a CLI helper outside a command, its stdout and stderr kept apart, colour on.

    Yields a function that returns (stdout, stderr) as written so far.
    """
    with CliRunner().isolation(color=True) as (out, err, _):
        yield lambda: (out.getvalue().decode(), err.getvalue().decode())
