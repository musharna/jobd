"""`_worker_health_banner`: the line `job list` prints above the jobs when a worker is unwell.

The nightly mutation run (#189) left 6 of its 34 mutants alive: its tests read
the banner by substring, so its exact text, its colour and the separator
between two unwell workers were each observed by nothing. Each test compares
both streams whole, with the request the banner made.
"""

from __future__ import annotations

import httpx
import pytest

from job_cli.cli import _worker_health_banner
from tests.unit.cli_rig import Broker, Request, captured, ok, yellow

WORKERS = Request("GET", "/workers")


def banner(reply) -> tuple[tuple[str, str], list[Request]]:
    broker = Broker({("GET", "/workers"): reply})
    with broker.client() as c, captured() as written:
        _worker_health_banner(c)
        return written(), broker.requests


def test_no_workers_is_said_in_yellow_on_stdout() -> None:
    assert banner(ok([])) == (
        (yellow("⚠ no workers registered — nothing will dispatch") + "\n", ""),
        [WORKERS],
    )


def test_each_unwell_worker_is_named_with_its_state() -> None:
    workers = [
        {"host": "a", "state": "online"},
        {"host": "b", "state": "stale"},
        {"host": "c"},
        {"host": "d", "state": None},
        {"host": "e", "state": "offline"},
    ]
    assert banner(ok(workers)) == (
        (yellow("⚠ worker health: b (stale), e (offline)") + "\n", ""),
        [WORKERS],
    )


def test_healthy_workers_print_nothing() -> None:
    assert banner(ok([{"host": "a", "state": "online"}, {"host": "b"}])) == (("", ""), [WORKERS])


@pytest.mark.parametrize(
    "reply",
    [
        ok({"detail": "no"}, status=401),
        ok({"detail": "no"}, status=404),
        ok({"detail": "boom"}, status=500),
        ok({"detail": "later"}, status=503),
        httpx.ConnectError("refused"),
    ],
)
def test_a_broker_that_cannot_answer_prints_nothing(reply) -> None:
    assert banner(reply) == (("", ""), [WORKERS])
    # The positive control: the same route answering does print.
    assert banner(ok([{"host": "z", "state": "offline"}]))[0] == (
        yellow("⚠ worker health: z (offline)") + "\n",
        "",
    )
