"""`main`: the `job` entry point's boundary for a broker that is down, failing or refusing.

The nightly mutation run (#189) left 18 of its 53 mutants alive: its tests read
the exit status and a substring of the diagnostic, so the colour of every line,
the stream the hint goes to, the hint itself, and the fallback advice for an
unreachable broker without a hint were each observed by nothing.

Each test runs the real entry point on `job workers` against a scripted broker
and compares the exit status and both streams whole, beside the same command
against a broker that answers.
"""

from __future__ import annotations

import sys

import httpx
import pytest

import job_cli.cli as cli_mod
from jobd.client import _UNREACHABLE_HINTS, BrokerUnreachable
from tests.unit.cli_rig import BROKER, Broker, captured, ok, red, use


def job_workers(monkeypatch: pytest.MonkeyPatch, reply) -> tuple[int, str, str]:
    broker = use(monkeypatch, Broker({("GET", "/workers"): reply}))
    monkeypatch.setattr(sys, "argv", ["job", "workers"])
    with captured() as written:
        with pytest.raises(SystemExit) as e:
            cli_mod.main()
        out, err = written()
    assert [(r.method, r.path) for r in broker.requests] == [("GET", "/workers")]
    return e.value.code, out, err


def answered(monkeypatch: pytest.MonkeyPatch) -> tuple[int, str, str]:
    return job_workers(monkeypatch, ok([{"host": "a", "state": "online"}]))


ANSWERED = (0, '[{"host": "a", "state": "online"}]\n', "")


def test_a_refused_connection_prints_its_cause_and_its_hint_in_red(monkeypatch) -> None:
    got = job_workers(monkeypatch, httpx.ConnectError("[Errno 111] Connection refused"))
    assert got == (
        2,
        "",
        red(
            f"broker unreachable at {BROKER}: ConnectError: [Errno 111] Connection refused "
            f"(JOBD_URL={BROKER})"
        )
        + "\n"
        + red("  " + _UNREACHABLE_HINTS["refused"])
        + "\n",
    )
    assert answered(monkeypatch) == ANSWERED


def test_an_unreachable_broker_without_a_hint_gets_the_fallback_advice(monkeypatch) -> None:
    got = job_workers(monkeypatch, BrokerUnreachable("no route", kind="network", hint=""))
    assert got == (
        2,
        "",
        red(f"broker unreachable at {BROKER}: no route")
        + "\n"
        + red("  is the broker running? check with `job ping`.")
        + "\n",
    )
    assert answered(monkeypatch) == ANSWERED


def test_a_server_error_is_exit_2_in_red(monkeypatch) -> None:
    got = job_workers(monkeypatch, ok({"detail": "db locked"}, status=503))
    assert got == (
        2,
        "",
        red(f'broker error (503) at {BROKER}: broker 503: {{"detail":"db locked"}}') + "\n",
    )
    assert answered(monkeypatch) == ANSWERED


def test_a_refusal_is_exit_1_in_red_with_its_detail(monkeypatch) -> None:
    got = job_workers(monkeypatch, ok({"detail": "token rejected"}, status=401))
    assert got == (1, "", red("broker refused (401): token rejected") + "\n")
    assert answered(monkeypatch) == ANSWERED
