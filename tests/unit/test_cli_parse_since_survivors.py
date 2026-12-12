"""`_parse_since`: `job graph --since`.

The nightly mutation run (#189) left one of its 13 mutants alive: the refusal
of a malformed window was checked by type, so its message could be anything.
Each refusal here is compared whole, beside a window that is accepted.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
import typer

from job_cli.cli import _parse_since
from tests.unit.cli_rig import Broker, ok, run, use


@pytest.mark.parametrize(
    ("since", "message"),
    [
        ("24", "--since must look like Nh|Nd|Nw (got '24')"),
        ("h", "--since must look like Nh|Nd|Nw (got 'h')"),
        ("1m", "--since must look like Nh|Nd|Nw (got '1m')"),
        ("-1h", "--since must look like Nh|Nd|Nw (got '-1h')"),
        ("", "--since must look like Nh|Nd|Nw (got '')"),
        ("0h", "--since must be positive"),
        ("99999999999w", "--since must not reach back before year 1"),
    ],
)
def test_a_malformed_window_is_refused_with_its_reason(since: str, message: str) -> None:
    with pytest.raises(typer.BadParameter) as e:
        _parse_since(since)
    assert e.value.message == message
    assert _parse_since(" 2d ") == timedelta(days=2)


@pytest.mark.parametrize(
    ("since", "window"),
    [("1h", timedelta(hours=1)), ("3d", timedelta(days=3)), ("2w", timedelta(weeks=2))],
)
def test_a_window_is_its_timedelta(since: str, window: timedelta) -> None:
    assert _parse_since(since) == window


def usage_error(message: str, width: int = 200) -> str:
    """Typer's usage error for `job graph`, drawn on the rig's pinned terminal."""
    inner = width - 2
    return (
        "Usage: root graph [OPTIONS]\n"
        "Try 'root graph --help' for help.\n"
        + "╭─ Error "
        + "─" * (inner - len("─ Error "))
        + "╮\n"
        + "│ "
        + message.ljust(inner - 2)
        + " │\n"
        + "╰"
        + "─" * inner
        + "╯\n"
    )


def test_the_command_prints_the_refusal_and_asks_nothing(monkeypatch) -> None:
    broker = use(monkeypatch, Broker({("GET", "/jobs"): ok([])}))
    refused = run(["graph", "--since", "5m"])
    assert (refused.exit_code, refused.stdout, refused.stderr) == (
        2,
        "",
        usage_error("Invalid value: --since must look like Nh|Nd|Nw (got '5m')"),
    )
    assert broker.requests == []

    accepted = run(["graph", "--since", "5h"])
    assert (accepted.exit_code, accepted.stdout, accepted.stderr) == (
        0,
        "(no jobs in window)\n",
        "",
    )
    assert [(r.method, r.path) for r in broker.requests] == [("GET", "/jobs")]
