"""A relative window ('24h', '7d', '2w') too large for a datetime is the caller's
error at every entry point that takes one, not an uncaught exception (issue #195).
So is a count or unit that is not a window's, at relative_window itself (#212).

Each test pairs the refusal with a window that still works, on the same path.
"""

from __future__ import annotations

import asyncio
import json
import unicodedata
from datetime import UTC, datetime, timedelta

import pytest
import respx
import typer
from httpx import Response
from hypothesis import given, settings
from hypothesis import strategies as st
from mcp.client import Client
from typer.testing import CliRunner

from jobd.client import JobdClient
from jobd.mcp.server import build_server
from jobd.mcp.tools import ArgumentError, parse_when
from jobd.timewindow import relative_window

NOW = datetime(2026, 12, 2, tzinfo=UTC)
# Whole days from NOW back to the earliest datetime: the last window that fits.
DAYS_TO_YEAR_1 = (NOW - datetime.min.replace(tzinfo=UTC)).days

# "800000d" and "200000000h" are the issue's own repros. The last is longer than
# int() converts by default (4300 digits), a ValueError rather than an overflow.
TOO_LARGE = ["800000d", "200000000h", "200000000w", "9" * 30 + "h", "9" * 5000 + "d"]


def test_the_bound_is_the_earliest_datetime_exactly():
    assert relative_window("24", "h", NOW) == timedelta(hours=24)
    assert relative_window(str(DAYS_TO_YEAR_1), "d", NOW) == timedelta(days=DAYS_TO_YEAR_1)
    with pytest.raises(ValueError, match="before year 1"):
        relative_window(str(DAYS_TO_YEAR_1 + 1), "d", NOW)
    with pytest.raises(ValueError, match="must be positive"):
        relative_window("0", "w", NOW)


# The three callers' regexes pass only (\d+)([hdw]), so none of these reaches
# relative_window through the CLI, the MCP tools or the broker today; the
# docstring's ValueError contract must hold for any str all the same (#212).
NOT_A_WINDOW = "must be digits followed by h, d or w"


@pytest.mark.parametrize("unit", ["", "m", "H", "hours", "h ", "\uff48"])
def test_a_unit_other_than_h_d_or_w_is_a_value_error(unit):
    # "" is the issue's repro; then minutes, the wrong case, a word, a trailing
    # space, and a fullwidth h. Each raised a bare KeyError.
    assert relative_window("1", "w", NOW) == timedelta(weeks=1)
    with pytest.raises(ValueError, match=f"^{NOT_A_WINDOW}$"):
        relative_window("1", unit, NOW)


@pytest.mark.parametrize("count", ["", "abc", "1.5", "1e3", "\u00b2"])
def test_a_count_that_is_not_digits_is_not_reported_as_too_large(count):
    # int() refuses each of these, and the refusal was read as "more digits
    # than int() converts": "must not reach back before year 1". "²" is a digit
    # to str.isdigit() but not one int() reads.
    assert relative_window("7", "d", NOW) == timedelta(days=7)
    with pytest.raises(ValueError, match=f"^{NOT_A_WINDOW}$"):
        relative_window(count, "d", NOW)


@pytest.mark.parametrize("count", [" 1", "1 ", "+1", "1_0"])
def test_digits_means_decimal_digits_only(count):
    # int() reads these as numbers, so they were accepted; the docstring and
    # the callers' \d+ say digits. \d and int() both read any Unicode decimal
    # digit, and so must this: Arabic-Indic three, fullwidth twenty-four.
    assert relative_window("\u0663", "d", NOW) == timedelta(days=3)
    assert relative_window("\uff12\uff14", "h", NOW) == timedelta(hours=24)
    with pytest.raises(ValueError, match=f"^{NOT_A_WINDOW}$"):
        relative_window(count, "h", NOW)


@settings(max_examples=500, deadline=None)
@given(
    count=st.one_of(st.text(), st.text(st.characters(categories=["Nd"]), min_size=1)),
    unit=st.one_of(st.text(max_size=2), st.sampled_from(["h", "d", "w"])),
)
def test_any_str_gives_a_window_or_a_value_error_with_its_real_reason(count, unit):
    shaped = count.isdecimal() and unit in ("h", "d", "w")
    try:
        delta = relative_window(count, unit, NOW)
    except ValueError as e:
        if not shaped:
            reason = NOT_A_WINDOW
        elif all(unicodedata.decimal(c) == 0 for c in count):
            reason = "must be positive"
        else:
            reason = "must not reach back before year 1"
        assert str(e) == reason, (count, unit)
    else:
        assert shaped and timedelta(0) < delta <= timedelta(days=DAYS_TO_YEAR_1), (count, unit)


@pytest.mark.parametrize("window", TOO_LARGE)
def test_mcp_parse_when_refuses_a_window_too_large(window):
    assert parse_when("finished_after", "3d", NOW) == NOW - timedelta(days=3)
    with pytest.raises(ArgumentError, match="before year 1"):
        parse_when("finished_after", window, NOW)


@pytest.mark.parametrize("window", TOO_LARGE)
def test_broker_parse_since_refuses_a_window_too_large(window):
    from fastapi import HTTPException

    from jobd.broker.events import _parse_since

    assert datetime.now(UTC) - _parse_since("3d") < timedelta(days=3, seconds=60)
    with pytest.raises(HTTPException) as e:
        _parse_since(window)
    assert e.value.status_code == 400 and "before year 1" in e.value.detail


@pytest.mark.parametrize("window", TOO_LARGE)
def test_cli_parse_since_refuses_a_window_too_large(window):
    from job_cli.cli import _parse_since

    assert _parse_since("2w") == timedelta(weeks=2)
    with pytest.raises(typer.BadParameter, match="before year 1"):
        _parse_since(window)


def test_events_route_answers_400_not_500(client):
    assert client.get("/events", params={"since": "24h"}).status_code == 200
    for window in TOO_LARGE:
        r = client.get("/events", params={"since": window})
        assert r.status_code == 400, (window[:20], r.status_code)
        assert "before year 1" in r.json()["detail"]


def test_graph_command_exits_2_with_a_message(monkeypatch):
    import job_cli.cli as cli_mod

    class FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def get(self, path, params=None):
            class R:
                def raise_for_status(self):
                    pass

                def json(self):
                    return []

            return R()

    monkeypatch.setattr(cli_mod, "_client", lambda: FakeClient())
    assert CliRunner().invoke(cli_mod.app, ["graph", "--since", "24h"]).exit_code == 0
    r = CliRunner().invoke(cli_mod.app, ["graph", "--since", "800000d"])
    assert r.exit_code == 2, (r.exit_code, r.exception)
    assert "before year 1" in r.output


@respx.mock
def test_mcp_tool_answers_invalid_arguments_over_the_protocol():
    respx.get("http://broker.test/jobs").mock(return_value=Response(200, json=[]))
    server = build_server(client=JobdClient(base_url="http://broker.test"))

    def call(args: dict):
        async def go():
            async with Client(server) as cl:
                return await cl.call_tool("jobd_list", args)

        r = asyncio.run(go())
        return r.is_error, json.loads(r.content[0].text)

    is_err, body = call({"finished_after": "3d"})
    assert not is_err, body
    is_err, body = call({"finished_after": "800000d"})
    assert is_err and body["error"]["kind"] == "invalid_arguments", body
    assert "before year 1" in body["error"]["message"]


def test_a_non_string_timestamp_gives_no_duration_not_a_crash():
    from jobd.mcp.translate import xlate_job_info

    ok = xlate_job_info(
        {"started_at": "2026-12-02T00:00:00Z", "finished_at": "2026-12-02T00:00:05Z"}
    )
    assert ok["duration_s"] == 5.0
    for bad in ([None], 5, {"a": 1}, True):
        out = xlate_job_info({"started_at": bad, "finished_at": "2026-12-02T00:00:05Z"})
        assert out["duration_s"] is None, bad
