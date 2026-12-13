"""`parse_when`: an aware UTC instant from '2h'/'3d'/'1w' or ISO-8601, whatever
the machine's local zone, and a refusal the agent can act on.

The nightly mutation run (#189) left ten of its mutants alive. The tests ran
in a container whose local zone is UTC, so nothing told local time from UTC:

- 5: the default clock read as naive local time;
- 42: a naive ISO value converted from local time instead of labelled UTC;
- 46: an offset value converted to local time instead of UTC.

The fixture here sets the local zone to UTC+14. The rest:

- 9, 12: the window's overflow check run against the real clock instead of
  the `now` given, so a window reaching back before year 1 from that `now`
  escaped as a bare OverflowError instead of the tool's refusal.
- 18, 21, 22, 23: the hint of a refused relative window, never read.
- 31: rewriting a lowercase `z` instead of `Z`. The broker's own `since`
  parser, which this one mirrors, refuses `...z`; so does this one, and the
  last test asks both.

Every refusal is beside a value the same call accepts.
"""

from __future__ import annotations

import os
import time
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from jobd.mcp.tools import ArgumentError, parse_when

NOW = datetime(2026, 10, 14, 12, 0, tzinfo=UTC)


@pytest.fixture
def utc_plus_14():
    saved = os.environ.get("TZ")
    os.environ["TZ"] = "Etc/GMT-14"  # POSIX sign: fourteen hours east of UTC
    time.tzset()
    try:
        assert datetime.now().astimezone().utcoffset() == timedelta(hours=14)
        yield
    finally:
        if saved is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = saved
        time.tzset()


def _is_utc(dt: datetime) -> bool:
    return dt.tzinfo is UTC


def test_the_default_clock_is_utc(utc_plus_14):
    before = datetime.now(UTC)
    got = parse_when("finished_after", "2h")
    after = datetime.now(UTC)
    assert _is_utc(got), got.tzinfo
    assert before - timedelta(hours=2) <= got <= after - timedelta(hours=2), (before, got, after)
    # Positive control: a `now` that is given is used as is.
    assert parse_when("finished_after", "2h", NOW) == datetime(2026, 10, 14, 10, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-10-14T06:00:00", datetime(2026, 10, 14, 6, 0, tzinfo=UTC)),  # naive: UTC
        ("2026-10-14T06:00:00Z", datetime(2026, 10, 14, 6, 0, tzinfo=UTC)),
        ("2026-10-14T06:00:00+02:00", datetime(2026, 10, 14, 4, 0, tzinfo=UTC)),
        (" 2026-10-14T06:00:00-05:00 ", datetime(2026, 10, 14, 11, 0, tzinfo=UTC)),
    ],
)
def test_iso_values_are_the_utc_instant_they_name(utc_plus_14, value, expected):
    got = parse_when("finished_after", value, NOW)
    assert got == expected and _is_utc(got), got
    assert got.isoformat() == expected.isoformat()


def test_a_window_reaching_before_year_one_from_the_given_now_is_refused():
    early = datetime(1, 1, 2, tzinfo=UTC)
    # Positive control: one day back from 1 Jan 2 AD is 1 Jan 1 AD.
    assert parse_when("finished_after", "1d", early) == datetime(1, 1, 1, tzinfo=UTC)
    with pytest.raises(ArgumentError) as exc:
        parse_when("finished_after", "2d", early)
    assert str(exc.value) == (
        "finished_after='2d': a relative window must not reach back before year 1"
    )
    assert exc.value.hint == "Use e.g. 2h, 3d or 1w."


def test_a_relative_window_that_is_not_positive_is_refused_with_its_hint():
    assert parse_when("finished_before", "1w", NOW) == NOW - timedelta(weeks=1)
    with pytest.raises(ArgumentError) as exc:
        parse_when("finished_before", "0h", NOW)
    assert str(exc.value) == "finished_before='0h': a relative window must be positive"
    assert exc.value.hint == "Use e.g. 2h, 3d or 1w."


def test_a_lowercase_z_is_refused_here_as_by_the_brokers_since(app):
    with pytest.raises(ArgumentError) as exc:
        parse_when("finished_after", "2026-10-14T06:00:00z", NOW)
    assert str(exc.value) == (
        "finished_after='2026-10-14T06:00:00z' is not a timestamp: "
        "Invalid isoformat string: '2026-10-14T06:00:00z'"
    )
    assert parse_when("finished_after", "2026-10-14T06:00:00Z", NOW) == datetime(
        2026, 10, 14, 6, 0, tzinfo=UTC
    )

    tc = TestClient(app)
    assert tc.get("/events", params={"since": "2026-10-14T06:00:00z"}).status_code == 400
    assert tc.get("/events", params={"since": "2026-10-14T06:00:00Z"}).status_code == 200
