"""Properties of `jobd.broker.events._parse_since`, the `since=` of GET /events.

Invariants:
- a relative window `N[hdw]` is exactly `now - N units`, or a 400 when that
  would start before year 1;
- an ISO-8601 instant comes back as the same instant with its own offset, a
  naive one as that wall time in UTC;
- surrounding whitespace does not change the answer;
- any other text is a 400 naming the value, never another exception (which
  FastAPI would turn into a 500).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from hypothesis import example, given, settings
from hypothesis import strategies as st

from jobd.broker import events as broker_events
from jobd.broker.events import _parse_since

_UNITS = {"h": "hours", "d": "days", "w": "weeks"}
_WS = st.text(alphabet=" \t\n\r\x0b\x0c", max_size=3)
_OFFSETS = st.builds(
    lambda minutes: timezone(timedelta(minutes=minutes)),
    st.integers(min_value=-(24 * 60 - 1), max_value=24 * 60 - 1),
)


def _frozen(at: datetime) -> type[datetime]:
    class _Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return at.astimezone(tz) if tz is not None else at.replace(tzinfo=None)

    return _Frozen


@settings(max_examples=300, deadline=None)
@given(
    now=st.datetimes(min_value=datetime(1, 1, 1), timezones=st.just(UTC)),
    n=st.integers(min_value=1, max_value=10**7),
    unit=st.sampled_from(sorted(_UNITS)),
    lead=_WS,
    trail=_WS,
)
@example(now=datetime(1, 1, 3, tzinfo=UTC), n=2, unit="d", lead="", trail="")
@example(now=datetime(1, 1, 3, tzinfo=UTC), n=3, unit="d", lead="", trail="")
def test_a_relative_window_is_now_minus_the_window_or_a_400(now, n, unit, lead, trail):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(broker_events, "datetime", _frozen(now))
        delta = timedelta(**{_UNITS[unit]: n})
        try:
            want = now - delta
        except OverflowError:
            with pytest.raises(HTTPException) as exc:
                _parse_since(f"{lead}{n}{unit}{trail}")
            assert exc.value.status_code == 400
            assert (
                exc.value.detail == f"invalid since='{n}{unit}': must not reach back before year 1"
            )
            return
        got = _parse_since(f"{lead}{n}{unit}{trail}")
    assert got == want
    assert got.tzinfo is UTC


@settings(max_examples=300, deadline=None)
@given(
    dt=st.datetimes(min_value=datetime(1, 1, 2), max_value=datetime(9999, 12, 30)),
    tz=st.none() | st.just(UTC) | _OFFSETS,
    zulu=st.booleans(),
    sep=st.sampled_from(["T", " "]),
    lead=_WS,
    trail=_WS,
)
def test_an_iso_instant_comes_back_as_the_same_instant(dt, tz, zulu, sep, lead, trail):
    text = dt.replace(tzinfo=tz).isoformat(sep=sep)
    if zulu and tz is UTC:
        text = text.removesuffix("+00:00") + "Z"
    got = _parse_since(f"{lead}{text}{trail}")
    assert got.tzinfo is not None
    if tz is None:
        # Naive means UTC, the zone every broker timestamp is in.
        assert got == dt.replace(tzinfo=UTC)
        assert got.tzinfo is UTC
    else:
        assert got == dt.replace(tzinfo=tz)
        assert got.utcoffset() == tz.utcoffset(None)


@settings(max_examples=500, deadline=None)
@given(s=st.text(max_size=40))
@example(s="")
@example(s="Z")
@example(s="0h")
@example(s="24H")
@example(s="-1h")
@example(s="1" * 5000 + "h")
@example(s="\ud800")
@example(s="２４h")  # fullwidth digits: int() reads them, so the regex may too
def test_any_text_is_an_aware_datetime_or_a_400_naming_it(s):
    try:
        got = _parse_since(s)
    except HTTPException as e:
        assert e.status_code == 400
        assert e.detail.startswith(f"invalid since={s.strip()!r}: ")
        return
    assert isinstance(got, datetime)
    assert got.tzinfo is not None


@pytest.mark.parametrize(
    ("since", "want"),
    [
        # fromisoformat alone refuses a date with a Z and no time; the Z rewrite
        # is what makes this midnight UTC rather than a 400.
        ("2026-06-01Z", datetime(2026, 6, 1, tzinfo=UTC)),
        ("2026-06-01", datetime(2026, 6, 1, tzinfo=UTC)),
        ("2026-06-01T00:00:00Z", datetime(2026, 6, 1, tzinfo=UTC)),
        ("20260601T0530Z", datetime(2026, 6, 1, 5, 30, tzinfo=UTC)),
    ],
)
def test_a_date_spelled_with_or_without_z_is_midnight_utc(since, want):
    got = _parse_since(since)
    assert got == want
    assert got.utcoffset() == timedelta(0)
