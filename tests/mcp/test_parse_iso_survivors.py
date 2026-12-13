"""What `_parse_iso` reads from a broker timestamp, compared whole (#189).

The nightly mutation run left 2 of its 12 mutants alive: both change which
suffix counts as UTC (`"Z"` becomes `"z"` or `"XXZXX"`). Its tests went
through `xlate_job_info` and read only `duration_s`, and every timestamp they
fed it parsed the same with or without the suffix rewrite, so no test offered a
suffix the parser itself refuses.

Every expected value below is spelled out here, not read from
`jobd.mcp.translate`. Each refusal (None) runs beside a value that parses.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from jobd.mcp.translate import _parse_iso, xlate_job_info


@pytest.mark.parametrize(
    "ts",
    [
        "2026-04-26T00:00:30Z",
        "2026-04-26T00:00:30+00:00",  # what the broker writes (models._as_utc_iso)
    ],
)
def test_a_utc_timestamp_parses_to_an_aware_utc_datetime(ts):
    parsed = _parse_iso(ts)
    assert parsed == datetime(2026, 4, 26, 0, 0, 30, tzinfo=UTC)
    assert parsed.utcoffset() == timedelta(0)


def test_another_offset_is_kept():
    assert _parse_iso("2026-04-26T02:00:30+02:00") == datetime(
        2026, 4, 26, 2, 0, 30, tzinfo=timezone(timedelta(hours=2))
    )
    assert _parse_iso("2026-04-26T02:00:30+02:00").utcoffset() == timedelta(hours=2)


def test_a_lowercase_z_is_not_read_as_utc():
    """Only the broker's own forms parse; a lowercase `z` is unparseable, so None.

    `datetime.fromisoformat` refuses it on every supported Python, and the
    suffix rewrite is for an uppercase `Z` only. A value that is not a
    timestamp gives no duration rather than a guessed one.
    """
    assert _parse_iso("2026-04-26T00:00:30Z") == datetime(2026, 4, 26, 0, 0, 30, tzinfo=UTC)
    assert _parse_iso("2026-04-26T00:00:30z") is None
    out = xlate_job_info(
        {
            "id": 3,
            "state": "completed",
            "started_at": "2026-04-26T00:00:00z",
            "finished_at": "2026-04-26T00:00:30z",
        }
    )
    assert out["duration_s"] is None


def test_a_date_only_z_is_not_turned_into_a_naive_midnight():
    """`"2026-04-26Z"` used to become `"2026-04-26+00:00"` by text rewrite.

    `fromisoformat` takes any character as the date/time separator, so it read
    the `+` as the separator and `00:00` as the time: a NAIVE midnight from a
    string marked UTC. Beside an aware `finished_at`, `xlate_job_info` then
    raised `TypeError: can't subtract offset-naive and offset-aware datetimes`
    and `jobd_status` failed as an internal error. The broker writes `+00:00`
    (`models._as_utc_iso`), so its replies never took this path.
    """
    # Positive control: the full UTC form still parses and gives a duration.
    ok = xlate_job_info(
        {
            "id": 4,
            "state": "completed",
            "started_at": "2026-04-26T00:00:00Z",
            "finished_at": "2026-04-26T00:00:30Z",
        }
    )
    assert ok["duration_s"] == 30.0
    assert _parse_iso("2026-04-26Z") is None
    out = xlate_job_info(
        {
            "id": 5,
            "state": "completed",
            "started_at": "2026-04-26Z",
            "finished_at": "2026-04-26T00:00:30Z",
        }
    )
    assert out["duration_s"] is None


@pytest.mark.parametrize("ts", [None, "", 1714089600, b"2026-04-26T00:00:30Z", "not a time"])
def test_a_value_that_is_not_a_timestamp_string_is_none(ts):
    assert _parse_iso("2026-04-26T00:00:30+00:00") == datetime(2026, 4, 26, 0, 0, 30, tzinfo=UTC)
    assert _parse_iso(ts) is None
