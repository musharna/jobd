"""`_filter_recent`: which jobs `job graph --since` keeps.

The nightly mutation run (#189) left 6 of its mutants alive: its tests put
every job well inside or well outside the window, each with a well-formed
aware timestamp, so the cutoff's `>=`, the naive timestamp read as UTC, an
aware one kept in its own zone, and a job with no or a bad timestamp that is
skipped without ending the scan were each observed by nothing. The clock here
is fixed, so the cutoff is an exact instant.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

import job_cli.cli as cli_mod

NOW = datetime(2026, 12, 12, 12, 0, 0, tzinfo=UTC)
WINDOW = timedelta(hours=24)
CUTOFF = NOW - WINDOW  # 2026-12-11T12:00:00Z


class _FixedClock(datetime):
    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        assert tz is UTC, f"the cutoff must be read in UTC, not {tz!r}"
        return NOW


@pytest.fixture(autouse=True)
def fixed_clock(monkeypatch):
    monkeypatch.setattr(cli_mod, "datetime", _FixedClock)


def job(job_id: int, submitted_at: str | None) -> dict:
    return {"id": job_id, "submitted_at": submitted_at}


def kept(*jobs: dict) -> list[int]:
    return [j["id"] for j in cli_mod._filter_recent(list(jobs), WINDOW)]


def test_the_cutoff_itself_is_inside_the_window_and_a_microsecond_before_is_not() -> None:
    assert kept(
        job(1, "2026-12-11T11:59:59.999999+00:00"),
        job(2, "2026-12-11T12:00:00+00:00"),
        job(3, "2026-12-11T12:00:00.000001+00:00"),
        job(4, "2026-12-12T12:00:00+00:00"),
    ) == [2, 3, 4]


def test_a_naive_timestamp_is_read_as_utc() -> None:
    # Naive, as an older broker wrote them: 12:00 is the cutoff in UTC.
    assert kept(job(1, "2026-12-11T11:59:59"), job(2, "2026-12-11T12:00:00")) == [2]


def test_an_aware_timestamp_keeps_its_own_zone() -> None:
    # 13:30+02:00 is 11:30Z, before the cutoff; read as UTC it would be after it.
    # 10:30-02:00 is 12:30Z, inside; read as UTC it would be before it.
    assert kept(job(1, "2026-12-11T13:30:00+02:00"), job(2, "2026-12-11T10:30:00-02:00")) == [2]


@pytest.mark.parametrize("unusable", [None, "", "yesterday", "2026-13-40T00:00:00"])
def test_a_job_without_a_usable_timestamp_is_skipped_and_the_scan_goes_on(unusable) -> None:
    assert kept(
        job(1, "2026-12-12T00:00:00+00:00"),
        job(2, unusable),
        job(3, "2026-12-12T01:00:00+00:00"),
    ) == [1, 3]
    # And a job without the key at all.
    assert kept(job(1, "2026-12-12T00:00:00+00:00"), {"id": 2}, job(3, "2026-12-12T01:00:00")) == [
        1,
        3,
    ]
