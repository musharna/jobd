"""`_naive_utc`, `_excluded_workers`, `_job_requires_idempotent`: exact return values.

Each helper is a few lines with one policy in it, read by several callers, so
the value it returns is compared whole (type included), for every shape of
input its callers hand it.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta, timezone

import pytest

from jobd.broker.state import _excluded_workers, _job_requires_idempotent, _naive_utc
from jobd.db import Job


@pytest.fixture
def local_zone_utc_plus_14(monkeypatch):
    """Put the process in UTC+14, so a conversion to *local* time is visible."""
    monkeypatch.setenv("TZ", "Etc/GMT-14")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


# ---- _naive_utc --------------------------------------------------------------


def test_naive_utc_converts_an_aware_time_to_naive_utc(local_zone_utc_plus_14):
    aware = datetime(2026, 3, 4, 10, 0, 0, tzinfo=timezone(timedelta(hours=5)))
    out = _naive_utc(aware)
    assert out == datetime(2026, 3, 4, 5, 0, 0)
    assert out.tzinfo is None
    utc = datetime(2026, 3, 4, 5, 0, 0, tzinfo=UTC)
    assert _naive_utc(utc) == datetime(2026, 3, 4, 5, 0, 0)


def test_naive_utc_passes_none_and_naive_times_through(local_zone_utc_plus_14):
    assert _naive_utc(None) is None
    naive = datetime(2026, 3, 4, 5, 0, 0)
    assert _naive_utc(naive) is naive


# ---- _excluded_workers -------------------------------------------------------


def test_excluded_workers_reads_the_list_and_defaults_to_empty():
    assert _excluded_workers(Job(excluded_workers_json='["a", "b"]')) == ["a", "b"]
    assert _excluded_workers(Job(excluded_workers_json=None)) == []
    assert _excluded_workers(Job(excluded_workers_json="")) == []
    assert _excluded_workers(Job(excluded_workers_json="[]")) == []


# ---- _job_requires_idempotent ------------------------------------------------


@pytest.mark.parametrize(
    "requires_json",
    [None, "", "{}", '{"idempotent": false}', '{"gpu": true}', "{not json", '{"bogus": 1}'],
)
def test_requires_idempotent_is_false_unless_declared(requires_json):
    assert _job_requires_idempotent(Job(requires_json=requires_json)) is False
    # Positive control in the same test: the declared flag is read as True.
    assert _job_requires_idempotent(Job(requires_json='{"idempotent": true}')) is True


def test_requires_idempotent_reads_the_flag_beside_other_keys():
    assert _job_requires_idempotent(Job(requires_json='{"gpu": true, "idempotent": true}')) is True
