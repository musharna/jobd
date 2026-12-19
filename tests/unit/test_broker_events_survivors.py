"""Exact-value tests for every function of `jobd.broker.events` (#189).

The nightly mutation run left survivors in both functions. `_parse_since` was
tested on relative windows by "within a minute of now", so the clock reading
the window was checked against could be a different one; and an absolute
`since=` was never naive, offset, or spelled with a lower-case `z`.
`_emit_event`'s two warnings were tested only for "no exception escaped", so
what they say, and which event they name, went unobserved.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from jobd.broker import events as broker_events
from jobd.broker.events import _emit_event, _parse_since

# ---- _parse_since ----


def _freeze(monkeypatch, at: datetime) -> None:
    """Replace the module's own `datetime` name with one whose now() is `at`."""

    class _Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return at.astimezone(tz) if tz is not None else at.replace(tzinfo=None)

    monkeypatch.setattr(broker_events, "datetime", _Frozen)


def test_parse_since_relative_window_is_now_minus_the_window(monkeypatch):
    at = datetime(2026, 6, 10, 12, 0, tzinfo=UTC)
    _freeze(monkeypatch, at)
    assert _parse_since("24h") == datetime(2026, 6, 9, 12, 0, tzinfo=UTC)
    assert _parse_since(" 2w ") == datetime(2026, 5, 27, 12, 0, tzinfo=UTC)
    assert _parse_since("3d").tzinfo is UTC


def test_parse_since_checks_the_window_against_the_same_now_it_subtracts_from(monkeypatch):
    # At 0001-01-03 UTC a 2-day window reaches 0001-01-01 and is fine; a 3-day
    # window would start before year 1. The bound is checked against the
    # clock reading the cutoff is computed from, so the refusal is a 400 and
    # not an OverflowError out of the subtraction.
    _freeze(monkeypatch, datetime(1, 1, 3, tzinfo=UTC))
    assert _parse_since("2d") == datetime(1, 1, 1, tzinfo=UTC)
    with pytest.raises(HTTPException) as exc:
        _parse_since("3d")
    assert exc.value.status_code == 400
    assert exc.value.detail == "invalid since='3d': must not reach back before year 1"


def test_parse_since_absolute_keeps_its_offset_and_reads_naive_as_utc():
    assert _parse_since("2026-06-01T00:05:00Z") == datetime(2026, 6, 1, 0, 5, tzinfo=UTC)

    plus2 = _parse_since("2026-06-01T00:05:00+02:00")
    assert plus2 == datetime(2026, 6, 1, 0, 5, tzinfo=timezone(timedelta(hours=2)))
    assert plus2.utcoffset() == timedelta(hours=2)

    naive = _parse_since("2026-06-01T00:05:00")
    assert naive == datetime(2026, 6, 1, 0, 5, tzinfo=UTC)
    assert naive.tzinfo is UTC


def test_parse_since_refuses_a_lower_case_z_and_accepts_the_upper_case_one():
    # fromisoformat does not read "z"; only "Z" is rewritten, so "z" is a 400.
    with pytest.raises(HTTPException) as exc:
        _parse_since("2026-06-01T00:05:00z")
    assert exc.value.status_code == 400
    assert exc.value.detail == (
        "invalid since='2026-06-01T00:05:00z': Invalid isoformat string: '2026-06-01T00:05:00z'"
    )
    assert _parse_since("2026-06-01T00:05:00Z") == datetime(2026, 6, 1, 0, 5, tzinfo=UTC)


# ---- _emit_event ----


def _jobd_records(caplog):
    return [(r.name, r.levelno, r.getMessage()) for r in caplog.records if r.name == "jobd"]


def test_emit_event_names_the_event_when_the_metric_fails_and_still_writes_the_row(
    tmp_path, monkeypatch, caplog
):
    def boom(**_labels):
        raise RuntimeError("registry gone")

    monkeypatch.setattr(broker_events, "EVENTS_TOTAL", SimpleNamespace(labels=boom))
    with caplog.at_level(logging.WARNING, logger="jobd"):
        _emit_event(tmp_path, "job_submitted", source="broker", job_id=7, project="p", n=1)

    assert _jobd_records(caplog) == [
        ("jobd", logging.WARNING, "event metric inc failed (job_submitted): registry gone")
    ]
    row = json.loads((tmp_path / "events.jsonl").read_text())
    assert {k: row[k] for k in ("source", "event", "job_id", "project", "payload")} == {
        "source": "broker",
        "event": "job_submitted",
        "job_id": 7,
        "project": "p",
        "payload": {"n": 1},
    }


def test_emit_event_names_the_event_when_the_append_fails(tmp_path, monkeypatch, caplog):
    # Positive control first: the same call, with a working append, writes
    # its row and warns about nothing.
    with caplog.at_level(logging.WARNING, logger="jobd"):
        _emit_event(tmp_path, "job_cancelled", source="broker", job_id=3)
    assert _jobd_records(caplog) == []
    assert json.loads((tmp_path / "events.jsonl").read_text())["job_id"] == 3

    def full(_logs_dir, _row):
        raise OSError("disk full")

    monkeypatch.setattr(broker_events._events, "append_event", full)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="jobd"):
        _emit_event(tmp_path, "job_cancelled", source="broker", job_id=4)
    assert _jobd_records(caplog) == [
        ("jobd", logging.WARNING, "event emit failed (job_cancelled): job_id=4: disk full")
    ]
