"""Exact-value tests for every function of `jobd.events` (#189).

A whole-module mutation sweep of `jobd.events` left survivors in each function
the existing tests in `tests/test_events.py` touch only on their happy path:
the rotation threshold was never set to 0 or 1, never hit to the byte; no row
carried a value JSON cannot encode; no `ts` was naive, offset or `Z`-suffixed;
no line held bytes that are not UTF-8, and no chunk boundary fell one byte from
the start of the file; and `read_events` never met a missing live file, a
blank line, an unparseable `ts` under a cutoff, or a cutoff crossed in the live
file while a backup sat beside it.
"""

from __future__ import annotations

import pytest

from jobd import events

# ---- max_bytes ----


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", 1),  # the smallest positive threshold is honoured
        (" 4096 ", 4096),  # surrounding whitespace is not an error
        ("0", events.DEFAULT_MAX_BYTES),  # zero is not positive: fail soft
        ("-1", events.DEFAULT_MAX_BYTES),
        ("1.5", events.DEFAULT_MAX_BYTES),  # unparseable as int
        ("", events.DEFAULT_MAX_BYTES),
        ("   ", events.DEFAULT_MAX_BYTES),
    ],
)
def test_max_bytes_reads_the_override_or_falls_back(monkeypatch, raw, expected):
    monkeypatch.setenv("JOBD_EVENTS_MAX_BYTES", raw)
    assert events.max_bytes() == expected


def test_max_bytes_unset_is_the_50_mb_default(monkeypatch):
    monkeypatch.delenv("JOBD_EVENTS_MAX_BYTES", raising=False)
    assert events.max_bytes() == events.DEFAULT_MAX_BYTES == 50 * 1024 * 1024


# ---- _maybe_rotate ----


def test_maybe_rotate_moves_the_live_file_when_it_reaches_the_threshold_exactly(
    tmp_path, monkeypatch
):
    live = tmp_path / events.EVENTS_FILENAME
    backup = tmp_path / events.ROTATED_FILENAME
    live.write_bytes(b"x" * 10)

    # One byte under the threshold: left in place.
    monkeypatch.setenv("JOBD_EVENTS_MAX_BYTES", "11")
    events._maybe_rotate(tmp_path)
    assert live.read_bytes() == b"x" * 10
    assert not backup.exists()

    # Exactly at the threshold: rotated whole into the backup.
    monkeypatch.setenv("JOBD_EVENTS_MAX_BYTES", "10")
    events._maybe_rotate(tmp_path)
    assert not live.exists()
    assert backup.read_bytes() == b"x" * 10


def test_maybe_rotate_without_a_live_file_is_a_no_op(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBD_EVENTS_MAX_BYTES", "1")
    events._maybe_rotate(tmp_path)
    assert list(tmp_path.iterdir()) == []


# ---- append_event ----


def test_append_event_writes_values_json_cannot_encode_as_their_str(tmp_path):
    from datetime import UTC, datetime
    from pathlib import PurePosixPath

    row = {
        "ts": "2026-06-01T00:00:00+00:00",
        "event": "job_submitted",
        "payload": {
            "when": datetime(2026, 6, 1, 12, 30, tzinfo=UTC),
            "where": PurePosixPath("runs/a"),
            "n": 3,
        },
    }
    events.append_event(tmp_path, row)
    text = (tmp_path / events.EVENTS_FILENAME).read_text()
    assert text == (
        '{"ts": "2026-06-01T00:00:00+00:00", "event": "job_submitted", '
        '"payload": {"when": "2026-06-01 12:30:00+00:00", "where": "runs/a", "n": 3}}\n'
    )


# ---- _parse_ts ----


def test_parse_ts_reads_z_offset_and_naive_stamps_as_aware_instants():
    from datetime import UTC, datetime, timedelta, timezone

    assert events._parse_ts("2026-06-01T00:05:00Z") == datetime(2026, 6, 1, 0, 5, tzinfo=UTC)
    assert events._parse_ts("2026-06-01T00:05:00+00:00") == datetime(2026, 6, 1, 0, 5, tzinfo=UTC)

    # An explicit offset is kept, not overwritten with UTC.
    plus2 = events._parse_ts("2026-06-01T00:05:00+02:00")
    assert plus2 == datetime(2026, 6, 1, 0, 5, tzinfo=timezone(timedelta(hours=2)))
    assert plus2.utcoffset() == timedelta(hours=2)

    # A naive stamp is read as UTC.
    naive = events._parse_ts("2026-06-01T00:05:00")
    assert naive == datetime(2026, 6, 1, 0, 5, tzinfo=UTC)
    assert naive.tzinfo is UTC


def test_parse_ts_refuses_what_fromisoformat_refuses_and_accepts_the_rest():
    from datetime import UTC, datetime

    # Lower-case "z" is not ISO-8601 to fromisoformat; it is not rewritten.
    assert events._parse_ts("2026-06-01T00:05:00z") is None
    assert events._parse_ts("not a time") is None
    assert events._parse_ts(None) is None
    assert events._parse_ts(1748736300) is None
    # Positive control, same shape as the refused lower-case form.
    assert events._parse_ts("2026-06-01T00:05:00Z") == datetime(2026, 6, 1, 0, 5, tzinfo=UTC)


# ---- _iter_lines_reverse ----


@pytest.mark.parametrize("chunk_size", range(1, 9))
def test_iter_lines_reverse_is_the_same_for_every_chunk_size(tmp_path, chunk_size):
    # 7 bytes, so with chunk_size 2 (and 3, 6) the last read starts one byte
    # from the start of the file: that byte holds the first line's first char.
    p = tmp_path / "f.txt"
    p.write_bytes(b"AB\nC\nDE")
    assert list(events._iter_lines_reverse(p, chunk_size=chunk_size)) == ["DE", "C", "AB"]


def test_iter_lines_reverse_replaces_bytes_that_are_not_utf8(tmp_path):
    # The first line comes out of the held-back buffer after the loop; the
    # second from inside the loop. Both decode with "replace", never raise.
    p = tmp_path / "f.txt"
    p.write_bytes(b"\xffA\nB\xfe\n")
    assert list(events._iter_lines_reverse(p)) == ["B�", "�A"]
    # Positive control: valid multi-byte UTF-8 is decoded, not replaced.
    p.write_bytes("µs\nσ\n".encode())
    assert list(events._iter_lines_reverse(p)) == ["σ", "µs"]


# ---- read_events ----


def _row(i, **kw):
    # ts is minute i, so file order is ts order, as the broker writes it.
    base = {"ts": f"2026-06-01T00:{i:02d}:00+00:00", "source": "broker", "job_id": i}
    base.update(kw)
    return base


def _write(path, rows):
    import json

    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _ids(rows):
    return [r["job_id"] for r in rows]


def _all(_row_):
    return True


def _cutoff(minute):
    from datetime import UTC, datetime

    return datetime(2026, 6, 1, 0, minute, tzinfo=UTC)


def test_read_events_reads_the_backup_when_the_live_file_is_missing(tmp_path):
    # Live file absent (e.g. rotated, nothing appended since): the backup
    # still answers.
    _write(tmp_path / events.ROTATED_FILENAME, [_row(0), _row(1)])
    assert _ids(events.read_events(tmp_path, match=_all, cutoff=None, limit=10)) == [0, 1]
    # And both together, backup first.
    _write(tmp_path / events.EVENTS_FILENAME, [_row(2)])
    assert _ids(events.read_events(tmp_path, match=_all, cutoff=None, limit=10)) == [0, 1, 2]


def test_read_events_skips_a_blank_line_and_reads_past_it(tmp_path):
    import json

    (tmp_path / events.EVENTS_FILENAME).write_text(
        json.dumps(_row(0)) + "\n   \n" + json.dumps(_row(1)) + "\n"
    )
    assert _ids(events.read_events(tmp_path, match=_all, cutoff=None, limit=10)) == [0, 1]


def test_read_events_skips_a_row_with_no_usable_ts_under_a_cutoff_and_reads_past_it(tmp_path):
    rows = [
        _row(4),  # older than the cutoff: the stop
        _row(6),
        _row(7, ts="garbage"),  # unparseable: skipped, not the stop
        _row(8, ts=None),  # missing: skipped, not the stop
        _row(9),
    ]
    _write(tmp_path / events.EVENTS_FILENAME, rows)
    out = events.read_events(tmp_path, match=_all, cutoff=_cutoff(5), limit=10)
    assert _ids(out) == [6, 9]
    # Without a cutoff the ts is not read, and every row comes back.
    out = events.read_events(tmp_path, match=_all, cutoff=None, limit=10)
    assert _ids(out) == [4, 6, 7, 8, 9]


def test_read_events_does_not_read_the_backup_once_the_live_file_crosses_the_cutoff(
    tmp_path, monkeypatch
):
    # Both files are opened together (one rotation state); this records which
    # of them is read.
    opened = []
    real = events._iter_file_lines_reverse

    def spy(f, *a, **kw):
        from pathlib import Path

        opened.append(Path(f.name).name)
        return real(f, *a, **kw)

    monkeypatch.setattr(events, "_iter_file_lines_reverse", spy)
    _write(tmp_path / events.ROTATED_FILENAME, [_row(0), _row(1)])
    _write(tmp_path / events.EVENTS_FILENAME, [_row(2), _row(3), _row(4)])

    out = events.read_events(tmp_path, match=_all, cutoff=_cutoff(3), limit=10)
    assert _ids(out) == [3, 4]
    assert opened == [events.EVENTS_FILENAME]

    # Positive control: a cutoff the live file does not cross reads on into
    # the backup.
    opened.clear()
    out = events.read_events(tmp_path, match=_all, cutoff=_cutoff(1), limit=10)
    assert _ids(out) == [1, 2, 3, 4]
    assert opened == [events.EVENTS_FILENAME, events.ROTATED_FILENAME]
