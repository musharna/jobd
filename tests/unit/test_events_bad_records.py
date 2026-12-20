"""`jobd.events`: one bad record in events.jsonl cannot break a read or a write.

A correctness review of `jobd.events` (2026-12-15) found `read_events` and
`append_event` letting a single bad line, or a rotation landing mid-read,
break or corrupt a whole `GET /events` page:

- a line that is JSON but not an object (`5`, `null`, `[1]`, `"source"`)
  raised `TypeError`/`AttributeError`, or came back as an "event";
- a line whose decoding raised something other than `JSONDecodeError` (an
  integer past Python's 4300-digit limit, nesting past the recursion limit)
  escaped the skip;
- `limit=0` returned one row;
- a rotation between the read of the live file and the open of the backup
  returned the live rows twice (the old live file is the backup by then);
- a torn last line (a crash or a full disk mid-write) swallowed the next
  appended event into one unparseable line;
- a line longer than a read chunk was re-copied and re-split on every chunk,
  so a 32 MB line took 11 s to read backwards.

Each test pairs the refused or repaired case with the valid path beside it.
(A stored lone surrogate is `GET /events`'s to skip, with its own warning, and
`POST /events` refuses one: tests/unit/test_events_route_correctness.py.)
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest

from jobd import events


def _row(i, **kw):
    base = {"ts": f"2026-06-01T00:{i:02d}:00+00:00", "source": "broker", "job_id": i}
    base.update(kw)
    return base


def _write_lines(path: Path, lines: list[str]) -> None:
    path.write_text("".join(line + "\n" for line in lines))


def _ids(rows):
    return [r["job_id"] for r in rows]


def _all(_row_):
    return True


def _has_source(row):
    # The broker's own predicate starts with this test (routes/events.py).
    return "source" in row


CUTOFF = datetime(2026, 1, 1, tzinfo=UTC)


# ---- a JSON line that is not an object ----


@pytest.mark.parametrize("line", ["5", "null", "true", "1.5", "[1]", "[]", '"source"', '"x"'])
@pytest.mark.parametrize("cutoff", [None, CUTOFF])
def test_a_json_line_that_is_not_an_object_is_skipped_and_the_rest_are_read(tmp_path, line, cutoff):
    live = tmp_path / events.EVENTS_FILENAME
    _write_lines(live, [json.dumps(_row(0)), line, json.dumps(_row(1))])
    out = events.read_events(tmp_path, match=_has_source, cutoff=cutoff, limit=10)
    assert out == [_row(0), _row(1)]
    # Positive control: the same file without the bad line reads the same.
    _write_lines(live, [json.dumps(_row(0)), json.dumps(_row(1))])
    assert events.read_events(tmp_path, match=_has_source, cutoff=cutoff, limit=10) == out


def test_a_non_object_line_never_reaches_the_callers_predicate(tmp_path):
    seen = []

    def match(row):
        seen.append(row)
        return True

    _write_lines(tmp_path / events.EVENTS_FILENAME, ['"source"', json.dumps(_row(0)), "[1]"])
    assert events.read_events(tmp_path, match=match, cutoff=None, limit=10) == [_row(0)]
    assert seen == [_row(0)]


# ---- a line whose decoding raises past JSONDecodeError ----


@pytest.mark.parametrize(
    "line",
    [
        '{"source": "broker", "n": ' + "1" * 5000 + "}",  # ValueError: int digit limit
        "[" * 100_000 + "]" * 100_000,  # RecursionError
    ],
    ids=["int-over-4300-digits", "nested-past-recursion-limit"],
)
def test_a_line_the_decoder_cannot_finish_is_skipped_like_malformed_json(tmp_path, line):
    _write_lines(
        tmp_path / events.EVENTS_FILENAME, [json.dumps(_row(0)), line, json.dumps(_row(1))]
    )
    out = events.read_events(tmp_path, match=_has_source, cutoff=None, limit=10)
    assert _ids(out) == [0, 1]


def test_a_long_integer_under_the_digit_limit_is_still_read(tmp_path):
    big = int("9" * 4000)
    _write_lines(tmp_path / events.EVENTS_FILENAME, [json.dumps(_row(0, n=big))])
    out = events.read_events(tmp_path, match=_all, cutoff=None, limit=10)
    assert out == [_row(0, n=big)]


# ---- limit ----


@pytest.mark.parametrize("limit", [0, -1])
def test_a_limit_below_one_returns_no_rows(tmp_path, limit):
    _write_lines(tmp_path / events.EVENTS_FILENAME, [json.dumps(_row(i)) for i in range(3)])
    assert events.read_events(tmp_path, match=_all, cutoff=None, limit=limit) == []
    # Positive control: limit 1 is the newest row.
    assert _ids(events.read_events(tmp_path, match=_all, cutoff=None, limit=1)) == [2]


# ---- a rotation during a read ----


def test_a_rotation_during_a_read_never_returns_a_row_twice(tmp_path, monkeypatch):
    backup = tmp_path / events.ROTATED_FILENAME
    live = tmp_path / events.EVENTS_FILENAME
    _write_lines(backup, [json.dumps(_row(0)), json.dumps(_row(1))])
    _write_lines(live, [json.dumps(_row(2)), json.dumps(_row(3))])
    monkeypatch.setenv("JOBD_EVENTS_MAX_BYTES", "1")

    appended = []

    def match(row):
        # A concurrent writer, deterministically placed: once the reader is
        # inside the live file, the next append rotates it to the backup.
        if row["job_id"] == 2 and not appended:
            events.append_event(tmp_path, _row(4))
            appended.append(True)
        return True

    out = events.read_events(tmp_path, match=match, cutoff=None, limit=10)
    # The rotation deleted rows 0 and 1 (the old backup) and moved 2 and 3 into
    # the backup's name; those were read already, from the live file.
    assert _ids(out) == [2, 3]
    # Control: the rotation really happened, and a read after it sees it.
    assert appended
    assert _ids(events.read_events(tmp_path, match=_all, cutoff=None, limit=10)) == [2, 3, 4]


def test_a_read_with_no_rotation_reads_the_backup_it_found(tmp_path):
    # Positive control for the check above: an append that does not rotate
    # leaves the backup in place, and the read goes on into it.
    _write_lines(tmp_path / events.ROTATED_FILENAME, [json.dumps(_row(0)), json.dumps(_row(1))])
    _write_lines(tmp_path / events.EVENTS_FILENAME, [json.dumps(_row(2)), json.dumps(_row(3))])
    appended = []

    def match(row):
        if row["job_id"] == 2 and not appended:
            events.append_event(tmp_path, _row(4))
            appended.append(True)
        return True

    out = events.read_events(tmp_path, match=match, cutoff=None, limit=10)
    assert _ids(out) == [0, 1, 2, 3]
    assert appended


def test_a_backup_deleted_during_a_read_is_not_an_error(tmp_path):
    # An operator clears the old backup while a read is in the live file: the
    # read returns what is left, not a 500. (Its positive control is the
    # no-rotation test above, which reads the backup it found.)
    backup = tmp_path / events.ROTATED_FILENAME
    _write_lines(backup, [json.dumps(_row(0)), json.dumps(_row(1))])
    _write_lines(tmp_path / events.EVENTS_FILENAME, [json.dumps(_row(2)), json.dumps(_row(3))])

    def match(row):
        if row["job_id"] == 2:
            backup.unlink(missing_ok=True)
        return True

    assert _ids(events.read_events(tmp_path, match=match, cutoff=None, limit=10)) == [2, 3]


def test_a_read_that_began_with_no_backup_does_not_read_one_rotated_in_since(tmp_path, monkeypatch):
    # The first rotation lands mid-read: the new backup is the live file the
    # read has just gone through.
    _write_lines(tmp_path / events.EVENTS_FILENAME, [json.dumps(_row(2)), json.dumps(_row(3))])
    monkeypatch.setenv("JOBD_EVENTS_MAX_BYTES", "1")
    appended = []

    def match(row):
        if row["job_id"] == 2 and not appended:
            events.append_event(tmp_path, _row(4))
            appended.append(True)
        return True

    assert _ids(events.read_events(tmp_path, match=match, cutoff=None, limit=10)) == [2, 3]
    assert (tmp_path / events.ROTATED_FILENAME).exists()


# ---- a torn last line ----


def test_an_append_after_a_torn_last_line_starts_on_its_own_line(tmp_path):
    live = tmp_path / events.EVENTS_FILENAME
    live.write_text(json.dumps(_row(0)) + "\n" + '{"ts": "2026-06-01T00:01:00+00:00", "sou')
    events.append_event(tmp_path, _row(2))
    events.append_event(tmp_path, _row(3))
    assert _ids(events.read_events(tmp_path, match=_all, cutoff=None, limit=10)) == [0, 2, 3]
    assert live.read_text().splitlines()[1] == '{"ts": "2026-06-01T00:01:00+00:00", "sou'


def test_an_append_to_a_whole_file_adds_exactly_one_line(tmp_path):
    # Positive control: no blank line is inserted when the file ends in "\n",
    # and an empty or missing file gets no leading newline.
    live = tmp_path / events.EVENTS_FILENAME
    events.append_event(tmp_path, _row(0))
    events.append_event(tmp_path, _row(1))
    assert live.read_text() == json.dumps(_row(0)) + "\n" + json.dumps(_row(1)) + "\n"
    live.write_bytes(b"")
    events.append_event(tmp_path, _row(2))
    assert live.read_text() == json.dumps(_row(2)) + "\n"


# ---- a line longer than a chunk ----


def _cpu_seconds(fn) -> float:
    best = float("inf")
    for _ in range(3):
        t0 = time.process_time()
        fn()
        best = min(best, time.process_time() - t0)
    return best


def test_a_line_longer_than_a_chunk_is_read_in_linear_time(tmp_path):
    # Not a wall-clock budget: the same input read two ways on the same host.
    # Read in one chunk it is one copy. In 4096 chunks of 1 KiB, a reader that
    # rebuilds the growing tail on every chunk copies ~L^2/(2*chunk) bytes (~8
    # GB here), whichever primitive it rebuilds with: the original `buf = read
    # + buf` measured ~890x the one-chunk read, a `b"".join([chunk, acc])`
    # rebuild ~150x. This reader measured ~2x. Timing is the only measure that
    # sees a join of exact `bytes`, which no bytes subclass can count
    # (tests/test_audit_scale.py counts the `+` and `split` kinds).
    #
    # The 1 KiB read also pays 4096 seeks, reads and loop turns the one-chunk
    # read does not, at whatever a syscall costs on the host: compared with the
    # one-chunk read alone, this linear reader measured 31x on CI's offline
    # pass (#396) and 21-30x here under strace. So that per-chunk cost is
    # measured on its own, with the same bytes in the same 1 KiB chunks but in
    # ~1 KB lines (nothing to stitch), and only the long line's excess over it
    # is set against one pass over the data.
    p = tmp_path / "long.jsonl"
    size = 4 * 1024 * 1024
    p.write_bytes(b"x" * size + b"\nshort\n")
    short_lines = tmp_path / "lines.jsonl"
    n_short = (size + 7) // 1000
    short_lines.write_bytes((b"x" * 999 + b"\n") * n_short)

    def chunked():
        assert len(list(events._iter_lines_reverse(p, chunk_size=1024))) == 2

    def chunked_short_lines():
        assert len(list(events._iter_lines_reverse(short_lines, chunk_size=1024))) == n_short

    def whole():
        assert len(list(events._iter_lines_reverse(p, chunk_size=size + 16))) == 2

    excess = _cpu_seconds(chunked) - _cpu_seconds(chunked_short_lines)
    ratio = excess / max(_cpu_seconds(whole), 1e-4)
    assert ratio < 20, f"stitching the long line cost {ratio:.0f}x one pass over it"
    # And it returns the same lines either way.
    assert list(events._iter_lines_reverse(p, chunk_size=1024)) == list(
        events._iter_lines_reverse(p, chunk_size=size + 16)
    )
