"""`jobd.events`: one bad record in events.jsonl cannot break a read or a write.

A correctness review of `jobd.events` (2026-12-15) found `read_events` and
`append_event` letting a single bad line, or a rotation landing mid-read,
break or corrupt a whole `GET /events` page:

- a line that is JSON but not an object (`5`, `null`, `[1]`, `"source"`)
  raised `TypeError`/`AttributeError`, or came back as an "event";
- a line whose decoding raised something other than `JSONDecodeError` (an
  integer past Python's 4300-digit limit, nesting past the recursion limit)
  escaped the skip;
- a row holding a lone surrogate, which `POST /events` accepts, was returned
  and could not be encoded as UTF-8: every later `GET /events` that reached it
  was a 500;
- `limit=0` returned one row;
- a rotation between the read of the live file and the open of the backup
  returned the live rows twice and the backup's not at all;
- a torn last line (a crash or a full disk mid-write) swallowed the next
  appended event into one unparseable line;
- a line longer than a read chunk was re-copied and re-split on every chunk,
  so a 32 MB line took 11 s to read backwards.

Each test pairs the refused or repaired case with the valid path beside it.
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


# ---- a row that cannot be sent back as UTF-8 ----


def test_a_row_holding_a_lone_surrogate_is_skipped_and_a_surrogate_pair_is_read(tmp_path):
    lone = '{"ts": "2026-06-01T00:01:00+00:00", "source": "hook", "job_id": 1, "k": "\\ud800"}'
    upper = '{"ts": "2026-06-01T00:02:00+00:00", "source": "hook", "job_id": 2, "k": "a\\uDFFFb"}'
    # Positive control: an escaped pair is one character (U+1F600), valid UTF-8.
    pair = (
        '{"ts": "2026-06-01T00:03:00+00:00", "source": "hook", "job_id": 3, "k": "\\ud83d\\ude00"}'
    )
    # An escaped backslash before "ud800" is the text \ud800, not a surrogate.
    text = '{"ts": "2026-06-01T00:04:00+00:00", "source": "hook", "job_id": 4, "k": "\\\\ud800"}'
    _write_lines(tmp_path / events.EVENTS_FILENAME, [json.dumps(_row(0)), lone, upper, pair, text])
    out = events.read_events(tmp_path, match=_all, cutoff=None, limit=10)
    assert _ids(out) == [0, 3, 4]
    assert out[1]["k"] == "\N{GRINNING FACE}"
    assert out[2]["k"] == "\\ud800"
    for row in out:
        json.dumps(row, ensure_ascii=False).encode("utf-8")


def test_an_event_posted_with_a_lone_surrogate_does_not_break_get_events(client_logs):
    # Through the real broker routes: POST /events takes the surrogate (its
    # body is valid JSON), and GET /events must still answer for the rest.
    client, _logs = client_logs
    ok = client.post("/events", json={"event": "good", "source": "hook", "payload": {"k": "v"}})
    assert ok.status_code == 204
    bad = client.post(
        "/events",
        content=b'{"event": "bad", "source": "hook", "payload": {"k": "\\ud800"}}',
        headers={"content-type": "application/json"},
    )
    assert bad.status_code == 204
    after = client.post("/events", json={"event": "after", "source": "hook"})
    assert after.status_code == 204

    r = client.get("/events", params={"source": "hook"})
    assert r.status_code == 200, r.text
    assert [e["event"] for e in r.json()] == ["good", "after"]


# ---- limit ----


@pytest.mark.parametrize("limit", [0, -1])
def test_a_limit_below_one_returns_no_rows(tmp_path, limit):
    _write_lines(tmp_path / events.EVENTS_FILENAME, [json.dumps(_row(i)) for i in range(3)])
    assert events.read_events(tmp_path, match=_all, cutoff=None, limit=limit) == []
    # Positive control: limit 1 is the newest row.
    assert _ids(events.read_events(tmp_path, match=_all, cutoff=None, limit=1)) == [2]


# ---- a rotation during a read ----


def test_a_rotation_during_a_read_neither_repeats_nor_drops_rows(tmp_path, monkeypatch):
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
    assert _ids(out) == [0, 1, 2, 3]
    # Control: the rotation really happened, and a read after it sees it.
    assert appended
    assert _ids(events.read_events(tmp_path, match=_all, cutoff=None, limit=10)) == [2, 3, 4]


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
    # Read in one chunk it is one copy; in 512 chunks of 8 KiB the old code
    # re-copied and re-split the growing tail every time (~1 GB of work here,
    # >100x the one-chunk read). Linear reading keeps the two within a small
    # factor of each other.
    p = tmp_path / "long.jsonl"
    size = 4 * 1024 * 1024
    p.write_bytes(b"x" * size + b"\nshort\n")

    def chunked():
        assert len(list(events._iter_lines_reverse(p, chunk_size=8192))) == 2

    def whole():
        assert len(list(events._iter_lines_reverse(p, chunk_size=size + 16))) == 2

    ratio = _cpu_seconds(chunked) / max(_cpu_seconds(whole), 1e-4)
    assert ratio < 20, f"chunked read took {ratio:.0f}x the single-chunk read"
    # And it returns the same lines either way.
    assert list(events._iter_lines_reverse(p, chunk_size=8192)) == list(
        events._iter_lines_reverse(p, chunk_size=size + 16)
    )
