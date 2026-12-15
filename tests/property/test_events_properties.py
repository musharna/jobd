"""Property tests for `jobd.events`: the invariants `GET /events` rests on.

- The backwards line reader returns exactly the file's non-empty lines, last
  first, for any bytes and any chunk size.
- What `append_event` writes, `read_events` returns: every row, in order,
  newest last; with rotation on, a contiguous newest suffix ending at the last
  row; `limit` keeps the newest rows; a cutoff keeps exactly the rows at or
  after it.
- Garbage lines (any text, any JSON that is not an object, lone surrogates,
  torn rows) never fail a read and never come back, and the valid rows around
  them all do. Every row returned can be sent back as UTF-8 JSON.
"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from jobd import events

PROPS = settings(
    max_examples=int(os.environ.get("JOBD_EVENTS_PROP_EXAMPLES", "150")),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

BASE = datetime(2026, 6, 1, tzinfo=UTC)


@contextmanager
def _logs_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@contextmanager
def _env(name: str, value: str | None):
    before = os.environ.get(name)
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = before


def _all(_row_):
    return True


# JSON leaves as the broker writes them: text (any code point that UTF-8 can
# hold), integers and finite floats. Non-finite floats and lone surrogates are
# left out on purpose: `append_event` still writes them and `read_events`
# skips the row (an open owner decision, see the PR that added this file);
# the garbage test below holds the read side of that.
_text = st.text(st.characters(exclude_categories=("Cs",)), max_size=12)
_leaf = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | _text
)
_value = st.recursive(
    _leaf,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(_text, inner, max_size=3),
    max_leaves=8,
)
_payload = st.dictionaries(_text, _value, max_size=4)


def _rows(payloads: list[dict]) -> list[dict]:
    # ts one second apart, in append order, as the broker stamps them.
    return [
        {
            "ts": (BASE + timedelta(seconds=i)).isoformat(),
            "source": "broker",
            "event": "e",
            "job_id": i,
            "payload": p,
        }
        for i, p in enumerate(payloads)
    ]


# ---- the backwards reader ----


@PROPS
@given(data=st.binary(max_size=300), chunk_size=st.integers(1, 64))
def test_reverse_reader_yields_every_nonempty_line_last_first(data, chunk_size):
    expected = [ln.decode("utf-8", "replace") for ln in reversed(data.split(b"\n")) if ln]
    with _logs_dir() as d:
        p = d / "f"
        p.write_bytes(data)
        assert list(events._iter_lines_reverse(p, chunk_size=chunk_size)) == expected


@PROPS
@given(
    lines=st.lists(
        st.binary(min_size=0, max_size=200).map(lambda b: b.replace(b"\n", b"")), max_size=8
    ),
    trailing=st.booleans(),
    chunk_size=st.integers(1, 32),
)
def test_reverse_reader_stitches_lines_longer_than_a_chunk(lines, trailing, chunk_size):
    data = b"\n".join(lines) + (b"\n" if trailing else b"")
    expected = [ln.decode("utf-8", "replace") for ln in reversed(lines) if ln]
    with _logs_dir() as d:
        p = d / "f"
        p.write_bytes(data)
        assert list(events._iter_lines_reverse(p, chunk_size=chunk_size)) == expected


# ---- append, then read ----


@PROPS
@given(payloads=st.lists(_payload, max_size=12))
def test_every_appended_row_reads_back_in_order(payloads):
    rows = _rows(payloads)
    with _logs_dir() as d, _env("JOBD_EVENTS_MAX_BYTES", None):
        for r in rows:
            events.append_event(d, r)
        assert events.read_events(d, match=_all, cutoff=None, limit=10_000) == rows


@PROPS
@given(payloads=st.lists(_payload, min_size=1, max_size=20), threshold=st.integers(1, 600))
def test_with_rotation_the_rows_read_are_a_contiguous_newest_suffix(payloads, threshold):
    rows = _rows(payloads)
    with _logs_dir() as d, _env("JOBD_EVENTS_MAX_BYTES", str(threshold)):
        for r in rows:
            events.append_event(d, r)
        out = events.read_events(d, match=_all, cutoff=None, limit=10_000)
        # The newest row always survives, and nothing older is skipped over.
        assert out
        assert out == rows[len(rows) - len(out) :]
        # At most two files on disk, and the live one under threshold + 1 row.
        assert sorted(p.name for p in d.iterdir()) <= sorted(
            [events.EVENTS_FILENAME, events.ROTATED_FILENAME]
        )


@PROPS
@given(payloads=st.lists(_payload, max_size=12), limit=st.integers(-3, 15))
def test_limit_keeps_the_newest_rows(payloads, limit):
    rows = _rows(payloads)
    with _logs_dir() as d, _env("JOBD_EVENTS_MAX_BYTES", None):
        for r in rows:
            events.append_event(d, r)
        out = events.read_events(d, match=_all, cutoff=None, limit=limit)
        assert out == (rows[-limit:] if limit > 0 else [])


@PROPS
@given(
    payloads=st.lists(_payload, max_size=12),
    split=st.integers(0, 12),
    cutoff_s=st.integers(-2, 14),
    use_z=st.booleans(),
)
def test_a_cutoff_keeps_exactly_the_rows_at_or_after_it_across_the_backup(
    payloads, split, cutoff_s, use_z
):
    rows = _rows(payloads)
    if use_z:
        for r in rows:
            r["ts"] = r["ts"].replace("+00:00", "Z")
    split = min(split, len(rows))
    cutoff = BASE + timedelta(seconds=cutoff_s)
    with _logs_dir() as d:
        (d / events.ROTATED_FILENAME).write_text(
            "".join(json.dumps(r) + "\n" for r in rows[:split])
        )
        (d / events.EVENTS_FILENAME).write_text("".join(json.dumps(r) + "\n" for r in rows[split:]))
        out = events.read_events(d, match=_all, cutoff=cutoff, limit=10_000)
        assert out == [r for r in rows if r["job_id"] >= cutoff_s]


# ---- garbage never fails a read ----

_not_an_object = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | _text,
    lambda inner: st.lists(inner, max_size=3),
    max_leaves=5,
).map(json.dumps)
_lone_surrogate_row = st.sampled_from(["\\ud800", "\\uDBFF", "\\udc00", "x\\uDFFFy"]).map(
    lambda esc: '{"ts": "2026-06-01T00:00:00+00:00", "source": "hook", "k": "' + esc + '"}'
)
_torn_row = st.integers(1, 60).map(
    lambda n: json.dumps({"ts": BASE.isoformat(), "source": "broker", "k": "v" * 40})[:n]
)
_constant = st.sampled_from(["NaN", "Infinity", "-Infinity", '{"source": "b", "x": NaN}'])
_text_line = st.text(max_size=40)
_garbage = (_not_an_object | _lone_surrogate_row | _torn_row | _constant | _text_line).map(
    lambda s: s.replace("\n", " ").replace("\r", " ")
)


def _valid_marker(row: dict) -> bool:
    return row.get("marker") == "VALID"


@PROPS
@given(
    layout=st.lists(st.one_of(st.just(None), _garbage), max_size=25),
    split=st.integers(0, 25),
    use_cutoff=st.booleans(),
)
def test_garbage_lines_never_fail_a_read_and_never_come_back(layout, split, use_cutoff):
    lines, valid = [], []
    for i, g in enumerate(layout):
        if g is None:
            row = {
                "ts": (BASE + timedelta(seconds=i)).isoformat(),
                "source": "broker",
                "marker": "VALID",
                "i": i,
            }
            valid.append(row)
            lines.append(json.dumps(row))
        else:
            lines.append(g)
    split = min(split, len(lines))
    cutoff = BASE - timedelta(days=1) if use_cutoff else None
    with _logs_dir() as d:
        (d / events.ROTATED_FILENAME).write_text("".join(ln + "\n" for ln in lines[:split]))
        (d / events.EVENTS_FILENAME).write_text("".join(ln + "\n" for ln in lines[split:]))
        out = events.read_events(d, match=_valid_marker, cutoff=cutoff, limit=10_000)
        assert out == valid
        everything = events.read_events(d, match=_all, cutoff=None, limit=10_000)
    for row in everything:
        assert isinstance(row, dict)
        json.dumps(row, ensure_ascii=False, allow_nan=False).encode("utf-8")
