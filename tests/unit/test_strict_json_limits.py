"""strict_json refuses what the broker cannot write back: a number literal that
overflows a float, and nesting past MAX_DEPTH, through every entry point.

The route-level reproductions live in tests/test_audit_{hostile,scale,fuzz}.py;
these pin the exact boundaries, and that `read_events` skips such a line already
on disk (written before ingest refused it) instead of returning it.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from jobd import events, strict_json

# The limit CHANGELOG states, pinned here so a change to it is a decision.
MAX_DEPTH = 512

ENTRY_POINTS = {
    "loads(str)": strict_json.loads,
    "loads(bytes)": lambda s: strict_json.loads(s.encode()),
    "loads(utf-16)": lambda s: strict_json.loads(s.encode("utf-16")),
    "decode_str": strict_json.decode_str,
}


def _lists(depth: int) -> str:
    return "[" * depth + "]" * depth


def _objects(depth: int) -> str:
    return '{"a":' * depth + "1" + "}" * depth


@pytest.mark.parametrize("decode", ENTRY_POINTS.values(), ids=ENTRY_POINTS.keys())
def test_nesting_is_refused_one_level_past_max_depth(decode):
    assert strict_json.MAX_DEPTH == MAX_DEPTH
    for nest in (_lists, _objects):
        assert decode(nest(MAX_DEPTH)) == json.loads(nest(MAX_DEPTH))
        with pytest.raises(json.JSONDecodeError, match=f"nested deeper than {MAX_DEPTH} levels"):
            decode(nest(MAX_DEPTH + 1))
    # The deep branch is found wherever it sits, not only in the first child.
    with pytest.raises(json.JSONDecodeError, match="nested deeper"):
        decode('{"x": [], "y": [1, ' + _lists(MAX_DEPTH) + "]}")
    # Wide is not deep: more brackets than MAX_DEPTH, in values and in strings,
    # at depth 3, is read.
    wide = '{"s": "' + "[{" * MAX_DEPTH + '", "l": [' + ",".join(["[{}]"] * MAX_DEPTH) + "]}"
    assert decode(wide) == json.loads(wide)


@pytest.mark.parametrize("decode", ENTRY_POINTS.values(), ids=ENTRY_POINTS.keys())
def test_a_number_that_overflows_a_float_is_refused(decode):
    assert decode('{"a": [1e308, -1.7976931348623157e308, 1e-400, 2.5]}') == {
        "a": [1e308, -1.7976931348623157e308, 0.0, 2.5]
    }
    for literal in ("1e400", "-1e400", "1.8e308", "1" * 400 + ".0"):
        with pytest.raises(json.JSONDecodeError, match="out of range for a float") as exc:
            decode(f'{{"a": {literal}}}')
        assert exc.value.msg.startswith(literal[:37])
    # The caller's literal is echoed in a 422: up to 40 characters whole, longer cut.
    for literal, shown in (
        ("1" * 36 + "e400", "1" * 36 + "e400"),
        ("1" * 37 + "e400", "1" * 37 + "..."),
    ):
        with pytest.raises(json.JSONDecodeError) as exc:
            decode(literal)
        assert exc.value.msg == f"{shown} is out of range for a float"


def test_read_events_skips_a_stored_line_that_overflows_or_nests_too_deep(tmp_path):
    def row(event: str, payload: object) -> str:
        ts = datetime(2026, 1, 1, tzinfo=UTC).isoformat()
        return json.dumps({"ts": ts, "source": "hook", "event": event, "payload": payload})

    deep = row("deep", "X").replace('"X"', _lists(MAX_DEPTH))
    edge = row("edge", "X").replace('"X"', _lists(MAX_DEPTH - 2))
    lines = [
        row("before", {"a": 1.5}),
        row("ovf", "X").replace('"X"', "1e400"),
        deep,
        edge,
        row("after", {"a": 1e300}),
    ]
    (tmp_path / events.EVENTS_FILENAME).write_text("\n".join(lines) + "\n")

    got = events.read_events(tmp_path, match=lambda r: True, cutoff=None, limit=10)

    assert [r["event"] for r in got] == ["before", "edge", "after"]
    assert got[-1]["payload"] == {"a": 1e300}


@pytest.mark.parametrize("decode", ENTRY_POINTS.values(), ids=ENTRY_POINTS.keys())
def test_only_a_source_with_more_brackets_than_max_depth_is_walked(decode, monkeypatch):
    """Every request body and events.jsonl line is read through here, so the
    walk is skipped when counting "[" and "{" already bounds the depth."""
    walked: list[object] = []
    monkeypatch.setattr(strict_json, "_refuse_past_max_depth", walked.append)
    at_limit = "[" + "{},[]," * ((MAX_DEPTH - 1) // 2) + "{}]"
    assert at_limit.count("[") + at_limit.count("{") == MAX_DEPTH
    decode(at_limit)
    assert walked == []
    decode(at_limit[:-1] + ",{}]")
    assert len(walked) == 1
