"""`jobd.broker.events._emit_event` writes rows every reader can return.

A string holding a lone surrogate (``"\\ud800"`` in a POST /events body, or a
file name that is not UTF-8, which Python decodes to U+DC80..U+DCFF) was
written to events.jsonl as a ``\\ud800`` escape. Reading it back gives the
surrogate again, which no UTF-8 response can carry, so every later
``GET /events`` that reached the row was a 500, not just the one row.
"""

from __future__ import annotations

import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st
from starlette.responses import JSONResponse

from jobd import events as jobd_events
from jobd.broker.events import _emit_event


def _lines(logs_dir: Path) -> list[str]:
    return (logs_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()


def test_a_lone_surrogate_is_written_as_the_replacement_character_and_the_rest_kept(tmp_path):
    _emit_event(
        tmp_path,
        "hook_\ud800",
        source="hook",
        job_id=3,
        project="p\udfff",
        note="a\ud800b",
        nested={"k\udc80": ["x", "\udcff", 1, 2.5, None, True]},
    )
    (line,) = _lines(tmp_path)
    row = json.loads(line)
    # Every string encodes as UTF-8, so a JSON response can carry the row.
    json.dumps(row, ensure_ascii=False).encode("utf-8")
    assert row["event"] == "hook_�"
    assert row["project"] == "p�"
    assert row["job_id"] == 3
    assert row["source"] == "hook"
    assert row["payload"] == {
        "note": "a�b",
        "nested": {"k\\udc80": ["x", "�", 1, 2.5, None, True]},
    }


def test_valid_unicode_including_astral_characters_is_written_unchanged(tmp_path):
    # Positive control: only lone surrogates are replaced. A character outside
    # the BMP is one code point in Python, not a surrogate pair.
    text = "日本語 — é 😀 \U0010fffd �"
    _emit_event(tmp_path, "job_submitted", source="broker", project=text, note=text)
    row = json.loads(_lines(tmp_path)[0])
    assert row["project"] == text
    assert row["payload"] == {"note": text}


def test_a_surrogate_pair_is_written_as_the_character_it_spells(tmp_path):
    # Two code points, high then low: the old `\\ud83d\\ude00` escapes read
    # back as one emoji, and still do. A pair split by another character does
    # not join.
    _emit_event(
        tmp_path, "x", source="broker", pair=chr(0xD83D) + chr(0xDE00), split="\ud83dx\ude00"
    )
    row = json.loads(_lines(tmp_path)[0])
    assert row["payload"] == {"pair": "😀", "split": "�x�"}


def test_keys_that_differ_only_in_a_lone_surrogate_all_survive(tmp_path, caplog):
    """Review of #331: U+FFFD in keys made "a\\ud800" and "a\\udc00" one key,
    and the JSON round trip kept only the last entry, with no log line. A key
    keeps its lone surrogate as escape text instead, so it stays distinct."""
    hi, lo = chr(0xD800), chr(0xDC00)
    _emit_event(
        tmp_path,
        "x",
        source="hook",
        **{"a" + hi: 1, "a" + lo: 2},
        nested={"k" + chr(0xDCFF): [{"j" + hi: 3, "j" + lo: 4}], "k" + chr(0xDCFE): 5},
        pair_key={chr(0xD83D) + chr(0xDE00): 6},
        clean={"a": 7, "b": 8},
    )
    payload = json.loads(_lines(tmp_path)[0])["payload"]
    assert payload == {
        "a\\ud800": 1,
        "a\\udc00": 2,
        "nested": {"k\\udcff": [{"j\\ud800": 3, "j\\udc00": 4}], "k\\udcfe": 5},
        "pair_key": {chr(0x1F600): 6},
        "clean": {"a": 7, "b": 8},
    }
    assert [r for r in caplog.records if r.name == "jobd"] == []


def test_a_repaired_key_that_spells_an_existing_key_keeps_the_first_and_says_so(tmp_path, caplog):
    # The one collision left: a clean key that is the escape text itself.
    _emit_event(tmp_path, "x", source="hook", **{"a\\ud800": "clean", "a" + chr(0xD800): "bad"})
    assert json.loads(_lines(tmp_path)[0])["payload"] == {"a\\ud800": "clean"}
    (msg,) = [r.getMessage() for r in caplog.records if r.name == "jobd"]
    assert msg == (
        "event 'x': payload key 'a\\ud800' is written as 'a\\\\ud800', "
        "which an earlier key already holds; dropped"
    )


def test_a_repaired_row_is_written_as_default_str_would_write_it(tmp_path):
    # The repair walks the row itself, so it must match json.dumps(default=str)
    # on everything but the bad text: int keys, tuples, numbers, non-JSON values.
    when = datetime(2026, 1, 2, tzinfo=UTC)
    _emit_event(
        tmp_path,
        "x",
        source="broker",
        bad="a" + chr(0xD800),
        nums={1: 1.5, 2: True, 3: None},
        tup=(1, "t" + chr(0xDC00)),
        when=when,
    )
    assert json.loads(_lines(tmp_path)[0])["payload"] == {
        "bad": "a�",
        "nums": {"1": 1.5, "2": True, "3": None},
        "tup": [1, "t�"],
        "when": str(when),
    }


def test_a_non_json_payload_value_is_still_written_as_its_str(tmp_path):
    # `default=str` in the append is kept: a Path, a datetime, a set.
    when = datetime(2026, 1, 2, 3, 4, tzinfo=UTC)
    _emit_event(tmp_path, "x", source="broker", path=Path("/a/b"), when=when)
    row = json.loads(_lines(tmp_path)[0])
    assert row["payload"] == {"path": "/a/b", "when": str(when)}


def test_a_path_from_a_non_utf8_file_name_is_written_readable(tmp_path):
    # os.fsdecode(b"\xff") is "\udcff": what os.listdir gives for such a name.
    _emit_event(tmp_path, "x", source="broker", path=Path("/logs/") / "job-\udcff.log")
    row = json.loads(_lines(tmp_path)[0])
    assert row["payload"] == {"path": "/logs/job-�.log"}


def test_an_unserializable_payload_is_logged_and_nothing_written(tmp_path, caplog):
    # A tuple key is refused by json.dumps: still swallowed, as the docstring says.
    _emit_event(tmp_path, "x", source="broker", bad={(1, 2): "v"})
    assert not (tmp_path / "events.jsonl").exists()
    assert any("event emit failed (x)" in r.getMessage() for r in caplog.records)
    # Positive control: the next emit writes.
    _emit_event(tmp_path, "y", source="broker", ok={"1": "v"})
    assert json.loads(_lines(tmp_path)[0])["payload"] == {"ok": {"1": "v"}}


def test_a_broker_row_with_a_lone_surrogate_is_returned_by_get_events(client, logs_dir):
    """Real HTTP read of a row the broker itself wrote.

    POST /events now refuses a surrogate at ingest (422, from the route), so
    what still reaches the writer is the broker's own text: a file name that
    is not UTF-8 decodes to U+DC80..U+DCFF. GET /events skips a row it cannot
    send; written by `_emit_event`, the row can be sent, so it is returned.
    """
    bad = '{"source":"hook","event":"x","project":"p","payload":{"k\\udc80":"\\ud800"}}'
    hdr = {"content-type": "application/json"}
    assert client.post("/events", content=bad, headers=hdr).status_code == 422

    _emit_event(
        logs_dir,
        "job_log_rotated",
        source="broker",
        project="p" + chr(0xDCFF),
        path=Path("/logs") / ("job-" + chr(0xDCFF) + ".log"),
        names={"job-" + chr(0xDCFE): 1, "job-" + chr(0xDCFF): 2},
    )
    good = '{"source":"hook","event":"ok","payload":{"k":"fine"}}'
    assert client.post("/events", content=good, headers=hdr).status_code == 204

    r = client.get("/events")
    assert r.status_code == 200, r.text
    rows = [(e["event"], e["project"], e["payload"]) for e in r.json()]
    assert rows == [
        (
            "job_log_rotated",
            "p�",
            {
                "path": "/logs/job-�.log",
                "names": {"job-\\udcfe": 1, "job-\\udcff": 2},
            },
        ),
        ("ok", None, {"k": "fine"}),
    ]


# ---- property: any payload comes back, as UTF-8, through the real reader ----

_ENVELOPE_PARAMS = {"source", "job_id", "project"}  # would collide with **payload


def _oracle(s: str, lone=lambda c: chr(0xFFFD)) -> str:
    """Independent of the implementation: walk code points, join a high/low
    pair into its character, and write every other surrogate as `lone(c)`."""
    out: list[str] = []
    i = 0
    while i < len(s):
        c = ord(s[i])
        nxt = ord(s[i + 1]) if i + 1 < len(s) else 0
        if 0xD800 <= c <= 0xDBFF and 0xDC00 <= nxt <= 0xDFFF:
            out.append(chr(0x10000 + ((c - 0xD800) << 10) + (nxt - 0xDC00)))
            i += 2
            continue
        out.append(lone(c) if 0xD800 <= c <= 0xDFFF else s[i])
        i += 1
    return "".join(out)


def _oracle_key(s: str) -> str:
    # A key keeps a lone surrogate as its escape text, so keys stay distinct.
    return _oracle(s, lone=lambda c: f"\\u{c:04x}")


def _expected(v):
    if isinstance(v, str):
        return _oracle(v)
    if isinstance(v, dict):
        out: dict = {}
        for k, x in v.items():
            out.setdefault(_oracle_key(k), _expected(x))  # first wins, as documented
        return out
    if isinstance(v, list):
        return [_expected(x) for x in v]
    return v


def _entries(v) -> int:
    """Every dict entry and list item, at any depth: what a lossy repair drops."""
    if isinstance(v, dict):
        return len(v) + sum(_entries(x) for x in v.values())
    if isinstance(v, list):
        return len(v) + sum(_entries(x) for x in v)
    return 0


def _keys(v):
    if isinstance(v, dict):
        for k, x in v.items():
            yield k
            yield from _keys(x)
    elif isinstance(v, list):
        for x in v:
            yield from _keys(x)


# Text with surrogates drawn often: the categories hypothesis favours rarely
# reach U+D800..U+DFFF on their own.
_TEXT = st.text(
    alphabet=st.one_of(
        st.characters(codec=None),
        st.characters(min_codepoint=0xD800, max_codepoint=0xDFFF),
        st.sampled_from(["\ud83d", "\ude00", "😀", "é", "\x00", '"', "\\"]),
    ),
    max_size=12,
)
_JSON = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(min_value=-(2**63), max_value=2**63 - 1)
    | st.floats(allow_nan=False, allow_infinity=False)
    | _TEXT,
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(_TEXT, inner, max_size=4),
    max_leaves=12,
)


@settings(max_examples=300, deadline=None)
@given(
    event=_TEXT.filter(bool),
    project=st.none() | _TEXT,
    job_id=st.none() | st.integers(min_value=-(2**63), max_value=2**63 - 1),
    payload=st.dictionaries(_TEXT.filter(lambda k: k not in _ENVELOPE_PARAMS), _JSON, max_size=5),
)
def test_any_row_is_written_once_and_read_back_as_text_a_response_can_carry(
    event, project, job_id, payload
):
    before = datetime.now(UTC)
    with tempfile.TemporaryDirectory() as d:
        logs_dir = Path(d)
        _emit_event(logs_dir, event, source="hook", job_id=job_id, project=project, **payload)
        lines = _lines(logs_dir)
        assert len(lines) == 1
        rows = jobd_events.read_events(logs_dir, match=lambda r: True, cutoff=None, limit=10)

    (row,) = rows
    assert list(row) == ["ts", "source", "event", "job_id", "project", "payload"]
    assert before <= datetime.fromisoformat(row["ts"]) <= datetime.now(UTC)
    assert row["source"] == "hook"
    assert row["job_id"] == job_id
    assert row["event"] == _oracle(event)
    assert row["project"] == (None if project is None else _oracle(project))
    assert row["payload"] == _expected(payload)
    # Not derived the way the code derives it: nothing is dropped unless a key
    # already spells a backslash escape (the one collision, logged).
    if not any("\\" in k for k in _keys(payload)):
        assert _entries(row["payload"]) == _entries(payload)
    # Clean input is written unchanged (the positive control inside the property).
    if all(_expected(x) == x for x in (event, project, payload)):
        assert (row["event"], row["project"], row["payload"]) == (event, project, payload)
    # What GET /events does with it: the real response class renders the page.
    assert json.loads(JSONResponse(content=rows).body.decode("utf-8")) == rows
