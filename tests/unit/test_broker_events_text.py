"""`jobd.broker.events._emit_event` writes rows every reader can return.

A string holding a lone surrogate (``"\\ud800"`` in a POST /events body, or a
file name that is not UTF-8, which Python decodes to U+DC80..U+DCFF) was
written to events.jsonl as a ``\\ud800`` escape. Reading it back gives the
surrogate again, which no UTF-8 response can carry, so every later
``GET /events`` that reached the row was a 500, not just the one row.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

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
        "nested": {"k�": ["x", "�", 1, 2.5, None, True]},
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
    _emit_event(tmp_path, "x", source="broker", pair="😀", split="\ud83dx\ude00")
    row = json.loads(_lines(tmp_path)[0])
    assert row["payload"] == {"pair": "😀", "split": "�x�"}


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


def test_a_posted_lone_surrogate_does_not_break_get_events(client, logs_dir):
    """Real HTTP: the body is sent as raw JSON text, as a hook would send it."""
    # EventIngest refuses a surrogate in `event` (a 422) but takes one in
    # `project` and in payload keys and values.
    bad = '{"source":"hook","event":"x","project":"p\\ud800","payload":{"k\\udc80":"\\ud800"}}'
    good = '{"source":"hook","event":"ok","payload":{"k":"fine"}}'
    hdr = {"content-type": "application/json"}
    assert client.post("/events", content=bad, headers=hdr).status_code == 204
    assert client.post("/events", content=good, headers=hdr).status_code == 204

    r = client.get("/events")
    assert r.status_code == 200, r.text
    rows = [(e["event"], e["project"], e["payload"]) for e in r.json()]
    assert rows == [("x", "p�", {"k�": "�"}), ("ok", None, {"k": "fine"})]
