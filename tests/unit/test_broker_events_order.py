"""`jobd.broker.events._emit_event` writes rows in the order it stamps them.

``ts`` was stamped before the append took the write lock, so two concurrent
emits could land in events.jsonl in the opposite order to their stamps.
``read_events`` stops at the first row older than ``since``, so it then
skipped a newer row written behind an older one.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

from jobd import events as jobd_events
from jobd.broker import events as broker_events
from jobd.broker.events import _emit_event


def _lines(logs_dir: Path) -> list[str]:
    return (logs_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()


def _ticking_clock(monkeypatch) -> None:
    """Each now() is one second after the last, so stamp order is call order."""
    lock = threading.Lock()
    t = [datetime(2026, 6, 1, tzinfo=UTC)]

    class _Ticking(datetime):
        @classmethod
        def now(cls, tz=None):
            with lock:
                t[0] += timedelta(seconds=1)
                return t[0]

    monkeypatch.setattr(broker_events, "datetime", _Ticking)


def test_concurrent_emits_are_written_in_the_order_they_were_stamped(tmp_path, monkeypatch):
    """A stamps, then B emits while A has not yet appended.

    With the stamp outside the lock, B stamps a later ts and appends first:
    the file holds B then A, ts going backwards. With the stamp under the
    lock, B cannot stamp until A's row is on disk, so A's wait for B ends at
    its timeout (only then; never a false failure on a slow host) and the
    file is in ts order.
    """
    _ticking_clock(monkeypatch)
    real_append = jobd_events.append_event
    a_in_append = threading.Event()
    b_done = threading.Event()

    def append(logs_dir, row):
        if row["event"] == "a":
            a_in_append.set()
            b_done.wait(timeout=1.0)
        real_append(logs_dir, row)
        if row["event"] == "b":
            b_done.set()

    monkeypatch.setattr(broker_events._events, "append_event", append)

    a = threading.Thread(target=_emit_event, args=(tmp_path, "a"), kwargs={"source": "broker"})
    b = threading.Thread(target=_emit_event, args=(tmp_path, "b"), kwargs={"source": "broker"})
    a.start()
    assert a_in_append.wait(timeout=10)
    b.start()
    a.join(timeout=10)
    b.join(timeout=10)
    assert not a.is_alive() and not b.is_alive()

    rows = [json.loads(ln) for ln in _lines(tmp_path)]
    stamps = [datetime.fromisoformat(r["ts"]) for r in rows]
    assert [r["event"] for r in rows] == ["a", "b"]
    assert stamps == sorted(stamps)


def test_since_finds_every_row_at_or_after_the_cutoff_after_concurrent_emits(tmp_path, monkeypatch):
    """What the order is for: read_events stops at the first row older than
    the cutoff, so a newer row written behind an older one is never returned."""
    _ticking_clock(monkeypatch)
    threads = [
        threading.Thread(target=_emit_event, args=(tmp_path, f"e{i}"), kwargs={"source": "broker"})
        for i in range(40)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    rows = [json.loads(ln) for ln in _lines(tmp_path)]
    stamps = [datetime.fromisoformat(r["ts"]) for r in rows]
    assert len(rows) == 40
    assert stamps == sorted(stamps)
    cutoff = stamps[20]
    got = jobd_events.read_events(tmp_path, match=lambda r: True, cutoff=cutoff, limit=1000)
    assert [r["ts"] for r in got] == [
        r["ts"] for r in rows if datetime.fromisoformat(r["ts"]) >= cutoff
    ]
