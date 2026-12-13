"""`_emit_cascade_cancellations`: one whole `job_cancelled` event per cascaded child.

The events are read back from the real `events.jsonl` the helper appends to,
and every field but the timestamp is compared exactly, in order.
"""

from __future__ import annotations

import json

from jobd.broker.state import _emit_cascade_cancellations


def _events(logs_dir) -> list[dict]:
    path = logs_dir / "events.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for r in rows:
        assert isinstance(r.pop("ts"), str)
    return rows


def test_one_event_per_child_in_order(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    _emit_cascade_cancellations(logs, [(11, "alpha"), (12, "beta")], 10, "failed")
    expected_payload = {
        "prior_state": "queued",
        "by": "cascade",
        "parent_job": 10,
        "parent_state": "failed",
    }
    assert _events(logs) == [
        {
            "source": "broker",
            "event": "job_cancelled",
            "job_id": 11,
            "project": "alpha",
            "payload": expected_payload,
        },
        {
            "source": "broker",
            "event": "job_cancelled",
            "job_id": 12,
            "project": "beta",
            "payload": expected_payload,
        },
    ]


def test_nothing_cascaded_writes_nothing(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    _emit_cascade_cancellations(logs, [], 10, "failed")
    assert _events(logs) == []
    # Positive control: the same directory takes an event for one child.
    _emit_cascade_cancellations(logs, [(3, "p")], 10, "orphaned")
    assert [(e["job_id"], e["payload"]["parent_state"]) for e in _events(logs)] == [(3, "orphaned")]
