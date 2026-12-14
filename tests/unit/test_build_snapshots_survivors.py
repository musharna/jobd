"""`jobd.broker.scheduling._build_snapshots`: worker rows to matcher snapshots.

A whole-module mutation sweep of `jobd.broker.scheduling` (#189) found 7 of
its mutants alive in the nightly run. Every worker the tests registered had
`arch`, `os` and `gpu` at or near their defaults and a JSON column holding a
list, so a field dropped (falling back to the snapshot's default) or a
`or "[]"` fallback that never ran went unseen. Here every field is set away
from its default and the snapshot is compared whole; the fallback is reached
with the one falsy value the NOT NULL columns can hold, `""`, written to and
read back from a real SQLite database.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import select

from jobd.broker.scheduling import _build_snapshots
from jobd.db import Worker
from jobd.matcher import WorkerSnapshot
from tests.unit.state_rig import StateDB

T = datetime(2026, 6, 7, 8, 0, 0)


def _worker(**over) -> Worker:
    row = dict(
        host="alpha",
        host_aliases_json='["alpha.lan", "a"]',
        last_heartbeat=T,
        free_vram_gb=11.5,
        unregistered_vram_gb=1.25,
        free_ram_gb=31.75,
        idle_cpus=7,
        arch="aarch64",
        os="darwin",
        gpu=True,
        tags_json='["cuda", "cuda-12gb"]',
        mount_roots_json='["/data", "/scratch"]',
    )
    row.update(over)
    return Worker(**row)


def test_every_field_is_carried_over_whole():
    assert _build_snapshots([_worker()]) == [
        WorkerSnapshot(
            host="alpha",
            host_aliases=["alpha.lan", "a"],
            free_vram_gb=11.5,
            unregistered_vram_gb=1.25,
            free_ram_gb=31.75,
            idle_cpus=7,
            arch="aarch64",
            os="darwin",
            gpu=True,
            tags=["cuda", "cuda-12gb"],
            mount_roots=["/data", "/scratch"],
        )
    ]


def test_no_workers_give_no_snapshots():
    assert _build_snapshots([]) == []
    assert len(_build_snapshots([_worker()])) == 1  # positive control


def test_one_snapshot_per_worker_in_order():
    rows = [
        _worker(host="c", idle_cpus=3),
        _worker(host="a", idle_cpus=1),
        _worker(host="b", idle_cpus=2),
    ]
    snaps = _build_snapshots(rows)
    assert [(s.host, s.idle_cpus) for s in snaps] == [("c", 3), ("a", 1), ("b", 2)]


def test_an_empty_json_column_reads_as_an_empty_list_beside_a_full_one(tmp_path):
    """`""` is the only falsy value the NOT NULL `*_json` columns can hold; it
    takes the `or "[]"` fallback. Round-tripped through SQLite, beside a row
    whose lists are full (the fallback must not apply to it)."""
    db = StateDB(tmp_path)
    db.add_worker(
        "empty",
        T,
        host_aliases_json="",
        tags_json="",
        mount_roots_json="",
    )
    db.add_worker(
        "full",
        T,
        host_aliases_json='["f"]',
        tags_json='["cuda"]',
        mount_roots_json='["/m"]',
    )
    with db.session() as s:
        rows = list(s.execute(select(Worker).order_by(Worker.id)).scalars())
    assert [(r.host_aliases_json, r.tags_json, r.mount_roots_json) for r in rows] == [
        ("", "", ""),
        ('["f"]', '["cuda"]', '["/m"]'),
    ]
    snaps = _build_snapshots(rows)
    assert [(s.host, s.host_aliases, s.tags, s.mount_roots) for s in snaps] == [
        ("empty", [], [], []),
        ("full", ["f"], ["cuda"], ["/m"]),
    ]


def test_each_empty_json_column_falls_back_on_its_own():
    """One column at `""` at a time, the others full: each fallback is tied to
    its own column."""
    full = {"host_aliases_json": '["h"]', "tags_json": '["t"]', "mount_roots_json": '["/r"]'}
    expected = {"host_aliases_json": ["h"], "tags_json": ["t"], "mount_roots_json": ["/r"]}
    field = {
        "host_aliases_json": "host_aliases",
        "tags_json": "tags",
        "mount_roots_json": "mount_roots",
    }
    for col in full:
        (snap,) = _build_snapshots([_worker(**{**full, col: ""})])
        got = {c: getattr(snap, field[c]) for c in full}
        assert got == {**expected, col: []}, col
