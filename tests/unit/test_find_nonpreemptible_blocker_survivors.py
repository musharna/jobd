"""`jobd.broker.scheduling._find_nonpreemptible_blocker`: the job a queued job
is reported as blocked behind when every eligible worker is held by one the
matcher cannot preempt.

A whole-module mutation sweep of `jobd.broker.scheduling` (#189). The sweep
reaches this probe with one eligible worker and one job on it. Here the probe
runs on a real SQLite database with several workers, and each row it must
not count (a preemptible job, a finished one, one on another host) sits on a
worker that is otherwise free, beside a worker that is truly blocked.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from jobd.broker.scheduling import _find_nonpreemptible_blocker
from jobd.matcher import WorkerSnapshot
from tests.unit.state_rig import StateDB

T = datetime(2026, 6, 7, 8, 0, 0)


def _ws(host: str) -> WorkerSnapshot:
    return WorkerSnapshot(
        host=host,
        host_aliases=[],
        free_vram_gb=0.0,
        unregistered_vram_gb=0.0,
        free_ram_gb=0.0,
        idle_cpus=0,
    )


@pytest.fixture
def db(tmp_path):
    return StateDB(tmp_path)


def _job(db: StateDB, worker: str, *, state: str = "running", preemptible: bool = False) -> int:
    return db.add_job(worker=worker, state=state, preemptible=preemptible, started_at=T)


def _blocker(db: StateDB, *hosts: str):
    with db.session() as s:
        got = _find_nonpreemptible_blocker([_ws(h) for h in hosts], s)
        return None if got is None else got.id


def test_no_eligible_worker_returns_none_not_a_placeholder(db):
    _job(db, "a")
    with db.session() as s:
        assert _find_nonpreemptible_blocker([], s) is None
    assert _blocker(db, "a") is not None  # positive control


@pytest.mark.parametrize("state", ["assigned", "running"])
def test_one_worker_held_by_a_nonpreemptible_job_is_blocked_by_it(db, state):
    jid = _job(db, "a", state=state)
    assert _blocker(db, "a") == jid


def test_every_worker_held_returns_the_first_workers_blocker(db):
    on_b = _job(db, "b")
    on_a = _job(db, "a")
    on_c = _job(db, "c")
    assert _blocker(db, "a", "b", "c") == on_a
    assert _blocker(db, "c", "a", "b") == on_c
    assert _blocker(db, "b", "c") == on_b


@pytest.mark.parametrize("free_at", [0, 1, 2])
def test_one_free_worker_anywhere_in_the_list_means_not_blocked(db, free_at):
    hosts = ["a", "b", "c"]
    for i, h in enumerate(hosts):
        if i != free_at:
            _job(db, h)
    assert _blocker(db, *hosts) is None
    # Positive control: hold the free worker too, and the first host's job blocks.
    _job(db, hosts[free_at])
    assert _blocker(db, *hosts) is not None


@pytest.mark.parametrize(
    "decoy",
    [
        pytest.param({"preemptible": True}, id="preemptible"),
        pytest.param({"state": "completed"}, id="completed"),
        pytest.param({"state": "queued"}, id="queued"),
        pytest.param({"state": "orphaned"}, id="orphaned"),
    ],
)
def test_a_worker_holding_only_a_decoy_is_free(db, decoy):
    """Worker `a` holds only a row the probe must not count; `b` is truly
    blocked. `a` free means not blocked. A dropped or inverted filter counts
    the decoy and returns it."""
    _job(db, "a", **decoy)
    held_b = _job(db, "b")
    assert _blocker(db, "a", "b") is None
    assert _blocker(db, "b") == held_b  # positive control


def test_a_job_on_another_host_does_not_hold_this_one(db):
    _job(db, "elsewhere")
    held_b = _job(db, "b")
    assert _blocker(db, "a", "b") is None
    assert _blocker(db, "a") is None
    assert _blocker(db, "b") == held_b  # positive control
