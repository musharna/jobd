"""`jobd.broker.scheduling._serialization_warning`: the submit-time "will queue
behind job N on HOST" line.

A whole-module mutation sweep of `jobd.broker.scheduling` (#189). The submit
tests reach this through `/submit` with one online worker and one job on it,
so nothing showed that the busy-job query is limited to that worker or to
in-flight states, or that each of `requires`, `host_pin` and `vram_gb` is the
one that narrowed the workers to exactly one. Here each input narrows two
workers to one on its own, and the line is compared whole, on a real SQLite
database.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from jobd.broker.scheduling import _serialization_warning
from jobd.matcher import WorkerSnapshot
from jobd.models import JobRequires
from tests.unit.state_rig import StateDB

T = datetime(2026, 6, 7, 8, 0, 0)


def _ws(host: str, *, arch: str = "x86_64", gpu: bool = True, aliases=()) -> WorkerSnapshot:
    return WorkerSnapshot(
        host=host,
        host_aliases=list(aliases),
        free_vram_gb=24.0,
        unregistered_vram_gb=0.0,
        free_ram_gb=64.0,
        idle_cpus=16,
        arch=arch,
        gpu=gpu,
    )


@pytest.fixture
def db(tmp_path):
    return StateDB(tmp_path)


def _warn(db: StateDB, snapshots, *, requires=None, host_pin="any", vram_gb=0.0):
    with db.session() as s:
        return _serialization_warning(requires, host_pin, snapshots, s, vram_gb=vram_gb)


def _job(db: StateDB, worker: str | None, state: str = "running") -> int:
    return db.add_job(worker=worker, state=state, started_at=T)


@pytest.mark.parametrize("state", ["assigned", "running"])
def test_the_one_eligible_worker_busy_gives_the_line(db, state):
    jid = _job(db, "a", state=state)
    assert _warn(db, [_ws("a")]) == f"will queue behind job {jid} on a"


def test_the_one_eligible_worker_idle_gives_none(db):
    assert _warn(db, [_ws("a")]) is None
    jid = _job(db, "a")
    assert _warn(db, [_ws("a")]) == f"will queue behind job {jid} on a"  # positive control


def test_no_eligible_worker_gives_none(db):
    _job(db, "a")
    assert _warn(db, []) is None
    assert _warn(db, [_ws("a")], host_pin="nowhere") is None
    assert _warn(db, [_ws("a")], host_pin="a") is not None  # positive control


def test_two_eligible_workers_give_none_even_both_busy(db):
    _job(db, "a")
    _job(db, "b")
    assert _warn(db, [_ws("a"), _ws("b")]) is None
    assert _warn(db, [_ws("a")]) is not None  # positive control


def test_requires_alone_narrows_to_one(db):
    _job(db, "x86")
    on_arm = _job(db, "arm")
    snaps = [_ws("x86", arch="x86_64"), _ws("arm", arch="aarch64")]
    assert _warn(db, snaps) is None  # both eligible
    assert (
        _warn(db, snaps, requires=JobRequires(arch="aarch64"))
        == f"will queue behind job {on_arm} on arm"
    )


def test_host_pin_alone_narrows_to_one(db):
    on_a = _job(db, "a")
    on_b = _job(db, "b")
    snaps = [_ws("a"), _ws("b", aliases=["bee"])]
    assert _warn(db, snaps) is None
    assert _warn(db, snaps, host_pin="a") == f"will queue behind job {on_a} on a"
    # An alias pins the worker it belongs to; the line names the worker's host.
    assert _warn(db, snaps, host_pin="bee") == f"will queue behind job {on_b} on b"


def test_vram_gb_alone_narrows_to_one(db):
    """A VRAM request rules out the worker that opted out of GPU work."""
    on_gpu = _job(db, "gpu")
    _job(db, "cpu")
    snaps = [_ws("cpu", gpu=False), _ws("gpu", gpu=True)]
    assert _warn(db, snaps, vram_gb=0.0) is None
    assert _warn(db, snaps, vram_gb=4.0) == f"will queue behind job {on_gpu} on gpu"


def test_the_first_eligible_worker_is_the_one_named_when_it_is_the_second_snapshot(db):
    on_b = _job(db, "b")
    snaps = [_ws("a", arch="aarch64"), _ws("b", arch="x86_64")]
    assert (
        _warn(db, snaps, requires=JobRequires(arch="x86_64"))
        == f"will queue behind job {on_b} on b"
    )


def test_a_busy_job_on_another_host_does_not_count(db):
    _job(db, "elsewhere")
    assert _warn(db, [_ws("a")]) is None
    jid = _job(db, "a")
    assert _warn(db, [_ws("a")]) == f"will queue behind job {jid} on a"  # positive control


@pytest.mark.parametrize(
    "state", ["queued", "completed", "failed", "cancelled", "preempted", "orphaned"]
)
def test_a_job_on_the_worker_that_is_not_in_flight_does_not_count(db, state):
    _job(db, "a", state=state)
    assert _warn(db, [_ws("a")]) is None
    jid = _job(db, "a", state="running")
    assert _warn(db, [_ws("a")]) == f"will queue behind job {jid} on a"  # positive control
