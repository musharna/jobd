"""`jobd.broker.scheduling` on a multi-slot worker (docs/concurrency.md).

`_serialization_warning`: the submit-time "will queue behind job N on HOST" line fired whenever the one
eligible worker had ANY job in flight. A worker started with
`JOBD_WORKER_MAX_CONCURRENT_JOBS=3` (docs/concurrency.md) runs a second job
beside the first, so the line told the submitter their job would wait when it
was dispatched on the very next poll. The line now fires only when every slot
the worker advertises is taken.

Driven through the real in-process `/heartbeat`, `/submit` and `/next-job`
routes: the slot count reaches the warning only through the worker row the
heartbeat writes, so a fixture-only test could not show the wiring.

`_find_nonpreemptible_blocker`: with two held jobs on one worker, the blocker
it named changed when the newer one went from ASSIGNED to RUNNING, and the
sweeper rewrote and re-emitted the blocked warning built from it.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from jobd.broker import sweeper
from jobd.broker.constants import _BLOCKED_WARNING_PREFIX, SWEEP_INTERVAL_SECONDS
from jobd.broker.scheduling import _find_nonpreemptible_blocker
from jobd.db import Job
from jobd.matcher import WorkerSnapshot
from jobd.models import JobState
from tests.unit.state_rig import StateDB
from tests.unit.test_sweep_once_survivors import Rig, _ago, _TickingClock

HOST = "solo"


def _heartbeat(client, *, max_concurrent: int) -> None:
    r = client.post(
        "/heartbeat",
        json={
            "host": HOST,
            "free_vram_gb": 0,
            "unregistered_vram_gb": 0,
            "free_ram_gb": 32,
            "idle_cpus": 16,
            "arch": "x86_64",
            "os": "linux",
            "gpu": False,
            "tags": [],
            "host_aliases": [],
            "max_concurrent": max_concurrent,
        },
    )
    assert r.status_code == 200, r.text


def _submit(client) -> dict:
    r = client.post(
        "/submit",
        json={"cmd": ["sleep", "60"], "cwd": "/tmp", "project": "project-a"},
    )
    assert r.status_code == 200, r.text
    return r.json()


def _claim(client) -> dict | None:
    r = client.post(
        "/next-job",
        json={
            "host": HOST,
            "free_vram_gb": 0,
            "unregistered_vram_gb": 0,
            "free_ram_gb": 32,
            "idle_cpus": 16,
        },
    )
    assert r.status_code in (200, 204), r.text
    return r.json() if r.status_code == 200 and r.content and r.json() else None


def _warning(job: dict) -> str:
    return job.get("warning") or ""


def test_a_free_slot_is_not_reported_as_queueing_behind(client):
    """Three slots, one taken: the second job is dispatched on the next poll,
    so the submit must not say it will queue behind the first."""
    _heartbeat(client, max_concurrent=3)
    first = _submit(client)
    assert _claim(client)["id"] == first["id"]

    second = _submit(client)
    assert "will queue behind" not in _warning(second)
    # The claim that proves the line would have been false: the job runs now.
    assert _claim(client)["id"] == second["id"]


def test_every_slot_taken_still_gives_the_line(client):
    """Positive control on the same path: two slots, both taken, so the third
    job really does wait, and the line names the oldest job holding the worker."""
    _heartbeat(client, max_concurrent=2)
    held = []
    for _ in range(2):
        job = _submit(client)
        assert _claim(client)["id"] == job["id"]
        held.append(job["id"])

    third = _submit(client)
    assert f"will queue behind job {held[0]} on {HOST}" in _warning(third)
    # It waits because the worker stops polling at max_concurrent
    # (job_worker.py's `live >= max_concurrent` gate); the broker hands a job
    # to any poll, so a further claim here would not show the wait.


def test_a_single_slot_worker_keeps_the_line(client):
    """The default (one slot) is unchanged: one job in flight is enough."""
    _heartbeat(client, max_concurrent=1)
    first = _submit(client)
    assert _claim(client)["id"] == first["id"]
    second = _submit(client)
    assert f"will queue behind job {first['id']} on {HOST}" in _warning(second)


# ---- _find_nonpreemptible_blocker: one blocker for as long as it blocks ----

T0 = datetime(2026, 6, 7, 8, 0, 0)


def _snap(host: str) -> WorkerSnapshot:
    return WorkerSnapshot(
        host=host,
        host_aliases=[],
        free_vram_gb=0.0,
        unregistered_vram_gb=0.0,
        free_ram_gb=8.0,
        idle_cpus=4,
    )


def test_the_blocker_is_the_oldest_in_flight_job_whatever_its_state(tmp_path):
    """Two non-preemptible jobs on one two-slot worker: the older RUNNING, the
    newer ASSIGNED. SQLite walks `ix_jobs_state` for this query, so with no
    ORDER BY the ASSIGNED one came first, and the blocker changed identity the
    moment it started running."""
    db = StateDB(tmp_path)
    older = db.add_job(worker="w", state="running", started_at=T0, preemptible=False)
    newer = db.add_job(worker="w", state="assigned", started_at=T0, preemptible=False)
    with db.session() as s:
        assert _find_nonpreemptible_blocker([_snap("w")], s).id == older
    with db.session() as s:
        s.get(Job, newer).state = "running"
        s.commit()
    with db.session() as s:
        assert _find_nonpreemptible_blocker([_snap("w")], s).id == older
    # Positive control: a free eligible worker still clears the blocker.
    with db.session() as s:
        assert _find_nonpreemptible_blocker([_snap("w"), _snap("idle")], s) is None


@pytest.fixture
def rig(app, tmp_path, monkeypatch):
    _TickingClock.reads = 0
    monkeypatch.setattr(sweeper, "datetime", _TickingClock)
    sweeper._last_sweep_wall = _ago(SWEEP_INTERVAL_SECONDS)
    return Rig(app, tmp_path / "logs")


def test_a_blocker_starting_to_run_does_not_rewrite_the_warning(rig):
    """The blocked warning is the sweeper's dedup key: it names the blocker so
    that it changes only when the blocker does. A second in-flight job moving
    from ASSIGNED to RUNNING changed which job the probe returned, so the queued
    job's warning was rewritten and a second `sweep_warning` emitted for a
    worker that had been held by the same job the whole time."""
    rig.worker("w", 1, max_concurrent=2)
    older = rig.job(
        state=JobState.RUNNING.value,
        worker="w",
        preemptible=False,
        submitted_at=_ago(2000),
        started_at=_ago(1000),
    )
    newer = rig.job(
        state=JobState.ASSIGNED.value,
        worker="w",
        preemptible=False,
        submitted_at=_ago(1500),
        started_at=_ago(5),
    )
    waiting = rig.job(host_pin="w", submitted_at=_ago(400))

    rig.sweep()
    with rig.session_local() as s:
        s.get(Job, newer).state = JobState.RUNNING.value
        s.commit()
    rig.sweep()

    expected = (
        f"{_BLOCKED_WARNING_PREFIX}non-preemptible job {older} on w is holding "
        f"the only eligible worker; preempt with `job preempt {older}`"
    )
    assert rig.get_job(newer).state == JobState.RUNNING.value  # the transition landed
    assert rig.get_job(waiting).warning == expected
    assert [e["payload"]["warning_text"] for e in rig.events("sweep_warning")] == [expected]
