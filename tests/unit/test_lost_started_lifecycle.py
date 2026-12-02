"""A lost `/started` must not let a non-idempotent job run twice, and a job that
finishes during a partition must not be written off for good.

Found by a TLA+ model of the broker (2026-12-02). The broker read ASSIGNED as
"the workload never launched", but the only thing that moved a job to RUNNING
was one `/started` POST that is never retried. With that POST lost, a running
job stayed ASSIGNED for its whole run, and both the sweeper (silent worker) and
the heartbeat reconcile (restarted worker) requeued it, so a second worker ran
it beside the first. Separately, a `/complete` that the worker gave up on during
a partition left a successful job ORPHANED for ever, its dependents cancelled.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient
from sqlalchemy import select, update

from jobd.db import Job, Worker

_SUBMIT = {"cmd": ["bash", "-c", "sleep 60"], "cwd": "/tmp", "project": "project-a"}
_IDEMPOTENT = {**_SUBMIT, "requires": {"idempotent": True}}
_CAPACITY = {"free_vram_gb": 48, "unregistered_vram_gb": 0, "free_ram_gb": 64, "idle_cpus": 16}


def _hb(client: TestClient, host: str, in_flight=None, pids=None) -> None:
    body: dict = {"host": host, **_CAPACITY}
    if in_flight is not None:
        body["in_flight_job_ids"] = in_flight
    if pids is not None:
        body["in_flight_pids"] = pids
    r = client.post("/heartbeat", json=body)
    assert r.status_code == 200, r.text


def _claim(client: TestClient, host: str) -> dict | None:
    r = client.post("/next-job", json={"host": host, **_CAPACITY})
    assert r.status_code == 200, r.text
    return r.json()


def _submit_and_claim(client: TestClient, host: str, payload: dict = _SUBMIT) -> dict:
    """Claim a job on `host` and deliberately LOSE its `/started`."""
    jid = client.post("/submit", json=payload).json()["id"]
    _hb(client, host)
    got = _claim(client, host)
    assert got and got["id"] == jid, got
    return got


def _row(client: TestClient, job_id: int):
    with client.app.state.engine.begin() as conn:
        return conn.execute(
            select(Job.state, Job.worker, Job.termination_reason).where(Job.id == job_id)
        ).one()


def _silence(client: TestClient, host: str) -> None:
    """Age the worker's heartbeat well past DEAD_WORKER_SECONDS."""
    stale = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=2)
    with client.app.state.engine.begin() as conn:
        conn.execute(update(Worker).where(Worker.host == host).values(last_heartbeat=stale))


def _age_claim(client: TestClient, job_id: int) -> None:
    """Past RECONCILE_MIN_AGE_SECONDS, so the reconcile may judge the claim."""
    old = datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=10)
    with client.app.state.engine.begin() as conn:
        conn.execute(update(Job).where(Job.id == job_id).values(started_at=old))


def _events(tmp_path, kind: str) -> list[dict]:
    path = tmp_path / "logs" / "events.jsonl"
    if not path.exists():
        return []
    return [e for e in map(json.loads, path.read_text().splitlines()) if e.get("event") == kind]


# --- F1: the sweeper path --------------------------------------------------


def test_silent_worker_with_lost_started_does_not_hand_the_job_to_another(client):
    """w1 runs the job with its `/started` lost, then goes silent (a suspend). The
    broker cannot tell that from "never launched", so it must not requeue a
    non-idempotent job: orphan it (resurrectable) as it would a RUNNING one."""
    job = _submit_and_claim(client, "w1")
    # Positive control, same sweep: an idempotent job in the same shape is still
    # requeued — that path is what idempotent means.
    idem = _submit_and_claim(client, "w1", _IDEMPOTENT)
    _silence(client, "w1")
    _hb(client, "w2")

    client.app.state.sweep_once()

    assert tuple(_row(client, job["id"])) == ("orphaned", "w1", "worker_died"), (
        "a non-idempotent ASSIGNED job on a silent worker was requeued: its workload "
        "may be running (only `/started` was lost), so w2 would run it a second time"
    )
    assert _row(client, idem["id"]).state == "queued"
    assert (_claim(client, "w2") or {}).get("id") == idem["id"], (
        "w2 must get the idempotent job and nothing else"
    )
    assert _claim(client, "w2") is None


def test_orphaned_lost_started_job_comes_back_when_its_worker_does(client):
    """The cost of orphaning is bounded: the worker reappears reporting the job,
    and the existing resurrect puts it back."""
    job = _submit_and_claim(client, "w1")
    _silence(client, "w1")
    client.app.state.sweep_once()
    assert _row(client, job["id"]).state == "orphaned"

    _hb(client, "w1", in_flight=[job["id"]])

    assert _row(client, job["id"]).state == "running"


# --- F2: the reconcile path (worker restart) -------------------------------


def test_restarted_worker_does_not_get_a_launched_assigned_job_requeued(client):
    """w1 reported the job in flight (so it received the claim), its `/started`
    was lost, then w1 crashed and restarted while the scope-wrapped workload
    survived. The restarted worker reports nothing in flight. Requeueing would
    run the job twice; it must be orphaned worker_restarted."""
    acked = _submit_and_claim(client, "w1")
    _hb(client, "w1", in_flight=[acked["id"]])
    # Positive control: a claim whose /next-job response never reached w1 — w1
    # never reports it. Requeueing that one is the lost-claim recovery the
    # reconcile exists for, and must survive.
    lost = _submit_and_claim(client, "w1")
    _age_claim(client, acked["id"])
    _age_claim(client, lost["id"])

    for _ in range(3):  # restarted process: knows of nothing
        _hb(client, "w1", in_flight=[])

    assert tuple(_row(client, acked["id"])) == ("orphaned", "w1", "worker_restarted"), (
        "an ASSIGNED job the worker had acknowledged was requeued after a restart; "
        "its workload may still be running in its scope"
    )
    assert _row(client, lost["id"]).state == "queued", (
        "a claim the worker never acknowledged (lost /next-job response) must still requeue"
    )


def test_a_new_claim_starts_unacknowledged(client):
    """The acknowledgement belongs to one claim. A job requeued and claimed again
    must not inherit the previous claim's ack, or a lost response to the second
    claim would orphan it instead of requeueing it."""
    first = _submit_and_claim(client, "w1", _IDEMPOTENT)
    _hb(client, "w1", in_flight=[first["id"]])
    _age_claim(client, first["id"])
    for _ in range(3):
        _hb(client, "w1", in_flight=[])
    assert _row(client, first["id"]).state == "queued"  # idempotent: requeued

    _hb(client, "w2")
    again = _claim(client, "w2")
    assert again and again["id"] == first["id"]
    with client.app.state.engine.begin() as conn:
        acked = conn.execute(select(Job.worker_acked).where(Job.id == first["id"])).scalar_one()
    assert not acked


# --- C / F4: heartbeat pids are launch evidence ----------------------------


def test_heartbeat_pids_promote_an_assigned_job_to_running(client, tmp_path):
    """The pid inventory is registered only after Popen, so a heartbeat carrying
    the job's pids proves it launched even when `/started` was lost."""
    job = _submit_and_claim(client, "w1")
    # Negative controls first: in flight with no pid entry (reserved, maybe not
    # yet launched), or an entry with no pids, is not launch evidence.
    _hb(client, "w1", in_flight=[job["id"]], pids={})
    _hb(client, "w1", in_flight=[job["id"]], pids={str(job["id"]): []})
    assert _row(client, job["id"]).state == "assigned"

    _hb(client, "w1", in_flight=[job["id"]], pids={str(job["id"]): [4242]})

    assert _row(client, job["id"]).state == "running"
    started = [e for e in _events(tmp_path, "job_started") if e["job_id"] == job["id"]]
    assert len(started) == 1 and started[0]["payload"]["via"] == "heartbeat"


def test_heartbeat_pids_from_another_host_do_not_promote(client):
    job = _submit_and_claim(client, "w1")
    _hb(client, "w2", in_flight=[], pids={str(job["id"]): [4242]})
    assert _row(client, job["id"]).state == "assigned"
    _hb(client, "w1", in_flight=[job["id"]], pids={str(job["id"]): [4242]})
    assert _row(client, job["id"]).state == "running"


# --- F3: a completion that arrives after the obituary ----------------------


def _orphaned_running_job_with_child(client) -> tuple[dict, int]:
    job = _submit_and_claim(client, "w1")
    hdr = {"X-Jobd-Worker": "w1", "X-Jobd-Dispatch": str(job["dispatch_seq"])}
    assert client.post(f"/jobs/{job['id']}/started", headers=hdr).json()["state"] == "running"
    child = client.post("/submit", json={**_SUBMIT, "depends_on": [job["id"]]}).json()["id"]
    _silence(client, "w1")
    client.app.state.sweep_once()
    assert tuple(_row(client, job["id"])) == ("orphaned", "w1", "worker_died")
    assert _row(client, child).state == "cancelled"
    return job, child


def test_late_complete_from_the_owning_run_lands_on_a_worker_gone_orphan(client):
    """The job exited 0 during the partition; `/complete` arrives before any
    heartbeat does. It is the same evidence a heartbeat gives (the owning worker,
    the owning claim), so it must land and restore the cascaded child."""
    job, child = _orphaned_running_job_with_child(client)
    url = f"/jobs/{job['id']}/complete"
    body = {"exit_code": 0, "final_state": "completed"}

    # Negative controls, same test: a report from another claim is refused, and
    # one that cannot prove its claim (a pre-seq worker) changes nothing.
    stale = client.post(url, json=body, headers={"X-Jobd-Worker": "w1", "X-Jobd-Dispatch": "99"})
    assert stale.status_code == 409
    unproven = client.post(url, json=body, headers={"X-Jobd-Worker": "w1"})
    assert unproven.status_code == 200 and unproven.json()["state"] == "orphaned"

    hdr = {"X-Jobd-Worker": "w1", "X-Jobd-Dispatch": str(job["dispatch_seq"])}
    r = client.post(url, json=body, headers=hdr)

    assert r.status_code == 200, r.text
    assert tuple(_row(client, job["id"])) == ("completed", "w1", None), (
        "a successful job's own /complete was discarded because the sweeper had "
        "written it off; no heartbeat will ever bring it back"
    )
    assert _row(client, child).state == "queued", "the cascade-cancelled child must come back"


def test_late_failure_report_restores_then_recascades(client):
    job, child = _orphaned_running_job_with_child(client)
    hdr = {"X-Jobd-Worker": "w1", "X-Jobd-Dispatch": str(job["dispatch_seq"])}
    r = client.post(
        f"/jobs/{job['id']}/complete", json={"exit_code": 3, "final_state": "failed"}, headers=hdr
    )
    assert r.status_code == 200, r.text
    assert _row(client, job["id"]).state == "failed"
    assert _row(client, child).state == "cancelled"


def test_a_deliberate_terminal_is_not_overwritten_by_a_late_complete(client):
    """Only worker-gone orphans are open. wall_clock_exceeded is a verdict."""
    job = _submit_and_claim(client, "w1")
    with client.app.state.engine.begin() as conn:
        conn.execute(
            update(Job)
            .where(Job.id == job["id"])
            .values(state="orphaned", termination_reason="wall_clock_exceeded")
        )
    hdr = {"X-Jobd-Worker": "w1", "X-Jobd-Dispatch": str(job["dispatch_seq"])}
    client.post(
        f"/jobs/{job['id']}/complete",
        json={"exit_code": 0, "final_state": "completed"},
        headers=hdr,
    )
    assert tuple(_row(client, job["id"])) == ("orphaned", "w1", "wall_clock_exceeded")
