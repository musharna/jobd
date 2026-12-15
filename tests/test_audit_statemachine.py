"""State-machine audit: every job state, every transition into and out of it.

Drives the real broker routes (`/submit`, `/next-job`, `/started`, `/complete`,
`/cancel`, `/preempt`, `/refuse-admission`, `/heartbeat`) and the real sweeper
pass on the standard in-process test app — no broker service, worker, systemd
scope or GPU process is started. Every test pairs the transition (or refusal)
it is about with a positive control on the legitimate path, and asserts exact
values read back through the API or straight from the database.

Tests marked `xfail(strict=True)` reproduce a real defect; each reason names
it. They pass (XPASS -> failure) the moment the defect is fixed, so the marker
has to come off with the fix.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select, update

from jobd.db import Job, Worker

HOST = "w1"
OTHER = "w2"
_CAPS = {"free_vram_gb": 48, "unregistered_vram_gb": 0, "free_ram_gb": 64, "idle_cpus": 16}


# --- harness ---------------------------------------------------------------


def _submit(client, **extra) -> int:
    body = {"cmd": ["bash", "-c", "true"], "cwd": "/tmp", "project": "project-a", **extra}
    r = client.post("/submit", json=body)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _hb(client, host: str = HOST, **extra):
    r = client.post("/heartbeat", json={"host": host, "max_concurrent": 8, **_CAPS, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def _next(client, host: str = HOST) -> dict | None:
    _hb(client, host)
    r = client.post("/next-job", json={"host": host, "max_concurrent": 8, **_CAPS})
    assert r.status_code == 200, r.text
    return r.json()


def _claim(client, job_id: int, host: str = HOST) -> dict:
    """Claim exactly `job_id` on `host` (ASSIGNED)."""
    got = _next(client, host)
    assert got is not None and got["id"] == job_id, got
    return got


def _headers(host: str, seq: int | None = None) -> dict[str, str]:
    h = {"X-Jobd-Worker": host}
    if seq is not None:
        h["X-Jobd-Dispatch"] = str(seq)
    return h


def _start(client, job_id: int, host: str = HOST) -> dict:
    """Claim and /started: the job is RUNNING on `host`. Returns the claim."""
    got = _claim(client, job_id, host)
    r = client.post(f"/jobs/{job_id}/started", headers=_headers(host, got["dispatch_seq"]))
    assert r.status_code == 200 and r.json()["state"] == "running", r.text
    return got


def _complete(client, job_id: int, host: str = HOST, seq: int | None = None, **payload):
    return client.post(f"/jobs/{job_id}/complete", json=payload, headers=_headers(host, seq))


def _row(client, job_id: int):
    with client.app.state.engine.begin() as conn:
        return conn.execute(select(Job.__table__).where(Job.id == job_id)).one()


def _force(client, job_id: int, **values) -> None:
    with client.app.state.engine.begin() as conn:
        conn.execute(update(Job).where(Job.id == job_id).values(**values))


def _age_worker(client, host: str, seconds: float) -> None:
    stale = datetime.now(UTC).replace(tzinfo=None) - timedelta(seconds=seconds)
    with client.app.state.engine.begin() as conn:
        conn.execute(update(Worker).where(Worker.host == host).values(last_heartbeat=stale))


def _sweep(client) -> None:
    client.app.state.sweep_once()


def _events(logs, kind: str, job_id: int | None = None) -> list[dict]:
    path = logs / "events.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    # Schema v2: {ts, source, event, job_id, project, payload}; flatten the payload.
    flat = [
        {**r.get("payload", {}), **{k: v for k, v in r.items() if k != "payload"}} for r in rows
    ]
    return [r for r in flat if r["event"] == kind and (job_id is None or r["job_id"] == job_id)]


# --- the happy path, and terminal-is-terminal ------------------------------


def test_full_lifecycle_records_each_transition_once(client_logs):
    client, logs = client_logs
    jid = _submit(client)
    assert _row(client, jid).state == "queued"

    got = _claim(client, jid)
    assert (got["state"], got["worker"], got["dispatch_seq"]) == ("assigned", HOST, 1)

    r = client.post(f"/jobs/{jid}/started", headers=_headers(HOST, 1))
    assert r.json()["state"] == "running"

    done = _complete(client, jid, seq=1, exit_code=0)
    assert done.status_code == 200
    row = _row(client, jid)
    assert (row.state, row.exit_code, row.signal, row.termination_reason) == (
        "completed",
        0,
        None,
        None,
    )
    assert row.finished_at is not None and row.finished_at >= row.started_at

    # Repeated terminal report with a different outcome: a no-op, not an overwrite.
    again = _complete(client, jid, seq=1, exit_code=9, final_state="failed")
    assert again.status_code == 200
    assert (again.json()["state"], again.json()["exit_code"]) == ("completed", 0)
    assert len(_events(logs, "job_dispatched", jid)) == 1
    assert len(_events(logs, "job_started", jid)) == 1
    completed = _events(logs, "job_completed", jid)
    assert [(e["final_state"], e["exit_code"]) for e in completed] == [("completed", 0)]


def test_repeated_started_is_a_noop_and_emits_once(client_logs):
    client, logs = client_logs
    jid = _submit(client)
    got = _claim(client, jid)
    for _ in range(3):
        r = client.post(f"/jobs/{jid}/started", headers=_headers(HOST, got["dispatch_seq"]))
        assert r.status_code == 200 and r.json()["state"] == "running"
    assert len(_events(logs, "job_started", jid)) == 1


def test_started_cannot_open_a_queued_or_terminal_job(client):
    queued = _submit(client)
    r = client.post(f"/jobs/{queued}/started")
    assert r.status_code == 200 and r.json()["state"] == "queued"
    assert _row(client, queued).started_at is None

    # Positive control: the ASSIGNED job is the one /started does move.
    _claim(client, queued)
    assert client.post(f"/jobs/{queued}/started").json()["state"] == "running"

    assert _complete(client, queued, exit_code=0).json()["state"] == "completed"
    r = client.post(f"/jobs/{queued}/started", headers=_headers(HOST, 1))
    assert r.status_code == 200 and r.json()["state"] == "completed"


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"exit_code": 0}, ("completed", 0)),
        ({"exit_code": None}, ("completed", None)),
        ({"exit_code": 3}, ("failed", 3)),
        ({"exit_code": -15, "final_state": "cancelled"}, ("cancelled", -15)),
        ({"exit_code": 143, "final_state": "preempted"}, ("preempted", 143)),
    ],
)
def test_complete_derives_or_takes_the_terminal_state(client, payload, expected):
    jid = _submit(client)
    _start(client, jid)
    r = _complete(client, jid, **payload)
    assert r.status_code == 200
    assert (r.json()["state"], r.json()["exit_code"]) == expected
    assert _row(client, jid).state == expected[0]


@pytest.mark.parametrize("bad", ["queued", "assigned", "running", "bogus", ""])
def test_complete_refuses_a_non_terminal_final_state(client, bad):
    jid = _submit(client)
    _start(client, jid)
    r = _complete(client, jid, exit_code=0, final_state=bad)
    assert r.status_code == 400, r.text
    row = _row(client, jid)
    assert (row.state, row.exit_code, row.finished_at) == ("running", None, None)
    # Positive control: the same job accepts a terminal state afterwards.
    assert _complete(client, jid, exit_code=1, final_state="failed").json()["state"] == "failed"


def test_complete_from_another_worker_or_claim_is_refused(client):
    jid = _submit(client)
    claim = _start(client, jid)
    seq = claim["dispatch_seq"]

    r = _complete(client, jid, host=OTHER, seq=seq, exit_code=0)
    assert r.status_code == 409 and "not 'w2'" in r.json()["detail"]
    r = _complete(client, jid, seq=seq + 1, exit_code=0)
    assert r.status_code == 409 and f"on dispatch {seq}, not {seq + 1}" in r.json()["detail"]
    assert _row(client, jid).state == "running"

    # Positive control: the owner's own claim lands.
    assert _complete(client, jid, seq=seq, exit_code=0).json()["state"] == "completed"


def test_headered_complete_on_an_unclaimed_queued_job_is_refused(client):
    jid = _submit(client)
    r = _complete(client, jid, seq=1, exit_code=0)
    assert r.status_code == 409
    assert _row(client, jid).state == "queued"
    # Positive control: once that worker holds the claim, the same report lands.
    _start(client, jid)
    assert _complete(client, jid, seq=1, exit_code=0).json()["state"] == "completed"


# --- retry -------------------------------------------------------------------


def test_a_failed_attempt_requeues_then_terminates_at_the_limit(client_logs):
    client, logs = client_logs
    jid = _submit(client, max_retries=1)
    first = _start(client, jid)
    r = _complete(client, jid, seq=first["dispatch_seq"], exit_code=2)
    assert (r.json()["state"], r.json()["attempt"], r.json()["worker"]) == ("queued", 1, None)
    row = _row(client, jid)
    assert (row.started_at, row.finished_at, row.exit_code, row.signal) == (None, None, None, None)

    # A duplicate of the report that caused the retry is refused, not applied to
    # the requeued row.
    dup = _complete(client, jid, seq=first["dispatch_seq"], exit_code=2)
    assert dup.status_code == 409
    assert _row(client, jid).state == "queued"

    second = _start(client, jid)
    assert second["dispatch_seq"] == first["dispatch_seq"] + 1
    r = _complete(client, jid, seq=second["dispatch_seq"], exit_code=2)
    assert (r.json()["state"], r.json()["attempt"], r.json()["exit_code"]) == ("failed", 1, 2)
    assert [e["attempt"] for e in _events(logs, "job_retry_scheduled", jid)] == [1]


@pytest.mark.parametrize(
    "payload",
    [
        {"exit_code": 1, "termination_reason": "wall_timeout"},
        {"exit_code": 1, "final_state": "cancelled"},
        {"exit_code": 1, "final_state": "preempted"},
        {"exit_code": 0},
    ],
)
def test_only_a_plain_failure_is_retried(client, payload):
    jid = _submit(client, max_retries=3)
    _start(client, jid)
    r = _complete(client, jid, seq=1, **payload)
    assert r.json()["state"] != "queued"
    assert r.json()["attempt"] == 0
    # Positive control: a plain non-zero exit on a fresh retryable job does requeue.
    other = _submit(client, max_retries=3)
    claim = _start(client, other)
    r2 = _complete(client, other, seq=claim["dispatch_seq"], exit_code=1)
    assert (r2.json()["state"], r2.json()["attempt"]) == ("queued", 1)


def test_a_pending_cancel_blocks_the_retry(client_logs):
    client, logs = client_logs
    jid = _submit(client, max_retries=3)
    _start(client, jid)
    assert client.post(f"/jobs/{jid}/cancel").json()["signal"] == "cancel"
    r = _complete(client, jid, seq=1, exit_code=1)
    assert (r.json()["state"], r.json()["attempt"], r.json()["signal"]) == ("failed", 0, None)
    assert _events(logs, "job_retry_scheduled", jid) == []


# --- cancel -----------------------------------------------------------------


def test_cancel_a_queued_job_is_terminal_and_idempotent(client_logs):
    client, logs = client_logs
    jid = _submit(client)
    r = client.post(f"/jobs/{jid}/cancel", json={"reason": "no longer needed"})
    assert (r.json()["state"], r.json()["signal"]) == ("cancelled", None)
    assert _row(client, jid).finished_at is not None
    r2 = client.post(f"/jobs/{jid}/cancel")
    assert r2.json()["state"] == "cancelled"
    ev = _events(logs, "job_cancelled", jid)
    assert [(e["prior_state"], e["by"], e.get("reason")) for e in ev] == [
        ("queued", "user", "no longer needed")
    ]
    # A cancelled job is never dispatched.
    assert _next(client) is None


def test_cancel_a_running_job_arms_the_signal_and_lands_cancelled(client_logs):
    client, logs = client_logs
    jid = _submit(client)
    _start(client, jid)
    r = client.post(f"/jobs/{jid}/cancel")
    assert (r.json()["state"], r.json()["signal"]) == ("running", "cancel")
    assert client.get(f"/jobs/{jid}/signal").json() == {"signal": "cancel"}
    done = _complete(client, jid, seq=1, exit_code=-15, final_state="cancelled")
    assert (done.json()["state"], done.json()["signal"]) == ("cancelled", None)
    assert [e["by"] for e in _events(logs, "job_cancelled", jid)] == ["user_signal_pending"]


@pytest.mark.parametrize("final", ["completed", "failed", "preempted"])
def test_cancel_on_a_settled_terminal_is_a_noop(client_logs, final):
    client, logs = client_logs
    jid = _submit(client)
    _start(client, jid)
    _complete(client, jid, seq=1, exit_code=0 if final == "completed" else 1, final_state=final)
    r = client.post(f"/jobs/{jid}/cancel")
    assert (r.json()["state"], r.json()["signal"]) == (final, None)
    assert _events(logs, "job_cancelled", jid) == []
    # Positive control: cancel does act on a live job.
    live = _submit(client)
    _start(client, live)
    assert client.post(f"/jobs/{live}/cancel").json()["signal"] == "cancel"


@pytest.mark.xfail(
    strict=True,
    reason="a repeated cancel on a running job re-arms the pending signal and emits a "
    "second job_cancelled event (routes/jobs.py:534)",
)
def test_a_repeated_cancel_on_a_running_job_emits_one_event(client_logs):
    client, logs = client_logs
    jid = _submit(client)
    _start(client, jid)
    first = client.post(f"/jobs/{jid}/cancel")
    assert first.json()["signal"] == "cancel"
    assert len(_events(logs, "job_cancelled", jid)) == 1  # positive control
    second = client.post(f"/jobs/{jid}/cancel")
    assert (second.json()["state"], second.json()["signal"]) == ("running", "cancel")
    assert len(_events(logs, "job_cancelled", jid)) == 1


# --- preempt ----------------------------------------------------------------


def test_preempt_only_applies_to_a_live_preemptible_job(client):
    queued = _submit(client, preemptible=True)
    r = client.post(f"/jobs/{queued}/preempt")
    assert r.status_code == 409 and "is queued" in r.json()["detail"]
    assert _row(client, queued).signal is None
    client.post(f"/jobs/{queued}/cancel")  # out of the way of the claims below

    stiff = _submit(client)
    _start(client, stiff)
    r = client.post(f"/jobs/{stiff}/preempt")
    assert r.status_code == 409 and "not preemptible" in r.json()["detail"]
    assert _row(client, stiff).signal is None

    soft = _submit(client, preemptible=True)
    _start(client, soft)
    r = client.post(f"/jobs/{soft}/preempt")
    assert (r.status_code, r.json()["signal"]) == (200, "preempt")
    done = _complete(client, soft, exit_code=143, final_state="preempted")
    assert (done.json()["state"], done.json()["signal"]) == ("preempted", None)
    r = client.post(f"/jobs/{soft}/preempt")
    assert r.status_code == 409 and "is preempted" in r.json()["detail"]


@pytest.mark.xfail(
    strict=True,
    reason="/preempt overwrites a pending user cancel signal (routes/jobs.py:577), so a "
    "sweeper reclaim then requeues and re-runs the cancelled job",
)
def test_preempt_does_not_erase_a_pending_cancel(client):
    # Positive control: cancel on an ASSIGNED idempotent job whose worker goes
    # silent is honored by the sweeper reclaim (the A2 rule).
    ctl = _submit(client, preemptible=True, requires={"idempotent": True})
    _claim(client, ctl)
    client.post(f"/jobs/{ctl}/cancel")
    _age_worker(client, HOST, 3600)
    _sweep(client)
    assert _row(client, ctl).state == "cancelled"

    jid = _submit(client, preemptible=True, requires={"idempotent": True})
    _claim(client, jid)
    assert client.post(f"/jobs/{jid}/cancel").json()["signal"] == "cancel"
    client.post(f"/jobs/{jid}/preempt")
    _age_worker(client, HOST, 3600)
    _sweep(client)
    row = _row(client, jid)
    assert (row.state, row.worker) == ("cancelled", None), (
        f"job the user cancelled is {row.state!r} after a preempt: it will run again"
    )


# --- refuse-admission ---------------------------------------------------------


def test_refuse_admission_requeues_only_an_assigned_job(client_logs):
    client, logs = client_logs
    jid = _submit(client)
    claim = _claim(client, jid)
    r = client.post(
        f"/jobs/{jid}/refuse-admission",
        json={"required_gb": 8, "free_gb": 1},
        headers=_headers(HOST, claim["dispatch_seq"]),
    )
    assert r.status_code == 200
    assert (r.json()["state"], r.json()["worker"], r.json()["attempt"]) == ("queued", None, 0)
    assert len(_events(logs, "admission_blocked", jid)) == 1
    # A repeat of that refusal now names a claim the job no longer has.
    again = client.post(
        f"/jobs/{jid}/refuse-admission",
        json={"required_gb": 8, "free_gb": 1},
        headers=_headers(HOST, claim["dispatch_seq"]),
    )
    assert again.status_code == 409
    assert len(_events(logs, "admission_blocked", jid)) == 1

    # RUNNING is past admission.
    _start(client, jid)
    r = client.post(f"/jobs/{jid}/refuse-admission", json={"required_gb": 8, "free_gb": 1})
    assert r.status_code == 409 and "must be 'assigned'" in r.json()["detail"]
    assert _row(client, jid).state == "running"


def test_refuse_admission_honours_a_pending_cancel(client_logs):
    client, logs = client_logs
    jid = _submit(client)
    _claim(client, jid)
    client.post(f"/jobs/{jid}/cancel")
    r = client.post(f"/jobs/{jid}/refuse-admission", json={"required_gb": 8, "free_gb": 1})
    assert (r.json()["state"], r.json()["signal"], r.json()["worker"]) == ("cancelled", None, None)
    assert [e.get("via") for e in _events(logs, "job_cancelled", jid)] == [
        None,
        "refuse_admission",
    ]
    assert _events(logs, "admission_blocked", jid) == []


# --- cascade ------------------------------------------------------------------


def test_a_failed_parent_cancels_its_default_descendants_transitively(client_logs):
    client, logs = client_logs
    a = _submit(client)
    b = _submit(client, depends_on=[a])
    c = _submit(client, depends_on=[b])
    anyx = _submit(client, depends_on=[a], depends_on_any_exit=True)
    _start(client, a)
    assert _complete(client, a, exit_code=4).json()["state"] == "failed"

    assert (_row(client, b).state, _row(client, b).warning) == (
        "cancelled",
        f"parent_failed: {a} → failed",
    )
    assert (_row(client, c).state, _row(client, c).warning) == (
        "cancelled",
        f"parent_failed: {b} → cancelled",
    )
    assert _row(client, anyx).state == "queued"
    ev = sorted((e["job_id"], e["by"]) for e in _events(logs, "job_cancelled"))
    assert ev == [(b, "cascade"), (c, "cascade")]
    # The any-exit child is the only one dispatchable now.
    assert _next(client)["id"] == anyx


@pytest.mark.xfail(
    strict=True,
    reason="a transitive cascade's job_cancelled event names the root as parent_job/"
    "parent_state, not the grandchild's real parent (broker/state.py:404, routes/jobs.py:493)",
)
def test_a_cascade_event_names_the_parent_the_child_actually_depends_on(client_logs):
    client, logs = client_logs
    a = _submit(client)
    b = _submit(client, depends_on=[a])
    c = _submit(client, depends_on=[b])
    _start(client, a)
    _complete(client, a, exit_code=4)
    # Positive control: the DB stamp on each child names its own parent.
    assert _row(client, c).warning == f"parent_failed: {b} → cancelled"
    ev = {e["job_id"]: (e["parent_job"], e["parent_state"]) for e in _events(logs, "job_cancelled")}
    assert ev[b] == (a, "failed")
    assert ev[c] == (b, "cancelled"), f"job {c} depends on {b} only, event says {ev[c]}"


def test_a_completed_parent_releases_its_child_and_cascades_nothing(client_logs):
    client, logs = client_logs
    a = _submit(client)
    b = _submit(client, depends_on=[a])
    _start(client, a)
    assert _next(client) is None  # b is blocked while a runs
    _complete(client, a, exit_code=0)
    assert _row(client, b).state == "queued"
    assert _events(logs, "job_cancelled") == []
    assert _next(client)["id"] == b


# --- sweeper ------------------------------------------------------------------


def test_scheduling_timeout_terminates_a_stale_queued_job_and_cascades(client_logs):
    client, logs = client_logs
    old = _submit(client, scheduling_timeout_s=60)
    fresh = _submit(client, scheduling_timeout_s=60)
    child = _submit(client, depends_on=[old])
    _force(
        client, old, last_enqueued_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=1)
    )
    _sweep(client)
    row = _row(client, old)
    assert (row.state, row.termination_reason) == ("scheduling_timeout", "scheduling_timeout")
    assert row.finished_at is not None
    assert _row(client, fresh).state == "queued"
    assert _row(client, child).warning == f"parent_failed: {old} → scheduling_timeout"
    assert [e["job_id"] for e in _events(logs, "scheduling_timeout")] == [old]
    # A second sweep does not re-emit or re-transition.
    _sweep(client)
    assert [e["job_id"] for e in _events(logs, "scheduling_timeout")] == [old]


def test_a_dead_worker_orphans_or_requeues_by_idempotency(client_logs):
    client, logs = client_logs
    plain = _submit(client)
    idem = _submit(client, requires={"idempotent": True})
    _start(client, plain)
    _start(client, idem)
    _age_worker(client, HOST, 3600)
    _sweep(client)
    p = _row(client, plain)
    assert (p.state, p.termination_reason, p.worker) == ("orphaned", "worker_died", HOST)
    i = _row(client, idem)
    assert (i.state, i.worker, i.started_at, i.signal) == ("queued", None, None, None)
    assert [e["job_id"] for e in _events(logs, "job_orphaned")] == [plain]
    _sweep(client)  # repeated sweep: nothing new
    assert [e["job_id"] for e in _events(logs, "job_orphaned")] == [plain]


def test_a_live_worker_keeps_its_jobs(client):
    jid = _submit(client)
    _start(client, jid)
    _sweep(client)
    assert _row(client, jid).state == "running"


def test_wall_clock_backstop_is_a_non_resurrectable_orphan(client):
    jid = _submit(client, max_wall_s=10)
    _start(client, jid)
    client.post(f"/jobs/{jid}/cancel")
    _force(client, jid, started_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=1))
    _sweep(client)
    row = _row(client, jid)
    assert (row.state, row.termination_reason, row.signal) == (
        "orphaned",
        "wall_clock_exceeded",
        None,
    )
    _hb(client, in_flight_job_ids=[jid])
    assert _row(client, jid).state == "orphaned"


# --- heartbeat reconcile / promote / resurrect -------------------------------------


def test_heartbeat_pids_promote_assigned_to_running_once(client_logs):
    client, logs = client_logs
    jid = _submit(client)
    claim = _claim(client, jid)
    _hb(client, in_flight_job_ids=[jid], in_flight_pids={str(jid): [4242]})
    assert _row(client, jid).state == "running"
    _hb(client, in_flight_job_ids=[jid], in_flight_pids={str(jid): [4242]})
    client.post(f"/jobs/{jid}/started", headers=_headers(HOST, claim["dispatch_seq"]))
    assert [e.get("via") for e in _events(logs, "job_started", jid)] == ["heartbeat"]
    # An entry with no pids is no launch evidence.
    other = _submit(client)
    _claim(client, other)
    _hb(client, in_flight_job_ids=[jid, other], in_flight_pids={str(other): []})
    assert _row(client, other).state == "assigned"


def test_reconcile_orphans_a_missing_job_after_the_debounce(client_logs):
    client, logs = client_logs
    jid = _submit(client)
    _start(client, jid)
    _hb(client, in_flight_job_ids=[jid])
    _force(client, jid, started_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(minutes=5))
    _hb(client, in_flight_job_ids=[])
    row = _row(client, jid)
    assert (row.state, row.reconcile_misses) == ("running", 1)
    _hb(client, in_flight_job_ids=[jid])  # reported again: debounce resets
    assert _row(client, jid).reconcile_misses == 0
    _hb(client, in_flight_job_ids=[])
    _hb(client, in_flight_job_ids=[])
    row = _row(client, jid)
    assert (row.state, row.termination_reason) == ("orphaned", "worker_restarted")
    assert len(_events(logs, "job_orphaned", jid)) == 1


def test_a_resurrected_parent_restores_its_cascade_cancelled_child(client_logs):
    client, logs = client_logs
    p = _submit(client)
    child = _submit(client, depends_on=[p])
    _start(client, p)
    _age_worker(client, HOST, 3600)
    _sweep(client)
    assert (_row(client, p).state, _row(client, child).state) == ("orphaned", "cancelled")
    _hb(client, in_flight_job_ids=[p])
    assert (_row(client, p).state, _row(client, child).state) == ("running", "queued")
    assert [e["job_id"] for e in _events(logs, "job_uncancelled")] == [child]


@pytest.mark.xfail(
    strict=True,
    reason="a fan-in child of two parents orphaned by the same worker stays cascade-"
    "cancelled after both are resurrected (broker/state.py:747,769)",
)
def test_resurrecting_two_orphaned_parents_restores_their_shared_child(client):
    p1 = _submit(client)
    p2 = _submit(client)
    child = _submit(client, depends_on=[p1, p2])
    _start(client, p1)
    _start(client, p2)
    _age_worker(client, HOST, 3600)
    _sweep(client)
    assert [_row(client, j).state for j in (p1, p2, child)] == [
        "orphaned",
        "orphaned",
        "cancelled",
    ]

    _hb(client, in_flight_job_ids=[p1, p2])  # the worker was frozen, not dead
    assert [_row(client, j).state for j in (p1, p2)] == ["running", "running"]
    assert _row(client, child).state == "queued", (
        "both parents are running again, but their shared child stays cancelled and will never run"
    )


@pytest.mark.xfail(
    strict=True,
    reason="a fan-in child of two worker-gone orphans stays cancelled after both "
    "parents' late /complete lands as completed (broker/state.py:747,769)",
)
def test_late_completion_of_two_orphaned_parents_restores_their_shared_child(client):
    p1 = _submit(client)
    p2 = _submit(client)
    child = _submit(client, depends_on=[p1, p2])
    c1 = _start(client, p1)
    c2 = _start(client, p2)
    _age_worker(client, HOST, 3600)
    _sweep(client)
    assert _row(client, child).warning == f"parent_failed: {p1} → orphaned"

    r1 = _complete(client, p1, seq=c1["dispatch_seq"], exit_code=0)
    r2 = _complete(client, p2, seq=c2["dispatch_seq"], exit_code=0)
    assert (r1.json()["state"], r2.json()["state"]) == ("completed", "completed")
    assert _row(client, child).state == "queued", (
        "both parents completed, yet the child they gate stays cancelled"
    )
