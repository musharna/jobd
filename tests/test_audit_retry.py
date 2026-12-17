"""Audit, category 'retry': running the same operation twice, resuming after a
crash mid-way, and retry/backoff paths that end in exhaustion.

Every test drives the real broker app (FastAPI TestClient over a SQLite file)
and, where the worker is involved, the worker's real `_post_complete_with_retry`
pointed at that app: the boundary under test is the HTTP contract between the
two, so neither side is replaced by a fixture of what it is believed to send.
Nothing here starts a broker service, a worker process, a systemd scope, or a
GPU process.

Tests marked `xfail(strict=True)` reproduce a defect found by this audit. Each
runs its positive control first (the path that does work), so the xfail can
only be satisfied by the defect's own assertion, which is last.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

import jobd.worker.job_worker as job_worker

HB = {
    "free_vram_gb": 0,
    "unregistered_vram_gb": 0,
    "free_ram_gb": 8,
    "idle_cpus": 4,
}


# --------------------------------------------------------------------- helpers


def _submit(client, **extra) -> int:
    r = client.post(
        "/submit", json={"cmd": ["false"], "cwd": "/tmp", "project": "project-a", **extra}
    )
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _heartbeat(client, host="w1", in_flight=None) -> None:
    body = {
        "host": host,
        **HB,
        "arch": "x86_64",
        "os": "linux",
        "gpu": False,
        "tags": [],
        "host_aliases": [],
    }
    if in_flight is not None:
        body["in_flight_job_ids"] = in_flight
    r = client.post("/heartbeat", json=body)
    assert r.status_code == 200, r.text


def _claim(client, host="w1", *, started=True) -> dict | None:
    """Heartbeat, take the next job, and (by default) report it started, as the
    worker does. Returns the claimed job (with its dispatch_seq) or None."""
    _heartbeat(client, host)
    body = client.post("/next-job", json={"host": host, **HB}).json()
    if body is not None and started:
        r = client.post(f"/jobs/{body['id']}/started", headers=_owner(body, host))
        assert r.status_code == 200, r.text
    return body


def _owner(job: dict, host="w1") -> dict[str, str]:
    """The headers the current worker sends with every report for one claim."""
    return {"X-Jobd-Worker": host, "X-Jobd-Dispatch": str(job["dispatch_seq"])}


def _complete(client, job: dict, host="w1", **payload):
    return client.post(f"/jobs/{job['id']}/complete", json=payload, headers=_owner(job, host))


def _get(client, jid) -> dict:
    r = client.get(f"/jobs/{jid}")
    assert r.status_code == 200, r.text
    return r.json()


def _events(logs, kind, jid=None) -> list[dict]:
    path = logs / "events.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    return [r for r in rows if r.get("event") == kind and (jid is None or r.get("job_id") == jid)]


def _naive_now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def _set_row(app, jid, **values) -> None:
    """Move a job's clocks (only clocks): stands in for time passing."""
    from jobd.db import Job

    with app.state.SessionLocal() as s:
        row = s.get(Job, jid)
        for k, v in values.items():
            setattr(row, k, v)
        s.commit()


def _shift_clocks(app, jid, *, seconds) -> None:
    """`seconds` pass for this job: its stored time stamps all move back."""
    from jobd.db import Job

    with app.state.SessionLocal() as s:
        row = s.get(Job, jid)
        for k in ("submitted_at", "last_enqueued_at", "not_before"):
            if getattr(row, k) is not None:
                setattr(row, k, getattr(row, k) - timedelta(seconds=seconds))
        s.commit()


def _silence_worker(app, host="w1", seconds=3600) -> None:
    """The worker's last heartbeat was `seconds` ago: it went quiet."""
    from jobd.db import Worker

    with app.state.SessionLocal() as s:
        w = s.query(Worker).filter_by(host=host).one()
        w.last_heartbeat = _naive_now() - timedelta(seconds=seconds)
        s.commit()


def _reconcile_misses(app, jid) -> int:
    from jobd.db import Job

    with app.state.SessionLocal() as s:
        return s.get(Job, jid).reconcile_misses or 0


class _LostResponse:
    """The worker's client for one run, over the real broker app: every POST
    reaches the broker, but the response to the first `lose` of them is lost on
    the way back (a read timeout), which is the case the worker's /complete
    retry exists for. Headers are the ones the current worker sends."""

    def __init__(self, app, job: dict, host="w1", lose=1) -> None:
        self._http = TestClient(app, headers=_owner(job, host))
        self.lose = lose
        self.statuses: list[int | str] = []
        self.timeouts: list[object] = []

    def post(self, path, **kwargs):
        # The worker bounds each POST; TestClient has no network to bound and
        # warns on the argument, so it is recorded here instead of passed on.
        self.timeouts.append(kwargs.pop("timeout", None))
        r = self._http.post(path, **kwargs)
        if self.lose:
            self.lose -= 1
            self.statuses.append(f"{r.status_code} (lost)")
            raise httpx.ReadTimeout("response lost", request=r.request)
        self.statuses.append(r.status_code)
        return r


# ------------------------------------------- the worker's /complete retry, end to end


def test_a_retried_complete_whose_first_answer_was_lost_does_not_burn_a_second_retry(
    client_logs, app
):
    """The worker POSTs a plain failure; the broker requeues it for a retry but
    the answer is lost, so the worker POSTs the same report again. The re-send
    must not requeue the job a second time (consuming another attempt) nor turn
    the waiting retry into FAILED: the broker answers 409 (the claim is gone),
    which ends the worker's loop after exactly one backoff sleep."""
    client, logs = client_logs
    jid = _submit(client, max_retries=2)
    job = _claim(client)
    assert (job["id"], job["attempt"]) == (jid, 0)

    worker_client = _LostResponse(app, job)
    sleeps: list[float] = []
    job_worker._post_complete_with_retry(
        worker_client, jid, {"exit_code": 3, "final_state": "failed"}, sleep=sleeps.append
    )

    assert worker_client.statuses == ["200 (lost)", 409]
    assert worker_client.timeouts == [10.0, 10.0]
    assert sleeps == [1]
    after = _get(client, jid)
    assert (after["state"], after["attempt"], after["worker"], after["exit_code"]) == (
        "queued",
        1,
        None,
        None,
    )
    assert [e["payload"]["attempt"] for e in _events(logs, "job_retry_scheduled", jid)] == [1]
    assert _events(logs, "job_completed", jid) == []

    # Positive control: the retry that was scheduled exactly once does run.
    again = _claim(client)
    assert (again["id"], again["attempt"], again["dispatch_seq"]) == (jid, 1, 2)


def test_the_exhausting_failure_re_sent_after_a_lost_answer_is_recorded_once(client_logs, app):
    """Exhaustion: the last allowed attempt fails, its answer is lost, the
    worker re-sends. The second POST finds the job terminal and is a no-op that
    returns 200 (the result was recorded): one job_completed, one cascade, the
    first report's exit code."""
    client, logs = client_logs
    jid = _submit(client, max_retries=1)
    child = _submit(client, cmd=["true"], depends_on=[jid])
    first = _claim(client)
    assert _complete(client, first, exit_code=5).json()["state"] == "queued"
    last = _claim(client)
    assert (last["id"], last["attempt"]) == (jid, 1)

    worker_client = _LostResponse(app, last)
    sleeps: list[float] = []
    job_worker._post_complete_with_retry(
        worker_client, jid, {"exit_code": 7, "final_state": "failed"}, sleep=sleeps.append
    )

    assert worker_client.statuses == ["200 (lost)", 200]
    assert worker_client.timeouts == [10.0, 10.0]
    assert sleeps == [1]
    done = _get(client, jid)
    assert (done["state"], done["attempt"], done["exit_code"]) == ("failed", 1, 7)
    assert [
        (e["payload"]["final_state"], e["payload"]["exit_code"])
        for e in _events(logs, "job_completed", jid)
    ] == [("failed", 7)]
    assert [e["payload"]["attempt"] for e in _events(logs, "job_retry_scheduled", jid)] == [1]
    # The dependent is cancelled once, by the attempt that ended the job.
    assert _get(client, child)["state"] == "cancelled"
    assert len(_events(logs, "job_cancelled", child)) == 1
    assert _claim(client) is None


def test_a_duplicate_terminal_report_never_rewrites_the_recorded_outcome(client_logs):
    """Terminal is terminal: after retries run out, a second /complete for the
    same claim that disagrees (exit 0, completed) changes nothing and emits
    nothing. Positive control: the first report did land."""
    client, logs = client_logs
    jid = _submit(client, max_retries=0)
    job = _claim(client)
    first = _complete(client, job, exit_code=9)
    assert first.status_code == 200
    assert (first.json()["state"], first.json()["exit_code"]) == ("failed", 9)
    finished_at = first.json()["finished_at"]

    dup = _complete(client, job, exit_code=0, final_state="completed")
    assert dup.status_code == 200
    assert (dup.json()["state"], dup.json()["exit_code"], dup.json()["finished_at"]) == (
        "failed",
        9,
        finished_at,
    )
    assert len(_events(logs, "job_completed", jid)) == 1


# --------------------------------------------- a report from an earlier attempt


def test_a_report_from_the_failed_attempt_cannot_touch_the_retry_on_the_same_host(client_logs):
    """The retry is re-claimed by the same host. Attempt 0's /started and
    /complete (dispatch_seq 1) arrive late; both are refused, and attempt 1
    (dispatch_seq 2) is untouched. Positive control: attempt 1's own report is
    taken."""
    client, logs = client_logs
    jid = _submit(client, max_retries=1)
    a0 = _claim(client)
    assert _complete(client, a0, exit_code=2).json()["state"] == "queued"
    a1 = _claim(client)
    assert (a1["id"], a1["attempt"], a0["dispatch_seq"], a1["dispatch_seq"]) == (jid, 1, 1, 2)

    stale_started = client.post(f"/jobs/{jid}/started", headers=_owner(a0))
    stale_complete = _complete(client, a0, exit_code=2)
    assert (stale_started.status_code, stale_complete.status_code) == (409, 409)
    assert "not 1; refusing stale completion" in stale_complete.json()["detail"]
    mid = _get(client, jid)
    assert (mid["state"], mid["attempt"], mid["exit_code"]) == ("running", 1, None)

    ok = _complete(client, a1, exit_code=0)
    assert (ok.status_code, ok.json()["state"], ok.json()["attempt"]) == (200, "completed", 1)
    assert [e["payload"]["final_state"] for e in _events(logs, "job_completed", jid)] == [
        "completed"
    ]


def test_started_sent_twice_starts_the_job_once(client_logs):
    """/started is retried by the worker on a transport error: the second one is
    a no-op (same state, no second job_started). After a retry requeue the
    failed attempt's /started is refused, so it cannot flip the QUEUED retry."""
    client, logs = client_logs
    jid = _submit(client, max_retries=1)
    job = _claim(client, started=False)
    assert _get(client, jid)["state"] == "assigned"
    for _ in range(2):
        r = client.post(f"/jobs/{jid}/started", headers=_owner(job))
        assert (r.status_code, r.json()["state"]) == (200, "running")
    assert len(_events(logs, "job_started", jid)) == 1

    assert _complete(client, job, exit_code=1).json()["state"] == "queued"
    late = client.post(f"/jobs/{jid}/started", headers=_owner(job))
    assert late.status_code == 409
    assert _get(client, jid)["state"] == "queued"
    assert len(_events(logs, "job_started", jid)) == 1


def test_a_failure_reported_while_still_assigned_is_retried(client_logs):
    """A worker whose /started was lost still reports the exit. ASSIGNED is a
    claimed run like RUNNING, so the retry applies; exhaustion then lands as
    FAILED with the last exit code."""
    client, logs = client_logs
    jid = _submit(client, max_retries=1)
    a0 = _claim(client, started=False)
    r0 = _complete(client, a0, exit_code=4).json()
    assert (r0["state"], r0["attempt"]) == ("queued", 1)
    a1 = _claim(client, started=False)
    r1 = _complete(client, a1, exit_code=6).json()
    assert (r1["state"], r1["attempt"], r1["exit_code"]) == ("failed", 1, 6)
    assert _events(logs, "job_cancelled", jid) == []


# ------------------------------------------------- exhaustion at the upper bound


def test_retries_run_out_at_exactly_max_retries_at_the_upper_bound(client_logs):
    """max_retries=20 (the schema's ceiling): 21 runs, attempts 0..20, then
    FAILED; never a 22nd claim. Positive control: every non-final run was
    requeued."""
    client, logs = client_logs
    jid = _submit(client, max_retries=20)
    states = []
    for expected in range(21):
        job = _claim(client)
        assert (job["id"], job["attempt"], job["dispatch_seq"]) == (jid, expected, expected + 1)
        states.append(_complete(client, job, exit_code=1).json()["state"])
    assert states == ["queued"] * 20 + ["failed"]
    assert _claim(client) is None
    final = _get(client, jid)
    assert (final["attempt"], final["max_retries"], final["exit_code"]) == (20, 20, 1)
    assert [e["payload"]["attempt"] for e in _events(logs, "job_retry_scheduled", jid)] == list(
        range(1, 21)
    )


# --------------------------------------------- resume after a crash: the sweeper


def test_a_dead_worker_reclaim_is_not_a_retry_and_a_second_sweep_does_nothing(client_logs, app):
    """An idempotent job whose worker died mid-run is requeued by the sweeper.
    That re-run is a resume, not a retry: attempt stays 0 and no
    job_retry_scheduled is emitted. Sweeping again changes nothing. The
    retry budget is then intact for real failures."""
    client, logs = client_logs
    jid = _submit(client, max_retries=1, requires={"idempotent": True})
    first = _claim(client)
    _silence_worker(app)
    app.state.sweep_once()
    once = _get(client, jid)
    assert (once["state"], once["attempt"], once["worker"]) == ("queued", 0, None)
    snapshot = (logs / "events.jsonl").read_text()

    app.state.sweep_once()
    assert _get(client, jid) == once
    assert (logs / "events.jsonl").read_text() == snapshot

    resumed = _claim(client)
    assert (resumed["id"], resumed["attempt"], resumed["dispatch_seq"]) == (jid, 0, 2)
    # The dead run's late report is refused; the resumed run's is taken.
    assert _complete(client, first, exit_code=1).status_code == 409
    assert _complete(client, resumed, exit_code=1).json()["state"] == "queued"
    last = _claim(client)
    assert _complete(client, last, exit_code=1).json()["state"] == "failed"
    assert [e["payload"]["attempt"] for e in _events(logs, "job_retry_scheduled", jid)] == [1]


def test_a_retry_hold_is_not_counted_as_time_waiting_to_be_scheduled(client, app):
    """scheduling_timeout bounds time a job could run but was not scheduled. A
    job submitted long ago that fails and waits out a retry delay is not
    timed out by the sweeper during the hold. Positive control: once the
    queue clock really runs past the timeout, it is."""
    jid = _submit(client, max_retries=1, retry_delay_s=600, scheduling_timeout_s=60)
    _set_row(app, jid, submitted_at=_naive_now() - timedelta(hours=2))
    job = _claim(client)
    held = _complete(client, job, exit_code=1).json()
    assert (held["state"], held["attempt"]) == ("queued", 1)

    # Two minutes of the ten-minute hold pass: every stored clock moves back
    # by the same amount, so the hold is still running and its queue clock,
    # which starts when the hold ends, has not started.
    _shift_clocks(app, jid, seconds=120)
    app.state.sweep_once()
    assert _get(client, jid)["state"] == "queued"

    # The hold ends and two more minutes pass with no worker taking the job.
    _shift_clocks(app, jid, seconds=600)
    app.state.sweep_once()
    out = _get(client, jid)
    assert (out["state"], out["termination_reason"], out["attempt"]) == (
        "scheduling_timeout",
        "scheduling_timeout",
        1,
    )


# ------------------------- resume after a crash: orphan, resurrect, late report


def test_a_resurrected_orphan_that_then_fails_is_retried(client_logs, app):
    """Control for the xfail below. The worker went quiet, the sweeper orphaned
    its job as worker_died, the worker came back and named the job in its
    heartbeat (resurrect), then reported a plain failure: the retry applies."""
    client, logs = client_logs
    jid = _submit(client, max_retries=2)
    job = _claim(client)
    _silence_worker(app)
    app.state.sweep_once()
    assert (_get(client, jid)["state"], _get(client, jid)["termination_reason"]) == (
        "orphaned",
        "worker_died",
    )
    _heartbeat(client, in_flight=[jid])
    assert _get(client, jid)["state"] == "running"
    r = _complete(client, job, exit_code=3).json()
    assert (r["state"], r["attempt"]) == ("queued", 1)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "a late /complete that lands on a worker_died orphan ends the job FAILED even "
        "with retries left; the same report after a heartbeat resurrect is retried"
    ),
)
def test_a_late_failure_landing_on_a_worker_died_orphan_still_gets_its_retry(client_logs, app):
    """Same facts as the control above, other arrival order: the worker's
    /complete gets through before any heartbeat does. `_land_late_completion`
    applies the report to the orphan, but the retry rule only looks at
    ASSIGNED/RUNNING (routes/jobs.py:413), so a job with 2 retries left is
    FAILED at attempt 0, its dependents are cancelled, and it never runs
    again. Which outcome the user gets depends only on which packet won."""
    client, logs = client_logs
    # Positive control, in the same broker: heartbeat first -> retried.
    ctl = _submit(client, max_retries=2)
    ctl_job = _claim(client)
    _silence_worker(app)
    app.state.sweep_once()
    _heartbeat(client, in_flight=[ctl])
    assert _complete(client, ctl_job, exit_code=3).json()["state"] == "queued"
    assert _complete(client, _claim(client), exit_code=0).json()["state"] == "completed"

    jid = _submit(client, max_retries=2)
    child = _submit(client, cmd=["true"], depends_on=[jid])
    job = _claim(client)
    _silence_worker(app)
    app.state.sweep_once()
    assert _get(client, jid)["termination_reason"] == "worker_died"
    late = _complete(client, job, exit_code=3)
    assert late.status_code == 200
    # Defect: ("failed", 0) and the child cancelled.
    assert (late.json()["state"], late.json()["attempt"]) == ("queued", 1)
    assert _get(client, child)["state"] == "queued"


# ------------------------------------- the same report twice, without headers


@pytest.mark.xfail(
    strict=True,
    reason=(
        "a /complete re-sent without X-Jobd-Worker after the first one requeued the job "
        "for a retry turns the waiting retry into FAILED"
    ),
)
def test_a_headerless_duplicate_complete_cannot_end_a_scheduled_retry(client_logs):
    """Workers older than the X-Jobd-Worker header, and any direct API caller,
    report with no owner header; `_reject_stale_worker` then skips its check
    (state.py:331). The retry requeue clears `worker`, so the duplicate's claim
    fence (worker IS NULL, same dispatch_seq) matches the QUEUED row and the
    terminal compare-and-swap (routes/jobs.py:444) wins: the caller sees 200
    "failed", attempt 1 of 2 is never run, and job_completed fires for a run
    that was requeued. The comment above that CAS says a duplicate cannot do
    this; it is only fenced against a concurrent one, not a sequential one."""
    client, logs = client_logs
    # Positive control: the same duplicate WITH the worker's headers is refused.
    ctl = _submit(client, max_retries=2)
    ctl_job = _claim(client)
    assert _complete(client, ctl_job, exit_code=3).json()["state"] == "queued"
    assert _complete(client, ctl_job, exit_code=3).status_code == 409
    assert _get(client, ctl)["state"] == "queued"
    assert _complete(client, _claim(client), exit_code=0).json()["state"] == "completed"

    jid = _submit(client, max_retries=2)
    _claim(client)
    first = client.post(f"/jobs/{jid}/complete", json={"exit_code": 3})
    assert (first.json()["state"], first.json()["attempt"]) == ("queued", 1)
    client.post(f"/jobs/{jid}/complete", json={"exit_code": 3})
    # Defect: ("failed", 1), and a job_completed event for the requeued run.
    assert _get(client, jid)["state"] == "queued"
    assert _events(logs, "job_completed", jid) == []


# ------------------------- the reconcile miss counter across a requeued attempt


def test_one_missed_heartbeat_report_does_not_end_a_fresh_run(client, app):
    """Control for the xfail below: the reconcile needs RECONCILE_MISS_THRESHOLD
    (2) consecutive heartbeats that omit a running job before it orphans it;
    one omission is tolerated and a report clears the count."""
    from jobd.broker.constants import RECONCILE_MISS_THRESHOLD

    assert RECONCILE_MISS_THRESHOLD == 2
    jid = _submit(client, max_retries=2)
    _claim(client)
    _set_row(app, jid, started_at=_naive_now() - timedelta(seconds=120))
    _heartbeat(client, in_flight=[])
    assert (_get(client, jid)["state"], _reconcile_misses(app, jid)) == ("running", 1)
    _heartbeat(client, in_flight=[jid])
    assert _reconcile_misses(app, jid) == 0
    _heartbeat(client, in_flight=[])
    assert _get(client, jid)["state"] == "running"
    _heartbeat(client, in_flight=[])
    out = _get(client, jid)
    assert (out["state"], out["termination_reason"]) == ("orphaned", "worker_restarted")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "reconcile_misses survives a retry requeue and the next claim, so the retried "
        "run is orphaned as worker_restarted after a single missed heartbeat report"
    ),
)
def test_a_retried_run_starts_with_no_missed_reports(client, app):
    """Attempt 0 was omitted from one heartbeat (miss 1 of 2), then failed and
    was requeued for a retry. Neither the retry requeue (routes/jobs.py:296,
    unlike the reconcile's own requeue, which sets reconcile_misses=0) nor the
    claim (routes/workers.py:433-449) resets the counter, so attempt 1 begins at
    1 miss and the first heartbeat that omits it (state.py:530) orphans it as
    worker_restarted, cascading to its dependents: one omission, not two."""
    jid = _submit(client, max_retries=2)
    child = _submit(client, cmd=["true"], depends_on=[jid])
    a0 = _claim(client)
    _set_row(app, jid, started_at=_naive_now() - timedelta(seconds=120))
    _heartbeat(client, in_flight=[])
    assert (_get(client, jid)["state"], _reconcile_misses(app, jid)) == ("running", 1)
    assert _complete(client, a0, exit_code=1).json()["state"] == "queued"

    a1 = _claim(client)
    assert (a1["id"], a1["attempt"]) == (jid, 1)
    _set_row(app, jid, started_at=_naive_now() - timedelta(seconds=120))
    _heartbeat(client, in_flight=[])
    # Defect: ("orphaned", "worker_restarted") after this one omission.
    out = _get(client, jid)
    assert (out["state"], out["termination_reason"]) == ("running", None)
    assert _get(client, child)["state"] == "queued"
