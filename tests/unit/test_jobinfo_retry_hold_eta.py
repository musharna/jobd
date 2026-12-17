"""`_populate_eta`: a queued job waiting out a retry delay cannot start before it ends.

A queued job held by `not_before` (a retry's `retry_delay_s`) reported
`eta_start_p50_s == 0.0` whenever nothing else was queued ahead of it, so
`job status` printed "next attempt not before <in ten minutes>" and
"eta: start in ~0s" for the same job. `/next-job` skips a job until its
`not_before`, so the hold is a floor on the start ETA.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from jobd.broker.jobinfo import _populate_eta, _to_info
from jobd.db import Job
from jobd.estimator import WallPrediction
from jobd.models import JobState

NOW = datetime(2026, 6, 1, 13, 0, 0, tzinfo=UTC)
NAIVE_NOW = NOW.replace(tzinfo=None)  # rows hold naive UTC, as SQLite gives it back
P = WallPrediction(p50_s=100.0, p90_s=200.0, n_samples=7, clipped=False)
HB = {"free_vram_gb": 0, "unregistered_vram_gb": 0, "free_ram_gb": 8, "idle_cpus": 4}


@pytest.fixture(autouse=True)
def _no_ctest(monkeypatch):
    monkeypatch.delenv("JOBD_CTEST_PARSE", raising=False)


class _Cache:
    def get(self, project, head):
        return P


def _job(job_id: int, state: str, *, not_before=None, started_s_ago=None) -> Job:
    return Job(
        id=job_id,
        project="proj",
        host_pin="any",
        priority=50,
        state=state,
        cmd_json=json.dumps(["python", "train.py"]),
        cwd="/w",
        preemptible=False,
        vram_gb=0.0,
        ram_gb=0.0,
        cpus=1,
        depends_on_any_exit=False,
        submitted_at=NAIVE_NOW - timedelta(hours=1),
        started_at=None if started_s_ago is None else NAIVE_NOW - timedelta(seconds=started_s_ago),
        not_before=not_before,
    )


def _start_eta(job: Job, *, running=()) -> float | None:
    info = _to_info(job)
    ctx = {"cache": _Cache(), "queued": [job], "running": list(running), "now": NOW}
    _populate_eta(info, job, ctx)
    return info.eta_start_p50_s


@pytest.mark.parametrize("aware", [False, True], ids=["naive-utc-row", "aware-utc"])
def test_a_held_retry_cannot_start_before_its_hold_ends(aware):
    hold = NAIVE_NOW + timedelta(seconds=600)
    held = _job(1, JobState.QUEUED.value, not_before=hold.replace(tzinfo=UTC) if aware else hold)

    # Nothing else in the queue: without the hold it would start now.
    assert _start_eta(held) == 600.0
    # Positive control: the same job without a hold starts now.
    assert _start_eta(_job(1, JobState.QUEUED.value)) == 0.0


def test_the_later_of_the_hold_and_the_queue_ahead_decides():
    running = _job(2, JobState.RUNNING.value, started_s_ago=10)  # 90 s left
    short = _job(1, JobState.QUEUED.value, not_before=NAIVE_NOW + timedelta(seconds=30))
    assert _start_eta(short, running=[running]) == 90.0
    long = _job(1, JobState.QUEUED.value, not_before=NAIVE_NOW + timedelta(seconds=500))
    assert _start_eta(long, running=[running]) == 500.0


def test_a_hold_that_has_already_ended_adds_nothing():
    spent = _job(1, JobState.QUEUED.value, not_before=NAIVE_NOW - timedelta(seconds=30))
    assert _start_eta(spent) == 0.0


def _seed_history(app, project, cmd):
    base = datetime(2026, 4, 1, tzinfo=UTC)
    with app.state.SessionLocal() as s:
        for i in range(5):
            s.add(
                Job(
                    project=project,
                    host_pin="any",
                    priority=50,
                    state=JobState.COMPLETED.value,
                    cmd_json=json.dumps(cmd),
                    cwd="/tmp",
                    submitted_at=base,
                    started_at=base + timedelta(hours=i),
                    finished_at=base + timedelta(hours=i, seconds=100),
                )
            )
        s.commit()


def _claim(client):
    client.post(
        "/heartbeat",
        json={
            "host": "w1",
            **HB,
            "arch": "x86_64",
            "os": "linux",
            "gpu": False,
            "tags": [],
            "host_aliases": [],
        },
    )
    return client.post("/next-job", json={"host": "w1", **HB}).json()


def test_job_status_no_longer_says_start_now_for_a_held_retry(client, app):
    """Through the real broker: submit, claim, fail, then GET /jobs/{id}."""
    from job_cli.cli import _render_status

    cmd = ["python", "held.py"]
    _seed_history(app, "project-a", cmd)
    r = client.post(
        "/submit",
        json={
            "cmd": cmd,
            "cwd": "/tmp",
            "project": "project-a",
            "max_retries": 1,
            "retry_delay_s": 600,
        },
    )
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    # Positive control: a fresh job with history and an empty queue starts now.
    assert r.json()["eta_start_p50_s"] == 0.0

    assert _claim(client)["id"] == jid
    client.post(f"/jobs/{jid}/started", headers={"X-Jobd-Worker": "w1"})
    done = client.post(
        f"/jobs/{jid}/complete", json={"exit_code": 1}, headers={"X-Jobd-Worker": "w1"}
    )
    assert done.json()["state"] == "queued"

    body = client.get(f"/jobs/{jid}").json()
    # The broker will not hand it out yet...
    assert _claim(client) is None
    # ...so the start ETA is the rest of the 600 s hold, not "now".
    assert 590.0 < body["eta_start_p50_s"] <= 600.0, body
    rendered = _render_status(body)
    assert "start in ~0s" not in rendered, rendered
    assert "next attempt not before" in rendered
    [listed] = [j for j in client.get("/jobs").json() if j["id"] == jid]
    assert listed["eta_start_p50_s"] == pytest.approx(body["eta_start_p50_s"], abs=5)
