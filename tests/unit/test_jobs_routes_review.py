"""Correctness review of jobd.broker.routes.jobs (2026-12-15).

Each test drives the real route through the real app (TestClient over a
per-test SQLite file); the only patches are the ones that place a concurrent
writer, or the log-retention prune, at the instant a race needs it.

- /preempt stamped signal='preempt' over a pending user cancel, so a job the
  user was told was being cancelled ended `preempted`; and when its write lost
  to a concurrent terminal transition it still answered 200.
- /preempt-blockers treated a host the queued job can never be dispatched to
  (one that refused it for a missing cwd, or whose mount_roots do not cover its
  cwd) as eligible, and preempted a running job there for nothing.
- /output and /wait checked that the log exists and then opened it; the
  retention prune landing between the two turned /output into a 500 and ended
  a /wait stream with no terminal event.
"""

from __future__ import annotations

import asyncio
import os
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, event, update

from jobd.broker.routes import jobs as jobs_routes_mod
from jobd.db import Job
from jobd.models import JobState


def _worker_body(host: str, mount_roots: list[str] | None = None) -> dict:
    body: dict = {
        "host": host,
        "free_vram_gb": 0,
        "unregistered_vram_gb": 0,
        "free_ram_gb": 8,
        "idle_cpus": 4,
    }
    if mount_roots is not None:
        body["mount_roots"] = mount_roots
    return body


def _hb(client: TestClient, host: str, mount_roots: list[str] | None = None) -> None:
    r = client.post("/heartbeat", json=_worker_body(host, mount_roots))
    assert r.status_code == 200, r.text


def _submit(client: TestClient, **overrides) -> int:
    payload = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a", **overrides}
    r = client.post("/submit", json=payload)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _claim(client: TestClient, host: str, mount_roots: list[str] | None = None) -> dict | None:
    r = client.post("/next-job", json=_worker_body(host, mount_roots))
    assert r.status_code == 200, r.text
    return r.json()


def _db_update(client: TestClient, job_id: int, **values) -> None:
    with client.app.state.engine.begin() as conn:
        conn.execute(update(Job).where(Job.id == job_id).values(**values))


def _running_preemptible(client: TestClient, host: str = "w1", **submit) -> int:
    _hb(client, host)
    job_id = _submit(client, **submit)
    claimed = _claim(client, host)
    assert claimed is not None and claimed["id"] == job_id
    assert client.post(f"/jobs/{job_id}/started").status_code == 200
    _db_update(client, job_id, preemptible=True, priority=10)
    return job_id


# ---------------------------------------------------------------------------
# /jobs/{id}/preempt
# ---------------------------------------------------------------------------


def test_preempt_refuses_a_job_with_a_pending_cancel_and_keeps_the_cancel(client):
    cancelled = _running_preemptible(client)
    assert client.post(f"/jobs/{cancelled}/cancel").status_code == 200
    assert client.get(f"/jobs/{cancelled}/signal").json() == {"signal": "cancel"}

    r = client.post(f"/jobs/{cancelled}/preempt")

    assert r.status_code == 409, r.text
    assert "cancel" in r.json()["detail"]
    # The worker polls this: it must still read the user's cancel, so the job
    # ends `cancelled`, not `preempted`.
    assert client.get(f"/jobs/{cancelled}/signal").json() == {"signal": "cancel"}

    # Positive control: a running preemptible job with no signal is preempted.
    live = _running_preemptible(client, host="w2")
    r = client.post(f"/jobs/{live}/preempt")
    assert r.status_code == 200, r.text
    assert client.get(f"/jobs/{live}/signal").json() == {"signal": "preempt"}


def test_preempt_twice_is_idempotent(client):
    job_id = _running_preemptible(client)
    assert client.post(f"/jobs/{job_id}/preempt").status_code == 200
    r = client.post(f"/jobs/{job_id}/preempt")
    assert r.status_code == 200, r.text
    assert client.get(f"/jobs/{job_id}/signal").json() == {"signal": "preempt"}


def test_preempt_that_loses_its_write_to_a_completion_answers_409(client, monkeypatch):
    job_id = _running_preemptible(client)
    real_cas = jobs_routes_mod._cas_state

    def completion_lands_first(session, jid, expected, **values):
        if values.get("signal") == "preempt":
            monkeypatch.setattr(jobs_routes_mod, "_cas_state", real_cas)  # once
            session.execute(
                update(Job).where(Job.id == jid).values(state=JobState.COMPLETED.value, exit_code=0)
            )
        return real_cas(session, jid, expected, **values)

    monkeypatch.setattr(jobs_routes_mod, "_cas_state", completion_lands_first)
    r = client.post(f"/jobs/{job_id}/preempt")

    # It used to answer 200 for a preempt that was never recorded.
    assert r.status_code == 409, r.text
    assert client.get(f"/jobs/{job_id}").json()["state"] == "completed"
    assert client.get(f"/jobs/{job_id}/signal").json() == {"signal": None}


def test_preempt_refusals_name_the_reason(client):
    assert client.post("/jobs/999999/preempt").status_code == 404
    not_preemptible = _running_preemptible(client)
    _db_update(client, not_preemptible, preemptible=False)
    queued = _submit(client)
    r = client.post(f"/jobs/{queued}/preempt")
    assert r.status_code == 409 and "running/assigned" in r.json()["detail"]
    r = client.post(f"/jobs/{not_preemptible}/preempt")
    assert r.status_code == 409 and "not preemptible" in r.json()["detail"]


# ---------------------------------------------------------------------------
# /jobs/{id}/preempt-blockers
# ---------------------------------------------------------------------------


def test_preempt_blockers_skips_a_host_the_job_is_excluded_from(client):
    """The queued job refused w1 for a missing cwd, so /next-job will never
    hand it to w1. Preempting w1's job frees a slot it cannot take."""
    on_w1 = _running_preemptible(client, host="w1")
    queued = _submit(client)
    _db_update(client, queued, excluded_workers_json='["w1"]', priority=90)

    r = client.post(f"/jobs/{queued}/preempt-blockers", params={"force": True})

    assert r.status_code == 200, r.text
    assert r.json()["signaled"] is None
    assert client.get(f"/jobs/{on_w1}/signal").json() == {"signal": None}

    # Positive control: the same job, excluded from some OTHER host, does
    # preempt w1's blocker.
    _db_update(client, queued, excluded_workers_json='["w9"]')
    r = client.post(f"/jobs/{queued}/preempt-blockers", params={"force": True})
    assert r.json()["signaled"] == on_w1, r.text
    assert client.get(f"/jobs/{on_w1}/signal").json() == {"signal": "preempt"}


def test_preempt_blockers_skips_a_host_whose_mount_roots_miss_the_cwd(client):
    """w1 advertises only /home; the queued job's cwd is under /data, which only
    w2 advertises. /next-job filters w1 out for that job; so must this."""
    _hb(client, "w1", ["/home"])
    on_w1 = _submit(client, cwd="/home/u/run")
    assert _claim(client, "w1", ["/home"])["id"] == on_w1
    _db_update(client, on_w1, preemptible=True, priority=10)
    _hb(client, "w2", ["/data"])
    on_w2 = _submit(client, cwd="/data/busy")
    assert _claim(client, "w2", ["/data"])["id"] == on_w2  # not preemptible
    queued = _submit(client, cwd="/data/x")
    _db_update(client, queued, priority=90)

    r = client.post(f"/jobs/{queued}/preempt-blockers", params={"force": True})

    assert r.status_code == 200, r.text
    assert r.json()["signaled"] is None
    assert client.get(f"/jobs/{on_w1}/signal").json() == {"signal": None}

    # Positive control: a queued job whose cwd w1 does cover preempts it.
    covered = _submit(client, cwd="/home/u/other")
    _db_update(client, covered, priority=90)
    r = client.post(f"/jobs/{covered}/preempt-blockers", params={"force": True})
    assert r.json()["signaled"] == on_w1, r.text


def test_preempt_blockers_reads_mount_roots_as_paths_not_text(client):
    """w1 advertises /data; the queued job's cwd /data2/x shares only text with
    it. /next-job never offers w1 that job, so preempting on w1 frees nothing."""
    _hb(client, "w1", ["/data"])
    on_w1 = _submit(client, cwd="/data/run")
    assert _claim(client, "w1", ["/data"])["id"] == on_w1
    _db_update(client, on_w1, preemptible=True, priority=10)
    _hb(client, "w2", ["/data2"])
    on_w2 = _submit(client, cwd="/data2/busy")
    assert _claim(client, "w2", ["/data2"])["id"] == on_w2  # not preemptible
    queued = _submit(client, cwd="/data2/x")
    _db_update(client, queued, priority=90)

    r = client.post(f"/jobs/{queued}/preempt-blockers", params={"force": True})

    assert r.status_code == 200, r.text
    assert r.json()["signaled"] is None
    assert client.get(f"/jobs/{on_w1}/signal").json() == {"signal": None}

    # Positive control: a queued job whose cwd is under /data preempts on w1.
    covered = _submit(client, cwd="/data/other")
    _db_update(client, covered, priority=90)
    r = client.post(f"/jobs/{covered}/preempt-blockers", params={"force": True})
    assert r.json()["signaled"] == on_w1, r.text


def test_preempt_blockers_with_every_host_filtered_reports_no_eligible_worker(client):
    _running_preemptible(client, host="w1")
    queued = _submit(client)
    _db_update(client, queued, excluded_workers_json='["w1"]', priority=90)
    r = client.post(f"/jobs/{queued}/preempt-blockers", params={"force": True})
    assert r.json() == {"signaled": None, "reason": "no eligible workers online"}


def test_preempt_blockers_does_not_overwrite_a_cancel_landing_after_its_select(client, monkeypatch):
    """The candidate was selected with no signal; a user cancel arms between
    that SELECT and the preempt write. The write must lose, not replace it."""
    on_w1 = _running_preemptible(client, host="w1")
    queued = _submit(client)
    _db_update(client, queued, priority=90)
    real_cas = jobs_routes_mod._cas_state

    def cancel_lands_first(session, jid, expected, **values):
        if values.get("signal") == "preempt":
            monkeypatch.setattr(jobs_routes_mod, "_cas_state", real_cas)  # once
            session.execute(update(Job).where(Job.id == jid).values(signal="cancel"))
        return real_cas(session, jid, expected, **values)

    monkeypatch.setattr(jobs_routes_mod, "_cas_state", cancel_lands_first)
    r = client.post(f"/jobs/{queued}/preempt-blockers", params={"force": True})

    assert r.status_code == 200, r.text
    assert r.json()["signaled"] is None
    assert client.get(f"/jobs/{on_w1}/signal").json() == {"signal": "cancel"}
    assert client.get("/events", params={"event": "auto_preempt"}).json() == []


def test_preempt_blockers_respects_priority_unless_forced(client):
    on_w1 = _running_preemptible(client, host="w1")
    queued = _submit(client)
    _db_update(client, queued, priority=10)  # equal to the blocker's
    r = client.post(f"/jobs/{queued}/preempt-blockers")
    assert r.json()["signaled"] is None
    assert "force=true" in r.json()["reason"]
    r = client.post(f"/jobs/{queued}/preempt-blockers", params={"force": True})
    assert r.json() == {"signaled": on_w1, "worker": "w1"}


def test_preempt_blockers_refusals(client):
    assert client.post("/jobs/999999/preempt-blockers").status_code == 404
    running = _running_preemptible(client)
    r = client.post(f"/jobs/{running}/preempt-blockers")
    assert r.status_code == 409 and "queued" in r.json()["detail"]
    queued = _submit(client)
    with client.app.state.engine.begin() as conn:
        conn.execute(update(jobs_routes_mod.Worker).values(state="offline"))
    r = client.post(f"/jobs/{queued}/preempt-blockers", params={"force": True})
    assert r.json() == {"signaled": None, "reason": "no eligible workers online"}


# ---------------------------------------------------------------------------
# /jobs/{id}/log is async: its blocking I/O must not run on the event loop
# ---------------------------------------------------------------------------


def _on_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def test_on_event_loop_detector_sees_a_running_loop():
    # Positive control for the detector the next test relies on.
    assert _on_event_loop() is False

    async def probe() -> bool:
        return _on_event_loop()

    assert asyncio.run(probe()) is True


def test_log_append_does_its_db_read_and_file_write_off_the_event_loop(client_logs, monkeypatch):
    """Every log chunk from every worker hits this async route. A synchronous
    SQLAlchemy read or file append inside it stalls every request the process
    is serving for as long as the pool checkout, the SQLite lock or the disk
    takes (the CHANGELOG said /wait's read was the last one; this was not)."""
    client, logs_dir = client_logs
    job_id = _submit(client)
    engine = client.app.state.engine
    sql_on_loop: list[str] = []

    def record(conn, cursor, statement, params, context, executemany):
        if _on_event_loop():
            sql_on_loop.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    writes_on_loop: list[str] = []
    real_path = jobs_routes_mod.job_log_path

    class RecordingPath(type(Path())):  # type: ignore[misc]
        def open(self, *a, **kw):  # type: ignore[override]
            if _on_event_loop():
                writes_on_loop.append(str(self))
            return super().open(*a, **kw)

    monkeypatch.setattr(
        jobs_routes_mod, "job_log_path", lambda d, i: RecordingPath(real_path(d, i))
    )
    try:
        r = client.post(f"/jobs/{job_id}/log", content=b"chunk\n")
        # Positive control: the append itself still lands.
        assert r.status_code == 200 and r.json() == {"bytes": 6}, r.text
        assert (logs_dir / f"{job_id}.log").read_bytes() == b"chunk\n"
        # And the detector does see this route's SQL: on a sync route it runs
        # in the threadpool, so nothing is recorded there either.
        assert client.get(f"/jobs/{job_id}").status_code == 200
    finally:
        event.remove(engine, "before_cursor_execute", record)

    assert sql_on_loop == [], sql_on_loop
    assert writes_on_loop == [], writes_on_loop


def test_log_append_refusals(client_logs):
    client, logs_dir = client_logs
    assert client.post("/jobs/999999/log", content=b"x").status_code == 404
    _hb(client, "w1")
    job_id = _submit(client)
    assert _claim(client, "w1")["id"] == job_id
    r = client.post(f"/jobs/{job_id}/log", content=b"x", headers={"X-Jobd-Worker": "w2"})
    assert r.status_code == 409 and "w2" in r.json()["detail"]
    r = client.post(
        f"/jobs/{job_id}/log",
        content=b"x",
        headers={"X-Jobd-Worker": "w1", "X-Jobd-Dispatch": "7"},
    )
    assert r.status_code == 409 and "dispatch" in r.json()["detail"]
    assert not (logs_dir / f"{job_id}.log").exists()
    # Positive control: the owning claim's chunk is appended.
    r = client.post(
        f"/jobs/{job_id}/log",
        content=b"ok",
        headers={"X-Jobd-Worker": "w1", "X-Jobd-Dispatch": "1"},
    )
    assert r.json() == {"bytes": 2}
    assert (logs_dir / f"{job_id}.log").read_bytes() == b"ok"


def test_log_chunk_whose_claim_is_reclaimed_after_its_check_is_not_appended(
    client_logs, monkeypatch
):
    """Review of #301: w1's ownership check passes; then, before its append, the
    job is reclaimed and re-dispatched to w2 and w2's first chunk lands. w1's
    chunk must not be written after it: the write itself has to be decided on
    the claim as it is when the bytes go to disk, not as it was before the body
    was read."""
    client, logs_dir = client_logs
    _hb(client, "w1")
    job_id = _submit(client)
    assert _claim(client, "w1")["id"] == job_id
    log_file = logs_dir / f"{job_id}.log"
    real = jobs_routes_mod._reject_stale_worker
    calls: list[str | None] = []

    def reclaimed_after_the_check(job_worker, reporting, *a, **kw):
        real(job_worker, reporting, *a, **kw)  # w1 is the owner: passes
        calls.append(reporting)
        if len(calls) == 1:
            _db_update(client, job_id, worker="w2", dispatch_seq=2)
            logs_dir.mkdir(parents=True, exist_ok=True)
            with log_file.open("ab") as f:
                f.write(b"w2-run\n")

    monkeypatch.setattr(jobs_routes_mod, "_reject_stale_worker", reclaimed_after_the_check)
    r = client.post(
        f"/jobs/{job_id}/log",
        content=b"w1-stale\n",
        headers={"X-Jobd-Worker": "w1", "X-Jobd-Dispatch": "1"},
    )

    assert r.status_code == 409, r.text
    assert "w2" in r.json()["detail"]
    assert log_file.read_bytes() == b"w2-run\n"

    # Positive control: with no reclaim in between, the new owner's chunk lands
    # after its own earlier bytes.
    monkeypatch.setattr(jobs_routes_mod, "_reject_stale_worker", real)
    r = client.post(
        f"/jobs/{job_id}/log",
        content=b"w2-more\n",
        headers={"X-Jobd-Worker": "w2", "X-Jobd-Dispatch": "2"},
    )
    assert r.json() == {"bytes": 8}, r.text
    assert log_file.read_bytes() == b"w2-run\nw2-more\n"


# ---------------------------------------------------------------------------
# /output and /wait against the log-retention prune
# ---------------------------------------------------------------------------


class _PrunedOnFirstTouch(type(Path())):  # type: ignore[misc]
    """The job log, unlinked by a concurrent retention prune the moment the
    route first touches it (whatever it touches first)."""

    def _prune(self) -> None:
        if os.path.exists(self):
            os.unlink(self)

    def exists(self, *a, **kw):  # type: ignore[override]
        self._prune()
        return True  # the answer the route got, just before the unlink

    def stat(self, *a, **kw):  # type: ignore[override]
        self._prune()
        return super().stat(*a, **kw)

    def open(self, *a, **kw):  # type: ignore[override]
        self._prune()
        return super().open(*a, **kw)


def _terminal_job_with_log(client_logs, content: bytes) -> tuple[int, Path]:
    client, logs_dir = client_logs
    job_id = _submit(client)
    logs_dir.mkdir(parents=True, exist_ok=True)
    path = logs_dir / f"{job_id}.log"
    path.write_bytes(content)
    _db_update(client, job_id, state=JobState.COMPLETED.value, exit_code=0)
    return job_id, path


def test_output_of_a_log_pruned_mid_request_is_empty_not_500(client_logs, monkeypatch):
    client, _ = client_logs
    job_id, path = _terminal_job_with_log(client_logs, b"hello\n")
    # Positive control: unpruned, the log is served.
    assert client.get(f"/jobs/{job_id}/output").json()["tail"] == "hello\n"

    monkeypatch.setattr(jobs_routes_mod, "job_log_path", lambda d, i: _PrunedOnFirstTouch(path))
    r = client.get(f"/jobs/{job_id}/output")

    assert r.status_code == 200, r.text
    assert r.json()["tail"] == ""
    assert r.json()["size_bytes"] == 0


def test_wait_on_a_log_pruned_mid_stream_still_ends_with_its_terminal_event(
    client_logs, monkeypatch
):
    client, _ = client_logs
    job_id, path = _terminal_job_with_log(client_logs, b"hello\n")
    # Positive control: unpruned, the log then the verdict.
    body = client.get(f"/wait/{job_id}").text
    assert "data: hello" in body and "event: terminal" in body

    monkeypatch.setattr(jobs_routes_mod, "job_log_path", lambda d, i: _PrunedOnFirstTouch(path))
    body = client.get(f"/wait/{job_id}").text

    assert "event: terminal" in body, body
    assert '"state": "completed"' in body


# ---------------------------------------------------------------------------
# /output tail bounds and UTF-8
# ---------------------------------------------------------------------------


def test_output_tail_cut_inside_a_utf8_character_drops_the_partial_bytes(client_logs):
    client, _ = client_logs
    # b"caf\xc3\xa9\n": "é" is 2 bytes, so a 2-byte tail starts on its second.
    job_id, _ = _terminal_job_with_log(client_logs, "café\n".encode())
    out = client.get(f"/jobs/{job_id}/output", params={"tail": 2}).json()

    assert out["tail"] == "\n", out
    assert out["returned_bytes"] == 1
    assert out["truncated"] is True
    # Positive control: a tail that starts on a character boundary keeps it.
    out = client.get(f"/jobs/{job_id}/output", params={"tail": 3}).json()
    assert out["tail"] == "é\n"
    assert out["returned_bytes"] == 3
    # A 4-byte emoji cut after its lead byte loses all three continuations.
    emoji_id, _ = _terminal_job_with_log(client_logs, "x\U0001f600".encode())
    out = client.get(f"/jobs/{emoji_id}/output", params={"tail": 3}).json()
    assert out["tail"] == "" and out["returned_bytes"] == 0 and out["truncated"] is True


@pytest.mark.parametrize(
    ("tail", "expected"),
    [(-5, b""), (0, b""), (3, b"789"), (10, b"0123456789"), (2**40, b"0123456789")],
)
def test_output_tail_is_clamped(client_logs, tail, expected):
    client, _ = client_logs
    job_id, _ = _terminal_job_with_log(client_logs, b"0123456789")
    out = client.get(f"/jobs/{job_id}/output", params={"tail": tail}).json()
    assert out["tail"].encode() == expected
    assert out["returned_bytes"] == len(expected)
    assert out["size_bytes"] == 10
    assert out["truncated"] is (len(expected) < 10)


# ---------------------------------------------------------------------------
# Branch coverage: each route's refusals beside its working path
# ---------------------------------------------------------------------------


def _events_of(client: TestClient, name: str) -> list[dict]:
    r = client.get("/events", params={"event": name})
    assert r.status_code == 200, r.text
    return [{**e.get("payload", {}), "job_id": e["job_id"]} for e in r.json()]


def test_get_job_and_signal_and_checkpoint_on_a_missing_job_are_404(client):
    for method, path in [
        ("get", "/jobs/999999"),
        ("get", "/jobs/999999/signal"),
        ("post", "/jobs/999999/started"),
        ("post", "/jobs/999999/checkpoint-complete"),
        ("post", "/jobs/999999/cancel"),
        ("get", "/jobs/999999/output"),
    ]:
        r = getattr(client, method)(path)
        assert r.status_code == 404, (path, r.text)
    # Positive control: the same routes answer for a job that exists.
    job_id = _submit(client)
    assert client.get(f"/jobs/{job_id}").json()["id"] == job_id
    assert client.get(f"/jobs/{job_id}/signal").json() == {"signal": None}
    assert client.post(f"/jobs/{job_id}/checkpoint-complete").json() == {"ok": True}
    assert [e["job_id"] for e in _events_of(client, "checkpoint_complete")] == [job_id]


def test_list_filters_by_state_warning_and_array(client):
    plain = _submit(client)
    warned = _submit(client)
    _db_update(client, warned, warning="queue-blocked: something", state="failed")
    arr = client.post(
        "/submit",
        json={"cmd": ["echo", "{i}"], "cwd": "/tmp", "project": "project-a", "count": 3},
    )
    assert arr.status_code == 200, arr.text
    array_id = arr.json()["array_id"]

    by_state = client.get("/jobs", params={"state_filter": "failed"}).json()
    assert [j["id"] for j in by_state] == [warned]
    r = client.get("/jobs", params={"array_id": array_id})
    assert [j["array_index"] for j in r.json()] == [0, 1, 2]
    assert r.headers["X-Total-Count"] == "3"
    assert client.get("/jobs", params={"state_filter": "nonsense"}).status_code == 422
    all_ids = {j["id"] for j in client.get("/jobs").json()}
    assert {plain, warned} <= all_ids
    warned_only = {j["id"] for j in client.get("/jobs", params={"warnings_only": True}).json()}
    assert plain not in warned_only


def test_log_append_size_limits(client_logs, monkeypatch):
    client, logs_dir = client_logs
    job_id = _submit(client)
    monkeypatch.setattr(jobs_routes_mod, "MAX_LOG_CHUNK_BYTES", 4)
    r = client.post(f"/jobs/{job_id}/log", content=b"12345")
    assert r.status_code == 413, r.text  # declared Content-Length over the cap

    def chunked():
        yield b"123"
        yield b"45"

    r = client.post(f"/jobs/{job_id}/log", content=chunked())
    assert r.status_code == 413, r.text  # no Content-Length: the streamed cap
    assert not (logs_dir / f"{job_id}.log").exists()
    # Positive control: at the cap is accepted, declared or streamed.
    assert client.post(f"/jobs/{job_id}/log", content=b"1234").json() == {"bytes": 4}
    assert client.post(f"/jobs/{job_id}/log", content=iter([b"ab"])).json() == {"bytes": 2}
    assert (logs_dir / f"{job_id}.log").read_bytes() == b"1234ab"


def test_log_append_that_cannot_write_reports_the_drop(client_logs):
    client, logs_dir = client_logs
    job_id = _submit(client)
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / f"{job_id}.log").mkdir()  # open("ab") raises IsADirectoryError
    r = client.post(f"/jobs/{job_id}/log", content=b"lost")
    assert r.status_code == 200, r.text
    assert r.json() == {"bytes": 0, "dropped": 4, "reason": "IsADirectoryError"}


def _running(client: TestClient, host: str = "w1", **submit) -> int:
    _hb(client, host)
    job_id = _submit(client, **submit)
    assert _claim(client, host)["id"] == job_id
    assert client.post(f"/jobs/{job_id}/started").json()["state"] == "running"
    return job_id


def test_started_is_idempotent_and_refuses_a_stale_worker(client):
    job_id = _running(client)
    r = client.post(f"/jobs/{job_id}/started", headers={"X-Jobd-Worker": "w9"})
    assert r.status_code == 409, r.text
    again = client.post(f"/jobs/{job_id}/started", headers={"X-Jobd-Worker": "w1"})
    assert again.status_code == 200 and again.json()["state"] == "running"
    assert len(_events_of(client, "job_started")) == 1


def test_complete_refuses_an_unknown_or_non_terminal_final_state(client):
    job_id = _running(client)
    r = client.post(f"/jobs/{job_id}/complete", json={"final_state": "banana"})
    assert r.status_code == 400 and "invalid final_state" in r.json()["detail"]
    r = client.post(f"/jobs/{job_id}/complete", json={"final_state": "queued"})
    assert r.status_code == 400 and "not a terminal state" in r.json()["detail"]
    assert client.get(f"/jobs/{job_id}").json()["state"] == "running"
    # Positive control: a terminal state lands, with its reason and wall time.
    r = client.post(
        f"/jobs/{job_id}/complete",
        json={"exit_code": 137, "final_state": "failed", "termination_reason": "wall_timeout"},
    )
    assert r.status_code == 200, r.text
    assert (r.json()["state"], r.json()["termination_reason"]) == ("failed", "wall_timeout")
    (ev,) = _events_of(client, "job_completed")
    assert ev["termination_reason"] == "wall_timeout" and ev["wall_s"] is not None


def test_complete_with_retries_left_requeues_then_fails_on_the_last_attempt(client):
    job_id = _running(client, max_retries=1)
    r = client.post(f"/jobs/{job_id}/complete", json={"exit_code": 3})
    assert r.status_code == 200, r.text
    assert (r.json()["state"], r.json()["attempt"], r.json()["worker"]) == ("queued", 1, None)
    (ev,) = _events_of(client, "job_retry_scheduled")
    assert (ev["attempt"], ev["exit_code"], ev["worker"]) == (1, 3, "w1")
    # The retry runs and fails too: no attempts left, so it is terminal.
    assert _claim(client, "w1")["id"] == job_id
    r = client.post(f"/jobs/{job_id}/complete", json={"exit_code": 3})
    assert r.json()["state"] == "failed"


def test_complete_retry_honours_a_cancel_that_lands_before_the_requeue(client, monkeypatch):
    job_id = _running(client, max_retries=2)
    real = jobs_routes_mod._requeue_or_honor_cancel

    def cancel_first(session, jid, expected, **kw):
        session.execute(update(Job).where(Job.id == jid).values(signal="cancel"))
        return real(session, jid, expected, **kw)

    monkeypatch.setattr(jobs_routes_mod, "_requeue_or_honor_cancel", cancel_first)
    r = client.post(f"/jobs/{job_id}/complete", json={"exit_code": 1})

    assert r.status_code == 200, r.text
    assert r.json()["state"] == "cancelled"
    (ev,) = _events_of(client, "job_cancelled")
    assert (ev["via"], ev["prior_state"]) == ("retry", "running")
    assert _events_of(client, "job_retry_scheduled") == []


def test_complete_retry_that_loses_the_row_falls_through_to_a_no_op(client, monkeypatch):
    job_id = _running(client, max_retries=2)
    real = jobs_routes_mod._requeue_or_honor_cancel

    def completed_first(session, jid, expected, **kw):
        session.execute(
            update(Job).where(Job.id == jid).values(state=JobState.COMPLETED.value, exit_code=0)
        )
        return real(session, jid, expected, **kw)

    monkeypatch.setattr(jobs_routes_mod, "_requeue_or_honor_cancel", completed_first)
    r = client.post(f"/jobs/{job_id}/complete", json={"exit_code": 1})

    assert r.status_code == 200, r.text
    assert (r.json()["state"], r.json()["exit_code"]) == ("completed", 0)
    assert _events_of(client, "job_completed") == []


def test_owning_workers_late_complete_lands_on_a_worker_gone_orphan(client):
    job_id = _running(client)
    _db_update(client, job_id, state="orphaned", termination_reason="worker_died")
    owner = {"X-Jobd-Worker": "w1", "X-Jobd-Dispatch": "1"}
    # Without the dispatch header it is not proved to be the owning run.
    r = client.post(
        f"/jobs/{job_id}/complete", json={"exit_code": 0}, headers={"X-Jobd-Worker": "w1"}
    )
    assert r.json()["state"] == "orphaned"
    r = client.post(f"/jobs/{job_id}/complete", json={"exit_code": 0}, headers=owner)
    assert r.status_code == 200, r.text
    assert (r.json()["state"], r.json()["termination_reason"]) == ("completed", None)
    assert len(_events_of(client, "job_completed")) == 1


def test_cancel_of_a_queued_job_records_the_reason(client):
    job_id = _submit(client)
    r = client.post(f"/jobs/{job_id}/cancel", json={"reason": "wrong data"})
    assert r.json()["state"] == "cancelled"
    (ev,) = _events_of(client, "job_cancelled")
    assert (ev["by"], ev["reason"], ev["prior_state"]) == ("user", "wrong data", "queued")
    # A cancel of a job already terminal is a no-op that emits nothing.
    assert client.post(f"/jobs/{job_id}/cancel").json()["state"] == "cancelled"
    assert len(_events_of(client, "job_cancelled")) == 1


def test_cancel_that_loses_a_queued_job_to_a_claim_signals_the_worker(client, monkeypatch):
    _hb(client, "w1")
    job_id = _submit(client)
    real = jobs_routes_mod._cas_state

    def claim_first(session, jid, expected, **values):
        if values.get("state") == JobState.CANCELLED:
            monkeypatch.setattr(jobs_routes_mod, "_cas_state", real)  # once
            session.execute(
                update(Job)
                .where(Job.id == jid)
                .values(state=JobState.ASSIGNED.value, worker="w1", dispatch_seq=1)
            )
        return real(session, jid, expected, **values)

    monkeypatch.setattr(jobs_routes_mod, "_cas_state", claim_first)
    r = client.post(f"/jobs/{job_id}/cancel")

    assert r.status_code == 200, r.text
    assert (r.json()["state"], r.json()["signal"]) == ("assigned", "cancel")
    (ev,) = _events_of(client, "job_cancelled")
    assert (ev["by"], ev["prior_state"]) == ("user_signal_pending", "assigned")


def test_preempt_blockers_reads_the_queued_jobs_requirements(client):
    """A GPU-requiring job's eligible set is the GPU hosts: a CPU host's
    preemptible job is not its blocker."""
    on_cpu = _running_preemptible(client, host="cpu1")
    gpu_job = _submit(client, requires={"gpu": True})
    _db_update(client, gpu_job, priority=90)
    r = client.post(f"/jobs/{gpu_job}/preempt-blockers", params={"force": True})
    assert r.json() == {"signaled": None, "reason": "no eligible workers online"}
    # Positive control: a job with no requirements does find it.
    plain = _submit(client)
    _db_update(client, plain, priority=90)
    r = client.post(f"/jobs/{plain}/preempt-blockers", params={"force": True})
    assert r.json()["signaled"] == on_cpu


def test_refuse_admission_adapter_reaches_the_service(client):
    r = client.post("/jobs/999999/refuse-admission", json={"reason": "cwd_unreachable"})
    assert r.status_code == 404, r.text


def test_output_of_a_pruned_log_says_so(client_logs):
    client, _ = client_logs
    job_id = _submit(client)
    out = client.get(f"/jobs/{job_id}/output").json()
    assert (out["pruned"], out["pruned_at"]) == (False, None)  # never written
    _db_update(client, job_id, log_pruned_at=datetime(2026, 1, 2, 3, 4, 5))
    out = client.get(f"/jobs/{job_id}/output").json()
    assert out["pruned"] is True and out["pruned_at"].startswith("2026-01-02T03:04:05")
    assert out["tail"] == "" and out["size_bytes"] == 0


def test_wait_on_a_job_deleted_mid_wait_ends_with_an_error_event(client_logs, monkeypatch):
    client, _ = client_logs
    job_id = _submit(client)
    with client.app.state.engine.begin() as conn:
        conn.execute(delete(Job).where(Job.id == job_id))
    body = client.get(f"/wait/{job_id}").text
    assert "event: error" in body and "no such job" in body


def test_wait_polls_a_live_job_then_drains_what_it_wrote_before_finishing(client_logs, monkeypatch):
    client, logs_dir = client_logs
    job_id = _running(client)
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_file = logs_dir / f"{job_id}.log"
    log_file.write_bytes(b"first\n")
    real_sleep = asyncio.sleep
    ticks: list[int] = []

    async def finish_during_the_tick(delay, *a, **kw):
        if delay == 0.5:  # the wait loop's poll interval
            ticks.append(1)
            # The worker's last bytes, ending inside a character, then the exit.
            with log_file.open("ab") as f:
                f.write("last é".encode()[:-1])
            _db_update(client, job_id, state=JobState.COMPLETED.value, exit_code=0)
            return await real_sleep(0)
        return await real_sleep(delay, *a, **kw)

    monkeypatch.setattr(jobs_routes_mod.asyncio, "sleep", finish_during_the_tick)
    body = client.get(f"/wait/{job_id}").text

    assert ticks == [1]
    assert "data: first" in body and "data: last " in body
    assert "�" in body  # the dangling lead byte, flushed at the end
    assert body.rstrip().endswith('data: {"state": "completed", "exit_code": 0}')
