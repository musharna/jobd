"""Concurrency audit: shared files and shared registries that the per-row CAS
work in test_broker_concurrency.py does not reach.

That suite fences every DATABASE write a worker report makes. Three writers
here are not database writes, so the fence never covered them:

- `POST /jobs/{id}/log` appends to a file. Its stale-claim check runs BEFORE
  the body is read, and reading the body is an `await`: a reclaim can commit
  between the check and the append.
- events.jsonl is append-only and serialized by a lock, and `read_events`
  stops its backward scan at the first row older than the `since` cutoff, on
  the stated belief that file order is ts order. Each row's `ts` was stamped
  BEFORE that lock was taken (fixed in #331: stamp and append share a lock).
- The worker's in-flight registries (`_in_flight`, `_drain_hooks`,
  `_in_flight_pids`) are keyed by job id alone, but the broker can hand the
  same job id to the same host again while its first run is still alive.

Every interleaving is forced, never hoped for: a test parks one writer at the
exact point a race needs and lets the other writer finish in the gap. Nothing
starts a real worker process, systemd scope, or GPU process. The broker is the
real app on a real SQLite file, driven over ASGI.

Tests marked xfail(strict=True) reproduce a bug in the shipped code; they pass
(and so turn the suite red) once the bug is fixed, which is the cue to drop the
marker.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

import jobd.events as jobd_events
import jobd.worker.job_worker as jw
from jobd.broker import sweeper
from jobd.broker.constants import (
    DEAD_WORKER_SECONDS,
    RECONCILE_MIN_AGE_SECONDS,
    RECONCILE_MISS_THRESHOLD,
)
from jobd.broker.events import _emit_event
from jobd.broker.joblog import job_log_path
from jobd.db import Job, Worker

HB = {"free_vram_gb": 0, "unregistered_vram_gb": 0, "free_ram_gb": 8, "idle_cpus": 4}


def _hb(host: str, *, in_flight: list[int] | None = None) -> dict:
    body: dict = {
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
    return body


def _submit(client: TestClient, **extra) -> int:
    r = client.post(
        "/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a", **extra}
    )
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _claim(client: TestClient, host: str) -> dict | None:
    r = client.post("/next-job", json={"host": host, **HB})
    assert r.status_code == 200, r.text
    return r.json()


def _report_headers(host: str, seq: int) -> dict[str, str]:
    """What a current worker sends on /log, /started and /complete."""
    return {"X-Jobd-Worker": host, "X-Jobd-Dispatch": str(seq)}


def _row(app, job_id: int) -> Job:
    """The committed row, read on a fresh session (never the ORM's cached copy)."""
    with app.state.SessionLocal() as s:
        job = s.get(Job, job_id)
        assert job is not None
        return job


def _sweeper_sees_dead(app, host: str) -> None:
    """Put `host` past every reclaim window and let the sweeper act on it."""
    with app.state.SessionLocal() as s:
        s.execute(
            Worker.__table__.update()
            .where(Worker.host == host)
            .values(last_heartbeat=datetime.now(UTC) - timedelta(seconds=DEAD_WORKER_SECONDS * 2))
        )
        s.commit()
    sweeper.reset_observation_state()
    sweeper._process_start_monotonic = time.monotonic() - DEAD_WORKER_SECONDS * 10


@pytest.fixture(autouse=True)
def _fresh_sweeper_clock():
    sweeper.reset_observation_state()
    yield
    sweeper.reset_observation_state()


@pytest.fixture(autouse=True)
def _clean_worker_registries():
    """The worker's registries are module state: never leak them across tests."""

    def clear() -> None:
        with jw._in_flight_lock:
            jw._in_flight.clear()
        with jw._drain_hooks_lock:
            jw._drain_hooks.clear()
        with jw._in_flight_pids_lock:
            jw._in_flight_pids.clear()

    clear()
    yield
    clear()


# --------------------------------------------------------------------------
# /log: the stale-claim check and the append are split by an await.
# --------------------------------------------------------------------------


def _post_log_streamed(
    app, job_id: int, headers: dict[str, str], body: bytes, before_body: Callable[[], None]
) -> httpx.Response:
    """POST a /log chunk whose body is delivered only after `before_body` ran.

    This is what a slow or briefly frozen worker looks like to the broker: the
    request line and headers arrive, the body is still in flight. httpx's
    ASGITransport pulls the body from this generator only when the app awaits
    `receive()`, so `before_body` runs exactly inside the route's body read,
    after everything the route did before it."""

    async def content():
        await asyncio.to_thread(before_body)
        yield body

    async def go() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://broker") as ac:
            return await ac.post(
                f"/jobs/{job_id}/log",
                content=content(),
                headers={**headers, "Content-Type": "application/octet-stream"},
            )

    return asyncio.run(go())


def test_log_chunk_from_a_claim_reclaimed_while_its_body_streamed_is_refused(app, tmp_path):
    """A worker freezes mid-POST of a /log chunk (the WSL-freeze case that
    motivated the resurrect path). The sweeper reclaims its idempotent job, w2
    claims it and starts writing its own log. Then w1 thaws and the rest of its
    body arrives. The chunk must be refused like any other report from a
    reclaimed claim (M2), not appended to w2's log."""
    client = TestClient(app)
    client.post("/heartbeat", json=_hb("w1"))
    jid = _submit(client, requires={"idempotent": True})
    log_file = job_log_path(tmp_path / "logs", jid)
    job = _claim(client, "w1")
    assert job is not None and (job["id"], job["dispatch_seq"]) == (jid, 1)

    def reclaim_and_claim_elsewhere() -> None:
        _sweeper_sees_dead(app, "w1")
        app.state.sweep_once()
        assert _row(app, jid).state == "queued"
        client.post("/heartbeat", json=_hb("w2"))
        again = _claim(client, "w2")
        assert again is not None and (again["id"], again["dispatch_seq"]) == (jid, 2)
        # Positive control: the live claim's own output is accepted.
        r = client.post(
            f"/jobs/{jid}/log", content=b"w2 output\n", headers=_report_headers("w2", 2)
        )
        assert (r.status_code, r.json()) == (200, {"bytes": 10})

    stale = _post_log_streamed(
        app, jid, _report_headers("w1", 1), b"w1 stale output\n", reclaim_and_claim_elsewhere
    )

    # Positive control: the same stale chunk, sent once the reclaim is visible,
    # is refused. The check exists; only its placement is wrong.
    late = client.post(f"/jobs/{jid}/log", content=b"w1 later\n", headers=_report_headers("w1", 1))
    assert late.status_code == 409, late.text

    row = _row(app, jid)
    assert (row.state, row.worker, row.dispatch_seq) == ("assigned", "w2", 2)
    assert (stale.status_code, log_file.read_bytes()) == (409, b"w2 output\n")


# --------------------------------------------------------------------------
# events.jsonl: ts must be stamped under the lock that orders the file.
# --------------------------------------------------------------------------


class _ParkOneWriter:
    """Stands in for `jobd.events._write_lock`. The thread named `parked` stops
    just before it takes the real lock, i.e. after `_emit_event` stamped its
    row's ts; every other thread goes straight through. That is the window two
    threadpool requests (or a request and the sweeper thread) already have."""

    def __init__(self, real: threading.Lock, parked: str) -> None:
        self.real = real
        self.parked = parked
        self.reached = threading.Event()
        self.reached_at: datetime | None = None
        self.go = threading.Event()

    def __enter__(self):
        if threading.current_thread().name == self.parked:
            self.reached_at = datetime.now(UTC)
            self.reached.set()
            assert self.go.wait(30), "parked writer was never released"
        return self.real.__enter__()

    def __exit__(self, *exc):
        return self.real.__exit__(*exc)


def test_since_filter_finds_an_event_emitted_while_an_older_stamp_is_unwritten(
    app, tmp_path, monkeypatch
):
    """Job 101 is stamped and parked before the write lock; job 202 is emitted
    meanwhile. With the stamp outside the lock (before #331), 202 stamps later
    and lands first, and a since= scan stops at 101 without returning 202.
    With the stamp under the lock, 202 waits for 101's row: the late writer's
    join below ends at its timeout (only then, so a slow host can never fail
    this on fixed code) and the file is in ts order."""
    client = TestClient(app)
    logs = tmp_path / "logs"
    park = _ParkOneWriter(jobd_events._write_lock, parked="early-writer")
    monkeypatch.setattr(jobd_events, "_write_lock", park)

    early = threading.Thread(
        target=lambda: _emit_event(logs, "job_submitted", source="broker", job_id=101),
        name="early-writer",
    )
    early.start()
    assert park.reached.wait(30)
    assert park.reached_at is not None
    # Job 101's ts is now fixed and <= reached_at. Take a cutoff strictly after it.
    cutoff = datetime.now(UTC)
    while cutoff <= park.reached_at:
        cutoff = datetime.now(UTC)
    late = threading.Thread(
        target=lambda: _emit_event(logs, "job_submitted", source="broker", job_id=202),
        name="late-writer",
    )
    late.start()
    late.join(1.0)  # finishes here only if it could overtake the parked row
    park.go.set()
    early.join(30)
    late.join(30)
    assert not early.is_alive() and not late.is_alive()

    lines = [json.loads(x) for x in (logs / "events.jsonl").read_text().splitlines()]
    stamps = [datetime.fromisoformat(r["ts"]) for r in lines]
    assert stamps == sorted(stamps), [r["job_id"] for r in lines]
    stamped = {r["job_id"]: datetime.fromisoformat(r["ts"]) for r in lines}
    assert stamped[101] < cutoff <= stamped[202]

    # Positive control: with no cutoff, both events come back.
    r = client.get("/events", params={"event": "job_submitted"})
    assert r.status_code == 200, r.text
    assert sorted(e["job_id"] for e in r.json()) == [101, 202]

    # Job 202's event is at/after the cutoff and must be returned.
    r = client.get("/events", params={"event": "job_submitted", "since": cutoff.isoformat()})
    assert r.status_code == 200, r.text
    assert [e["job_id"] for e in r.json()] == [202]


def test_concurrent_appends_across_a_rotation_keep_every_line_whole(tmp_path, monkeypatch):
    """The write lock must make check-size + rotate + append one step. Sized so
    that exactly ONE rotation is due: every line ever written is then still in
    the live file or the single backup, so a lost or torn line is a defect, not
    retention. Without the lock two writers can both see the file oversized and
    the second `os.replace` moves the fresh live file over the backup."""
    threads_n, per_thread = 8, 200

    def row(t: int, i: int) -> dict:
        return {"t": t, "i": i, "pad": "x" * 64}

    total = sum(
        len(json.dumps(row(t, i)) + "\n") for t in range(threads_n) for i in range(per_thread)
    )
    # Rotation fires once the live file reaches 60% of everything written; the
    # remaining 40% cannot reach the threshold again.
    monkeypatch.setenv("JOBD_EVENTS_MAX_BYTES", str(total * 3 // 5))
    barrier = threading.Barrier(threads_n)

    def writer(t: int) -> None:
        barrier.wait()
        for i in range(per_thread):
            jobd_events.append_event(tmp_path, row(t, i))

    ths = [threading.Thread(target=writer, args=(t,)) for t in range(threads_n)]
    for th in ths:
        th.start()
    for th in ths:
        th.join(60)
        assert not th.is_alive()

    live = (tmp_path / jobd_events.EVENTS_FILENAME).read_text().splitlines()
    backup = (tmp_path / jobd_events.ROTATED_FILENAME).read_text().splitlines()
    assert backup, "the sizing above must force one rotation"
    seen = [(r["t"], r["i"]) for r in map(json.loads, backup + live)]
    assert sorted(seen) == [(t, i) for t in range(threads_n) for i in range(per_thread)]
    # Each writer's own rows stay in its own order across the rotation boundary.
    for t in range(threads_n):
        assert [i for tt, i in seen if tt == t] == list(range(per_thread))


# --------------------------------------------------------------------------
# Worker registries keyed by job id: the same job twice on one host.
# --------------------------------------------------------------------------


def test_the_mirrored_dispatch_teardown_matches_the_real_worker():
    """The next test mirrors `main()`'s `_dispatch_in_thread` teardown rather
    than running `main()` (which starts a heartbeat thread, installs signal
    handlers and sweeps systemd scopes). Pin the real teardown so the mirror
    cannot drift from it."""
    src = inspect.getsource(jw.main)
    body = src[src.index("def _dispatch_in_thread") : src.index("job_threads: list")]
    finally_block = body[body.index("finally:") :]
    assert [ln.strip() for ln in finally_block.splitlines()[1:] if ln.strip()] == [
        '_unregister_drain_hook(int(job["id"]))',
        '_unregister_in_flight_pid(int(job["id"]))',
        '_unregister_in_flight(int(job["id"]))',
    ]
    # And the reservation is still taken by _reserve_and_dispatch, keyed by id.
    assert "_register_in_flight(job)" in inspect.getsource(jw._reserve_and_dispatch)
    assert '_in_flight[int(job["id"])]' in inspect.getsource(jw._register_in_flight)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "worker in-flight registries are keyed by job id: when a requeued job is "
        "re-claimed by the same host, the first run's teardown erases the live "
        "run, whose heartbeat then omits it and the broker requeues it again"
    ),
)
def test_a_reclaim_by_the_same_host_survives_the_first_runs_teardown(app):
    client = TestClient(app)

    # --- broker: the same host is handed the same job while still running it.
    client.post("/heartbeat", json=_hb("w1"))
    jid = _submit(client, requires={"idempotent": True})
    first = _claim(client, "w1")
    assert first is not None and (first["id"], first["dispatch_seq"]) == (jid, 1)
    r = client.post(f"/jobs/{jid}/started", headers=_report_headers("w1", 1))
    assert r.status_code == 200 and r.json()["state"] == "running"
    _sweeper_sees_dead(app, "w1")  # w1 froze past IDEMPOTENT_RECLAIM_SECONDS
    app.state.sweep_once()
    assert _row(app, jid).state == "queued"
    # w1 thaws (max_concurrent >= 2, so its poll loop keeps claiming) and
    # reports run 1 as still in flight; the broker hands it the job again.
    r = client.post("/heartbeat", json=_hb("w1", in_flight=[jid]))
    assert r.status_code == 200, r.text
    second = _claim(client, "w1")
    assert second is not None and (second["id"], second["dispatch_seq"]) == (jid, 2)
    r = client.post(f"/jobs/{jid}/started", headers=_report_headers("w1", 2))
    assert r.status_code == 200 and r.json()["state"] == "running"

    # --- worker: both claims run on real threads through _reserve_and_dispatch,
    # registering what run_job registers and tearing down as _dispatch_in_thread
    # does (pinned by the test above).
    finish = {1: threading.Event(), 2: threading.Event()}
    started = {1: threading.Event(), 2: threading.Event()}
    threads: list[threading.Thread] = []

    def run_in_thread(job: dict) -> None:
        seq = job["dispatch_seq"]
        try:
            jw._register_in_flight_pid(job["id"], 40000 + seq)
            jw._register_drain_hook(job["id"], lambda reason, grace, seq=seq: None)
            started[seq].set()
            assert finish[seq].wait(30)
        finally:
            jw._unregister_drain_hook(int(job["id"]))
            jw._unregister_in_flight_pid(int(job["id"]))
            jw._unregister_in_flight(int(job["id"]))

    for claim in (first, second):
        jw._reserve_and_dispatch(claim, job_threads=threads, run_in_thread=run_in_thread)
        assert started[claim["dispatch_seq"]].wait(30)

    def age_the_claim() -> None:
        with app.state.SessionLocal() as s:
            s.execute(
                Job.__table__.update()
                .where(Job.id == jid)
                .values(
                    started_at=datetime.now(UTC).replace(tzinfo=None)
                    - timedelta(seconds=RECONCILE_MIN_AGE_SECONDS * 2)
                )
            )
            s.commit()

    def heartbeats_as_the_worker_reports() -> list[int]:
        report = jw._in_flight_ids()
        for _ in range(RECONCILE_MISS_THRESHOLD):
            r = client.post("/heartbeat", json=_hb("w1", in_flight=report))
            assert r.status_code == 200, r.text
        return report

    try:
        age_the_claim()
        # Positive control: while both runs are alive the worker reports the job
        # and the broker keeps run 2's claim.
        assert heartbeats_as_the_worker_reports() == [jid]
        row = _row(app, jid)
        assert (row.state, row.worker, row.dispatch_seq) == ("running", "w1", 2)

        # Run 1 (the reclaimed one) ends; run 2 is still running.
        finish[1].set()
        threads[0].join(30)
        assert not threads[0].is_alive() and threads[1].is_alive()

        registries = (
            jw._in_flight_ids(),
            sorted(jw._drain_hooks),
            jw._in_flight_pid_map(),
        )
        report = heartbeats_as_the_worker_reports()
        row = _row(app, jid)
        assert (report, registries, row.state, row.worker, row.dispatch_seq) == (
            [jid],
            ([jid], [jid], {str(jid): [40002]}),
            "running",
            "w1",
            2,
        )
    finally:
        finish[1].set()
        finish[2].set()
        for th in threads:
            th.join(30)
