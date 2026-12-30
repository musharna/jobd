"""Concurrent writers against the broker's shared state, on a real SQLite file.

Every test here drives the real endpoints (through the real app, its real
engine, WAL and busy_timeout) from several threads at once, or from several
processes on one database file. Nothing is mocked: the race is the boundary,
and a fixture standing in for the database would encode the belief under test.

Two kinds of test:

- Interleaving tests pin one request at a chosen SQL statement (a
  `before_cursor_execute` hook on the app's own engine), let a second writer
  commit in the gap, then release the first. They reproduce a race on every
  run, so each one fails on the code it guards against, every time.
- Stress tests run free, many rounds, and assert invariants that must hold
  under ANY interleaving: no job claimed twice, no lost update, no state
  transition outside the state machine (recorded by a SQLite trigger, so every
  write is seen, not only the ones a test thought to look at), and no error,
  'database is locked' included, reaching a caller.

Iteration counts are fixed, never wall-clock budgets.
"""

from __future__ import annotations

import json
import multiprocessing
import random
import threading
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, select, text

from jobd.broker import sweeper
from jobd.broker.constants import (
    _PARENT_FAILED_WARNING_PREFIX,
    _UNMATCHEABLE_WARNING_PREFIX,
    DEAD_WORKER_SECONDS,
)
from jobd.db import Job, Worker
from jobd.procident import ADOPT_WORKER_TAG
from tests.process_state import running_a_mutant

HB = {"free_vram_gb": 0, "unregistered_vram_gb": 0, "free_ram_gb": 8, "idle_cpus": 4}


def _hb(host: str, tags: tuple[str, ...] = ()) -> dict:
    return {
        "host": host,
        **HB,
        "arch": "x86_64",
        "os": "linux",
        "gpu": False,
        "tags": list(tags),
        "host_aliases": [],
    }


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
    """What a current worker sends on /log, /started, /complete, /refuse-admission."""
    return {"X-Jobd-Worker": host, "X-Jobd-Dispatch": str(seq)}


def _row(app, job_id: int) -> Job:
    """The committed row, read on a fresh session (never the ORM's cached copy)."""
    with app.state.SessionLocal() as s:
        job = s.get(Job, job_id)
        assert job is not None
        return job


def _events(app_logs: Path, kind: str) -> list[dict]:
    path = app_logs / "events.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    return [r for r in rows if r.get("event") == kind]


def _in_threads(fns: list[Callable[[], object]]) -> list[object]:
    """Run every fn at once (a barrier releases them together). Returns each
    result, or the exception it raised, in order."""
    barrier = threading.Barrier(len(fns))
    out: list[object] = [None] * len(fns)

    def run(i: int, fn: Callable[[], object]) -> None:
        barrier.wait()
        try:
            out[i] = fn()
        except BaseException as e:  # noqa: BLE001 - returned to the test, never swallowed
            out[i] = e

    threads = [threading.Thread(target=run, args=(i, fn)) for i, fn in enumerate(fns)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
        assert not t.is_alive(), "a concurrent request never returned"
    return out


class PauseAtStatement:
    """Hold the first SQL statement matching `match`, on whichever connection
    issues it, until `release()`.

    Fires once. A paused statement has not run yet, and pysqlite opens its
    transaction inside cursor.execute, so the paused request holds no lock:
    another writer can commit in the gap, which is exactly the window a race
    needs."""

    def __init__(self, engine, match: Callable[[str], bool]) -> None:
        self.engine = engine
        self.match = match
        self.reached = threading.Event()
        self._go = threading.Event()
        self._lock = threading.Lock()
        self._fired = False
        event.listen(engine, "before_cursor_execute", self._hook)

    def _hook(self, conn, cursor, statement, parameters, context, executemany):
        with self._lock:
            if self._fired or not self.match(statement):
                return
            self._fired = True
        self.reached.set()
        assert self._go.wait(30), "paused statement was never released"

    def release(self) -> None:
        self._go.set()

    def close(self) -> None:
        event.remove(self.engine, "before_cursor_execute", self._hook)


def _run_paused(
    app, match: Callable[[str], bool], request: Callable[[], object], gap: Callable[[], None]
):
    """Start `request`, hold it at its first statement matching `match`, run
    `gap` (another writer, committing) while it waits, then let it finish.
    Returns what `request` returned, or raises what it raised."""
    pause = PauseAtStatement(app.state.engine, match)
    result: list[object] = []

    def run() -> None:
        try:
            result.append(request())
        except BaseException as e:  # noqa: BLE001 - re-raised below
            result.append(e)

    t = threading.Thread(target=run)
    try:
        t.start()
        assert pause.reached.wait(30), "the request never reached the statement to pause at"
        gap()
    finally:
        # Release, and let the paused thread leave the hook, BEFORE removing
        # the listener: SQLAlchemy iterates its listener deque while the hook
        # runs, and removing from it underneath that iteration raises.
        pause.release()
        t.join(30)
        pause.close()
    assert not t.is_alive()
    if isinstance(result[0], BaseException):
        raise result[0]
    return result[0]


def _starts(prefix: str) -> Callable[[str], bool]:
    return lambda sql: sql.lstrip().upper().startswith(prefix)


def _sweeper_sees_dead(app, host: str) -> None:
    """Put `host` past every reclaim window and let the sweeper act on it: an
    old heartbeat, and a broker that has been up (and watching) long enough."""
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


# --------------------------------------------------------------------------
# Worker reports are fenced to the claim they were validated against.
# --------------------------------------------------------------------------


def test_duplicate_complete_cannot_turn_a_scheduled_retry_into_a_failure(app):
    """A worker that re-sends /complete (a timeout on the first POST) must not
    undo the retry the first one scheduled.

    Both reports read the job RUNNING and pass the stale-worker check. The
    first requeues it for its retry; the second's retry CAS then loses, and it
    fell through to the terminal CAS, which accepted any non-terminal state,
    QUEUED included: the job went QUEUED -> FAILED with a job_retry_scheduled
    event on record and no retry ever run."""
    client = TestClient(app)
    client.post("/heartbeat", json=_hb("w1"))
    jid = _submit(client, max_retries=1)
    job = _claim(client, "w1")
    assert job["id"] == jid
    headers = _report_headers("w1", job["dispatch_seq"])

    def first_report() -> None:
        r = client.post(f"/jobs/{jid}/complete", json={"exit_code": 3}, headers=headers)
        assert r.status_code == 200, r.text
        assert r.json()["state"] == "queued"  # the retry was scheduled

    second = _run_paused(
        app,
        _starts("UPDATE JOBS"),
        lambda: client.post(f"/jobs/{jid}/complete", json={"exit_code": 3}, headers=headers),
        first_report,
    )
    assert second.status_code == 200, second.text
    row = _row(app, jid)
    assert (row.state, row.attempt, row.exit_code) == ("queued", 1, None)
    assert second.json()["state"] == "queued"

    # Positive control: the retried attempt runs and its own report lands.
    again = _claim(client, "w1")
    assert again["id"] == jid and again["attempt"] == 1
    r = client.post(
        f"/jobs/{jid}/complete",
        json={"exit_code": 0},
        headers=_report_headers("w1", again["dispatch_seq"]),
    )
    assert r.status_code == 200 and r.json()["state"] == "completed"


@pytest.mark.parametrize(
    ("path", "body", "must_not_be"),
    [
        ("complete", {"exit_code": 0}, "completed"),
        ("started", None, "running"),
        ("refuse-admission", {"required_gb": 8, "free_gb": 1}, "queued"),
    ],
)
def test_stale_report_cannot_land_on_the_next_claim(app, path, body, must_not_be):
    """A report from w1's claim, validated while w1 still owned the job, must
    not be applied after the sweeper reclaimed it and w2 claimed it.

    `_reject_stale_worker` checks the owner and dispatch_seq on a READ; the
    write was a CAS on state alone. So w1's late /complete terminalized w2's
    run, its /started marked w2's claim launched, and its refusal requeued the
    job under w2, which would run it beside a third claimant."""
    client = TestClient(app)
    client.post("/heartbeat", json=_hb("w1"))
    jid = _submit(client, requires={"idempotent": True})
    job = _claim(client, "w1")
    assert job["id"] == jid and job["dispatch_seq"] == 1

    def reclaim_and_reclaim_elsewhere() -> None:
        _sweeper_sees_dead(app, "w1")
        app.state.sweep_once()
        assert _row(app, jid).state == "queued"  # the sweeper requeued it
        client.post("/heartbeat", json=_hb("w2"))
        again = _claim(client, "w2")
        assert again is not None and again["id"] == jid and again["dispatch_seq"] == 2

    kwargs = {"json": body} if body is not None else {}
    stale = _run_paused(
        app,
        _starts("UPDATE JOBS"),
        lambda: client.post(f"/jobs/{jid}/{path}", headers=_report_headers("w1", 1), **kwargs),
        reclaim_and_reclaim_elsewhere,
    )
    assert stale.status_code in (200, 409), stale.text
    row = _row(app, jid)
    assert row.state != must_not_be
    assert (row.state, row.worker, row.dispatch_seq) == ("assigned", "w2", 2)

    # Positive control: the same report from the live claim is applied.
    r = client.post(f"/jobs/{jid}/{path}", headers=_report_headers("w2", 2), **kwargs)
    assert r.status_code == 200, r.text
    assert _row(app, jid).state == must_not_be


def test_concurrent_duplicate_completes_never_reverse_a_retry(app):
    """Free-running: each round, two identical failed /complete reports race.
    Whatever the interleaving, exactly the retry is recorded."""
    client = TestClient(app)
    client.post("/heartbeat", json=_hb("w1"))
    outcomes: Counter[tuple] = Counter()
    for _ in range(25):
        jid = _submit(client, max_retries=1)
        job = _claim(client, "w1")
        assert job["id"] == jid
        headers = _report_headers("w1", job["dispatch_seq"])
        results = _in_threads(
            [
                lambda j=jid, h=headers: client.post(
                    f"/jobs/{j}/complete", json={"exit_code": 3}, headers=h
                )
            ]
            * 2
        )
        for r in results:
            assert not isinstance(r, BaseException), r
            assert r.status_code in (200, 409), r.text
        row = _row(app, jid)
        outcomes[(row.state, row.attempt, row.exit_code)] += 1
        # Clear the requeued job so the next round claims the next submit.
        assert client.post(f"/jobs/{jid}/cancel").json()["state"] == "cancelled"
    assert outcomes == Counter({("queued", 1, None): 25})


# --------------------------------------------------------------------------
# Adoption: one process, one job.
# --------------------------------------------------------------------------


def _adopt_body(pid: int, ticks: int) -> dict:
    return {
        "host": "w1",
        "pid": pid,
        "start_ticks": ticks,
        "cmd": ["sleep", "30"],
        "cwd": "/tmp",
        "project": "project-a",
    }


def _running_adoptions(app, pid: int) -> list[int]:
    with app.state.SessionLocal() as s:
        return list(
            s.execute(select(Job.id).where(Job.adopt_pid == pid, Job.state == "running")).scalars()
        )


def test_adopt_checks_for_a_duplicate_after_taking_the_write_lock(app):
    """Two /adopt calls for one process: the second to commit must see the first.

    The duplicate check was a SELECT ahead of the INSERT, outside any write
    transaction, so a second adopt that read before the first committed passed
    it too: two RUNNING jobs watching one pid, each reported and each
    counted against the host's slots."""
    client = TestClient(app)
    client.post("/heartbeat", json=_hb("w1", (ADOPT_WORKER_TAG,)))
    body = _adopt_body(4242, 777)

    def other_adopt_commits() -> None:
        r = client.post("/adopt", json=body)
        assert r.status_code == 200, r.text

    late = _run_paused(
        app,
        _starts("INSERT INTO JOBS"),
        lambda: client.post("/adopt", json=body),
        other_adopt_commits,
    )
    assert late.status_code == 409, late.text
    assert "already adopted" in late.json()["detail"]
    assert len(_running_adoptions(app, 4242)) == 1

    # Positive control: a different process on the same host adopts fine.
    r = client.post("/adopt", json=_adopt_body(4243, 778))
    assert r.status_code == 200, r.text
    assert len(_running_adoptions(app, 4243)) == 1


def test_concurrent_adopts_of_one_process_create_exactly_one_job(app):
    client = TestClient(app)
    client.post("/heartbeat", json=_hb("w1", (ADOPT_WORKER_TAG,)))
    for i in range(15):
        pid = 20_000 + i
        body = _adopt_body(pid, 900 + i)
        results = _in_threads([lambda b=body: client.post("/adopt", json=b)] * 6)
        codes = sorted(r.status_code for r in results if not isinstance(r, BaseException))
        assert len(codes) == 6, results
        assert codes == [200] + [409] * 5, codes
        assert len(_running_adoptions(app, pid)) == 1


# --------------------------------------------------------------------------
# Worker registration: a host is inserted once, whoever gets there first.
# --------------------------------------------------------------------------


def _workers_named(app, host: str) -> int:
    with app.state.SessionLocal() as s:
        return len(list(s.execute(select(Worker.id).where(Worker.host == host)).scalars()))


def test_first_heartbeats_racing_to_register_a_host_both_succeed(app, tmp_path):
    """Two first heartbeats for one host: both saw no row and both INSERTed, so
    the loser's commit raised IntegrityError (UNIQUE workers.host) out of the
    endpoint as a 500. A worker whose first POST timed out client-side and was
    re-sent, or a broker restart under a fleet, is enough to get there."""
    client = TestClient(app)

    def other_heartbeat_commits() -> None:
        r = client.post("/heartbeat", json=_hb("racer"))
        assert r.status_code == 200, r.text

    late = _run_paused(
        app,
        lambda sql: "INTO WORKERS" in sql.upper() and sql.lstrip().upper().startswith("INSERT"),
        lambda: client.post("/heartbeat", json=_hb("racer")),
        other_heartbeat_commits,
    )
    assert late.status_code == 200, late.text
    assert _workers_named(app, "racer") == 1
    assert len(_events(tmp_path / "logs", "worker_registered")) == 1
    # Positive control: the loser's report was still applied to the one row.
    with app.state.SessionLocal() as s:
        w = s.execute(select(Worker).where(Worker.host == "racer")).scalar_one()
        assert w.state == "online" and w.idle_cpus == HB["idle_cpus"]


def test_concurrent_first_heartbeats_register_each_host_once(app, tmp_path):
    client = TestClient(app)
    hosts = [f"h{i}" for i in range(15)]
    for host in hosts:
        results = _in_threads([lambda h=host: client.post("/heartbeat", json=_hb(h))] * 5)
        for r in results:
            assert not isinstance(r, BaseException), r
            assert r.status_code == 200, r.text
        assert _workers_named(app, host) == 1
    registered = Counter(
        e["payload"]["host"] for e in _events(tmp_path / "logs", "worker_registered")
    )
    assert registered == Counter({h: 1 for h in hosts})


# --------------------------------------------------------------------------
# The sweeper's queue warnings must not overwrite a cascade's warning.
# --------------------------------------------------------------------------


def test_sweeper_warning_does_not_overwrite_a_cascade_cancel(app):
    """The sweeper reads stale QUEUED jobs, decides a warning for each, and
    wrote it with a plain ORM attribute set flushed at commit: UPDATE ...
    WHERE id=? and nothing else. A cascade-cancel committing in between (the
    child's parent failed) stamped `parent_failed: <pid> -> failed`, and the
    sweeper's flush then replaced it with its own 'no matching worker'. That
    stamp is the only key the un-cascade (`_uncascade_on_parent_resurrect`) and
    the env scrub's exclusion match on, so the child stayed cancelled when its
    parent came back."""
    client = TestClient(app)
    client.post("/heartbeat", json=_hb("w1"))
    parent = _submit(client)
    p = _claim(client, "w1")
    assert p["id"] == parent
    # A child nobody online can run, queued long enough to be warned about.
    child = _submit(client, depends_on=[parent], requires={"needs": ["nowhere"]})
    with app.state.SessionLocal() as s:
        s.execute(
            Job.__table__.update()
            .where(Job.id == child)
            .values(submitted_at=datetime.now(UTC) - timedelta(seconds=3600))
        )
        s.commit()

    def parent_fails() -> None:
        r = client.post(
            f"/jobs/{parent}/complete",
            json={"exit_code": 1},
            headers=_report_headers("w1", p["dispatch_seq"]),
        )
        assert r.status_code == 200 and r.json()["state"] == "failed", r.text
        assert _row(app, child).state == "cancelled"  # cascaded

    _run_paused(
        app,
        _starts("UPDATE JOBS SET WARNING"),
        app.state.sweep_once,
        parent_fails,
    )
    row = _row(app, child)
    assert row.state == "cancelled"
    assert row.warning == f"{_PARENT_FAILED_WARNING_PREFIX}{parent} → failed"

    # Positive control: the same sweep, with no cascade in its way, warns.
    other = _submit(client, requires={"needs": ["nowhere"]})
    with app.state.SessionLocal() as s:
        s.execute(
            Job.__table__.update()
            .where(Job.id == other)
            .values(submitted_at=datetime.now(UTC) - timedelta(seconds=3600))
        )
        s.commit()
    app.state.sweep_once()
    assert (_row(app, other).warning or "").startswith(_UNMATCHEABLE_WARNING_PREFIX)


# --------------------------------------------------------------------------
# Free-running stress over the whole write surface.
# --------------------------------------------------------------------------

# Every state change the broker may make. Anything else in the audit is a
# skipped or reversed transition.
_ALLOWED = {
    ("queued", "assigned"),
    ("queued", "cancelled"),
    ("queued", "scheduling_timeout"),
    ("assigned", "running"),
    ("assigned", "queued"),  # requeue: reclaim, refusal, retry
    ("running", "queued"),  # retry, idempotent reclaim
    *{
        (s, t)
        for s in ("assigned", "running")
        for t in ("completed", "failed", "cancelled", "preempted", "orphaned")
    },
    ("orphaned", "running"),  # resurrect
    *{
        ("orphaned", t) for t in ("completed", "failed", "cancelled", "preempted")
    },  # late completion
    ("cancelled", "queued"),  # un-cascade
}


def _install_state_audit(engine) -> None:
    """A SQLite trigger records every job state change, from every writer."""
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE state_audit (seq INTEGER PRIMARY KEY AUTOINCREMENT, "
                "job_id INTEGER, old TEXT, new TEXT)"
            )
        )
        conn.execute(
            text(
                "CREATE TRIGGER audit_state AFTER UPDATE OF state ON jobs "
                "WHEN old.state IS NOT new.state BEGIN "
                "INSERT INTO state_audit (job_id, old, new) VALUES (old.id, old.state, new.state); "
                "END"
            )
        )


def _audit(engine) -> list[tuple[int, str, str]]:
    with engine.connect() as conn:
        return [
            tuple(r)
            for r in conn.execute(text("SELECT job_id, old, new FROM state_audit ORDER BY seq"))
        ]


def test_stress_mixed_writers_keep_every_invariant(app):
    """Workers claim, start, complete (sometimes twice), refuse; a user cancels;
    the sweeper sweeps; heartbeats reconcile; new jobs arrive: all at once, on
    one database file. Then: every claim was unique and counted, every state
    change was one the state machine allows, and no request failed."""
    _install_state_audit(app.state.engine)
    client = TestClient(app)
    hosts = ["w1", "w2", "w3"]
    for h in hosts:
        client.post("/heartbeat", json=_hb(h))
    job_ids = [_submit(client, max_retries=random.Random(i).choice([0, 1])) for i in range(30)]

    errors: list[str] = []
    claims: list[tuple[int, int, str]] = []  # (job_id, dispatch_seq, host)
    claims_lock = threading.Lock()

    def check(r) -> None:
        if r.status_code not in (200, 409):
            errors.append(
                f"{r.request.method} {r.request.url.path}: {r.status_code} {r.text[:200]}"
            )

    def worker(host: str, seed: int) -> None:
        rnd = random.Random(seed)
        for _ in range(40):
            r = client.post("/next-job", json={"host": host, **HB})
            check(r)
            job = r.json() if r.status_code == 200 else None
            if job is None:
                check(client.post("/heartbeat", json={**_hb(host), "in_flight_job_ids": []}))
                continue
            with claims_lock:
                claims.append((job["id"], job["dispatch_seq"], host))
            h = _report_headers(host, job["dispatch_seq"])
            jid = job["id"]
            roll = rnd.random()
            if roll < 0.15:
                check(
                    client.post(
                        f"/jobs/{jid}/refuse-admission",
                        json={"required_gb": 4, "free_gb": 1},
                        headers=h,
                    )
                )
                continue
            check(client.post(f"/jobs/{jid}/started", headers=h))
            check(client.post("/heartbeat", json={**_hb(host), "in_flight_job_ids": [jid]}))
            payload = {"exit_code": rnd.choice([0, 0, 3])}
            if roll < 0.5:  # a re-sent /complete racing the first
                for res in _in_threads(
                    [
                        lambda j=jid, p=payload, h=h: client.post(
                            f"/jobs/{j}/complete", json=p, headers=h
                        )
                    ]
                    * 2
                ):
                    if isinstance(res, BaseException):
                        errors.append(repr(res))
                    else:
                        check(res)
            else:
                check(client.post(f"/jobs/{jid}/complete", json=payload, headers=h))

    def canceller() -> None:
        rnd = random.Random(99)
        for _ in range(40):
            check(client.post(f"/jobs/{rnd.choice(job_ids)}/cancel"))

    def submitter() -> None:
        for _ in range(15):
            r = client.post(
                "/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a"}
            )
            check(r)

    def sweeps() -> None:
        for _ in range(15):
            try:
                app.state.sweep_once()
            except Exception as e:  # noqa: BLE001 - recorded and asserted on
                errors.append(f"sweep: {e!r}")

    fns: list[Callable[[], object]] = [lambda h=h, i=i: worker(h, i) for i, h in enumerate(hosts)]
    fns += [canceller, submitter, sweeps]
    for res in _in_threads(fns):
        if isinstance(res, BaseException):
            errors.append(repr(res))

    assert errors == []
    audit = _audit(app.state.engine)
    bad = [t for t in audit if (t[1], t[2]) not in _ALLOWED]
    assert bad == [], f"transitions outside the state machine: {bad}"
    # Positive control: the run exercised the paths it claims to.
    seen = {(o, n) for _, o, n in audit}
    assert {("queued", "assigned"), ("assigned", "running"), ("running", "completed")} <= seen

    # Every claim handed out a distinct (job, dispatch) and was counted on the row.
    assert len(set((j, s) for j, s, _ in claims)) == len(claims)
    per_job = Counter(j for j, _, _ in claims)
    with app.state.SessionLocal() as s:
        seqs = dict(s.execute(select(Job.id, Job.dispatch_seq)).tuples().all())
    for jid, n in per_job.items():
        assert seqs[jid] == n, (jid, seqs[jid], n)
    assert sum(1 for _, o, n in audit if (o, n) == ("queued", "assigned")) == len(claims)


# --------------------------------------------------------------------------
# Claims from separate processes on one database file.
# --------------------------------------------------------------------------


_START: threading.Barrier | None = None


def _init_claimer(barrier) -> None:
    global _START
    _START = barrier


def _claim_from_process(args: tuple[str, str, str, str, str]) -> list[tuple[int, int]]:
    """One broker process: claim until the shared queue is empty.

    A /next-job that loses the claim race returns None without retrying, so
    "nothing for me" is only final once no QUEUED row is left."""
    db_dir, projects, profiles, classifier, host = args
    import os

    os.environ["JOBD_ALLOW_NO_AUTH"] = "1"
    os.environ["JOBD_DISABLE_TAILNET_ACL"] = "1"
    from fastapi.testclient import TestClient as _TC

    from jobd.app import build_app as _build

    app = _build(
        db_url=f"sqlite:///{db_dir}/jobd.db",
        projects_path=projects,
        profiles_path=profiles,
        classifier_path=classifier,
        logs_path=Path(db_dir) / f"logs-{host}",
    )
    client = _TC(app)
    got: list[tuple[int, int]] = []
    assert _START is not None
    _START.wait(60)  # every process built and ready: claim together
    for _ in range(500):
        r = client.post("/next-job", json={"host": host, **HB})
        if r.status_code != 200:
            raise AssertionError(f"{host}: /next-job {r.status_code} {r.text[:200]}")
        job = r.json()
        if job is not None:
            got.append((job["id"], job["dispatch_seq"]))
            continue
        with app.state.SessionLocal() as s:
            if s.execute(select(Job.id).where(Job.state == "queued").limit(1)).first() is None:
                return got
    raise AssertionError(f"{host}: queue never drained")


def test_claims_from_separate_processes_assign_each_job_once(
    app, tmp_path, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
):
    """Four broker processes on one SQLite file (each its own engine and
    connection pool), all claiming from the same queue at once: every job is
    handed to exactly one of them, and no claim fails on a locked database.

    Two when mutmut runs a mutant: each process loads the whole package, which
    takes 650 MB in mutmut's copy (every function once per mutant), and the
    nightly runs four mutants at once."""
    client = TestClient(app)
    hosts = ["p1", "p2"] if running_a_mutant() else ["p1", "p2", "p3", "p4"]
    for h in hosts:
        client.post("/heartbeat", json=_hb(h))
    n_jobs = 60
    job_ids = {_submit(client) for _ in range(n_jobs)}
    args = [
        (
            str(tmp_path),
            str(sample_projects_yaml),
            str(sample_profiles_yaml),
            str(sample_classifier_yaml),
            h,
        )
        for h in hosts
    ]
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(
        len(hosts), initializer=_init_claimer, initargs=(ctx.Barrier(len(hosts)),)
    ) as pool:
        results = pool.map(_claim_from_process, args, chunksize=1)
    claimed = [jid for per_host in results for jid, _ in per_host]
    assert len(claimed) == len(set(claimed)), Counter(claimed).most_common(3)
    assert set(claimed) == job_ids  # positive control: the whole queue was drained
    assert all(seq == 1 for per_host in results for _, seq in per_host)
    with app.state.SessionLocal() as s:
        states = Counter(s.execute(select(Job.state).where(Job.id.in_(job_ids))).scalars())
    assert states == Counter({"assigned": n_jobs})
