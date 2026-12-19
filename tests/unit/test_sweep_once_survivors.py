"""`sweep_once`, driven directly on a frozen clock, with every event read back whole.

The nightly mutation run (issue #189) left 208 mutants of `sweep_once` alive. Most
were event fields no test read back, `<` vs `<=` edges no test could reach with a
moving clock, and `continue` turned into `break` in loops tested with one row.
These tests close those gaps:

- the sweep's clock is frozen at `T` (and ticks one second per later read), so a
  timestamp can sit exactly on a cutoff, and a phase that reads its own clock
  instead of the sweep's `now` is caught;
- each emitted event is compared whole (minus `ts`), not by name;
- each loop gets a second row after the one it skips;
- a "concurrent writer" lands on the sweep's own connection between its SELECT and
  its guarded UPDATE, which is the race every CAS guard here exists for.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import sqlite3
import time
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import event, select

from jobd import __version__ as broker_version
from jobd.broker import scheduling, sweeper
from jobd.broker.constants import (
    _BLOCKED_WARNING_PREFIX,
    _UNMATCHEABLE_WARNING_PREFIX,
    SWEEP_INTERVAL_SECONDS,
)
from jobd.broker.joblog import job_log_path
from jobd.db import Job, Worker
from jobd.events import EVENTS_FILENAME
from jobd.models import JobState

T = datetime(2026, 6, 1, 12, 0, 0)  # the sweep's `now` (naive UTC, as stored)
FMT = "%Y-%m-%d %H:%M:%S.%f"  # SQLAlchemy's SQLite DateTime storage format


def _ago(seconds: float) -> datetime:
    return T - timedelta(seconds=seconds)


def _ago_iso(seconds: float) -> str:
    """`_ago` as an event payload carries it: stored naive UTC, written with its offset."""
    return _ago(seconds).replace(tzinfo=UTC).isoformat()


class _TickingClock(datetime):
    """`datetime.now` for the sweeper module: T on the first read, then one second
    later on every read after it. The sweep reads the clock once and passes that
    `now` to every phase, so only a phase that reads its own clock sees T+1s."""

    reads = 0

    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        value = T + timedelta(seconds=cls.reads)
        cls.reads += 1
        return value.replace(tzinfo=UTC) if tz is not None else value


class Rig:
    def __init__(self, app, logs_dir):
        self.session_local = app.state.SessionLocal
        self.engine = app.state.engine
        self.logs_dir = logs_dir
        self.wakes = 0

    def _wake(self) -> None:
        self.wakes += 1

    def sweep(self) -> None:
        sweeper.sweep_once(self.session_local, self.logs_dir, self._wake)

    def worker(self, host: str, silent_s: float, **kw) -> None:
        with self.session_local() as s:
            s.add(Worker(host=host, last_heartbeat=_ago(silent_s), state="online", **kw))
            s.commit()

    def job(self, **kw) -> int:
        values = dict(
            project="p",
            priority=50,
            cmd_json='["true"]',
            cwd="/tmp",
            state=JobState.QUEUED.value,
            submitted_at=_ago(10),
        )
        values.update(kw)
        with self.session_local() as s:
            row = Job(**values)
            s.add(row)
            s.commit()
            return row.id

    def get_job(self, job_id: int) -> Job:
        with self.session_local() as s:
            return s.execute(select(Job).where(Job.id == job_id)).scalar_one()

    def get_worker(self, host: str) -> Worker:
        with self.session_local() as s:
            return s.execute(select(Worker).where(Worker.host == host)).scalar_one()

    def events(self, *names: str) -> list[dict]:
        path = self.logs_dir / EVENTS_FILENAME
        if not path.exists():
            return []
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        for r in rows:
            r.pop("ts")
        return [r for r in rows if not names or r["event"] in names]

    def race(self, table: str, targets: set, sql: str, *, other_connection: bool = False) -> list:
        """Before the sweep's first UPDATE on `table` that names one of `targets`,
        run `sql` (one `?`, bound to that target) on the sweep's own connection —
        a write that landed between the sweep's SELECT and its guarded UPDATE.
        Returns a list that receives the target it fired for."""
        hit: list = []

        def before(conn, cursor, statement, parameters, context, executemany):
            if hit or not statement.lstrip().upper().startswith(f"UPDATE {table.upper()} "):
                return
            named = [p for p in (parameters or ()) if p in targets]
            if not named:
                return
            hit.append(named[0])
            if other_connection:
                # Another request's own connection and commit: only possible
                # while the sweep holds no write lock, i.e. before its first write.
                # closing(): `with other` only commits or rolls back; the
                # connection must close even when the write raises.
                with contextlib.closing(
                    sqlite3.connect(self.engine.url.database, timeout=0)
                ) as other:
                    with other:
                        other.execute(sql, (named[0],))
            else:
                cursor.connection.execute(sql, (named[0],))

        event.listen(self.engine, "before_cursor_execute", before)
        return hit

    def commit_before_select(self, marker: str, sql: str, params: tuple) -> list:
        """Before the sweep's first SELECT whose text contains `marker`, commit
        `sql` from another connection: a request that landed after the sweep had
        already loaded the row in an earlier phase. Returns a list that receives
        the statement it fired before."""
        hit: list = []

        def before(conn, cursor, statement, parameters, context, executemany):
            if (
                hit
                or not statement.lstrip().upper().startswith("SELECT ")
                or marker not in statement
            ):
                return
            hit.append(statement)
            with contextlib.closing(sqlite3.connect(self.engine.url.database, timeout=0)) as other:
                with other:
                    other.execute(sql, params)

        event.listen(self.engine, "before_cursor_execute", before)
        return hit


def _event(name: str, *, job_id=None, project=None, **payload) -> dict:
    return {
        "source": "broker",
        "event": name,
        "job_id": job_id,
        "project": project,
        "payload": payload,
    }


@pytest.fixture
def rig(app, tmp_path, monkeypatch):
    for var in (
        "JOBD_STALE_WORKER_THRESHOLD_S",
        "JOBD_JOB_RETENTION_DAYS",
        "JOBD_LOG_RETENTION_DAYS",
        "JOBD_ENV_SCRUB_HOURS",
        "JOBD_VERSION_DRIFT_WARN_HOURS",
    ):
        monkeypatch.delenv(var, raising=False)
    _TickingClock.reads = 0
    monkeypatch.setattr(sweeper, "datetime", _TickingClock)
    # Steady state (conftest ages the process): the previous sweep was one
    # interval ago, so nothing is suppressed unless a test says so.
    sweeper._last_sweep_wall = _ago(SWEEP_INTERVAL_SECONDS)
    return Rig(app, tmp_path / "logs")


COMPLETE_JOB = f"UPDATE jobs SET state = '{JobState.COMPLETED.value}' WHERE id = ?"
HEARTBEAT = (
    f"UPDATE workers SET state = 'online', last_heartbeat = '{T.strftime(FMT)}' WHERE host = ?"
)


# --- observation gap ---------------------------------------------------------


def test_a_suppressed_sweep_says_why_and_reclaims_nothing(rig, caplog):
    sweeper._last_sweep_wall = _ago(1000)
    rig.worker("dead", 1000)
    timed_out = rig.job(scheduling_timeout_s=10, submitted_at=_ago(500))
    assigned = rig.job(
        state=JobState.ASSIGNED.value,
        worker="dead",
        requires_json='{"idempotent": true}',
        started_at=_ago(900),
    )

    with caplog.at_level(logging.WARNING, logger="jobd"):
        rig.sweep()

    reason = (
        f"1000s since the previous sweep (expected ~{SWEEP_INTERVAL_SECONDS}s) "
        "— the broker was not observing, so elapsed time proves nothing about workers"
    )
    assert rig.events("reclaim_suppressed") == [_event("reclaim_suppressed", reason=reason)]
    assert f"sweep: reclaim phases suppressed — {reason}" in [
        r.getMessage() for r in caplog.records if r.name == "jobd"
    ]
    assert rig.get_job(timed_out).state == JobState.QUEUED.value
    assert rig.get_job(assigned).state == JobState.ASSIGNED.value
    # Positive control: the phases that end no job still ran.
    assert rig.get_worker("dead").state == "offline"


# --- scheduling timeout -------------------------------------------------------


def test_scheduling_timeout_edge_signal_cascade_and_event(rig):
    on_edge = rig.job(scheduling_timeout_s=60, last_enqueued_at=_ago(60))
    past = rig.job(scheduling_timeout_s=60, last_enqueued_at=_ago(61), signal="preempt")
    child = rig.job(depends_on_json=json.dumps([past]), project="kids")

    rig.sweep()

    assert rig.get_job(on_edge).state == JobState.QUEUED.value
    timed = rig.get_job(past)
    assert (timed.state, timed.finished_at, timed.termination_reason, timed.signal) == (
        JobState.SCHEDULING_TIMEOUT.value,
        T,
        "scheduling_timeout",
        None,
    )
    assert rig.get_job(child).state == JobState.CANCELLED.value
    assert rig.events("scheduling_timeout", "job_cancelled") == [
        _event(
            "job_cancelled",
            job_id=child,
            project="kids",
            prior_state=JobState.QUEUED.value,
            by="cascade",
            parent_job=past,
            parent_state=JobState.SCHEDULING_TIMEOUT.value,
        ),
        _event("scheduling_timeout", job_id=past, project="p", threshold_s=60),
    ]
    # Only the cascade changed queue state; it still wakes the dispatchers.
    assert rig.wakes == 1


def test_scheduling_timeout_skips_a_job_claimed_mid_sweep_and_goes_on(rig):
    rig.worker("live", 1)
    first = rig.job(scheduling_timeout_s=10, last_enqueued_at=_ago(100))
    second = rig.job(scheduling_timeout_s=10, last_enqueued_at=_ago(100))
    claim = f"UPDATE jobs SET state = '{JobState.ASSIGNED.value}', worker = 'live' WHERE id = ?"
    hit = rig.race("jobs", {first, second}, claim, other_connection=True)

    rig.sweep()

    assert hit == [first]
    claimed = rig.get_job(first)
    assert (claimed.state, claimed.worker) == (JobState.ASSIGNED.value, "live")
    assert rig.get_job(second).state == JobState.SCHEDULING_TIMEOUT.value


# --- worker offline / stale ----------------------------------------------------


def test_offline_spares_a_worker_that_heartbeats_mid_sweep(rig):
    rig.worker("w1", 300)
    rig.worker("w2", 200)
    hit = rig.race("workers", {"w1", "w2"}, HEARTBEAT)

    rig.sweep()

    assert len(hit) == 1
    spared, other = hit[0], ({"w1", "w2"} - set(hit)).pop()
    assert rig.get_worker(spared).state == "online"
    assert rig.get_worker(other).state == "offline"
    silent = {"w1": 300, "w2": 200}[other]
    assert rig.events("worker_offline") == [
        _event("worker_offline", host=other, last_heartbeat=_ago_iso(silent))
    ]


def test_stale_spares_a_worker_that_heartbeats_mid_sweep(rig):
    rig.worker("w1", 90)
    rig.worker("w2", 80)
    hit = rig.race("workers", {"w1", "w2"}, HEARTBEAT)

    rig.sweep()

    assert len(hit) == 1
    spared, other = hit[0], ({"w1", "w2"} - set(hit)).pop()
    assert rig.get_worker(spared).state == "online"
    assert rig.get_worker(other).state == "stale"
    silent = {"w1": 90, "w2": 80}[other]
    assert rig.events("worker_stale", "worker_offline") == [
        _event("worker_stale", host=other, last_heartbeat=_ago_iso(silent))
    ]


@pytest.mark.parametrize("held", [JobState.ASSIGNED, JobState.RUNNING])
def test_a_heartbeat_mid_sweep_also_saves_the_workers_jobs(rig, held):
    """The offline phase loads the silent worker; its heartbeat commits before
    the guarded UPDATE, which then (rightly) misses. The reclaim phases later in
    the same sweep must judge the worker on that heartbeat, not on the copy the
    offline phase loaded."""
    rig.worker("w", 400)
    jid = rig.job(state=held.value, worker="w", started_at=_ago(500))
    hit = rig.race("workers", {"w"}, HEARTBEAT, other_connection=True)

    rig.sweep()

    assert hit == ["w"]
    assert rig.get_worker("w").state == "online"
    assert rig.get_job(jid).state == held.value
    assert rig.events("job_orphaned", "worker_offline") == []


def test_stale_threshold_is_read_from_the_environment(rig, monkeypatch):
    monkeypatch.setenv("JOBD_STALE_WORKER_THRESHOLD_S", "30")
    rig.worker("quiet", 45)
    rig.worker("chatty", 20)

    rig.sweep()

    assert rig.get_worker("quiet").state == "stale"
    assert rig.get_worker("chatty").state == "online"


def test_a_bad_stale_threshold_is_refused_and_the_default_applies_when_unset(rig, monkeypatch):
    monkeypatch.setenv("JOBD_STALE_WORKER_THRESHOLD_S", "soon")
    rig.worker("quiet", 90)
    rig.worker("chatty", 45)

    with pytest.raises(ValueError, match="^JOBD_STALE_WORKER_THRESHOLD_S='soon' is not a whole"):
        rig.sweep()
    assert rig.get_worker("quiet").state == "online"  # nothing was marked on a guess

    monkeypatch.delenv("JOBD_STALE_WORKER_THRESHOLD_S")
    rig.sweep()

    assert rig.get_worker("quiet").state == "stale"
    assert rig.get_worker("chatty").state == "online"


# The guarded UPDATEs re-check both halves of their SELECT. A write landing
# between the two that leaves the worker on the wrong side of either half must
# win: the heartbeat moved to exactly the cutoff (`<` is strict), or the row
# already in the state the UPDATE checks against. In each test the other worker
# is the positive control that the same UPDATE goes through.


def _heartbeat_at(when: datetime) -> str:
    return f"UPDATE workers SET last_heartbeat = '{when.strftime(FMT)}' WHERE host = ?"


def _state_to(state: str) -> str:
    return f"UPDATE workers SET state = '{state}' WHERE host = ?"


def test_offline_spares_a_heartbeat_that_lands_exactly_on_the_cutoff(rig):
    rig.worker("w1", 300)
    rig.worker("w2", 200)
    hit = rig.race("workers", {"w1", "w2"}, _heartbeat_at(_ago(120)))

    rig.sweep()

    assert len(hit) == 1
    spared, other = hit[0], ({"w1", "w2"} - set(hit)).pop()
    # Not offline on the edge; 120 s of silence is still past the stale window.
    assert rig.get_worker(spared).state == "stale"
    assert rig.get_worker(spared).last_heartbeat == _ago(120)
    assert rig.get_worker(other).state == "offline"
    silent = {"w1": 300, "w2": 200}[other]
    assert rig.events("worker_offline", "worker_stale") == [
        _event("worker_offline", host=other, last_heartbeat=_ago_iso(silent)),
        _event("worker_stale", host=spared, last_heartbeat=_ago_iso(120)),
    ]


def test_offline_does_not_re_announce_a_worker_already_offline(rig):
    rig.worker("w1", 300)
    rig.worker("w2", 200)
    hit = rig.race("workers", {"w1", "w2"}, _state_to("offline"))

    rig.sweep()

    assert len(hit) == 1
    already, other = hit[0], ({"w1", "w2"} - set(hit)).pop()
    assert rig.get_worker(already).state == "offline"
    assert rig.get_worker(other).state == "offline"
    silent = {"w1": 300, "w2": 200}[other]
    assert rig.events("worker_offline", "worker_stale") == [
        _event("worker_offline", host=other, last_heartbeat=_ago_iso(silent))
    ]


def test_stale_spares_a_heartbeat_that_lands_exactly_on_the_cutoff(rig):
    rig.worker("w1", 90)
    rig.worker("w2", 80)
    hit = rig.race("workers", {"w1", "w2"}, _heartbeat_at(_ago(60)))

    rig.sweep()

    assert len(hit) == 1
    spared, other = hit[0], ({"w1", "w2"} - set(hit)).pop()
    assert rig.get_worker(spared).state == "online"
    assert rig.get_worker(other).state == "stale"
    silent = {"w1": 90, "w2": 80}[other]
    assert rig.events("worker_stale", "worker_offline") == [
        _event("worker_stale", host=other, last_heartbeat=_ago_iso(silent))
    ]


def test_stale_does_not_overwrite_a_worker_that_left_online_mid_sweep(rig):
    rig.worker("w1", 90)
    rig.worker("w2", 80)
    hit = rig.race("workers", {"w1", "w2"}, _state_to("offline"))

    rig.sweep()

    assert len(hit) == 1
    gone, other = hit[0], ({"w1", "w2"} - set(hit)).pop()
    assert rig.get_worker(gone).state == "offline"
    assert rig.get_worker(other).state == "stale"
    silent = {"w1": 90, "w2": 80}[other]
    assert rig.events("worker_stale", "worker_offline") == [
        _event("worker_stale", host=other, last_heartbeat=_ago_iso(silent))
    ]


@pytest.fixture
def local_clock_14h_ahead_of_utc():
    """Move the process's local zone to UTC+14 (POSIX names it Etc/GMT-14), so
    a clock that reads local time is told apart from one that reads UTC. In UTC
    (as in CI) the two are the same clock."""
    saved = os.environ.get("TZ")
    os.environ["TZ"] = "Etc/GMT-14"
    time.tzset()
    try:
        yield
    finally:
        if saved is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = saved
        time.tzset()


def test_the_sweep_reads_the_utc_clock(app, tmp_path, monkeypatch, local_clock_14h_ahead_of_utc):
    """The real clock, not the rig's: the conftest recorded the previous sweep a
    moment ago on the UTC clock, so a sweep on a local clock 14 h ahead would
    also see a 14 h gap and suppress reclaim."""
    monkeypatch.delenv("JOBD_STALE_WORKER_THRESHOLD_S", raising=False)
    utc_now = datetime.now(UTC).replace(tzinfo=None)
    # The setup took: local time really is 14 h ahead of UTC here.
    assert round((datetime.now() - utc_now).total_seconds() / 3600) == 14
    rig = Rig(app, tmp_path / "logs")
    with rig.session_local() as s:
        for host, silent in (("fresh", 5), ("quiet", 90), ("gone", 400)):
            s.add(
                Worker(
                    host=host,
                    last_heartbeat=utc_now - timedelta(seconds=silent),
                    state="online",
                    version=broker_version,
                )
            )
        s.commit()

    rig.sweep()

    assert {h: rig.get_worker(h).state for h in ("fresh", "quiet", "gone")} == {
        "fresh": "online",
        "quiet": "stale",
        "gone": "offline",
    }
    assert [e["event"] for e in rig.events()] == ["worker_offline", "worker_stale"]
    assert rig.wakes == 0


# --- ASSIGNED reclaim ------------------------------------------------------------


IDEMPOTENT = '{"idempotent": true}'


def test_assigned_reclaim_windows_and_orphan_record(rig):
    rig.worker("edge", 300)  # exactly DEAD_WORKER_SECONDS
    rig.worker("between", 100)  # past the idempotent window, not the default one
    rig.worker("dead", 301)
    rig.worker("idem_edge", 90)  # exactly IDEMPOTENT_RECLAIM_SECONDS
    assigned = dict(state=JobState.ASSIGNED.value, started_at=_ago(1000))
    on_edge = rig.job(worker="edge", **assigned)
    between = rig.job(worker="between", **assigned)
    dead = rig.job(worker="dead", **assigned)
    idem_edge = rig.job(worker="idem_edge", requires_json=IDEMPOTENT, **assigned)
    no_row = rig.job(worker="gone", **assigned)

    rig.sweep()

    for jid in (on_edge, between, idem_edge):
        assert rig.get_job(jid).state == JobState.ASSIGNED.value, jid
    for jid in (dead, no_row):
        j = rig.get_job(jid)
        assert (j.state, j.finished_at, j.termination_reason) == (
            JobState.ORPHANED.value,
            T,
            "worker_died",
        )
    assert rig.events("job_orphaned") == [
        _event(
            "job_orphaned",
            job_id=dead,
            project="p",
            worker="dead",
            last_heartbeat=_ago_iso(301),
            termination_reason="worker_died",
        ),
        _event(
            "job_orphaned",
            job_id=no_row,
            project="p",
            worker="gone",
            last_heartbeat=None,
            termination_reason="worker_died",
        ),
    ]


def test_assigned_orphan_skips_a_job_completed_mid_sweep_and_goes_on(rig):
    rig.worker("dead", 400)
    first = rig.job(state=JobState.ASSIGNED.value, worker="dead", started_at=_ago(500))
    second = rig.job(state=JobState.ASSIGNED.value, worker="dead", started_at=_ago(500))
    hit = rig.race("jobs", {first, second}, COMPLETE_JOB)

    rig.sweep()

    assert hit == [first]
    assert rig.get_job(first).state == JobState.COMPLETED.value
    assert rig.get_job(second).state == JobState.ORPHANED.value


def test_assigned_idempotent_requeue_clears_the_claim(rig):
    rig.worker("dead", 100)
    jid = rig.job(
        state=JobState.ASSIGNED.value,
        worker="dead",
        requires_json=IDEMPOTENT,
        started_at=_ago(200),
        last_enqueued_at=_ago(300),
    )

    rig.sweep()

    j = rig.get_job(jid)
    assert (j.state, j.worker, j.started_at, j.last_enqueued_at) == (
        JobState.QUEUED.value,
        None,
        None,
        T,
    )
    assert rig.wakes == 1


@pytest.mark.parametrize("prior", [JobState.ASSIGNED, JobState.RUNNING])
def test_reclaim_honors_a_pending_cancel_with_cascade_and_events(rig, prior):
    rig.worker("dead", 400)
    parent = rig.job(
        state=prior.value,
        worker="dead",
        requires_json=IDEMPOTENT,
        started_at=_ago(500),
        signal="cancel",
    )
    child = rig.job(depends_on_json=json.dumps([parent]), project="kids")

    rig.sweep()

    assert rig.get_job(parent).state == JobState.CANCELLED.value
    assert rig.get_job(child).state == JobState.CANCELLED.value
    assert rig.events("job_cancelled") == [
        _event(
            "job_cancelled",
            job_id=child,
            project="kids",
            prior_state=JobState.QUEUED.value,
            by="cascade",
            parent_job=parent,
            parent_state=JobState.CANCELLED.value,
        ),
        _event(
            "job_cancelled",
            job_id=parent,
            project="p",
            prior_state=prior.value,
            by="user",
            via="sweeper_reclaim",
        ),
    ]


def test_an_honored_cancel_alone_wakes_the_dispatchers(rig):
    rig.worker("dead", 400)
    rig.job(
        state=JobState.ASSIGNED.value,
        worker="dead",
        requires_json=IDEMPOTENT,
        started_at=_ago(500),
        signal="cancel",
    )

    rig.sweep()

    assert rig.wakes == 1


# --- RUNNING: wall-clock backstop ------------------------------------------------


def test_wall_clock_backstop_edges_grace_and_orphan_record(rig):
    rig.worker("wk1", 5)
    rig.worker("wk2", 7)
    running = dict(state=JobState.RUNNING.value, max_wall_s=100)
    on_edge = rig.job(worker="wk1", started_at=_ago(220), **running)  # 100 + 120 grace
    in_grace = rig.job(worker="wk1", started_at=_ago(260), checkpoint_grace_s=50, **running)
    over = rig.job(worker="wk1", started_at=_ago(220.5), signal="preempt", **running)
    no_row = rig.job(worker="gone", started_at=_ago(1000), **running)

    rig.sweep()

    assert rig.get_job(on_edge).state == JobState.RUNNING.value
    assert rig.get_job(in_grace).state == JobState.RUNNING.value
    for jid in (over, no_row):
        j = rig.get_job(jid)
        assert (j.state, j.finished_at, j.termination_reason, j.signal) == (
            JobState.ORPHANED.value,
            T,
            "wall_clock_exceeded",
            None,
        )
    assert rig.events("job_orphaned") == [
        _event(
            "job_orphaned",
            job_id=over,
            project="p",
            worker="wk1",
            last_heartbeat=_ago_iso(5),
            termination_reason="wall_clock_exceeded",
        ),
        _event(
            "job_orphaned",
            job_id=no_row,
            project="p",
            worker="gone",
            last_heartbeat=None,
            termination_reason="wall_clock_exceeded",
        ),
    ]


def test_wall_clock_skips_a_job_completed_mid_sweep_and_goes_on(rig):
    rig.worker("wk", 5)
    running = dict(state=JobState.RUNNING.value, worker="wk", max_wall_s=10)
    first = rig.job(started_at=_ago(1000), **running)
    second = rig.job(started_at=_ago(1000), **running)
    hit = rig.race("jobs", {first, second}, COMPLETE_JOB)

    rig.sweep()

    assert hit == [first]
    assert rig.get_job(first).state == JobState.COMPLETED.value
    assert rig.get_job(second).state == JobState.ORPHANED.value


# --- RUNNING: dead-worker reclaim -------------------------------------------------


def test_running_reclaim_windows_requeue_and_orphan_record(rig):
    rig.worker("edge", 300)  # exactly DEAD_WORKER_SECONDS: still alive
    rig.worker("between", 100)
    rig.worker("dead", 400)
    rig.worker("dead_idem", 100)
    running = dict(state=JobState.RUNNING.value, started_at=_ago(2000))
    on_edge = rig.job(worker="edge", **running)
    between = rig.job(worker="between", **running)
    dead = rig.job(worker="dead", **running)
    idem = rig.job(
        worker="dead_idem", requires_json=IDEMPOTENT, last_enqueued_at=_ago(3000), **running
    )
    no_row = rig.job(worker="gone", **running)

    rig.sweep()

    assert rig.get_job(on_edge).state == JobState.RUNNING.value
    assert rig.get_job(between).state == JobState.RUNNING.value
    requeued = rig.get_job(idem)
    assert (requeued.state, requeued.worker, requeued.started_at, requeued.last_enqueued_at) == (
        JobState.QUEUED.value,
        None,
        None,
        T,
    )
    for jid in (dead, no_row):
        assert rig.get_job(jid).state == JobState.ORPHANED.value
    assert rig.events("job_orphaned") == [
        _event(
            "job_orphaned",
            job_id=dead,
            project="p",
            worker="dead",
            last_heartbeat=_ago_iso(400),
            termination_reason="worker_died",
        ),
        _event(
            "job_orphaned",
            job_id=no_row,
            project="p",
            worker="gone",
            last_heartbeat=None,
            termination_reason="worker_died",
        ),
    ]


def test_a_running_requeue_alone_wakes_the_dispatchers(rig):
    rig.worker("dead", 100)
    jid = rig.job(
        state=JobState.RUNNING.value,
        worker="dead",
        requires_json=IDEMPOTENT,
        started_at=_ago(500),
    )

    rig.sweep()

    assert rig.get_job(jid).state == JobState.QUEUED.value
    assert rig.wakes == 1


def test_running_orphan_skips_a_job_completed_mid_sweep_and_goes_on(rig):
    rig.worker("dead", 400)
    first = rig.job(state=JobState.RUNNING.value, worker="dead", started_at=_ago(500))
    second = rig.job(state=JobState.RUNNING.value, worker="dead", started_at=_ago(500))
    hit = rig.race("jobs", {first, second}, COMPLETE_JOB)

    rig.sweep()

    assert hit == [first]
    assert rig.get_job(first).state == JobState.COMPLETED.value
    assert rig.get_job(second).state == JobState.ORPHANED.value


# --- phase 2: queue warnings and auto-preempt -------------------------------------


def _unmatcheable(*hosts: str) -> str:
    return f"{_UNMATCHEABLE_WARNING_PREFIX} none of {list(hosts)} advertise required capabilities"


NEEDS_NOPE = '{"needs": ["nope"]}'


def test_unmatcheable_warning_window_text_and_stamp(rig):
    rig.worker("w1", 1)
    on_edge = rig.job(requires_json=NEEDS_NOPE, submitted_at=_ago(60))
    fresh = rig.job(requires_json=NEEDS_NOPE, submitted_at=T)
    old = rig.job(requires_json=NEEDS_NOPE, submitted_at=_ago(61))
    running = rig.job(
        state=JobState.RUNNING.value,
        worker="w1",
        requires_json=NEEDS_NOPE,
        submitted_at=_ago(500),
        started_at=_ago(400),
    )

    rig.sweep()

    for jid in (on_edge, fresh, running):
        assert rig.get_job(jid).warning is None, jid
    warned = rig.get_job(old)
    assert (warned.warning, warned.warning_at) == (_unmatcheable("w1"), T)


def test_a_malformed_requires_does_not_end_the_warning_scan(rig):
    rig.worker("w1", 1)
    rig.job(requires_json="not json", submitted_at=_ago(100))
    later = rig.job(requires_json=NEEDS_NOPE, submitted_at=_ago(100))

    rig.sweep()

    assert rig.get_job(later).warning == _unmatcheable("w1")


def test_an_any_gpu_pin_on_a_cpu_only_fleet_is_unmatcheable(rig):
    rig.worker("cpu", 1, tags_json='["python3"]', gpu=False)
    pinned = rig.job(
        requires_json='{"needs": ["python3"]}', host_pin="any-gpu", submitted_at=_ago(100)
    )
    unpinned = rig.job(requires_json='{"needs": ["python3"]}', submitted_at=_ago(100))

    rig.sweep()

    assert rig.get_job(pinned).warning == _unmatcheable("cpu")
    assert rig.get_job(unpinned).warning is None


def test_one_gb_of_vram_on_a_cpu_only_fleet_is_unmatcheable(rig):
    rig.worker("cpu", 1, gpu=False)
    wants_gpu = rig.job(vram_gb=1.0, submitted_at=_ago(100))
    cpu_only = rig.job(vram_gb=0.0, submitted_at=_ago(100))

    rig.sweep()

    assert rig.get_job(wants_gpu).warning == _unmatcheable("cpu")
    assert rig.get_job(cpu_only).warning is None


def test_blocker_warning_uses_the_jobs_requires_and_the_age_edge(rig):
    rig.worker("tagged", 1, tags_json='["x"]')
    rig.worker("plain", 1)
    blocker = rig.job(
        state=JobState.RUNNING.value,
        worker="tagged",
        preemptible=False,
        submitted_at=_ago(2000),
        started_at=_ago(1000),
    )
    on_edge = rig.job(requires_json='{"needs": ["x"]}', submitted_at=_ago(300))
    young = rig.job(requires_json='{"needs": ["x"]}', submitted_at=_ago(299))

    rig.sweep()

    expected = (
        f"{_BLOCKED_WARNING_PREFIX}non-preemptible job {blocker} on tagged is holding "
        f"the only eligible worker; preempt with `job preempt {blocker}`"
    )
    j = rig.get_job(on_edge)
    assert (j.warning, j.warning_at) == (expected, T)
    assert rig.get_job(young).warning is None


def test_the_blocker_warning_names_the_worker_the_blocker_is_on_now(rig):
    """The RUNNING phase loads every running job. If one is requeued and claimed
    by another worker before the blocker probe, the probe's query finds it on the
    new worker, and the warning must say so, not the host the earlier phase read."""
    rig.worker("a", 1)
    rig.worker("b", 1)
    moved = rig.job(
        state=JobState.RUNNING.value,
        worker="a",
        preemptible=False,
        submitted_at=_ago(2000),
        started_at=_ago(1000),
    )
    waiting = rig.job(host_pin="b", submitted_at=_ago(400))
    hit = rig.commit_before_select(
        "jobs.preemptible IS 0",
        "UPDATE jobs SET state = ?, worker = 'b', started_at = ? WHERE id = ?",
        (JobState.ASSIGNED.value, T.strftime(FMT), moved),
    )

    rig.sweep()

    assert len(hit) == 1  # the claim landed before the blocker probe
    expected = (
        f"{_BLOCKED_WARNING_PREFIX}non-preemptible job {moved} on b is holding "
        f"the only eligible worker; preempt with `job preempt {moved}`"
    )
    assert rig.get_job(waiting).warning == expected
    assert rig.events("sweep_warning") == [
        _event("sweep_warning", job_id=waiting, project="p", warning_text=expected)
    ]


def _in_flight(worker: str, priority: int, started_s: float, **kw) -> dict:
    return (
        dict(
            state=JobState.RUNNING.value,
            worker=worker,
            priority=priority,
            preemptible=True,
            submitted_at=_ago(started_s + 10),
            started_at=_ago(started_s),
        )
        | kw
    )


def _signaled(rig, *ids: int) -> list[int]:
    return [i for i in ids if rig.get_job(i).signal == "preempt"]


def test_auto_preempt_takes_the_lowest_priority_then_the_longest_running(rig):
    rig.worker("w1", 1)
    older_but_higher = rig.job(**_in_flight("w1", 20, 1000))
    newer = rig.job(**_in_flight("w1", 10, 400))
    oldest_of_lowest = rig.job(**_in_flight("w1", 10, 500))
    rig.job(priority=90, submitted_at=_ago(400))

    rig.sweep()

    assert _signaled(rig, older_but_higher, newer, oldest_of_lowest) == [oldest_of_lowest]


def test_auto_preempt_skips_every_job_it_must_not_take(rig):
    """Each excluded job ran longer at a lower priority than the one taken, so a
    probe that dropped any one rule would take that job instead."""
    rig.worker("w1", 1)
    rig.worker("w2", 1)
    excluded = [
        rig.job(**_in_flight("w2", 10, 1000)),  # a worker the queued job cannot use
        rig.job(**_in_flight("w1", 10, 1000, state=JobState.COMPLETED.value)),
        rig.job(**_in_flight("w1", 10, 1000, preemptible=False)),
        rig.job(**_in_flight("w1", 10, 1000, signal="preempt")),  # already told to stop
        rig.job(**_in_flight("w1", 10, 299)),  # under the 300 s runtime floor
    ]
    on_the_floor = rig.job(**_in_flight("w1", 10, 300))
    rig.job(priority=50, host_pin="w1", submitted_at=_ago(400))

    rig.sweep()

    assert _signaled(rig, on_the_floor, *excluded) == [on_the_floor, excluded[3]]
    assert rig.get_job(excluded[3]).warning is None  # untouched, not re-signaled


def test_auto_preempt_needs_a_strictly_lower_priority(rig):
    rig.worker("same", 1)
    rig.worker("lower", 1)
    equal = rig.job(**_in_flight("same", 50, 1000))
    lower = rig.job(**_in_flight("lower", 49, 1000))
    rig.job(priority=50, host_pin="same", submitted_at=_ago(400))
    rig.job(priority=50, host_pin="lower", submitted_at=_ago(400))

    rig.sweep()

    assert _signaled(rig, equal, lower) == [lower]


def test_a_blocker_counts_only_on_an_eligible_worker(rig):
    rig.worker("free", 1)
    rig.worker("busy", 1)
    blocker = rig.job(**_in_flight("busy", 50, 1000, preemptible=False))
    on_free = rig.job(host_pin="free", submitted_at=_ago(400))
    on_busy = rig.job(host_pin="busy", submitted_at=_ago(400))

    rig.sweep()

    assert rig.get_job(on_free).warning is None
    assert rig.get_job(on_busy).warning == (
        f"{_BLOCKED_WARNING_PREFIX}non-preemptible job {blocker} on busy is holding "
        f"the only eligible worker; preempt with `job preempt {blocker}`"
    )


def test_a_cleared_warning_is_none_not_empty(rig):
    rig.worker("w1", 1)
    jid = rig.job(
        submitted_at=_ago(100),
        warning=f"{_UNMATCHEABLE_WARNING_PREFIX} from an earlier sweep",
        warning_at=_ago(70),
    )

    rig.sweep()

    j = rig.get_job(jid)
    assert (j.warning, j.warning_at) == (None, None)


def test_auto_preempt_stamps_the_sweeps_time(rig):
    rig.worker("w1", 1)
    low = rig.job(
        state=JobState.RUNNING.value,
        worker="w1",
        priority=10,
        preemptible=True,
        submitted_at=_ago(20000),
        started_at=_ago(10000),
    )
    high = rig.job(priority=90, submitted_at=_ago(400))

    rig.sweep()

    j = rig.get_job(low)
    assert (j.signal, j.warning_at) == ("preempt", T)
    assert j.warning.endswith(str(high))


# --- retention phases run on the sweep's clock --------------------------------------


def test_job_retention_uses_the_sweeps_now(rig, monkeypatch):
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "1")
    edge = rig.job(state=JobState.COMPLETED.value, finished_at=_ago(86_400 - 0.5))
    gone = rig.job(state=JobState.COMPLETED.value, finished_at=_ago(86_401))

    rig.sweep()

    with rig.session_local() as s:
        ids = set(s.execute(select(Job.id)).scalars())
    assert edge in ids
    assert gone not in ids  # positive control: the phase did run


def test_log_retention_uses_the_sweeps_now(rig, monkeypatch):
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", "2")
    edge = rig.job(state=JobState.COMPLETED.value, finished_at=_ago(2 * 86_400 - 0.5))
    old = rig.job(state=JobState.COMPLETED.value, finished_at=_ago(2 * 86_400 + 1))
    for jid in (edge, old):
        job_log_path(rig.logs_dir, jid).write_text("output\n")

    rig.sweep()

    assert job_log_path(rig.logs_dir, edge).exists()
    assert rig.get_job(edge).log_pruned_at is None
    assert not job_log_path(rig.logs_dir, old).exists()
    assert rig.get_job(old).log_pruned_at == T


def test_env_scrub_uses_the_sweeps_now_and_logs_dir(rig, monkeypatch):
    monkeypatch.setenv("JOBD_ENV_SCRUB_HOURS", "1")
    jid = rig.job(
        state=JobState.COMPLETED.value,
        finished_at=_ago(7200),
        env_json='{"TOKEN": "s3cret"}',
    )

    rig.sweep()

    j = rig.get_job(jid)
    assert j.env_scrubbed_at == T
    assert "s3cret" not in j.env_json
    assert rig.events("env_scrubbed") == [_event("env_scrubbed", count=1, scrub_hours=1.0)]


def test_version_drift_uses_the_sweeps_now(rig):
    rig.worker("old", 1, version="0.0.1")
    rig.worker("current", 1, version=broker_version)

    rig.sweep()

    assert rig.get_worker("old").version_mismatch_since == T
    assert rig.get_worker("current").version_mismatch_since is None


# --- every select in the sweep reads current rows ----------------------------------


@pytest.mark.parametrize(
    ("module", "name", "at_least"),
    [
        (sweeper, "sweep_once", 10),
        (scheduling, "_find_preemptible_candidate", 1),
        (scheduling, "_find_nonpreemptible_blocker", 1),
    ],
)
def test_every_select_in_the_sweep_goes_through_current(module, name, at_least):
    """A select added to `sweep_once`, or to a probe it calls with its session,
    without `_current` brings back the stale-row bug the race tests above pin
    (2026-12-05). Reads the source, so mutmut's rewritten copy cannot run it
    (deselected in pyproject's [tool.mutmut])."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(module))
    func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    wrapped: set[int] = set()
    selects: list[ast.Call] = []
    for node in ast.walk(func):
        if not isinstance(node, ast.Call):
            continue
        fn = getattr(node.func, "id", None)
        if fn == "_current":
            wrapped.update(id(n) for a in node.args for n in ast.walk(a))
        elif fn == "select":
            selects.append(node)
    assert len(selects) >= at_least  # positive control: the walk found the selects
    bare = [n.lineno for n in selects if id(n) not in wrapped]
    assert bare == [], f"select() outside _current() in {name} at lines {bare}"
