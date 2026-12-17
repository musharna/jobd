"""Property-based tests for the invariants `jobd.broker.sweeper` promises.

Each property drives the real functions against a real SQLite file and real log
files, built fresh per example (no broker service, worker or child process):

- a sweep window either yields `now - window` or "nothing is that old", for any
  float the knob readers accept, and a longer window never yields a later cutoff;
- the IN-list chunking loses, duplicates and reorders nothing;
- each retention pass acts on exactly the terminal rows finished before the
  cutoff, and a second pass at the same instant finds nothing;
- the env scrub keeps every key, masks every value, spares the `parent_failed:`
  rows a resurrect can restore, and never exceeds its batch;
- the observation-gap guard suppresses exactly when uptime is under the reclaim
  window or the wall gap since the previous sweep is over 3 intervals;
- the starvation probe preempts for a queued job only when the matcher could
  dispatch it now.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from jobd.broker import sweeper
from jobd.broker.constants import (
    _AUTO_PREEMPT_WARNING_PREFIX,
    _PARENT_FAILED_WARNING_PREFIX,
    DEAD_WORKER_SECONDS,
    ENV_SCRUB_BATCH,
    SWEEP_INTERVAL_SECONDS,
)
from jobd.broker.joblog import job_log_path
from jobd.db import Job, Worker, init_db
from jobd.models import TERMINAL_STATES, JobState

NOW = datetime(2026, 6, 1, 12, 0, 0)
_TERMINAL = {s.value for s in TERMINAL_STATES}
_STATES = sorted(s.value for s in JobState)
_PROPS = settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)


@contextmanager
def _db():
    root = Path(tempfile.mkdtemp(prefix="jobd-sweeper-prop-"))
    engine = create_engine(f"sqlite:///{root}/jobd.db")
    try:
        init_db(engine)
        logs = root / "logs"
        logs.mkdir()
        yield sessionmaker(engine, expire_on_commit=False), logs
    finally:
        engine.dispose()
        shutil.rmtree(root, ignore_errors=True)


def _add(session_local, **kw) -> int:
    values = dict(
        project="p",
        priority=50,
        cmd_json='["true"]',
        cwd="/tmp",
        state=JobState.QUEUED.value,
        submitted_at=NOW - timedelta(days=900),
    )
    values.update(kw)
    with session_local() as s:
        row = Job(**values)
        s.add(row)
        s.commit()
        return row.id


# --- the window arithmetic ------------------------------------------------------

_windows = st.floats(allow_nan=False)  # every value the readers let through
_nows = st.datetimes(min_value=datetime(1, 1, 2), max_value=datetime(9999, 12, 30))


@given(now=_nows, a=_windows, b=_windows, unit=st.sampled_from(["days", "hours", "seconds"]))
@_PROPS
def test_a_cutoff_is_exact_or_none_and_monotone_in_the_window(now, a, b, unit):
    short, long_ = sorted((a, b))
    for w in (short, long_):
        got = sweeper._cutoff(now, **{unit: w})
        try:
            want = now - timedelta(**{unit: w})
        except OverflowError:
            want = None
        assert got == want
    c_short = sweeper._cutoff(now, **{unit: short})
    c_long = sweeper._cutoff(now, **{unit: long_})
    if c_short is not None and c_long is not None:
        assert c_long <= c_short
    if short >= 0 and c_short is None:
        assert c_long is None  # past the calendar stays past it


@given(ids=st.lists(st.integers(), max_size=2_000))
@_PROPS
def test_chunks_partition_the_ids_in_order(ids):
    chunks = list(sweeper._chunks(ids))
    assert [i for c in chunks for i in c] == ids
    assert all(0 < len(c) <= sweeper._ID_CHUNK for c in chunks)
    assert len(chunks) == -(-len(ids) // sweeper._ID_CHUNK)


# --- the retention passes -----------------------------------------------------

_rows = st.lists(
    st.tuples(
        st.sampled_from(_STATES),
        # finished this many seconds before NOW; None = never finished
        st.one_of(st.none(), st.integers(min_value=-86_400, max_value=500 * 86_400)),
        st.booleans(),  # has a log file
    ),
    max_size=25,
)


def _expected(rows, ids, days):
    cutoff = NOW - timedelta(days=days)
    return {
        jid
        for jid, (state, ago, _) in zip(ids, rows, strict=True)
        if state in _TERMINAL and ago is not None and NOW - timedelta(seconds=ago) < cutoff
    }


@given(rows=_rows, days=st.integers(min_value=1, max_value=400))
@_PROPS
def test_job_retention_deletes_exactly_the_old_terminal_rows(monkeypatch, rows, days):
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", str(days))
    with _db() as (session_local, logs):
        ids = []
        for state, ago, has_log in rows:
            fin = None if ago is None else NOW - timedelta(seconds=ago)
            jid = _add(session_local, state=state, finished_at=fin)
            if has_log:
                job_log_path(logs, jid).write_text("x")
            ids.append(jid)
        want = _expected(rows, ids, days)

        assert sweeper.prune_old_jobs(session_local, logs, NOW) == len(want)

        with session_local() as s:
            left = set(s.execute(select(Job.id)).scalars())
        assert left == set(ids) - want
        for jid, (_, _, has_log) in zip(ids, rows, strict=True):
            assert job_log_path(logs, jid).exists() is (has_log and jid not in want)
        assert sweeper.prune_old_jobs(session_local, logs, NOW) == 0


@given(rows=_rows, days=st.integers(min_value=1, max_value=400))
@_PROPS
def test_log_retention_settles_exactly_the_old_terminal_rows(monkeypatch, rows, days):
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", str(days))
    with _db() as (session_local, logs):
        ids = []
        for state, ago, has_log in rows:
            fin = None if ago is None else NOW - timedelta(seconds=ago)
            jid = _add(session_local, state=state, finished_at=fin)
            if has_log:
                job_log_path(logs, jid).write_text("x")
            ids.append(jid)
        want = _expected(rows, ids, days)
        had_log = {jid for jid, r in zip(ids, rows, strict=True) if r[2]}

        assert sweeper.prune_old_logs(session_local, logs, NOW) == len(want & had_log)

        with session_local() as s:
            stamps = dict(s.execute(select(Job.id, Job.log_pruned_at)).all())
        assert {jid for jid, at in stamps.items() if at is not None} == want
        assert all(at in (None, NOW) for at in stamps.values())
        assert {jid for jid in ids if job_log_path(logs, jid).exists()} == had_log - want
        assert sweeper.prune_old_logs(session_local, logs, NOW) == 0


_env = st.dictionaries(st.text(min_size=1, max_size=8), st.text(max_size=8), max_size=4)


@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from(_STATES),
            st.one_of(st.none(), st.integers(min_value=0, max_value=10 * 3600)),
            _env,
            st.booleans(),  # carries a parent_failed: stamp
        ),
        max_size=15,
    ),
    hours=st.floats(min_value=0, max_value=5),
)
@_PROPS
def test_env_scrub_masks_values_keeps_keys_and_spares_restorable_rows(monkeypatch, rows, hours):
    monkeypatch.setenv("JOBD_ENV_SCRUB_HOURS", repr(hours))
    with _db() as (session_local, logs):
        ids = []
        for state, ago, env, parent_failed in rows:
            fin = None if ago is None else NOW - timedelta(seconds=ago)
            ids.append(
                _add(
                    session_local,
                    state=state,
                    finished_at=fin,
                    env_json=json.dumps(env),
                    warning=f"{_PARENT_FAILED_WARNING_PREFIX}parent 1" if parent_failed else None,
                )
            )
        cutoff = NOW - timedelta(hours=hours)
        want = {
            jid
            for jid, (state, ago, env, pf) in zip(ids, rows, strict=True)
            if state in _TERMINAL
            and ago is not None
            and NOW - timedelta(seconds=ago) < cutoff
            and env
            and not pf
        }

        assert sweeper.scrub_terminal_env(session_local, logs, NOW) == len(want)

        with session_local() as s:
            now_env = dict(s.execute(select(Job.id, Job.env_json)).all())
        for jid, (_, _, env, _) in zip(ids, rows, strict=True):
            got = json.loads(now_env[jid])
            if jid in want:
                assert got == dict.fromkeys(env, "***")
            else:
                assert got == env
        assert sweeper.scrub_terminal_env(session_local, logs, NOW) == 0


def test_env_scrub_takes_at_most_one_batch_per_pass(monkeypatch):
    monkeypatch.setenv("JOBD_ENV_SCRUB_HOURS", "0")
    with _db() as (session_local, logs):
        for _ in range(ENV_SCRUB_BATCH + 3):
            _add(
                session_local,
                state=JobState.COMPLETED.value,
                finished_at=NOW - timedelta(hours=1),
                env_json='{"K": "v"}',
            )
        assert sweeper.scrub_terminal_env(session_local, logs, NOW) == ENV_SCRUB_BATCH
        assert sweeper.scrub_terminal_env(session_local, logs, NOW) == 3
        assert sweeper.scrub_terminal_env(session_local, logs, NOW) == 0


# --- the observation-gap guard ------------------------------------------------


@given(
    steps=st.lists(
        st.tuples(
            st.floats(min_value=0, max_value=2 * DEAD_WORKER_SECONDS),  # monotonic advance
            st.floats(min_value=-600, max_value=10 * SWEEP_INTERVAL_SECONDS),  # wall advance
        ),
        min_size=1,
        max_size=12,
    )
)
@_PROPS
def test_reclaim_is_suppressed_exactly_on_short_uptime_or_a_long_gap(steps):
    mono = [1_000.0]
    clock = SimpleNamespace(monotonic=lambda: mono[0])
    real_time = sweeper.time
    sweeper.reset_observation_state()
    sweeper.time = clock
    try:
        wall = NOW
        previous = None
        for mono_step, wall_step in steps:
            mono[0] += mono_step
            wall += timedelta(seconds=wall_step)
            uptime = mono[0] - 1_000.0 - steps[0][0]
            reason = sweeper._note_sweep_and_suppression(wall)
            gap_too_long = (
                previous is not None
                and (wall - previous).total_seconds() > 3 * SWEEP_INTERVAL_SECONDS
            )
            assert (reason is not None) is (uptime < DEAD_WORKER_SECONDS or gap_too_long)
            previous = wall
            assert sweeper._last_sweep_wall == wall
    finally:
        sweeper.time = real_time
        sweeper.reset_observation_state()


# --- the starvation probe -----------------------------------------------------


@given(
    parent=st.sampled_from(["none", *_STATES]),
    any_exit=st.booleans(),
    delay=st.sampled_from([None, -60, 600]),  # not_before relative to now, seconds
    gap=st.integers(min_value=-5, max_value=5),  # queued priority minus victim's
)
@_PROPS
def test_the_probe_preempts_only_for_a_job_that_could_dispatch_now(parent, any_exit, delay, gap):
    now = datetime.now(UTC).replace(tzinfo=None)
    with _db() as (session_local, logs):
        with session_local() as s:
            s.add(Worker(host="w1", last_heartbeat=now, state="online"))
            s.commit()
        victim = _add(
            session_local,
            state=JobState.RUNNING.value,
            worker="w1",
            priority=50,
            preemptible=True,
            submitted_at=now - timedelta(seconds=2000),
            started_at=now - timedelta(seconds=1000),
        )
        deps: list[int] = []
        if parent != "none":
            deps.append(
                _add(
                    session_local,
                    state=parent,
                    finished_at=now - timedelta(seconds=10) if parent in _TERMINAL else None,
                    termination_reason="exit",
                    submitted_at=now - timedelta(seconds=3000),
                )
            )
        queued = _add(
            session_local,
            priority=50 + gap,
            submitted_at=now - timedelta(seconds=400),
            depends_on_json=json.dumps(deps),
            depends_on_any_exit=any_exit,
            not_before=None if delay is None else now + timedelta(seconds=delay),
        )
        deps_ok = (
            parent == "none"
            or parent == JobState.COMPLETED.value
            or (any_exit and parent in _TERMINAL)
        )
        want = gap > 0 and deps_ok and (delay is None or delay < 0)

        sweeper.reset_observation_state()
        sweeper._process_start_monotonic = -86_400.0  # long up, steadily observed
        sweeper._last_sweep_wall = now
        try:
            sweeper.sweep_once(session_local, logs, lambda: None)
        finally:
            sweeper.reset_observation_state()

        with session_local() as s:
            v = s.execute(select(Job).where(Job.id == victim)).scalar_one()
        assert (v.signal == "preempt") is want
        if want:
            assert v.warning == f"{_AUTO_PREEMPT_WARNING_PREFIX}{queued}"
