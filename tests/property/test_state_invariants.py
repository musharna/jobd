"""Property-based tests for the invariants of `jobd.broker.state`.

Each property runs the real helpers on a real (in-memory) SQLite database:

1. Cascade / un-cascade agree with a model. Fail some root jobs and cascade
   from each, then resurrect any subset of them in any order and un-cascade
   from each. Every queued job must end exactly where a cascade from only the
   roots still failed would have put it: cancelled iff a default-policy edge
   leads to a failed root or a cancelled job. (Before the 2026-12-15 fix a
   fan-in child stamped with one parent stayed cancelled after all of them
   came back.)
2. `_deps_satisfied_bulk` is a batch of `_deps_satisfied`: the answer for a job
   does not depend on which other jobs share the batch, and it matches the
   documented policy (default: every known parent COMPLETED; any-exit: every
   known parent terminal and no unsettled worker-gone orphan; unknown = pruned
   = satisfied).
3. `_requeue_or_honor_cancel` gives exactly one of three dispositions, and the
   row agrees with it.
4. `_reject_stale_worker` raises 409 iff the reporting worker or dispatch differs.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest
from fastapi import HTTPException
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, select, update
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from jobd.broker.state import (
    _cascade_on_parent_terminal,
    _deps_satisfied,
    _deps_satisfied_bulk,
    _reject_stale_worker,
    _requeue_or_honor_cancel,
    _uncascade_on_parent_resurrect,
)
from jobd.db import Job, init_db
from jobd.models import TERMINAL_STATES, JobState

_SETTINGS = settings(
    max_examples=120,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
_T0 = datetime(2026, 1, 2, 3, 4, 5)


@contextmanager
def _engine():
    """A fresh in-memory database per example, disposed after it (no leaked
    connection outlives the example)."""
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    try:
        init_db(engine)
        yield engine
    finally:
        engine.dispose()


def _insert(engine, rows: list[dict]) -> None:
    with Session(engine) as s:
        for row in rows:
            s.add(
                Job(
                    project="proj",
                    priority=50,
                    cmd_json='["true"]',
                    cwd="/tmp",
                    submitted_at=_T0,
                    **row,
                )
            )
        s.commit()


def _states(engine) -> dict[int, tuple[str, str | None]]:
    with engine.connect() as c:
        return {r[0]: (r[1], r[2]) for r in c.execute(select(Job.id, Job.state, Job.warning))}


# ---- 1. cascade / un-cascade vs a model ---------------------------------------


@st.composite
def _dag_scenarios(draw):
    n_roots = draw(st.integers(1, 4))
    n_kids = draw(st.integers(1, 9))
    kids = []
    for i in range(n_kids):
        # Ids are 1-based and a job only depends on earlier ones (as at submit).
        deps = draw(st.lists(st.integers(1, n_roots + i), min_size=1, max_size=3))
        any_exit = draw(st.sampled_from([False, False, False, True]))
        kids.append((deps, any_exit))
    roots = list(range(1, n_roots + 1))
    failing = draw(st.permutations(roots))[: draw(st.integers(1, n_roots))]
    resurrected = draw(st.lists(st.sampled_from(failing), unique=True))
    return n_roots, kids, failing, resurrected


def _model(n_roots, kids, still_failed: set[int]) -> dict[int, str]:
    out: dict[int, str] = {}
    dead = set(still_failed)
    for i, (deps, any_exit) in enumerate(kids):
        jid = n_roots + 1 + i
        if not any_exit and any(d in dead for d in deps):
            dead.add(jid)
            out[jid] = "cancelled"
        else:
            out[jid] = "queued"
    return out


@_SETTINGS
@given(_dag_scenarios())
def test_uncascade_leaves_exactly_what_the_remaining_failures_cascade(scenario):
    n_roots, kids, failing, resurrected = scenario
    with _engine() as engine:
        rows = [{"id": r, "state": "running"} for r in range(1, n_roots + 1)]
        rows += [
            {
                "id": n_roots + 1 + i,
                "state": "queued",
                "depends_on_json": json.dumps(deps),
                "depends_on_any_exit": any_exit,
            }
            for i, (deps, any_exit) in enumerate(kids)
        ]
        _insert(engine, rows)

        for root in failing:
            with engine.begin() as c:
                c.execute(
                    update(Job)
                    .where(Job.id == root)
                    .values(state="orphaned", termination_reason="worker_died", finished_at=_T0)
                )
            with Session(engine, expire_on_commit=False) as s:
                _cascade_on_parent_terminal(s, s.get(Job, root))
                s.commit()
        assert {k: v[0] for k, v in _states(engine).items() if k > n_roots} == _model(
            n_roots, kids, set(failing)
        )

        for root in resurrected:
            with engine.begin() as c:
                c.execute(
                    update(Job)
                    .where(Job.id == root)
                    .values(state="running", termination_reason=None, finished_at=None)
                )
            with Session(engine, expire_on_commit=False) as s:
                _uncascade_on_parent_resurrect(s, s.get(Job, root))
                s.commit()

        got = _states(engine)
        expected = _model(n_roots, kids, set(failing) - set(resurrected))
        assert {k: v[0] for k, v in got.items() if k > n_roots} == expected
        for jid, want in expected.items():
            warning = got[jid][1]
            if want == "queued":
                assert warning is None, (jid, warning)
            else:
                assert warning is not None and warning.startswith("parent_failed: "), (jid, warning)


# ---- 2. _deps_satisfied_bulk is a batch of _deps_satisfied --------------------

_PARENT_KINDS = st.sampled_from(
    [
        ("queued", None, False),
        ("running", None, False),
        ("completed", None, False),
        ("failed", None, False),
        ("cancelled", None, False),
        ("scheduling_timeout", None, False),
        ("orphaned", "worker_shutdown", True),  # deliberate: settles at once
        ("orphaned", "worker_died", True),  # recent: unsettled
        ("orphaned", "worker_restarted", False),  # long ago: settled
    ]
)


def _policy(parents: dict[int, tuple], deps: list[int], any_exit: bool) -> bool:
    terminal = {s.value for s in TERMINAL_STATES}
    for d in deps:
        if d not in parents:
            continue  # pruned
        state, reason, recent = parents[d]
        if not any_exit:
            if state != "completed":
                return False
        elif state not in terminal or (reason in ("worker_died", "worker_restarted") and recent):
            return False
    return True


@_SETTINGS
@given(
    parents=st.lists(_PARENT_KINDS, min_size=1, max_size=5),
    kids=st.lists(
        st.tuples(st.lists(st.integers(1, 7), max_size=4), st.booleans()),
        min_size=1,
        max_size=6,
    ),
)
def test_deps_satisfied_bulk_matches_the_policy_job_by_job(parents, kids):
    with _engine() as engine:
        now = datetime.now(UTC).replace(tzinfo=None)
        rows = []
        for i, (state, reason, recent) in enumerate(parents, start=1):
            fin = None
            if state in {s.value for s in TERMINAL_STATES}:
                fin = now - (timedelta(seconds=5) if recent else timedelta(days=3))
            rows.append(
                {
                    "id": i,
                    "state": state,
                    "termination_reason": reason,
                    "finished_at": fin,
                    "worker": "gone-host" if reason else None,
                }
            )
        base = 100
        rows += [
            {
                "id": base + i,
                "state": "queued",
                "depends_on_json": json.dumps(deps),
                "depends_on_any_exit": any_exit,
            }
            for i, (deps, any_exit) in enumerate(kids)
        ]
        _insert(engine, rows)
        by_id = dict(enumerate(parents, start=1))

        with Session(engine, expire_on_commit=False) as s:
            jobs = s.execute(select(Job).where(Job.id >= base).order_by(Job.id)).scalars().all()
            bulk = _deps_satisfied_bulk(jobs, s)
            for job, (deps, any_exit) in zip(jobs, kids, strict=True):
                want = _policy(by_id, deps, any_exit)
                assert (job.id in bulk) is want, (job.id, deps, any_exit)
                assert _deps_satisfied(job, s) is want
                assert _deps_satisfied_bulk([job], s) == ({job.id} if want else set())
            assert _deps_satisfied_bulk([], s) == set()


# ---- 3. _requeue_or_honor_cancel dispositions ---------------------------------

_ALL_STATES = [s for s in JobState]


@_SETTINGS
@given(
    state=st.sampled_from(_ALL_STATES),
    signal=st.sampled_from([None, "cancel", "preempt", "checkpoint"]),
    expected=st.sets(st.sampled_from(_ALL_STATES), max_size=3).map(tuple),
)
def test_requeue_or_honor_cancel_has_one_disposition_and_the_row_agrees(state, signal, expected):
    with _engine() as engine:
        _insert(
            engine,
            [{"id": 1, "state": state.value, "signal": signal, "worker": "w", "started_at": _T0}],
        )
        with Session(engine) as s:
            out = _requeue_or_honor_cancel(
                s, 1, expected, now=_T0, state=JobState.QUEUED.value, worker=None, started_at=None
            )
            s.commit()
        with engine.connect() as c:
            row = c.execute(select(Job.state, Job.signal, Job.worker).where(Job.id == 1)).one()
        if state not in expected:
            assert out == "lost"
            assert tuple(row) == (state.value, signal, "w")
        elif signal == "cancel":
            assert out == "cancelled"
            assert tuple(row) == ("cancelled", None, None)
        else:
            assert out == "requeued"
            assert tuple(row) == ("queued", None, None)


# ---- 4. _reject_stale_worker --------------------------------------------------

_HOSTS = st.one_of(st.none(), st.sampled_from(["a", "b", "ä", ""]))
_SEQS = st.one_of(st.none(), st.integers(-2, 3))


@settings(max_examples=300, deadline=None)
@given(owner=_HOSTS, reporting=_HOSTS, job_seq=_SEQS, reporting_seq=_SEQS)
def test_reject_stale_worker_raises_409_iff_the_claim_differs(
    owner, reporting, job_seq, reporting_seq
):
    stale = (reporting is not None and reporting != owner) or (
        reporting_seq is not None and reporting_seq != (job_seq or 0)
    )
    call = lambda: _reject_stale_worker(  # noqa: E731
        owner, reporting, 7, "complete", job_seq=job_seq, reporting_seq=reporting_seq
    )
    if stale:
        with pytest.raises(HTTPException) as exc:
            call()
        assert exc.value.status_code == 409
        assert "job 7" in exc.value.detail and "complete" in exc.value.detail
    else:
        assert call() is None
