"""`_build_eta_ctx`: the per-request ETA context, read key by key.

The nightly mutation run (#189) left `jobd.broker.jobinfo.x__build_eta_ctx`
mutants alive. `GET /jobs` used it with a queue of one job and nothing
running, and read only the ETA that came out, so the rows each list holds, the
session the prediction cache reads and the clock (UTC-aware or local naive)
could change unseen.

Here every job state is in the database at once; the context's lists must hold
exactly the queued and the running rows, its cache must read this session, and
its `now` must be an aware UTC time from this call.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from jobd.broker.jobinfo import _build_eta_ctx
from jobd.db import Job, init_db, migrate
from jobd.estimator import _PredictCache
from jobd.models import JobState

T0 = datetime(2026, 6, 1, 12, 0, 0)


@pytest.fixture
def session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/ctx.db", future=True)
    init_db(engine)
    migrate(engine)
    with sessionmaker(engine, future=True)() as s:
        yield s


def _seed(session, states) -> dict[str, list[int]]:
    ids: dict[str, list[int]] = {}
    for state in states:
        job = Job(
            project="p",
            priority=50,
            state=state,
            cmd_json=json.dumps(["true"]),
            cwd="/w",
            submitted_at=T0,
        )
        session.add(job)
        session.flush()
        ids.setdefault(state, []).append(job.id)
    session.commit()
    return ids


def test_an_empty_database_gives_empty_lists_and_a_fresh_cache(session):
    before = datetime.now(UTC)
    ctx = _build_eta_ctx(session)
    after = datetime.now(UTC)

    assert sorted(ctx) == ["cache", "now", "queued", "running"]
    assert (ctx["queued"], ctx["running"]) == ([], [])
    assert type(ctx["cache"]) is _PredictCache
    assert (ctx["cache"].session, ctx["cache"].cache) == (session, {})
    assert ctx["now"].tzinfo is UTC
    assert before <= ctx["now"] <= after


def test_the_lists_hold_exactly_the_queued_and_the_running_rows(session):
    every = [s.value for s in JobState]
    ids = _seed(session, every + [JobState.QUEUED.value, JobState.RUNNING.value])

    ctx = _build_eta_ctx(session)

    assert sorted(j.id for j in ctx["queued"]) == ids[JobState.QUEUED.value]
    assert sorted(j.id for j in ctx["running"]) == ids[JobState.RUNNING.value]
    assert len(ids[JobState.QUEUED.value]) == len(ids[JobState.RUNNING.value]) == 2
    assert all(type(j) is Job for j in ctx["queued"] + ctx["running"])
    # The cache reads history through this session: a predict goes through it.
    ctx["cache"].get("p", "true")
    assert list(ctx["cache"].cache) == [("p", "true")]
