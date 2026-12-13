"""`make_predict_cache` / `_PredictCache.get`: one history read per bucket.

A local mutmut run (#189) left 1 of the 9 mutants of `_PredictCache.get`
alive (`key = None`): every test asked a cache for one bucket, so a cache that
filed every bucket under one key answered correctly. These read what each
`get` returns, what it stored and under which key, and how many history reads
it made. (`make_predict_cache`'s 4 mutants were already killed; the first
test here reads its result whole.)
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

import jobd.estimator as estimator
from jobd.db import Job, init_db, migrate
from jobd.estimator import ColdStart, WallPrediction, make_predict_cache
from jobd.models import JobState

T0 = datetime(2026, 4, 1)


@pytest.fixture
def engine(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path}/est.db", future=True)
    init_db(eng)
    migrate(eng)
    return eng


@pytest.fixture
def session(engine):
    with sessionmaker(engine, future=True)() as s:
        yield s


def _completed(job_id: int, project: str, cmd: list[str], wall_s: float) -> Job:
    start = T0 + timedelta(seconds=job_id)
    return Job(
        id=job_id,
        project=project,
        host_pin="any",
        priority=50,
        state=JobState.COMPLETED.value,
        cmd_json=json.dumps(cmd),
        cwd="/tmp",
        env_json="{}",
        submitted_at=start,
        started_at=start,
        finished_at=start + timedelta(seconds=wall_s),
    )


def test_a_new_cache_is_empty_and_bound_to_its_session(session) -> None:
    cache = make_predict_cache(session)
    assert cache.cache == {}
    assert cache.session is session
    # Two caches never share a store.
    other = make_predict_cache(session)
    cache.get("p1", "python t.py")
    assert other.cache == {}


def test_each_bucket_is_read_once_and_kept_under_its_own_key(engine, session) -> None:
    session.add_all([_completed(i, "p1", ["python", "t.py"], 10.0) for i in range(1, 4)])
    session.add_all([_completed(i, "p2", ["python", "t.py"], 30.0) for i in range(4, 7)])
    session.commit()

    selects: list[str] = []

    @event.listens_for(engine, "before_cursor_execute")
    def _count(conn, cursor, statement, *args):
        if statement.lstrip().upper().startswith("SELECT") and "FROM jobs" in statement:
            selects.append(statement)

    cache = make_predict_cache(session)
    p1 = WallPrediction(p50_s=10.0, p90_s=10.0, n_samples=3, clipped=False)
    p2 = WallPrediction(p50_s=30.0, p90_s=30.0, n_samples=3, clipped=False)
    assert cache.get("p1", "python t.py") == p1
    assert cache.get("p2", "python t.py") == p2
    assert cache.get("p1", "python x.py") == ColdStart(n_samples=0)
    assert len(selects) == 3
    # Asked again, each comes from the store: no further read, same answers.
    assert cache.get("p1", "python t.py") == p1
    assert cache.get("p2", "python t.py") == p2
    assert cache.get("p1", "python x.py") == ColdStart(n_samples=0)
    assert len(selects) == 3
    assert cache.cache == {
        ("p1", "python t.py"): p1,
        ("p2", "python t.py"): p2,
        ("p1", "python x.py"): ColdStart(n_samples=0),
    }


def test_get_passes_its_own_session_project_and_head(monkeypatch, session) -> None:
    calls: list[tuple[object, str, str]] = []

    def fake(sess, project, head):
        calls.append((sess, project, head))
        return ColdStart(n_samples=len(calls))

    monkeypatch.setattr(estimator, "predict_wall", fake)
    cache = make_predict_cache(session)
    assert cache.get("proj", "head") == ColdStart(n_samples=1)
    assert cache.get("proj", "head") == ColdStart(n_samples=1)
    assert calls == [(session, "proj", "head")]
