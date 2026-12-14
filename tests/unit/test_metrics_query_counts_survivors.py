"""`jobd.metrics._JobdCollector._query_counts`: the /metrics DB read (#189).

A whole-module mutation sweep left `_query_counts__mutmut_22` alive: the
`ORDER BY host` of the worker-version query dropped. Every test registered its
workers already in host order, and SQLite hands back an unordered SELECT in
rowid (insertion) order, so the rows came back sorted either way. Here the
workers are inserted out of host order on a real SQLite database, and all
three results are compared whole.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from jobd.db import Base, Job, Worker
from jobd.metrics import _JobdCollector

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


@pytest.fixture
def session_local(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'jobd.db'}")
    Base.metadata.create_all(engine)
    yield sessionmaker(bind=engine)
    engine.dispose()


def _job(state: str) -> Job:
    return Job(project="p", priority=50, state=state, cmd_json="[]", cwd="/tmp", submitted_at=NOW)


def test_worker_versions_come_back_in_host_order_not_insertion_order(session_local):
    with session_local() as s:
        s.add_all(
            [
                Worker(host="zeta", state="online", last_heartbeat=NOW, version="0.5.70"),
                Worker(host="alpha", state="stale", last_heartbeat=NOW, version=None),
                Worker(host="mid", state="online", last_heartbeat=NOW, version=""),
                Worker(host="beta", state="draining", last_heartbeat=NOW, version="0.5.69"),
            ]
        )
        s.add_all([_job("queued"), _job("running"), _job("queued"), _job("weird")])
        s.commit()

    job_counts, worker_counts, worker_versions = _JobdCollector(
        session_local, cache_ttl_s=0.0
    )._query_counts()

    assert job_counts == {"queued": 2, "running": 1, "weird": 1}
    assert worker_counts == {"online": 2, "stale": 1, "draining": 1}
    # Sorted by host; a NULL or empty version reads "unknown".
    assert worker_versions == [
        ("alpha", "unknown"),
        ("beta", "0.5.69"),
        ("mid", "unknown"),
        ("zeta", "0.5.70"),
    ]


def test_an_empty_database_gives_empty_results(session_local):
    assert _JobdCollector(session_local, cache_ttl_s=0.0)._query_counts() == ({}, {}, [])
