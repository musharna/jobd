"""`presentable_warning_clause` picks exactly the rows `_presentable_warning` shows.

The two are documented as one rule, but the SQL form used `LIKE`, which SQLite
matches case-insensitively for ASCII, while `str.startswith` does not. A
finished job whose (non-durable) warning began with a durable prefix in
another case was picked by `GET /jobs?warnings_only=true` and then shown with
no warning by the same response.
"""

from __future__ import annotations

from datetime import datetime

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from jobd.broker.jobinfo import _presentable_warning
from jobd.broker.jobinfo import presentable_warning_clause as clause
from jobd.db import Job, init_db, migrate
from jobd.models import JobState

T0 = datetime(2026, 6, 1, 12, 0, 0)
DURABLE = "parent_failed: 7 → failed"
LOOKALIKES = [
    "PARENT_FAILED: 7 → failed",
    "Auto-Preempted in favor of job 9",
    "parent-failed: 7 → failed",  # `_` is a LIKE wildcard unless escaped
]


def _row(i: int, state: str, warning: str) -> Job:
    return Job(
        id=i,
        project="p",
        priority=50,
        state=state,
        cmd_json='["true"]',
        cwd="/w",
        submitted_at=T0,
        warning=warning,
    )


@pytest.fixture
def session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/w.db", future=True)
    init_db(engine)
    migrate(engine)
    with sessionmaker(engine, future=True)() as s:
        yield s
    engine.dispose()


@pytest.mark.parametrize("warning", LOOKALIKES)
def test_the_sql_filter_matches_a_durable_prefix_exactly_as_python_does(session, warning):
    session.add_all(
        [_row(1, JobState.COMPLETED.value, warning), _row(2, JobState.CANCELLED.value, DURABLE)]
    )
    session.commit()

    picked = session.execute(select(Job.id).where(clause())).scalars().all()
    shown = [j.id for j in session.execute(select(Job)).scalars() if _presentable_warning(j)]
    # The look-alike is hidden by Python, so SQL must not pick it...
    assert shown == [2]
    # ...and the real durable prefix is still picked (positive control).
    assert picked == [2]


@pytest.mark.parametrize("warning", LOOKALIKES)
def test_warnings_only_lists_no_row_it_then_shows_without_a_warning(client, app, warning):
    with app.state.SessionLocal() as s:
        s.add_all(
            [
                _row(1, JobState.COMPLETED.value, warning),
                _row(2, JobState.CANCELLED.value, DURABLE),
                _row(3, JobState.QUEUED.value, warning),  # queued: any warning shows
            ]
        )
        s.commit()

    r = client.get("/jobs", params={"warnings_only": "true"})
    assert r.status_code == 200, r.text
    rows = r.json()
    assert sorted(j["id"] for j in rows) == [2, 3]
    assert all(j["warning"] for j in rows)
    assert r.headers["X-Total-Count"] == "2"
    # Positive control: the unfiltered listing still holds every row.
    assert sorted(j["id"] for j in client.get("/jobs").json()) == [1, 2, 3]
