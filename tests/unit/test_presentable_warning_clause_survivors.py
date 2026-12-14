"""`presentable_warning_clause` selects exactly the rows `_presentable_warning` shows.

The nightly mutation run (#189) left mutants of
`jobd.broker.jobinfo.x_presentable_warning_clause` alive: two tests reached
it, through `GET /jobs?warnings_only=true` on a handful of rows, none with an
empty warning, a queued job with an ordinary advisory beside a running job
with a durable one, or a warning that differs from a durable prefix only where
an unescaped LIKE would let it match (`_` in `parent_failed: `).

Here one table holds every kind of row; the SQL filter is run over it, and
the ids it keeps must equal both a hand-written list and the rows the Python
rule shows (the two are documented as the same rule).

One mutant is equivalent: dropping `warning IS NOT NULL` (mutant 4). For a
NULL warning `warning != ''` is itself NULL, so the AND is never true.
"""

from __future__ import annotations

import json
from datetime import datetime

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from jobd.broker.constants import (
    _AUTO_PREEMPT_WARNING_PREFIX,
    _BLOCKED_WARNING_PREFIX,
    _PARENT_FAILED_WARNING_PREFIX,
)
from jobd.broker.jobinfo import _presentable_warning, presentable_warning_clause
from jobd.db import Job, init_db, migrate
from jobd.models import JobState

T0 = datetime(2026, 6, 1, 12, 0, 0)
Q = JobState.QUEUED.value
R = JobState.RUNNING.value
C = JobState.CANCELLED.value
P = JobState.PREEMPTED.value

PARENT = f"{_PARENT_FAILED_WARNING_PREFIX}3 → failed"
PREEMPT = f"{_AUTO_PREEMPT_WARNING_PREFIX}9"
# `parent_failed: ` with its `_` taken as a LIKE wildcard would match this.
PARENT_LOOKALIKE = PARENT.replace("_", "X", 1)
ADVISORY = "will queue behind job 3037 on laptop"
BLOCKED = f"{_BLOCKED_WARNING_PREFIX}non-preemptible job 7 holds the only worker"

# (state, warning, shown?)
ROWS = [
    (Q, ADVISORY, True),
    (Q, BLOCKED, True),
    (Q, PARENT, True),
    (Q, "", False),
    (Q, None, False),
    (R, ADVISORY, False),
    (R, BLOCKED, False),
    (R, PREEMPT, True),
    (R, "", False),
    (R, None, False),
    (C, PARENT, True),
    (C, PARENT_LOOKALIKE, False),
    (C, ADVISORY, False),
    (P, PREEMPT, True),
    (P, f"x{PREEMPT}", False),
]


@pytest.fixture
def session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/w.db", future=True)
    init_db(engine)
    migrate(engine)
    with sessionmaker(engine, future=True)() as s:
        yield s


def _seed(session, rows) -> dict[int, tuple]:
    by_id = {}
    for state, warning, shown in rows:
        job = Job(
            project="p",
            priority=50,
            state=state,
            cmd_json=json.dumps(["true"]),
            cwd="/w",
            submitted_at=T0,
            warning=warning,
        )
        session.add(job)
        session.flush()
        by_id[job.id] = (state, warning, shown)
    session.commit()
    return by_id


def _selected(session) -> list[int]:
    return list(
        session.execute(select(Job.id).where(presentable_warning_clause()).order_by(Job.id))
        .scalars()
        .all()
    )


def test_the_filter_keeps_exactly_the_rows_whose_warning_is_shown(session):
    by_id = _seed(session, ROWS)

    expected = [jid for jid, (_, _, shown) in by_id.items() if shown]
    assert _selected(session) == expected
    # The Python rule agrees row by row, on the stored rows themselves.
    jobs = session.execute(select(Job).order_by(Job.id)).scalars().all()
    assert [j.id for j in jobs if _presentable_warning(j) is not None] == expected
    assert len(expected) == 6  # the table above is not vacuous


@pytest.mark.parametrize(
    ("state", "warning"),
    [(Q, ""), (Q, None), (R, ADVISORY), (C, PARENT_LOOKALIKE)],
    ids=["queued-empty", "queued-null", "running-advisory", "lookalike-prefix"],
)
def test_each_hidden_kind_alone_selects_nothing(session, state, warning):
    """Alone, so no other row can make the count right by accident; beside it,
    the shown row of the same state is selected."""
    _seed(session, [(state, warning, False)])
    assert _selected(session) == []

    shown = {Q: ADVISORY, R: PREEMPT, C: PARENT}[state]
    (jid,) = _seed(session, [(state, shown, True)])
    assert _selected(session) == [jid]
