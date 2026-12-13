"""`_promote_launched`: ASSIGNED -> RUNNING for exactly the jobs a host reports pids for.

Rows on each side of each filter (another host, another state, an id not in the
report) sit beside the rows that must be promoted, and the return value is
compared whole, as are the states left on disk.
"""

from __future__ import annotations

import pytest
from sqlalchemy import update

import jobd.broker.state as state_mod
from jobd.broker.state import _promote_launched
from jobd.db import Job

from .state_rig import StateDB


@pytest.fixture
def db(tmp_path) -> StateDB:
    return StateDB(tmp_path)


def test_promotes_only_the_reported_assigned_jobs_of_this_host(db):
    a = db.add_job(state="assigned", worker="w", project="pa")
    b = db.add_job(state="assigned", worker="w", project="pb")
    unreported = db.add_job(state="assigned", worker="w")
    elsewhere = db.add_job(state="assigned", worker="other")
    running = db.add_job(state="running", worker="w")
    queued = db.add_job(state="queued", worker="w")
    with db.session() as s:
        got = _promote_launched(s, "w", {a, b, elsewhere, running, queued})
        s.commit()
    assert sorted(got) == [(a, "pa"), (b, "pb")]
    assert [db.row(j, "state")[0] for j in (a, b, unreported, elsewhere, running, queued)] == [
        "running",
        "running",
        "assigned",
        "assigned",
        "running",
        "queued",
    ]


def test_no_reported_pids_promotes_nothing(db):
    a = db.add_job(state="assigned", worker="w")
    with db.session() as s:
        assert _promote_launched(s, "w", set()) == []
        s.commit()
    assert db.row(a, "state") == ("assigned",)
    with db.session() as s:
        assert _promote_launched(s, "w", {a}) == [(a, "proj")]  # positive control


def test_a_job_that_left_assigned_after_the_read_is_not_reported(db, monkeypatch):
    """The SELECT and the CAS are two statements: a row that leaves ASSIGNED in
    between is skipped, and the session's copy is refreshed only for the winner."""
    raced = db.add_job(state="assigned", worker="w", project="raced")
    calm = db.add_job(state="assigned", worker="w", project="calm")
    real = state_mod._cas_state

    def cancel_lands_first(session, job_id, expected, **values):
        if job_id == raced:
            session.execute(update(Job).where(Job.id == raced).values(state="cancelled"))
        return real(session, job_id, expected, **values)

    monkeypatch.setattr(state_mod, "_cas_state", cancel_lands_first)
    with db.session() as s:
        got = _promote_launched(s, "w", {raced, calm})
        rows = {j.id: j.state for j in s.query(Job).all()}
        s.commit()
    assert got == [(calm, "calm")]
    # The refreshed winner reads RUNNING in the caller's own session.
    assert rows[calm] == "running"
    assert (db.row(raced, "state"), db.row(calm, "state")) == (("cancelled",), ("running",))
