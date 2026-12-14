"""The guarded writes of `jobd.broker.state`, compared row by row.

`_cas_state`, `_honor_pending_cancel`, `_requeue_or_honor_cancel`,
`_land_late_completion`, `_arm_cancel_signal` and the `_resurrectable_orphan`
predicate each write a row only while it is in an expected state (and, for the
cancel paths, carries an expected signal). Every test drives a real SQLite
database, checks the exact return value and the exact columns written, and
puts a row that must NOT match beside one that must, in the same call set, so
a guard that widens or narrows shows on one of the two.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from jobd.broker.state import (
    _arm_cancel_signal,
    _cas_state,
    _honor_pending_cancel,
    _land_late_completion,
    _requeue_or_honor_cancel,
)
from jobd.models import JobState

from .state_rig import T0, StateDB

NOW = datetime(2026, 5, 6, 7, 8, 9)
LATER = datetime(2026, 5, 6, 8, 0, 0)


@pytest.fixture
def db(tmp_path) -> StateDB:
    return StateDB(tmp_path)


# ---- _cas_state ----------------------------------------------------------------


def test_cas_state_writes_only_a_row_in_an_expected_state(db):
    hit = db.add_job(state="assigned", worker="w")
    other_state = db.add_job(state="completed", worker="w")
    with db.session() as s:
        won = _cas_state(s, hit, (JobState.QUEUED, JobState.ASSIGNED), state="running", worker="w2")
        lost = _cas_state(
            s, other_state, (JobState.QUEUED, JobState.ASSIGNED), state="running", worker="w2"
        )
        s.commit()
    assert (won, lost) == (1, 0)
    assert type(won) is int
    assert db.row(hit, "state", "worker") == ("running", "w2")
    assert db.row(other_state, "state", "worker") == ("completed", "w")


def test_cas_state_touches_only_the_named_job(db):
    a = db.add_job(state="queued")
    b = db.add_job(state="queued")
    with db.session() as s:
        assert _cas_state(s, a, (JobState.QUEUED,), state="cancelled") == 1
        s.commit()
    assert db.row(a, "state") == ("cancelled",)
    assert db.row(b, "state") == ("queued",)


# ---- _honor_pending_cancel -----------------------------------------------------


def _claimed(db, **over):
    row = {
        "state": "running",
        "worker": "w",
        "started_at": T0,
        "signal": "cancel",
        "finished_at": None,
    }
    row.update(over)
    return db.add_job(**row)


_COLS = ("state", "finished_at", "worker", "started_at", "signal")


def test_honor_pending_cancel_cancels_only_a_cancel_signalled_row_in_state(db):
    hit = _claimed(db)
    preempt = _claimed(db, signal="preempt")
    no_signal = _claimed(db, signal=None)
    wrong_state = _claimed(db, state="queued")
    with db.session() as s:
        got = [
            _honor_pending_cancel(s, j, (JobState.ASSIGNED, JobState.RUNNING), now=NOW)
            for j in (hit, preempt, no_signal, wrong_state)
        ]
        s.commit()
    assert got == [1, 0, 0, 0]
    assert type(got[0]) is int
    assert db.row(hit, *_COLS) == ("cancelled", NOW, None, None, None)
    assert db.row(preempt, *_COLS) == ("running", None, "w", T0, "preempt")
    assert db.row(no_signal, *_COLS) == ("running", None, "w", T0, None)
    assert db.row(wrong_state, *_COLS) == ("queued", None, "w", T0, "cancel")


# ---- _requeue_or_honor_cancel --------------------------------------------------

_RQ = ("state", "worker", "started_at", "signal", "last_enqueued_at", "finished_at")


def _requeue(s, job_id, **kw):
    return _requeue_or_honor_cancel(
        s,
        job_id,
        (JobState.ASSIGNED, JobState.RUNNING),
        now=NOW,
        state=JobState.QUEUED.value,
        worker=None,
        started_at=None,
        **kw,
    )


def test_requeue_clears_a_non_cancel_signal_and_restarts_the_queue_clock(db):
    preempt = _claimed(db, signal="preempt", last_enqueued_at=T0)
    plain = _claimed(db, signal=None, last_enqueued_at=T0)
    with db.session() as s:
        got = (_requeue(s, preempt), _requeue(s, plain))
        s.commit()
    assert got == ("requeued", "requeued")
    assert db.row(preempt, *_RQ) == ("queued", None, None, None, NOW, None)
    assert db.row(plain, *_RQ) == ("queued", None, None, None, NOW, None)


def test_requeue_without_a_clock_reset_keeps_last_enqueued_at(db):
    kept = _claimed(db, signal="preempt", last_enqueued_at=T0)
    reset = _claimed(db, signal="preempt", last_enqueued_at=T0)
    with db.session() as s:
        got = (_requeue(s, kept, reset_queue_clock=False), _requeue(s, reset))
        s.commit()
    assert got == ("requeued", "requeued")
    assert db.row(kept, *_RQ) == ("queued", None, None, None, T0, None)
    assert db.row(reset, *_RQ) == ("queued", None, None, None, NOW, None)


def test_requeue_honours_a_pending_cancel_instead(db):
    cancel = _claimed(db, last_enqueued_at=T0)
    with db.session() as s:
        got = _requeue(s, cancel)
        s.commit()
    assert got == "cancelled"
    assert db.row(cancel, *_RQ) == ("cancelled", None, None, None, T0, NOW)


def test_requeue_of_a_row_that_left_the_expected_state_is_lost(db):
    gone = _claimed(db, state="completed", signal="preempt", last_enqueued_at=T0)
    ok = _claimed(db, signal="preempt", last_enqueued_at=T0)
    with db.session() as s:
        got = (_requeue(s, gone), _requeue(s, ok))
        s.commit()
    assert got == ("lost", "requeued")
    assert db.row(gone, *_RQ) == ("completed", "w", T0, "preempt", T0, None)


def test_requeue_does_not_drop_a_cancel_that_lands_after_the_honour_check(db, monkeypatch):
    """The requeue UPDATE re-checks `signal != 'cancel'` itself: a cancel stamped
    between the honour CAS and the requeue write must survive it."""
    import jobd.broker.state as state_mod

    raced = _claimed(db, signal=None, last_enqueued_at=T0)
    calm = _claimed(db, signal=None, last_enqueued_at=T0)
    real = state_mod._honor_pending_cancel

    def honour_then_cancel_lands(session, job_id, expected, *, now, fence=()):
        n = real(session, job_id, expected, now=now, fence=fence)
        if job_id == raced:
            from sqlalchemy import update

            from jobd.db import Job

            session.execute(update(Job).where(Job.id == raced).values(signal="cancel"))
        return n

    monkeypatch.setattr(state_mod, "_honor_pending_cancel", honour_then_cancel_lands)
    with db.session() as s:
        got = (_requeue(s, raced), _requeue(s, calm))
        s.commit()
    assert got == ("lost", "requeued")
    assert db.row(raced, *_RQ) == ("running", "w", T0, "cancel", T0, None)
    assert db.row(calm, *_RQ) == ("queued", None, None, None, NOW, None)


def test_requeue_passes_extra_values_through(db):
    j = _claimed(db, signal=None, reconcile_misses=3)
    with db.session() as s:
        assert _requeue(s, j, reconcile_misses=0) == "requeued"
        s.commit()
    assert db.row(j, "reconcile_misses", "state") == (0, "queued")


# ---- _land_late_completion / _resurrectable_orphan -----------------------------


@pytest.mark.parametrize("reason", ["worker_died", "worker_restarted"])
def test_late_completion_lands_on_a_worker_gone_orphan(db, reason):
    j = db.add_job(state="orphaned", termination_reason=reason, worker="w", finished_at=T0)
    with db.session() as s:
        got = _land_late_completion(s, j, state="completed", exit_code=0, finished_at=NOW)
        s.commit()
    assert got is True
    assert db.row(j, "state", "exit_code", "finished_at") == ("completed", 0, NOW)


@pytest.mark.parametrize(
    "state, reason",
    [
        ("orphaned", "worker_shutdown"),
        ("orphaned", None),
        ("cancelled", "worker_died"),
        ("running", None),
    ],
)
def test_late_completion_leaves_any_other_row(db, state, reason):
    j = db.add_job(state=state, termination_reason=reason, worker="w", finished_at=T0)
    ok = db.add_job(state="orphaned", termination_reason="worker_died", worker="w")
    with db.session() as s:
        got = _land_late_completion(s, j, state="completed", exit_code=0, finished_at=NOW)
        # Positive control: the same call lands on a resurrectable orphan.
        assert _land_late_completion(s, ok, state="completed", finished_at=NOW) is True
        s.commit()
    assert got is False
    assert db.row(j, "state", "exit_code", "termination_reason", "finished_at") == (
        state,
        None,
        reason,
        T0,
    )
    assert db.row(ok, "state") == ("completed",)


def test_late_completion_touches_only_the_named_job(db):
    a = db.add_job(state="orphaned", termination_reason="worker_died")
    b = db.add_job(state="orphaned", termination_reason="worker_died")
    with db.session() as s:
        assert _land_late_completion(s, a, state="completed") is True
        s.commit()
    assert (db.row(a, "state"), db.row(b, "state")) == (("completed",), ("orphaned",))


# ---- _arm_cancel_signal --------------------------------------------------------


@pytest.mark.parametrize(
    "state, reason",
    [
        ("running", None),
        ("assigned", None),
        ("orphaned", "worker_died"),
        ("orphaned", "worker_restarted"),
    ],
)
def test_arm_cancel_signal_on_a_job_whose_workload_may_run(db, state, reason):
    j = db.add_job(state=state, termination_reason=reason, signal=None)
    with db.session() as s:
        got = _arm_cancel_signal(s, j)
        s.commit()
    assert got is True
    assert db.row(j, "signal", "state", "termination_reason") == ("cancel", state, reason)


@pytest.mark.parametrize(
    "state, reason",
    [
        ("queued", None),
        ("completed", None),
        ("cancelled", None),
        ("orphaned", "worker_shutdown"),
        ("orphaned", None),
        ("failed", "worker_died"),
    ],
)
def test_arm_cancel_signal_leaves_a_row_that_cannot_run(db, state, reason):
    j = db.add_job(state=state, termination_reason=reason, signal="preempt")
    ok = db.add_job(state="running")
    with db.session() as s:
        got = _arm_cancel_signal(s, j)
        assert _arm_cancel_signal(s, ok) is True  # positive control
        s.commit()
    assert got is False
    assert db.row(j, "signal") == ("preempt",)
    assert db.row(ok, "signal") == ("cancel",)


def test_arm_cancel_signal_touches_only_the_named_job(db):
    a = db.add_job(state="running")
    b = db.add_job(state="running")
    with db.session() as s:
        assert _arm_cancel_signal(s, a) is True
        s.commit()
    assert (db.row(a, "signal"), db.row(b, "signal")) == (("cancel",), (None,))
