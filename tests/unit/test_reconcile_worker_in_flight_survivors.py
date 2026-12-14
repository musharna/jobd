"""`_reconcile_worker_in_flight` and `_resurrect_reported_orphans`, one heartbeat at a time.

Each test seeds claimed rows for a host, runs the reconcile once (or twice, for
the miss threshold) on a real database under a frozen clock in a UTC+14 zone,
commits, and compares the whole six-part return value and every column the
reconcile writes. A row that must be left alone sits beside each row that must
move, and rows whose handling ends in `continue` come before rows that must
still be handled, so a `continue` that became `break` leaves a row unmoved.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import update

import jobd.broker.state as state_mod
from jobd.broker.constants import RECONCILE_MIN_AGE_SECONDS
from jobd.broker.state import _reconcile_worker_in_flight, _resurrect_reported_orphans
from jobd.db import Job

from .state_rig import FROZEN, T0, StateDB, freeze_state_clock

OLD = FROZEN - timedelta(seconds=RECONCILE_MIN_AGE_SECONDS)  # exactly old enough
IDEM = '{"idempotent": true}'
EMPTY = ([], [], [], [], [], [])


@pytest.fixture
def db(tmp_path) -> StateDB:
    return StateDB(tmp_path)


@pytest.fixture
def frozen(monkeypatch):
    yield from freeze_state_clock(monkeypatch)


def _reconcile(db, reported, host="w"):
    with db.session() as s:
        out = _reconcile_worker_in_flight(s, host, set(reported))
        s.commit()
    return out


def _claimed(db, **over):
    row = {"state": "running", "worker": "w", "started_at": OLD, "worker_acked": True}
    row.update(over)
    return db.add_job(**row)


# ---- the jobs the worker reports -------------------------------------------------


def test_a_reported_job_clears_its_misses_and_is_acknowledged(db, frozen):
    a = _claimed(db, reconcile_misses=1, worker_acked=False, state="assigned")
    b = _claimed(db, reconcile_misses=0, worker_acked=True)
    assert _reconcile(db, {a, b}) == EMPTY
    assert db.row(a, "state", "reconcile_misses", "worker_acked") == ("assigned", 0, True)
    assert db.row(b, "state", "reconcile_misses", "worker_acked") == ("running", 0, True)


def test_a_reported_job_does_not_stop_the_pass(db, frozen):
    reported = _claimed(db)
    missing = _claimed(db, reconcile_misses=1)
    out = _reconcile(db, {reported})
    assert out[0] == [(missing, "proj")]
    assert db.row(missing, "state") == ("orphaned",)


# ---- the claim-age gate and the miss threshold -----------------------------------


def test_a_claim_younger_than_the_minimum_age_is_not_counted(db, frozen):
    young = _claimed(db, started_at=OLD + timedelta(microseconds=1))
    unstarted = _claimed(db, started_at=None, state="assigned")
    edge = _claimed(db)
    assert _reconcile(db, set()) == EMPTY
    assert db.row(young, "reconcile_misses", "state") == (0, "running")
    assert db.row(unstarted, "reconcile_misses", "state") == (0, "assigned")
    # Exactly the minimum age counts as a miss.
    assert db.row(edge, "reconcile_misses", "state") == (1, "running")


def test_one_miss_is_counted_and_the_second_acts(db, frozen):
    j = _claimed(db)
    null = _claimed(db, reconcile_misses=None)
    assert _reconcile(db, set()) == EMPTY
    assert db.row(j, "reconcile_misses", "state") == (1, "running")
    assert db.row(null, "reconcile_misses", "state") == (1, "running")
    out = _reconcile(db, set())
    assert out[0] == [(j, "proj"), (null, "proj")]
    assert db.row(j, "reconcile_misses", "state") == (2, "orphaned")


def test_only_this_hosts_claimed_rows_are_reconciled(db, frozen):
    other_host = _claimed(db, worker="x", reconcile_misses=1)
    queued = _claimed(db, state="queued", reconcile_misses=1)
    completed = _claimed(db, state="completed", reconcile_misses=1)
    mine = _claimed(db, reconcile_misses=1)
    out = _reconcile(db, set())
    assert out == ([(mine, "proj")], [(mine, "orphaned", [])], [], [], [], [])
    assert [db.row(j, "state", "reconcile_misses") for j in (other_host, queued, completed)] == [
        ("running", 1),
        ("queued", 1),
        ("completed", 1),
    ]


# ---- the dispositions ---------------------------------------------------------------

_RQ = ("state", "worker", "started_at", "reconcile_misses", "signal", "last_enqueued_at")


def test_an_idempotent_job_is_requeued(db, frozen):
    run = _claimed(
        db, requires_json=IDEM, reconcile_misses=1, signal="preempt", last_enqueued_at=T0
    )
    asg = _claimed(db, requires_json=IDEM, reconcile_misses=1, state="assigned")
    out = _reconcile(db, set())
    # The claimed rows come back in index order (state, then id): not asserted.
    assert out[:2] == ([], []) and out[3:] == ([], [], [])
    assert sorted(out[2]) == sorted([run, asg])
    assert db.row(run, *_RQ) == ("queued", None, None, 0, None, FROZEN)
    assert db.row(asg, *_RQ) == ("queued", None, None, 0, None, FROZEN)


def test_an_unacknowledged_assigned_job_is_requeued_and_an_acknowledged_one_orphaned(db, frozen):
    never = _claimed(db, state="assigned", worker_acked=False, reconcile_misses=1)
    acked = _claimed(db, state="assigned", worker_acked=True, reconcile_misses=1)
    unacked_running = _claimed(db, state="running", worker_acked=False, reconcile_misses=1)
    out = _reconcile(db, set())
    assert out == (
        [(acked, "proj"), (unacked_running, "proj")],
        [(acked, "orphaned", []), (unacked_running, "orphaned", [])],
        [never],
        [],
        [],
        [],
    )
    assert db.row(never, *_RQ) == ("queued", None, None, 0, None, FROZEN)


def test_an_orphan_keeps_its_signal_and_cascades(db, frozen):
    j = _claimed(db, reconcile_misses=1, signal="cancel", project="pj")
    kid = db.add_job(depends_on=[j], project="pk")
    out = _reconcile(db, set())
    assert out == ([(j, "pj")], [(j, "orphaned", [(kid, "pk")])], [], [], [], [])
    assert db.row(j, "state", "finished_at", "termination_reason", "signal", "worker") == (
        "orphaned",
        FROZEN,
        "worker_restarted",
        "cancel",
        "w",
    )
    assert db.row(kid, "state", "warning") == ("cancelled", f"parent_failed: {j} → orphaned")


def test_a_pending_cancel_on_a_requeue_is_honoured_and_cascades(db, frozen):
    lone = _claimed(db, requires_json=IDEM, reconcile_misses=1, signal="cancel", project="pl")
    parent = _claimed(
        db, state="assigned", worker_acked=False, reconcile_misses=1, signal="cancel", project="pp"
    )
    kid = db.add_job(depends_on=[parent], project="pk")
    out = _reconcile(db, set())
    assert out[:3] == ([], [(parent, "cancelled", [(kid, "pk")])], [])
    assert sorted(out[3]) == [(lone, "pl", "running"), (parent, "pp", "assigned")]
    assert out[4:] == ([], [])
    assert db.row(lone, "state", "finished_at", "worker", "signal") == (
        "cancelled",
        FROZEN,
        None,
        None,
    )
    assert db.row(kid, "state", "warning") == ("cancelled", f"parent_failed: {parent} → cancelled")


def test_a_row_that_left_its_state_before_the_write_is_not_recorded(db, frozen, monkeypatch):
    """Both writes are CAS on the state read: a /complete landing between the
    SELECT and the write wins, and the reconcile records nothing for that row."""
    raced_orphan = _claimed(db, reconcile_misses=1)
    raced_requeue = _claimed(db, reconcile_misses=1, requires_json=IDEM)
    calm = _claimed(db, reconcile_misses=1)
    kid = db.add_job(depends_on=[raced_orphan])
    real_cas = state_mod._cas_state
    real_honour = state_mod._honor_pending_cancel

    def complete_lands(session, job_id):
        session.execute(update(Job).where(Job.id == job_id).values(state="completed"))

    def cas(session, job_id, expected, **values):
        if job_id == raced_orphan:
            complete_lands(session, job_id)
        return real_cas(session, job_id, expected, **values)

    def honour(session, job_id, expected, *, now, fence=()):
        if job_id == raced_requeue:
            complete_lands(session, job_id)
        return real_honour(session, job_id, expected, now=now, fence=fence)

    monkeypatch.setattr(state_mod, "_cas_state", cas)
    monkeypatch.setattr(state_mod, "_honor_pending_cancel", honour)
    out = _reconcile(db, set())
    assert out == ([(calm, "proj")], [(calm, "orphaned", [])], [], [], [], [])
    assert db.row(raced_orphan, "state", "termination_reason") == ("completed", None)
    assert db.row(raced_requeue, "state", "worker") == ("completed", "w")
    assert db.row(kid, "state") == ("queued",)


# ---- the reverse direction ------------------------------------------------------------


def _orphan(db, reason="worker_died", **over):
    row = {
        "state": "orphaned",
        "termination_reason": reason,
        "worker": "w",
        "finished_at": T0,
        "reconcile_misses": 2,
        "started_at": T0,
        "signal": "cancel",
    }
    row.update(over)
    return db.add_job(**row)


_RES = ("state", "finished_at", "termination_reason", "reconcile_misses", "signal", "started_at")


def test_the_reconcile_resurrects_a_reported_orphan_and_restores_its_children(db, frozen):
    claimed = _claimed(db)
    o = _orphan(db, project="po")
    kid = db.add_job(
        state="cancelled",
        warning=f"parent_failed: {o} → orphaned",
        depends_on=[o],
        project="pk",
    )
    out = _reconcile(db, {claimed, o})
    assert out == ([], [], [], [], [(o, "po")], [(kid, "pk")])
    assert db.row(o, *_RES) == ("running", None, None, 0, "cancel", T0)
    assert db.row(kid, "state", "warning", "last_enqueued_at") == ("queued", None, FROZEN)


def test_resurrect_takes_only_reported_unclaimed_worker_gone_orphans_of_this_host(db, frozen):
    died = _orphan(db, "worker_died")
    restarted = _orphan(db, "worker_restarted")
    shutdown = _orphan(db, "worker_shutdown")
    elsewhere = _orphan(db, worker="x")
    cancelled = _orphan(db, state="cancelled")
    claimed = _orphan(db)
    unreported = _orphan(db)
    reported = {died, restarted, shutdown, elsewhere, cancelled, claimed}
    with db.session() as s:
        got = _resurrect_reported_orphans(s, "w", reported, {claimed})
        s.commit()
    assert got == ([(died, "proj"), (restarted, "proj")], [])
    for j in (shutdown, elsewhere, cancelled, claimed, unreported):
        assert db.row(j, "finished_at", "reconcile_misses") == (T0, 2), j
    assert db.row(died, *_RES) == ("running", None, None, 0, "cancel", T0)


def test_resurrect_with_nothing_unclaimed_reads_nothing(db, frozen):
    o = _orphan(db)
    with db.session() as s:
        assert _resurrect_reported_orphans(s, "w", {o}, {o}) == ([], [])
        assert _resurrect_reported_orphans(s, "w", set(), set()) == ([], [])
        assert _resurrect_reported_orphans(s, "w", {o}, set()) == ([(o, "proj")], [])


def test_a_resurrect_that_loses_its_cas_is_skipped(db, frozen, monkeypatch):
    raced = _orphan(db)
    calm = _orphan(db)
    real = state_mod._cas_state

    def cancel_lands(session, job_id, expected, **values):
        if job_id == raced:
            session.execute(update(Job).where(Job.id == raced).values(state="cancelled"))
        return real(session, job_id, expected, **values)

    monkeypatch.setattr(state_mod, "_cas_state", cancel_lands)
    with db.session() as s:
        got = _resurrect_reported_orphans(s, "w", {raced, calm}, set())
        s.commit()
    assert got == ([(calm, "proj")], [])
    assert db.row(raced, "state") == ("cancelled",)
