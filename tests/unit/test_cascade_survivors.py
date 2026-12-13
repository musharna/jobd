"""`_cascade_on_parent_terminal` and `_uncascade_on_parent_resurrect`, row by row.

The cascade cancels a failed parent's QUEUED default-policy descendants and
stamps each with `parent_failed: <pid> → <state>`; the un-cascade finds exactly
those stamps again and restores the rows. Each test builds a small DAG in a
real database, runs one helper, and compares the returned list and every
written column, so a frontier that pops in another order, a skipped `processed`
check, a widened warning match or a lost clock reset changes a value compared.

Times come from a frozen clock under a UTC+14 local zone (`state_rig`).
"""

from __future__ import annotations

import pytest
from sqlalchemy import update

import jobd.broker.state as state_mod
from jobd.broker.state import _cascade_on_parent_terminal, _uncascade_on_parent_resurrect
from jobd.db import Job

from .state_rig import FROZEN, T0, StateDB, freeze_state_clock

_COLS = ("state", "finished_at", "warning", "warning_at", "last_enqueued_at")


@pytest.fixture
def db(tmp_path) -> StateDB:
    return StateDB(tmp_path)


@pytest.fixture
def frozen(monkeypatch):
    yield from freeze_state_clock(monkeypatch)


def _cascade(db, parent_id):
    with db.session() as s:
        out = _cascade_on_parent_terminal(s, s.get(Job, parent_id))
        s.commit()
    return out


def _cancelled(pid, pstate):
    return ("cancelled", FROZEN, f"parent_failed: {pid} → {pstate}", FROZEN, None)


QUEUED = ("queued", None, None, None, None)

# ---- _cascade_on_parent_terminal ------------------------------------------------


@pytest.mark.parametrize(
    "state", ["failed", "cancelled", "orphaned", "preempted", "scheduling_timeout"]
)
def test_a_failed_side_parent_cancels_its_queued_default_policy_child(db, frozen, state):
    a = db.add_job(state=state)
    b = db.add_job(depends_on=[a], project="pb")
    assert _cascade(db, a) == [(b, "pb")]
    assert db.row(b, *_COLS) == _cancelled(a, state)


@pytest.mark.parametrize("state", ["completed", "running", "queued", "assigned"])
def test_any_other_parent_cascades_nothing(db, frozen, state):
    a = db.add_job(state=state)
    b = db.add_job(depends_on=[a])
    assert _cascade(db, a) == []
    assert db.row(b, *_COLS) == QUEUED
    # Positive control: the same child cascades once the parent fails.
    with db.engine.begin() as c:
        c.execute(update(Job).where(Job.id == a).values(state="failed"))
    assert _cascade(db, a) == [(b, "proj")]


def test_the_cascade_is_transitive_and_names_the_direct_parent(db, frozen):
    a = db.add_job(state="failed")
    b = db.add_job(depends_on=[a], project="pb")
    c = db.add_job(depends_on=[b], project="pc")
    d = db.add_job(depends_on=[c], project="pd")
    assert _cascade(db, a) == [(b, "pb"), (c, "pc"), (d, "pd")]
    assert db.row(b, *_COLS) == _cancelled(a, "failed")
    assert db.row(c, *_COLS) == _cancelled(b, "cancelled")
    assert db.row(d, *_COLS) == _cancelled(c, "cancelled")


def test_only_queued_default_policy_children_are_cancelled(db, frozen):
    a = db.add_job(state="failed")
    any_exit = db.add_job(depends_on=[a], depends_on_any_exit=True)
    running = db.add_job(state="running", depends_on=[a])
    unrelated = db.add_job(depends_on=[])
    null_deps = db.add_job(depends_on_json="")  # NOT NULL column: "" is its falsy value
    hit = db.add_job(depends_on=[a])
    assert _cascade(db, a) == [(hit, "proj")]
    assert db.row(any_exit, *_COLS) == QUEUED
    assert db.row(running, "state", "warning") == ("running", None)
    assert db.row(unrelated, *_COLS) == QUEUED
    assert db.row(null_deps, *_COLS) == QUEUED
    # The any-exit child's own default-policy child is not reached through it.
    assert db.row(hit, *_COLS) == _cancelled(a, "failed")


def test_a_diamond_cancels_each_job_once_and_keeps_walking(db, frozen):
    """A <- B, and D needs both A and B; E needs B. Walking A cancels B and D;
    walking B then meets D again (already processed) BEFORE E, and must go on
    to E rather than stop."""
    a = db.add_job(state="failed")
    b = db.add_job(depends_on=[a])
    d = db.add_job(depends_on=[a, b])
    e = db.add_job(depends_on=[b])
    got = _cascade(db, a)
    assert sorted(got) == sorted([(b, "proj"), (d, "proj"), (e, "proj")])
    assert len(got) == 3
    assert db.row(b, *_COLS) == _cancelled(a, "failed")
    assert db.row(d, *_COLS) == _cancelled(a, "failed")
    assert db.row(e, *_COLS) == _cancelled(b, "cancelled")


def test_a_fan_in_child_cancels_on_either_parent(db, frozen):
    ok = db.add_job(state="completed")
    bad = db.add_job(state="orphaned")
    child = db.add_job(depends_on=[ok, bad])
    assert _cascade(db, bad) == [(child, "proj")]
    assert db.row(child, *_COLS) == _cancelled(bad, "orphaned")


def test_a_child_that_left_queued_before_the_write_is_skipped_with_its_subtree(
    db, frozen, monkeypatch
):
    """The CAS on QUEUED loses to a user cancel landing after the snapshot: that
    child is not reported, keeps the user's row, and its own children are not
    walked through it. A sibling is the positive control."""
    a = db.add_job(state="failed")
    raced = db.add_job(depends_on=[a])
    raced_kid = db.add_job(depends_on=[raced])
    sibling = db.add_job(depends_on=[a])
    sibling_kid = db.add_job(depends_on=[sibling])
    real = state_mod._cas_state

    def user_cancel_first(session, job_id, expected, **values):
        if job_id == raced:
            session.execute(update(Job).where(Job.id == raced).values(state="cancelled"))
        return real(session, job_id, expected, **values)

    monkeypatch.setattr(state_mod, "_cas_state", user_cancel_first)
    got = _cascade(db, a)
    assert sorted(got) == sorted([(sibling, "proj"), (sibling_kid, "proj")])
    assert db.row(raced, "state", "warning") == ("cancelled", None)
    assert db.row(raced_kid, *_COLS) == QUEUED
    assert db.row(sibling_kid, *_COLS) == _cancelled(sibling, "cancelled")


# ---- _uncascade_on_parent_resurrect ---------------------------------------------


def _restore(db, parent_id):
    with db.session() as s:
        out = _uncascade_on_parent_resurrect(s, s.get(Job, parent_id))
        s.commit()
    return out


RESTORED = ("queued", None, None, None, FROZEN)


def _cascaded(db, pid, pstate, **kw):
    return db.add_job(
        state="cancelled",
        finished_at=T0,
        warning=f"parent_failed: {pid} → {pstate}",
        warning_at=T0,
        last_enqueued_at=T0,
        **kw,
    )


def test_a_round_trip_restores_what_the_cascade_cancelled(db, frozen):
    a = db.add_job(state="failed")
    b = db.add_job(depends_on=[a], last_enqueued_at=T0, project="pb")
    c = db.add_job(depends_on=[b], last_enqueued_at=T0, project="pc")
    _cascade(db, a)
    with db.engine.begin() as conn:
        conn.execute(update(Job).where(Job.id == a).values(state="running"))
    assert _restore(db, a) == [(b, "pb"), (c, "pc")]
    assert db.row(b, *_COLS) == RESTORED
    assert db.row(c, *_COLS) == RESTORED


def test_only_this_parents_stamp_is_undone(db, frozen):
    """Ids 1 and 12: the LIKE pattern `parent_failed: 1 → %` must not reach
    `parent_failed: 12 → …`, and a user cancel (no stamp) is never restored."""
    one = db.add_job(id=1, state="running")
    twelve = db.add_job(id=12, state="failed")
    mine = _cascaded(db, one, "orphaned", depends_on=[one])
    theirs = _cascaded(db, twelve, "failed", depends_on=[twelve])
    user = db.add_job(state="cancelled", finished_at=T0, depends_on=[one], last_enqueued_at=T0)
    requeued = db.add_job(
        state="queued", warning=f"parent_failed: {one} → orphaned", depends_on=[one]
    )
    assert _restore(db, one) == [(mine, "proj")]
    assert db.row(mine, *_COLS) == RESTORED
    assert db.row(theirs, *_COLS) == (
        "cancelled",
        T0,
        f"parent_failed: {twelve} → failed",
        T0,
        T0,
    )
    assert db.row(user, *_COLS) == ("cancelled", T0, None, None, T0)
    assert db.row(requeued, "state", "warning") == ("queued", f"parent_failed: {one} → orphaned")


def test_a_child_with_another_failed_parent_stays_cancelled(db, frozen):
    p = db.add_job(state="running")
    other_failed = db.add_job(state="failed")
    other_done = db.add_job(state="completed")
    other_queued = db.add_job(state="queued")
    stays = _cascaded(db, p, "orphaned", depends_on=[p, other_failed])
    back = _cascaded(db, p, "orphaned", depends_on=[other_done, p, other_queued])
    alone = _cascaded(db, p, "orphaned", depends_on=[p])
    stays_kid = _cascaded(db, stays, "cancelled", depends_on=[stays])
    got = _restore(db, p)
    assert sorted(got) == sorted([(back, "proj"), (alone, "proj")])
    assert db.row(stays, *_COLS) == ("cancelled", T0, f"parent_failed: {p} → orphaned", T0, T0)
    assert db.row(stays_kid, "state") == ("cancelled",)
    assert db.row(back, *_COLS) == RESTORED
    assert db.row(alone, *_COLS) == RESTORED


def test_a_still_failed_check_does_not_stop_the_walk(db, frozen):
    """The held child comes first among this parent's children; the next one
    must still be restored (`continue`, not `break`)."""
    p = db.add_job(state="running")
    failed = db.add_job(state="failed")
    held = _cascaded(db, p, "orphaned", depends_on=[p, failed])
    after = _cascaded(db, p, "orphaned", depends_on=[p])
    assert _restore(db, p) == [(after, "proj")]
    assert db.row(held, "state") == ("cancelled",)


def test_a_restore_that_loses_its_cas_is_not_reported_nor_walked(db, frozen, monkeypatch):
    p = db.add_job(state="running")
    raced = _cascaded(db, p, "orphaned", depends_on=[p])
    raced_kid = _cascaded(db, raced, "cancelled", depends_on=[raced])
    calm = _cascaded(db, p, "orphaned", depends_on=[p])
    calm_kid = _cascaded(db, calm, "cancelled", depends_on=[calm])
    real = state_mod._cas_state

    def pruned_first(session, job_id, expected, **values):
        if job_id == raced:
            session.execute(update(Job).where(Job.id == raced).values(state="failed"))
        return real(session, job_id, expected, **values)

    monkeypatch.setattr(state_mod, "_cas_state", pruned_first)
    got = _restore(db, p)
    assert sorted(got) == sorted([(calm, "proj"), (calm_kid, "proj")])
    assert db.row(raced_kid, "state") == ("cancelled",)
    assert db.row(calm_kid, *_COLS) == RESTORED


def test_nothing_to_restore_is_an_empty_list(db, frozen):
    p = db.add_job(state="running")
    assert _restore(db, p) == []
    kid = _cascaded(db, p, "orphaned", depends_on=[p])
    assert _restore(db, p) == [(kid, "proj")]


def test_a_stamped_child_with_an_empty_depends_list_is_restored(db, frozen):
    """`depends_on_json` is NOT NULL, so "" is the one falsy value a row holds:
    it reads as no other parents, and the child comes back."""
    p = db.add_job(state="running")
    kid = _cascaded(db, p, "orphaned", depends_on_json="")
    assert _restore(db, p) == [(kid, "proj")]
    assert db.row(kid, *_COLS) == RESTORED
