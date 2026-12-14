"""`_deps_satisfied`, `_deps_satisfied_bulk`, `_unsettled_orphans`: the dispatch gate.

Every case returns an exact id set (or bool) from one call over a real
database, with a job that must pass beside one that must not, so a loop exit
that changes (`break`/`continue`), a policy read from the wrong job, or an
orphan wrongly counted (un)settled shows as an id that moved.

The clock is frozen (`state_rig.FrozenDatetime`) under a UTC+14 local zone, so
the settle window is hit to the microsecond and a "local now" is 14 h off.
"""

from __future__ import annotations

from datetime import UTC, timedelta, timezone

import pytest

import jobd.broker.state as state_mod
from jobd.broker.state import _deps_satisfied, _deps_satisfied_bulk, _unsettled_orphans

from .state_rig import FROZEN, StateDB, freeze_state_clock

US = timedelta(microseconds=1)


@pytest.fixture
def db(tmp_path) -> StateDB:
    return StateDB(tmp_path)


@pytest.fixture
def frozen(monkeypatch):
    yield from freeze_state_clock(monkeypatch)


def _jobs(db, *ids):
    with db.session() as s:
        return [s.get(state_mod.Job, i) for i in ids]


def _bulk(db, *ids) -> set[int]:
    with db.session() as s:
        jobs = [s.get(state_mod.Job, i) for i in ids]
        return _deps_satisfied_bulk(jobs, s)


# ---- _deps_satisfied_bulk: default policy ---------------------------------------


def test_no_jobs_is_an_empty_set(db):
    with db.session() as s:
        got = _deps_satisfied_bulk([], s)
    assert got == set() and isinstance(got, set)


def test_default_policy_needs_every_parent_completed(db, frozen):
    done = db.add_job(state="completed")
    done2 = db.add_job(state="completed")
    failed = db.add_job(state="failed")
    running = db.add_job(state="running")
    pruned = 999_999  # no such row: a parent removed by retention
    free = db.add_job()
    # `depends_on_json` is NOT NULL; "" is the falsy value a row can hold.
    free_null = db.add_job(depends_on_json="")
    ok = db.add_job(depends_on=[done])
    ok_two = db.add_job(depends_on=[done, done2])
    ok_pruned = db.add_job(depends_on=[pruned])
    ok_pruned_first = db.add_job(depends_on=[pruned, done])
    blocked_failed = db.add_job(depends_on=[failed])
    blocked_running = db.add_job(depends_on=[running])
    blocked_second = db.add_job(depends_on=[done, running])
    blocked_after_pruned = db.add_job(depends_on=[pruned, running])
    got = _bulk(
        db,
        free,
        free_null,
        ok,
        ok_two,
        ok_pruned,
        ok_pruned_first,
        blocked_failed,
        blocked_running,
        blocked_second,
        blocked_after_pruned,
    )
    assert got == {free, free_null, ok, ok_two, ok_pruned, ok_pruned_first}


def test_a_blocked_dep_alone_blocks(db, frozen):
    """One job, one non-terminal parent: nothing after the `break` can rescue it."""
    running = db.add_job(state="running")
    child = db.add_job(depends_on=[running])
    assert _bulk(db, child) == set()
    other = db.add_job(depends_on=[])
    assert _bulk(db, other) == {other}  # positive control


def test_a_pruned_parent_alone_passes(db, frozen):
    child = db.add_job(depends_on=[424242])
    assert _bulk(db, child) == {child}
    running = db.add_job(state="running")
    assert _bulk(db, db.add_job(depends_on=[424242, running])) == set()


# ---- _deps_satisfied_bulk: any-exit policy and unsettled orphans -------------------


def _orphan(db, reason, *, age, worker="w"):
    return db.add_job(
        state="orphaned", termination_reason=reason, worker=worker, finished_at=FROZEN - age
    )


def test_any_exit_takes_any_terminal_but_an_unsettled_worker_gone_orphan(db, frozen, monkeypatch):
    monkeypatch.setenv("JOBD_ORPHAN_SETTLE_S", "100")
    db.add_worker("w", FROZEN - timedelta(hours=1))
    failed = db.add_job(state="failed", worker="w", finished_at=FROZEN)
    completed = db.add_job(state="completed", worker="w", finished_at=FROZEN)
    wall = _orphan(db, "wall_clock_exceeded", age=timedelta(0))
    died = _orphan(db, "worker_died", age=timedelta(0))
    restarted = _orphan(db, "worker_restarted", age=timedelta(0))
    settled = _orphan(db, "worker_died", age=timedelta(seconds=100))
    running = db.add_job(state="running", worker="w")

    def any_exit(parent):
        return db.add_job(depends_on=[parent], depends_on_any_exit=True)

    kids = {p: any_exit(p) for p in (failed, completed, wall, died, restarted, settled, running)}
    # A default-policy child of the completed parent, in the same batch.
    plain = db.add_job(depends_on=[completed])
    plain_failed = db.add_job(depends_on=[failed])
    got = _bulk(db, *kids.values(), plain, plain_failed)
    assert got == {kids[failed], kids[completed], kids[wall], kids[settled], plain}


def test_only_worker_gone_orphans_are_checked_for_settling(db, frozen, monkeypatch):
    """A fresh failed parent and a fresh wall-clock orphan, each on a worker that has
    not heartbeated since: were they handed to `_unsettled_orphans` they would read
    as unsettled. A fresh worker_died orphan in the batch makes the check run."""
    monkeypatch.setenv("JOBD_ORPHAN_SETTLE_S", "100")
    db.add_worker("w", FROZEN - timedelta(hours=1))
    failed = db.add_job(
        state="failed", termination_reason="worker_died", worker="w", finished_at=FROZEN
    )
    wall = _orphan(db, "wall_clock_exceeded", age=timedelta(0))
    died = _orphan(db, "worker_died", age=timedelta(0))
    a = db.add_job(depends_on=[failed], depends_on_any_exit=True)
    b = db.add_job(depends_on=[wall], depends_on_any_exit=True)
    c = db.add_job(depends_on=[died], depends_on_any_exit=True)
    assert _bulk(db, a, b, c) == {a, b}


def test_the_any_exit_unsettled_check_is_per_job(db, frozen, monkeypatch):
    """A default-policy child with a completed parent and an any-exit child sharing
    an unsettled orphan in one batch: only the any-exit job is held by the orphan."""
    monkeypatch.setenv("JOBD_ORPHAN_SETTLE_S", "100")
    db.add_worker("w", FROZEN - timedelta(hours=1))
    died = _orphan(db, "worker_died", age=timedelta(0))
    done = db.add_job(state="completed")
    held = db.add_job(depends_on=[died], depends_on_any_exit=True)
    free = db.add_job(depends_on=[done], depends_on_any_exit=True)
    plain = db.add_job(depends_on=[done])
    assert _bulk(db, held, free, plain) == {free, plain}


def test_deps_satisfied_is_the_single_job_answer(db, frozen):
    done = db.add_job(state="completed")
    failed = db.add_job(state="failed")
    ok, blocked = db.add_job(depends_on=[done]), db.add_job(depends_on=[failed])
    with db.session() as s:
        got = (
            _deps_satisfied(s.get(state_mod.Job, ok), s),
            _deps_satisfied(s.get(state_mod.Job, blocked), s),
        )
    assert got == (True, False)


# ---- _unsettled_orphans -----------------------------------------------------------


def _rows(*specs):
    """(id, finished_at, worker) -> the 5-tuples the caller selects."""
    return [(i, "orphaned", "worker_died", fin, w) for i, fin, w in specs]


def _unsettled(db, rows):
    with db.session() as s:
        return _unsettled_orphans(s, rows)


def test_the_settle_window_is_hit_to_the_microsecond(db, frozen, monkeypatch):
    monkeypatch.setenv("JOBD_ORPHAN_SETTLE_S", "100")
    rows = _rows(
        (1, FROZEN - timedelta(seconds=100), None),
        (2, FROZEN - timedelta(seconds=100) + US, None),
        (3, None, None),
        (4, FROZEN, None),
    )
    got = _unsettled(db, rows)
    assert got == {2, 4} and isinstance(got, set)


def test_an_unset_window_is_the_default_and_an_unparseable_one_is_refused(db, frozen, monkeypatch):
    default = timedelta(seconds=state_mod.ORPHAN_SETTLE_S_DEFAULT)
    rows = _rows((1, FROZEN - default, None), (2, FROZEN - default + US, None))
    monkeypatch.setenv("JOBD_ORPHAN_SETTLE_S", "soon")
    with pytest.raises(ValueError, match="^JOBD_ORPHAN_SETTLE_S='soon' is not a number"):
        _unsettled(db, rows)
    monkeypatch.delenv("JOBD_ORPHAN_SETTLE_S")
    assert _unsettled(db, rows) == {2}
    monkeypatch.setenv("JOBD_ORPHAN_SETTLE_S", "1e9")  # positive control: the knob is read
    assert _unsettled(db, rows) == {1, 2}


def test_a_heartbeat_strictly_after_the_orphan_settles_it(db, frozen, monkeypatch):
    monkeypatch.setenv("JOBD_ORPHAN_SETTLE_S", "100")
    fin = FROZEN - timedelta(seconds=10)
    db.add_worker("after", fin + US)
    db.add_worker("equal", fin)
    db.add_worker("before", fin - US)
    rows = _rows(
        (1, fin, "after"),
        (2, fin, "equal"),
        (3, fin, "before"),
        (4, fin, "never-seen"),
        (5, fin, None),
        (6, fin, ""),
    )
    assert _unsettled(db, rows) == {2, 3, 4, 5, 6}


def test_aware_times_are_compared_as_utc(db, frozen, monkeypatch):
    """A finished_at carrying a zone is the same instant as its naive UTC form."""
    monkeypatch.setenv("JOBD_ORPHAN_SETTLE_S", "100")
    plus5 = timezone(timedelta(hours=5))
    edge = (FROZEN - timedelta(seconds=100)).replace(tzinfo=UTC).astimezone(plus5)
    rows = [
        (1, "orphaned", "worker_died", edge, None),
        (2, "orphaned", "worker_died", edge + US, None),
    ]
    assert _unsettled(db, rows) == {2}


def test_no_rows_is_an_empty_set(db, frozen):
    got = _unsettled(db, [])
    assert got == set() and isinstance(got, set)
