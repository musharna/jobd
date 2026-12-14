"""`jobd.broker.scheduling._current`: every sweep select reloads committed rows.

A whole-module mutation sweep of `jobd.broker.scheduling` (#189). The sweep's
race tests reach `_current` only through `sweep_once`; here the option it sets
is read directly, and a real SQLite session shows what it is for: a re-select
in a session that already holds the row sees what another connection
committed since, where a plain re-select hands back the stale copy.
"""

from __future__ import annotations

from sqlalchemy import select, update

from jobd.broker.scheduling import _current
from jobd.db import Job
from tests.unit.state_rig import StateDB


def test_current_sets_populate_existing_true_and_leaves_the_statement_alone():
    plain = select(Job).where(Job.id == 1)
    wrapped = _current(plain)
    assert wrapped.get_execution_options() == {"populate_existing": True}
    # Same SQL: only the load option differs.
    assert str(wrapped) == str(plain)
    # Generative: the caller's statement is not changed in place.
    assert plain.get_execution_options() == {}


def test_current_reselect_sees_a_commit_from_another_connection(tmp_path):
    db = StateDB(tmp_path)
    jid = db.add_job(priority=50, worker="w1")
    with db.session() as s:
        held = s.execute(select(Job).where(Job.id == jid)).scalar_one()
        assert held.priority == 50

        # Another connection commits between the sweep's phases.
        with db.session() as other:
            other.execute(update(Job).where(Job.id == jid).values(priority=7, worker="w2"))
            other.commit()

        # Control: a plain re-select returns the identity map's stale copy, so
        # this test can tell the two apart.
        stale = s.execute(select(Job).where(Job.id == jid)).scalar_one()
        assert (stale.priority, stale.worker) == (50, "w1")

        fresh = s.execute(_current(select(Job).where(Job.id == jid))).scalar_one()
        assert fresh is held  # same identity, attributes overwritten
        assert (fresh.priority, fresh.worker) == (7, "w2")
