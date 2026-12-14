"""`jobd.broker.scheduling._find_preemptible_candidate`: which running job the
sweep's auto-preempt displaces for a higher-priority queued one.

A whole-module mutation sweep of `jobd.broker.scheduling` (#189). The sweep
tests reached this probe with one candidate that met every condition by a
margin, so no filter was ever the only thing between a wrong row and the
answer, the runtime floor was never hit exactly, and nothing read how many
rows the query asks for. Here each filter gets a DECOY: a row that fails
only that filter and would otherwise sort first (priority 1), beside a
VALID row (priority 5) that must be returned. Dropping the filter returns the
decoy; a filter that matches nothing returns None. Runs on a real SQLite
database.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import event

from jobd.broker.constants import AUTO_PREEMPT_MIN_RUNTIME_SECONDS
from jobd.broker.scheduling import _find_preemptible_candidate
from jobd.matcher import WorkerSnapshot
from tests.unit.state_rig import StateDB

NOW = datetime(2026, 6, 7, 8, 9, 10, 500000)
CUTOFF = NOW - timedelta(seconds=AUTO_PREEMPT_MIN_RUNTIME_SECONDS)
OLD = CUTOFF - timedelta(minutes=10)


def _ws(host: str) -> WorkerSnapshot:
    return WorkerSnapshot(
        host=host,
        host_aliases=[],
        free_vram_gb=0.0,
        unregistered_vram_gb=0.0,
        free_ram_gb=0.0,
        idle_cpus=0,
    )


def _queued(priority: int = 10) -> SimpleNamespace:
    # The probe reads only `.priority` off the queued job.
    return SimpleNamespace(priority=priority)


@pytest.fixture
def db(tmp_path):
    return StateDB(tmp_path)


def _running(db: StateDB, **over) -> int:
    row = {
        "worker": "a",
        "state": "running",
        "preemptible": True,
        "priority": 5,
        "signal": None,
        "started_at": OLD,
    }
    row.update(over)
    return db.add_job(**row)


def _find(db: StateDB, hosts=("a",), queued_priority: int = 10):
    with db.session() as s:
        got = _find_preemptible_candidate([_ws(h) for h in hosts], _queued(queued_priority), s, NOW)
        return None if got is None else got.id


def test_the_valid_candidate_alone_is_returned(db):
    jid = _running(db)
    assert _find(db) == jid


def test_no_eligible_worker_means_no_candidate_even_with_one_running(db):
    _running(db)
    assert _find(db, hosts=()) is None
    assert _find(db, hosts=("a",)) is not None  # positive control


@pytest.mark.parametrize(
    "decoy",
    [
        pytest.param({"worker": "elsewhere"}, id="on-a-worker-not-eligible"),
        pytest.param({"state": "queued"}, id="queued"),
        pytest.param({"state": "completed"}, id="completed"),
        pytest.param({"state": "preempted"}, id="preempted"),
        pytest.param({"preemptible": False}, id="not-preemptible"),
        pytest.param({"signal": "SIGTERM"}, id="already-signalled"),
        pytest.param({"started_at": None}, id="never-started"),
        pytest.param(
            {"started_at": CUTOFF + timedelta(microseconds=1)}, id="started-inside-the-floor"
        ),
    ],
)
def test_a_decoy_failing_one_filter_loses_to_the_valid_candidate(db, decoy):
    """The decoy sorts first (priority 1, started earliest) on every key but
    the one filter it fails, so a dropped or inverted filter returns it."""
    decoy = dict(decoy)  # the parametrize dict is shared across runs in one process
    started = decoy.pop("started_at", OLD - timedelta(hours=1))
    decoy_id = _running(db, priority=1, started_at=started, **decoy)
    valid_id = _running(db, priority=5)
    assert _find(db) == valid_id
    assert decoy_id != valid_id


@pytest.mark.parametrize("state", ["assigned", "running"])
def test_both_in_flight_states_are_candidates(db, state):
    jid = _running(db, state=state)
    assert _find(db) == jid


def test_candidates_on_every_eligible_worker_are_considered(db):
    on_b = _running(db, worker="b", priority=2)
    _running(db, worker="a", priority=3)
    assert _find(db, hosts=("a", "b")) == on_b
    assert _find(db, hosts=("a",)) != on_b


def test_priority_must_be_strictly_below_the_queued_job(db):
    equal = _running(db, priority=10)
    _running(db, priority=11)
    assert _find(db, queued_priority=10) is None
    # Positive control: one point higher and the equal-priority row qualifies.
    assert _find(db, queued_priority=11) == equal


def test_the_runtime_floor_is_inclusive_to_the_microsecond(db):
    """started_at == now - AUTO_PREEMPT_MIN_RUNTIME_SECONDS qualifies; one
    microsecond later does not."""
    late = _running(db, priority=1, started_at=CUTOFF + timedelta(microseconds=1))
    at_floor = _running(db, priority=2, started_at=CUTOFF)
    assert _find(db) == at_floor
    assert late != at_floor


def test_a_job_started_inside_the_floor_is_never_a_candidate(db):
    _running(db, started_at=NOW - timedelta(seconds=1))
    assert _find(db) is None
    ok = _running(db, started_at=OLD)
    assert _find(db) == ok  # positive control


def test_the_lowest_priority_wins_over_the_longest_running(db):
    _running(db, priority=4, started_at=OLD - timedelta(hours=5))
    lowest = _running(db, priority=2, started_at=OLD)
    _running(db, priority=3, started_at=OLD - timedelta(hours=9))
    assert _find(db) == lowest


def test_at_equal_priority_the_longest_running_wins(db):
    # Inserted newest-started first, so row order (and the priority index's
    # tie order) disagrees with started_at order.
    _running(db, priority=3, started_at=OLD)
    _running(db, priority=3, started_at=OLD - timedelta(hours=2))
    oldest = _running(db, priority=3, started_at=OLD - timedelta(hours=3))
    _running(db, priority=3, started_at=OLD - timedelta(hours=1))
    assert _find(db) == oldest


def test_the_query_asks_the_database_for_one_row(db):
    """The probe wants the single best candidate; the database is asked for
    exactly one row (LIMIT 1), not every matching row."""
    for p in (1, 2, 3):
        _running(db, priority=p)
    sent: list[tuple[str, tuple]] = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            sent.append((statement, tuple(parameters)))

    event.listen(db.engine, "before_cursor_execute", record)
    try:
        assert _find(db) is not None
    finally:
        event.remove(db.engine, "before_cursor_execute", record)
    assert len(sent) == 1
    sql, params = sent[0]
    assert sql.rstrip().endswith("LIMIT ? OFFSET ?")
    assert params[-2:] == (1, 0)
