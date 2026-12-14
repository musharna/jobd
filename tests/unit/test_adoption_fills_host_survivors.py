"""`adoption_fills_host`: whether a host's adopted job leaves it no slot.

The nightly mutation run (#189) left mutants of
`jobd.broker.adopt.x_adoption_fills_host` alive. Its callers' tests (the
`/next-job` long-poll) reached it with one adopted job on a one-slot worker,
so a slot count of 2, a worker row that is missing or says 0, a count that
lands exactly on the slots, an ASSIGNED job beside the adopted one, and
another host's or a finished adopted job could all change unseen.

Each case reads the exact boolean, beside the input that flips it, in the same
test. The worker row is an unsaved `Worker`: the function reads only its
`max_concurrent`.
"""

from __future__ import annotations

import json
from datetime import datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from jobd.broker.adopt import adoption_fills_host
from jobd.db import Job, Worker, init_db, migrate
from jobd.models import JobState

T0 = datetime(2026, 6, 1, 12, 0, 0)
RUNNING = JobState.RUNNING.value
ASSIGNED = JobState.ASSIGNED.value


@pytest.fixture
def session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/adopt.db", future=True)
    init_db(engine)
    migrate(engine)
    with sessionmaker(engine, future=True)() as s:
        yield s


def _add(session, host: str, state: str, *, adopted: bool) -> Job:
    job = Job(
        project="p",
        host_pin=host,
        priority=50,
        state=state,
        cmd_json=json.dumps(["python", "t.py"]),
        cwd="/w",
        worker=host,
        submitted_at=T0,
        started_at=T0,
        adopt_pid=4242 if adopted else None,
        adopt_start_ticks=1000 if adopted else None,
    )
    session.add(job)
    session.commit()
    return job


def _worker(slots: int | None) -> Worker:
    return Worker(host="w1", max_concurrent=slots)


def test_a_host_full_of_launched_jobs_but_no_adopted_one_is_left_to_the_worker(session):
    """The early return: without an adoption the worker alone enforces its
    slots, however many launched jobs the host already has."""
    _add(session, "w1", RUNNING, adopted=False)
    _add(session, "w1", RUNNING, adopted=False)
    assert adoption_fills_host(session, _worker(1), "w1") is False

    # Positive control: one adopted job on the same host, and it is full.
    _add(session, "w1", RUNNING, adopted=True)
    assert adoption_fills_host(session, _worker(3), "w1") is True


def test_the_host_is_full_when_its_jobs_reach_the_slots_exactly(session):
    _add(session, "w1", RUNNING, adopted=True)
    assert adoption_fills_host(session, _worker(2), "w1") is False

    # An ASSIGNED launch holds a slot as a RUNNING one does: 2 of 2.
    _add(session, "w1", ASSIGNED, adopted=False)
    assert adoption_fills_host(session, _worker(2), "w1") is True
    assert adoption_fills_host(session, _worker(3), "w1") is False


@pytest.mark.parametrize("worker", [None, _worker(0), _worker(None)], ids=["no-row", "0", "null"])
def test_a_host_with_no_slot_count_has_one_slot(session, worker):
    assert adoption_fills_host(session, worker, "w1") is False  # nothing adopted yet
    _add(session, "w1", RUNNING, adopted=True)
    assert adoption_fills_host(session, worker, "w1") is True


def test_only_this_host_s_in_flight_jobs_count(session):
    """Another host's adopted and launched jobs, and this host's finished or
    still-queued ones, take no slot here."""
    for state in (JobState.COMPLETED.value, JobState.ORPHANED.value):
        _add(session, "w1", state, adopted=True)
    _add(session, "w1", JobState.QUEUED.value, adopted=False)
    _add(session, "w2", RUNNING, adopted=True)
    _add(session, "w2", RUNNING, adopted=False)
    assert adoption_fills_host(session, _worker(1), "w1") is False

    _add(session, "w1", RUNNING, adopted=True)
    assert adoption_fills_host(session, _worker(2), "w1") is False  # 1 of 2
    assert adoption_fills_host(session, _worker(1), "w1") is True
    # w2's own count is its two jobs, not w1's.
    assert adoption_fills_host(session, _worker(2), "w2") is True
    assert adoption_fills_host(session, _worker(3), "w2") is False


@pytest.mark.parametrize("adopted_first", [True, False], ids=["adopted-first", "adopted-last"])
def test_adopted_and_launched_jobs_are_counted_apart_then_added(session, adopted_first):
    """Two groups, read whichever row SQLite meets first: a single group would
    carry one row's adopted flag for both and could read as "none adopted"."""
    order = [True, False] if adopted_first else [False, True]
    for adopted in order:
        _add(session, "w1", RUNNING, adopted=adopted)

    assert adoption_fills_host(session, _worker(2), "w1") is True
    assert adoption_fills_host(session, _worker(3), "w1") is False
