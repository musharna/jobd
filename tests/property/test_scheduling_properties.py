"""Property tests for `jobd.broker.scheduling`: each probe against a plain-Python
oracle over random job tables, on a real (in-memory) SQLite database.

The unit tests pin chosen rows; these draw the rows (states, workers, priorities,
signals, start times on and around the runtime floor, unicode host names,
slot counts) and check that the SQL each probe sends selects what its
docstring says. Where the docstring leaves a tie open (two candidates with the
same priority and start time), the oracle accepts any member of the tie.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from jobd.broker.constants import AUTO_PREEMPT_MIN_RUNTIME_SECONDS
from jobd.broker.scheduling import (
    _build_snapshots,
    _find_nonpreemptible_blocker,
    _find_preemptible_candidate,
    _serialization_warning,
)
from jobd.db import Job, Worker, init_db
from jobd.matcher import WorkerSnapshot, eligible_workers
from jobd.models import JobState

NOW = datetime(2026, 6, 7, 12, 0, 0)
IN_FLIGHT = {JobState.ASSIGNED.value, JobState.RUNNING.value}
PROPS = settings(
    max_examples=150,
    deadline=None,  # each example builds a schema
    suppress_health_check=[HealthCheck.too_slow],
)

hosts_st = st.lists(
    st.text(min_size=1, max_size=6).filter(lambda h: h not in ("any", "any-gpu")),
    min_size=1,
    max_size=3,
    unique=True,
)
# Start times on both sides of the runtime floor, the floor itself included.
_FLOOR = AUTO_PREEMPT_MIN_RUNTIME_SECONDS
started_st = st.one_of(
    st.none(),
    st.sampled_from([_FLOOR - 1, _FLOOR, _FLOOR + 1, 0, 3 * _FLOOR]).map(
        lambda s: NOW - timedelta(seconds=s)
    ),
    st.integers(min_value=-60, max_value=4 * _FLOOR).map(lambda s: NOW - timedelta(seconds=s)),
)


def _session() -> Session:
    engine = create_engine("sqlite://", poolclass=StaticPool)
    init_db(engine)
    return Session(engine, expire_on_commit=False)


def _snap(host: str) -> WorkerSnapshot:
    return WorkerSnapshot(
        host=host,
        host_aliases=[],
        free_vram_gb=0.0,
        unregistered_vram_gb=0.0,
        free_ram_gb=8.0,
        idle_cpus=4,
    )


@st.composite
def table_st(draw):
    """(fleet hosts, eligible subset in a drawn order, job rows as dicts)."""
    hosts = draw(hosts_st)
    elig = draw(
        st.permutations(hosts).flatmap(lambda p: st.integers(0, len(p)).map(lambda n: p[:n]))
    )
    jobs = draw(
        st.lists(
            st.fixed_dictionaries(
                {
                    # Weighted toward in-flight jobs on fleet hosts: the rows
                    # every probe is about, and the only ones that can collide.
                    "worker": st.one_of(
                        st.sampled_from(hosts),
                        st.sampled_from(hosts),
                        st.sampled_from([None, "elsewhere"]),
                    ),
                    "state": st.one_of(
                        st.sampled_from(sorted(IN_FLIGHT)),
                        st.sampled_from(sorted(IN_FLIGHT)),
                        st.sampled_from([s.value for s in JobState]),
                    ),
                    "preemptible": st.booleans(),
                    "priority": st.integers(min_value=-(2**31), max_value=2**31),
                    "signal": st.sampled_from([None, "preempt", "cancel"]),
                    "started_at": started_st,
                }
            ),
            max_size=12,
        )
    )
    return hosts, list(elig), jobs


def _insert(s: Session, jobs: list[dict]) -> list[Job]:
    rows = [Job(project="p", cmd_json='["true"]', cwd="/tmp", submitted_at=NOW, **j) for j in jobs]
    s.add_all(rows)
    s.commit()
    return rows


@PROPS
@given(table=table_st(), queued_priority=st.integers(min_value=-(2**31), max_value=2**31))
def test_preemptible_candidate_matches_its_oracle(table, queued_priority):
    _hosts, elig, jobs = table
    with _session() as s:
        rows = _insert(s, jobs)
        queued = Job(priority=queued_priority)
        got = _find_preemptible_candidate([_snap(h) for h in elig], queued, s, NOW)

    cutoff = NOW - timedelta(seconds=AUTO_PREEMPT_MIN_RUNTIME_SECONDS)
    ok = [
        r
        for r in rows
        if r.worker in elig
        and r.state in IN_FLIGHT
        and r.preemptible
        and r.priority < queued_priority
        and r.signal is None
        and r.started_at is not None
        and r.started_at <= cutoff
    ]
    if not ok:
        assert got is None
        return
    best = min((r.priority, r.started_at) for r in ok)
    assert got is not None
    assert got.id in {r.id for r in ok if (r.priority, r.started_at) == best}


@PROPS
@given(table=table_st())
def test_nonpreemptible_blocker_matches_its_oracle(table):
    _hosts, elig, jobs = table
    with _session() as s:
        rows = _insert(s, jobs)
        got = _find_nonpreemptible_blocker([_snap(h) for h in elig], s)

    expected: Job | None = None
    for h in elig:
        held = [r for r in rows if r.worker == h and r.state in IN_FLIGHT and not r.preemptible]
        if not held:
            expected = None
            break
        if expected is None:
            expected = min(held, key=lambda r: r.id)
    assert (got.id if got is not None else None) == (expected.id if expected is not None else None)


@PROPS
@given(
    table=table_st(),
    pin_index=st.integers(min_value=-1, max_value=2),
    slots=st.one_of(st.none(), st.integers(min_value=-3, max_value=5)),
)
def test_serialization_warning_matches_its_oracle(table, pin_index, slots):
    """The line appears iff exactly one worker is eligible and its in-flight
    jobs fill every slot it advertises (a missing or non-positive count is
    one), and it names the oldest of them."""
    hosts, _elig, jobs = table
    host_pin = "any" if pin_index < 0 or pin_index >= len(hosts) else hosts[pin_index]
    snapshots = [_snap(h) for h in hosts]
    with _session() as s:
        for h in hosts:
            s.add(Worker(host=h, last_heartbeat=NOW, max_concurrent=slots))
        rows = _insert(s, jobs)
        got = _serialization_warning(None, host_pin, snapshots, s, vram_gb=0.0)

    elig = eligible_workers(None, host_pin, snapshots, vram_gb=0.0)
    expected = None
    if len(elig) == 1:
        host = elig[0].host
        held = sorted(r.id for r in rows if r.worker == host and r.state in IN_FLIGHT)
        if held and len(held) >= max(1, slots or 1):
            expected = f"will queue behind job {held[0]} on {host}"
    assert got == expected


json_list_st = st.lists(st.text(max_size=8), max_size=4)


@PROPS
@given(
    workers=st.lists(
        st.fixed_dictionaries(
            {
                "host": st.text(min_size=1, max_size=8),
                "host_aliases": json_list_st,
                "tags": json_list_st,
                "mount_roots": json_list_st,
                "free_vram_gb": st.floats(allow_nan=False, allow_infinity=False, width=32),
                "unregistered_vram_gb": st.floats(allow_nan=False, allow_infinity=False, width=32),
                "free_ram_gb": st.floats(allow_nan=False, allow_infinity=False, width=32),
                "idle_cpus": st.integers(min_value=-(2**63), max_value=2**63 - 1),
                "arch": st.text(max_size=8),
                "os": st.text(max_size=8),
                "gpu": st.booleans(),
                "empty": st.sets(st.sampled_from(["host_aliases", "tags", "mount_roots"])),
            }
        ),
        max_size=5,
    )
)
def test_build_snapshots_is_a_field_for_field_copy(workers):
    """One snapshot per row, in row order; every scalar carried as is; each
    JSON column decoded, and the empty column (`""`) read as an empty list."""
    rows = []
    for w in workers:
        cols = {
            f"{name}_json": "" if name in w["empty"] else json.dumps(w[name])
            for name in ("host_aliases", "tags", "mount_roots")
        }
        scalars = {
            k: v for k, v in w.items() if k not in ("host_aliases", "tags", "mount_roots", "empty")
        }
        rows.append(Worker(last_heartbeat=NOW, **scalars, **cols))

    snaps = _build_snapshots(rows)

    assert len(snaps) == len(rows)
    for snap, w in zip(snaps, workers, strict=True):
        assert snap == WorkerSnapshot(
            host=w["host"],
            host_aliases=[] if "host_aliases" in w["empty"] else w["host_aliases"],
            free_vram_gb=w["free_vram_gb"],
            unregistered_vram_gb=w["unregistered_vram_gb"],
            free_ram_gb=w["free_ram_gb"],
            idle_cpus=w["idle_cpus"],
            arch=w["arch"],
            os=w["os"],
            gpu=w["gpu"],
            tags=[] if "tags" in w["empty"] else w["tags"],
            mount_roots=[] if "mount_roots" in w["empty"] else w["mount_roots"],
        )


def test_the_oracles_can_fail():
    """Positive and negative control for the harness itself: a table the
    probes must answer, and the same table with the answer moved, on the real
    database (so a probe that ignored its query would show here)."""
    with _session() as s:
        rows = _insert(
            s,
            [
                dict(
                    worker="w",
                    state="running",
                    preemptible=True,
                    priority=1,
                    signal=None,
                    started_at=NOW - timedelta(seconds=AUTO_PREEMPT_MIN_RUNTIME_SECONDS),
                ),
                dict(
                    worker="w",
                    state="running",
                    preemptible=True,
                    priority=1,
                    signal=None,
                    started_at=NOW - timedelta(seconds=AUTO_PREEMPT_MIN_RUNTIME_SECONDS - 1),
                ),
            ],
        )
        got = _find_preemptible_candidate([_snap("w")], Job(priority=2), s, NOW)
        assert got is not None and got.id == rows[0].id  # on the floor: eligible
        assert _find_preemptible_candidate([_snap("w")], Job(priority=1), s, NOW) is None
        assert _find_preemptible_candidate([_snap("v")], Job(priority=2), s, NOW) is None
        assert s.execute(select(Job.id)).scalars().all() == [r.id for r in rows]
