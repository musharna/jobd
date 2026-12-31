"""`adopted_jobs_for_host`: the adopted jobs a heartbeat response carries.

The nightly mutation run (#189) left mutants of
`jobd.broker.adopt.x_adopted_jobs_for_host` alive. Its callers' tests (the
`/heartbeat` response) had one adopted job on one host and nothing else, so
dropping any one of the three filters (this host, adopted, RUNNING) left the
result the same, and the payload was never read as the JSON a worker gets.

Here the host carries every kind of row the query must leave out beside the
two it must return, and each returned row is compared whole, as JSON.
"""

from __future__ import annotations

import json
from datetime import datetime

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from jobd.broker.adopt import adopted_jobs_for_host
from jobd.db import Job, init_db, migrate
from jobd.models import JobState

T0 = datetime(2026, 6, 1, 12, 0, 0)  # naive, as SQLite hands DateTime back


@pytest.fixture
def session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/adopt.db", future=True)
    init_db(engine)
    migrate(engine)
    with sessionmaker(engine, future=True)() as s:
        yield s


def _add(session, host: str, state: str, pid: int | None) -> int:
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
        adopt_pid=pid,
        adopt_start_ticks=None if pid is None else pid * 10,
    )
    session.add(job)
    session.commit()
    return job.id


def _expected(job_id: int, pid: int) -> dict:
    """The `/next-job` shape of an adopted job, as JSON: every field."""
    return {
        "id": job_id,
        "project": "p",
        "project_label": None,
        "profile": None,
        "host_pin": "w1",
        "priority": 50,
        "state": "running",
        "cmd": ["python", "t.py"],
        "cwd": "/w",
        "preemptible": False,
        "worker": "w1",
        "submitted_at": "2026-06-01T12:00:00+00:00",
        "started_at": "2026-06-01T12:00:00+00:00",
        "finished_at": None,
        "exit_code": None,
        "vram_gb": 0.0,
        "ram_gb": 0.0,
        "cpus": 1,
        "env": {},
        "requires": None,
        "warning": None,
        "depends_on": [],
        "depends_on_any_exit": False,
        "session_id": None,
        "fast_path": False,
        "max_wall_s": None,
        "idle_timeout_s": None,
        "checkpoint_grace_s": None,
        "scheduling_timeout_s": None,
        "attempt": 0,
        "max_retries": 0,
        "retry_delay_s": 0,
        "dispatch_seq": 0,
        "not_before": None,
        "termination_reason": None,
        "peak_vram_gb": None,
        "peak_vram_method": None,
        "peak_ram_gb": None,
        "vram_history": None,
        "ram_history": None,
        "signal": None,
        "adopt_pid": pid,
        "adopt_start_ticks": pid * 10,
        "array_id": None,
        "array_index": None,
        "array_size": None,
        "eta_p50_s": None,
        "eta_p90_s": None,
        "eta_remaining_p50_s": None,
        "eta_remaining_p90_s": None,
        "eta_start_p50_s": None,
        "eta_basis": None,
        "eta_clipped": False,
        "submitted_via": None,
    }


def test_only_this_host_s_running_adopted_jobs_are_offered_as_json(session):
    # Left out: another host's adoption, a launched job here, and adoptions
    # here that are no longer running (orphaned as worker_died, or finished).
    _add(session, "w2", JobState.RUNNING.value, 7)
    _add(session, "w1", JobState.RUNNING.value, None)
    _add(session, "w1", JobState.ORPHANED.value, 8)
    _add(session, "w1", JobState.COMPLETED.value, 9)
    assert adopted_jobs_for_host(session, "w1") == []

    # Positive control: two running adoptions on w1 are both offered.
    a = _add(session, "w1", JobState.RUNNING.value, 11)
    b = _add(session, "w1", JobState.RUNNING.value, 12)
    offered = adopted_jobs_for_host(session, "w1")

    assert sorted(offered, key=lambda j: j["id"]) == [_expected(a, 11), _expected(b, 12)]
    # JSON-native, as `mode="json"` makes it: `state` is a plain str, not the
    # JobState enum that compares equal to it, and no datetime is left.
    assert _non_json(offered) == []


_JSON_TYPES = (dict, list, str, int, float, bool, type(None))


def _non_json(value, path="$") -> list[str]:
    """Every value under `value` whose exact type is not a JSON type."""
    if type(value) not in _JSON_TYPES:
        return [f"{path}: {type(value).__name__}"]
    if type(value) is dict:
        return [bad for k, v in value.items() for bad in _non_json(v, f"{path}.{k}")]
    if type(value) is list:
        return [bad for i, v in enumerate(value) for bad in _non_json(v, f"{path}[{i}]")]
    return []


def test_the_json_check_sees_an_enum_that_equals_its_string():
    """Control for `_non_json`: a python-mode dump is caught, a json one is not."""
    from jobd.broker.jobinfo import _to_info

    row = Job(
        id=1,
        project="p",
        host_pin="w1",
        priority=50,
        state=JobState.RUNNING.value,
        cmd_json="[]",
        cwd="/w",
        submitted_at=T0,
        # An unsaved row has no column defaults: give the non-null ones.
        preemptible=False,
        vram_gb=0.0,
        ram_gb=0.0,
        cpus=1,
        depends_on_any_exit=False,
    )
    assert _non_json(_to_info(row).model_dump()) == ["$.state: JobState"]
    assert _non_json(_to_info(row).model_dump(mode="json")) == []
