"""Property tests for `jobd.broker.adopt` (docs/adoption.md).

Each property compares the module with a small model of what the docs promise,
over generated inputs, instead of with hand-picked cases:

1. `adoption_fills_host` is true exactly when the host has an adopted job among
   its ASSIGNED/RUNNING jobs and those jobs fill its slots (a missing worker row
   or a slot count of 0 means one slot).
2. `adopted_jobs_for_host` lists exactly the host's RUNNING adopted jobs, each in
   the shape the worker reads (a valid `JobInfo` carrying the pid and ticks).
3. Over any sequence of `/adopt` calls and process exits, one process (host, pid,
   start ticks) is never RUNNING as two jobs; each call is refused (404 no such
   worker; 409 no adopt tag, worker not online, or a duplicate) or accepted
   exactly as the model says, and every accepted call and nothing else
   emits `job_adopted`. The heartbeat's `adopted` list follows the same model.
4. The command and cwd, which are labels read from /proc, are stored and handed
   back to the worker verbatim, whatever Unicode they hold.

Each property has both outcomes in its domain (refusals beside acceptances,
true beside false), so a module that always answered one way fails it.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import delete, select, update

from jobd.app import build_app
from jobd.broker.adopt import adopted_jobs_for_host, adoption_fills_host
from jobd.db import Job, Worker
from jobd.events import EVENTS_FILENAME
from jobd.models import JobInfo, JobState
from jobd.procident import ADOPT_WORKER_TAG

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=80,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

T0 = datetime(2026, 6, 1, 12, 0, 0)
STATES = [s.value for s in JobState]
IN_FLIGHT = {JobState.ASSIGNED.value, JobState.RUNNING.value}
HOSTS = ["w1", "w2"]
# Text a real /proc argv or cwd can carry once decoded: anything but NUL (the
# kernel's separator) and lone surrogates (the CLI decodes with "replace").
LABEL = st.text(
    alphabet=st.characters(exclude_categories=["Cs"], exclude_characters="\x00"),
    max_size=24,
)


@pytest.fixture
def rig(tmp_path):
    """One real broker (FastAPI app + SQLite file) per test; each example starts
    from an empty jobs table. Workers: w1 and w2 advertise adoption, w4
    is online without the tag, w5 has the tag but is stale, w3 is not
    registered at all."""
    root = tmp_path
    projects = root / "projects.yaml"
    projects.write_text("projects:\n  project-a:\n    priority: 55\n")
    profiles = root / "profiles.yaml"
    profiles.write_text("profiles: {}\n")
    classifier = root / "classifier.yaml"
    classifier.write_text("rules: []\n")
    app = build_app(
        db_url=f"sqlite:///{root}/jobd.db",
        projects_path=projects,
        profiles_path=profiles,
        classifier_path=classifier,
        logs_path=root / "logs",
    )
    client = TestClient(app)
    for host, tags in (
        ("w1", [ADOPT_WORKER_TAG]),
        ("w2", [ADOPT_WORKER_TAG]),
        ("w4", []),
        ("w5", [ADOPT_WORKER_TAG]),
    ):
        r = client.post("/heartbeat", json=_hb(host, tags))
        assert r.status_code == 200, r.text
    with app.state.SessionLocal() as s:
        s.execute(update(Worker).where(Worker.host == "w5").values(state="stale"))
        s.commit()
    return client, root / "logs"


def _hb(host: str, tags: list[str]) -> dict:
    return {
        "host": host,
        "free_vram_gb": 0,
        "unregistered_vram_gb": 0,
        "free_ram_gb": 8,
        "idle_cpus": 4,
        "tags": tags,
    }


def _reset(client) -> None:
    with client.app.state.SessionLocal() as s:
        s.execute(delete(Job))
        s.commit()


def _adopted_events(logs_dir: Path) -> list[dict]:
    path = logs_dir / EVENTS_FILENAME
    if not path.exists():
        return []
    lines = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return [e for e in lines if e["event"] == "job_adopted"]


def _add_row(session, *, host: str, state: str, adopted: bool, pid=4242, ticks=1000) -> Job:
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
        adopt_pid=pid if adopted else None,
        adopt_start_ticks=ticks if adopted else None,
    )
    session.add(job)
    return job


ROWS = st.lists(
    st.tuples(st.sampled_from(HOSTS), st.sampled_from(STATES), st.booleans()),
    max_size=8,
)


@PROPS
@given(
    rows=ROWS,
    has_worker=st.booleans(),
    max_concurrent=st.none() | st.integers(min_value=0, max_value=4),
)
def test_fills_host_matches_the_slot_model(rig, rows, has_worker, max_concurrent):
    client, _ = rig
    _reset(client)
    with client.app.state.SessionLocal() as s:
        for host, state, adopted in rows:
            _add_row(s, host=host, state=state, adopted=adopted)
        s.commit()
        worker = Worker(host="w1", max_concurrent=max_concurrent) if has_worker else None
        got = adoption_fills_host(s, worker, "w1")

    live = [adopted for host, state, adopted in rows if host == "w1" and state in IN_FLIGHT]
    slots = (max_concurrent if has_worker else None) or 1
    assert got is (any(live) and len(live) >= slots)


@PROPS
@given(
    rows=st.lists(
        st.tuples(
            st.sampled_from(HOSTS),
            st.sampled_from(STATES),
            st.booleans(),
            st.integers(min_value=1, max_value=2**63 - 1),
            st.integers(min_value=0, max_value=2**63 - 1),
        ),
        max_size=8,
    )
)
def test_heartbeat_offers_exactly_the_hosts_running_adopted_jobs(rig, rows):
    client, _ = rig
    _reset(client)
    with client.app.state.SessionLocal() as s:
        jobs = [
            _add_row(s, host=h, state=st_, adopted=a, pid=pid, ticks=ticks)
            for h, st_, a, pid, ticks in rows
        ]
        s.commit()
        expected = {
            j.id: (j.adopt_pid, j.adopt_start_ticks)
            for j in jobs
            if j.worker == "w1" and j.adopt_pid is not None and j.state == JobState.RUNNING.value
        }
        offered = adopted_jobs_for_host(s, "w1")

    assert {o["id"]: (o["adopt_pid"], o["adopt_start_ticks"]) for o in offered} == expected
    for o in offered:
        # The worker's parse of what it is handed: a valid JobInfo, RUNNING, on it.
        info = JobInfo.model_validate(o)
        assert (info.state, info.worker) == (JobState.RUNNING, "w1")


# One op: adopt (host, pid, ticks) or end the RUNNING adoption with index n.
ADOPT = st.tuples(
    st.just("adopt"),
    st.sampled_from(["w1", "w2", "w3", "w4", "w5"]),
    st.sampled_from([1, 2]),
    st.sampled_from([10, 11]),
)
END = st.tuples(st.just("end"), st.integers(min_value=0, max_value=7))


@PROPS
@given(ops=st.lists(ADOPT | END, min_size=1, max_size=12))
def test_one_process_is_never_running_as_two_jobs(rig, ops):
    client, logs_dir = rig
    _reset(client)
    events_before = len(_adopted_events(logs_dir))
    running: dict[tuple[str, int, int], int] = {}  # the model
    accepted: list[int] = []
    for op in ops:
        if op[0] == "end":
            if not running:
                continue
            key = sorted(running)[op[1] % len(running)]
            with client.app.state.SessionLocal() as s:
                s.execute(
                    update(Job)
                    .where(Job.id == running.pop(key))
                    .values(
                        state=JobState.ORPHANED.value, termination_reason="adopted_exit_unobserved"
                    )
                )
                s.commit()
            continue
        _, host, pid, ticks = op
        body = {
            "pid": pid,
            "start_ticks": ticks,
            "host": host,
            "project": "project-a",
            "cmd": ["python", "train.py"],
            "cwd": "/work",
        }
        r = client.post("/adopt", json=body)
        if host == "w3":
            assert r.status_code == 404, r.text
        elif host == "w4":
            assert r.status_code == 409, r.text
            assert "does not advertise" in r.json()["detail"]
        elif host == "w5":
            assert r.status_code == 409, r.text
            assert r.json() == {"detail": "worker 'w5' is stale; nothing would watch the process"}
        elif (host, pid, ticks) in running:
            assert r.status_code == 409, r.text
            assert r.json() == {
                "detail": f"pid {pid} on {host!r} is already adopted as job "
                f"{running[(host, pid, ticks)]}"
            }
        else:
            assert r.status_code == 200, r.text
            info = r.json()
            assert (
                info["state"],
                info["worker"],
                info["adopt_pid"],
                info["adopt_start_ticks"],
            ) == (
                "running",
                host,
                pid,
                ticks,
            )
            running[(host, pid, ticks)] = info["id"]
            accepted.append(info["id"])

        with client.app.state.SessionLocal() as s:
            stored = s.execute(
                select(Job.worker, Job.adopt_pid, Job.adopt_start_ticks, Job.id).where(
                    Job.state == JobState.RUNNING.value, Job.adopt_pid.is_not(None)
                )
            ).all()
        assert {(w, p, t): i for w, p, t, i in stored} == running
        assert len(stored) == len(running)  # no identity twice

    events = _adopted_events(logs_dir)[events_before:]
    assert [e["job_id"] for e in events] == accepted
    for host in HOSTS:
        r = client.post("/heartbeat", json=_hb(host, [ADOPT_WORKER_TAG]))
        assert r.status_code == 200, r.text
        assert sorted(j["id"] for j in r.json()["adopted"]) == sorted(
            i for (h, _, _), i in running.items() if h == host
        )


@PROPS
@given(cmd=st.lists(LABEL, min_size=1, max_size=4), cwd=LABEL)
def test_the_command_and_cwd_reach_the_worker_verbatim(rig, cmd, cwd):
    client, _ = rig
    _reset(client)
    body = {
        "pid": 7,
        "start_ticks": 70,
        "host": "w1",
        "project": "project-a",
        "cmd": cmd,
        "cwd": cwd,
    }
    r = client.post("/adopt", json=body)
    assert r.status_code == 200, r.text
    assert (r.json()["cmd"], r.json()["cwd"]) == (cmd, cwd)
    hb = client.post("/heartbeat", json=_hb("w1", [ADOPT_WORKER_TAG]))
    assert hb.status_code == 200, hb.text
    [offered] = hb.json()["adopted"]
    assert (offered["cmd"], offered["cwd"], offered["adopt_pid"]) == (cmd, cwd, 7)
