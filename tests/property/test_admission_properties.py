"""Properties of `jobd.broker.admission.refuse_admission`, against the real broker.

In-process FastAPI app, real SQLite file, real `/next-job` dispatch. One app per
test; each hypothesis example first retires every job and worker the previous
example left, so examples do not see each other.

1. A cwd_missing refusal requeues the job iff `/next-job` would offer it to some
   online worker; otherwise it fails cwd_unreachable. "Would offer" is asked of
   the real dispatcher, not recomputed here: the requeued job itself, or for a
   failed one a QUEUED twin with the same placement, is polled for by every
   online worker.
2. The exclusion set after a cwd refusal is the one before it plus the refusing
   host, once, in order.
3. Any reason other than `cwd_missing` takes the gpu_contention path (the
   model's default reason), and the `admission_blocked` event carries the
   payload's figures unchanged.
4. A refusal of a job that is not ASSIGNED is a 409 that changes nothing.
"""

from __future__ import annotations

import json

import pytest
from hypothesis import HealthCheck, event, given, settings
from hypothesis import strategies as st
from sqlalchemy import select, update

from jobd.db import Job, Worker
from jobd.events import EVENTS_FILENAME
from jobd.models import JobRequires, JobState

OTHERS = ["laptop", "nas", "gpu1"]
ROOTS = ["/home", "/home/u", "/data", "/srv"]
CWDS = ["/home/u/p", "/data/x", "/srv/y/z", "/opt/q"]
TAGS = ["R", "S"]
CWD_MISSING = {"reason": "cwd_missing", "cwd": "/home/u/p"}

SETTINGS = settings(
    max_examples=60,
    deadline=None,  # each example drives several real requests
    # The app fixture is shared across examples on purpose; _fresh() resets it.
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)


def _subset(items):
    return st.lists(st.sampled_from(items), unique=True)


worker_spec = st.fixed_dictionaries(
    {"mount_roots": _subset(ROOTS), "tags": _subset(TAGS), "gpu": st.booleans()}
)


def _fresh(client) -> None:
    """Retire whatever the previous example left: no live job, no online worker.

    "archive" is known (offline rows count at submit) and advertises `/`, so
    submit's mount_roots check never refuses `_job`'s placeholder cwd; being
    offline, it is never a candidate for the re-route."""
    _heartbeat(client, "archive", {"mount_roots": ["/"], "tags": [], "gpu": False})
    with client.app.state.engine.begin() as conn:
        conn.execute(
            update(Job)
            .where(Job.state.in_(["queued", "assigned", "running"]))
            .values(state="cancelled", worker=None)
        )
        conn.execute(update(Worker).values(state="offline"))


def _heartbeat(client, host: str, spec: dict) -> None:
    r = client.post(
        "/heartbeat",
        json={
            "host": host,
            "free_vram_gb": 20,
            "unregistered_vram_gb": 0,
            "free_ram_gb": 30,
            "idle_cpus": 8,
            **spec,
        },
    )
    assert r.status_code == 200, r.text


def _job(client, *, state: str, worker: str | None, **placement) -> int:
    """A job placed straight into the row: submit-time checks (mount_roots
    reachability, host_pin preflight) would refuse some of the placements the
    examples need, and they are not what is under test."""
    r = client.post("/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "p"})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    with client.app.state.engine.begin() as conn:
        conn.execute(
            update(Job)
            .where(Job.id == jid)
            .values(state=state, worker=worker, dispatch_seq=1, **placement)
        )
    return jid


def _row(client, jid: int) -> Job:
    with client.app.state.SessionLocal() as s:
        return s.execute(select(Job).where(Job.id == jid)).scalar_one()


def _offered_to(client, hosts, jid: int) -> list[str]:
    """Poll /next-job as each host until one is handed `jid` (which claims it)."""
    for host in hosts:
        got = client.post(
            "/next-job",
            json={
                "host": host,
                "free_vram_gb": 30.0,
                "unregistered_vram_gb": 0.0,
                "free_ram_gb": 28.0,
                "idle_cpus": 10,
            },
        ).json()
        if got is not None:
            assert got["id"] == jid, f"{host} was handed a job no example made: {got}"
            return [host]
    return []


@pytest.fixture
def events_path(tmp_path):
    return tmp_path / "logs" / EVENTS_FILENAME


def _read_events(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


# --- 1 & 2 ----------------------------------------------------------------------------


@SETTINGS
@given(
    fleet=st.dictionaries(st.sampled_from(OTHERS), worker_spec, max_size=3),
    cwd=st.sampled_from(CWDS),
    needs=_subset(TAGS),
    pin=st.sampled_from(["any", "desktop", *OTHERS]),
    vram_gb=st.sampled_from([0.0, 4.0]),
    pre_excluded=_subset(["desktop", *OTHERS]),
)
def test_a_cwd_refusal_requeues_exactly_when_dispatch_can_place_the_job(
    client, fleet, cwd, needs, pin, vram_gb, pre_excluded
):
    _fresh(client)
    _heartbeat(client, "desktop", {"mount_roots": [], "tags": TAGS, "gpu": True})
    for host, spec in fleet.items():
        _heartbeat(client, host, spec)
    placement = {
        "cwd": cwd,
        "host_pin": pin,
        "vram_gb": vram_gb,
        "requires_json": JobRequires(needs=needs).model_dump_json() if needs else "{}",
    }
    jid = _job(
        client,
        state="assigned",
        worker="desktop",
        excluded_workers_json=json.dumps(pre_excluded),
        **placement,
    )

    r = client.post(f"/jobs/{jid}/refuse-admission", json={**CWD_MISSING, "cwd": cwd})

    assert r.status_code == 200, r.text
    row = _row(client, jid)
    # 2. the exclusion set grows by the refusing host, once, in order.
    want = pre_excluded if "desktop" in pre_excluded else [*pre_excluded, "desktop"]
    assert json.loads(row.excluded_workers_json) == want
    assert row.worker is None and row.signal is None

    # 1. requeued <=> the real dispatcher hands it to someone.
    polled = ["desktop", *fleet]
    event(f"outcome: {row.state}")
    if row.state == JobState.QUEUED:
        assert row.termination_reason is None
        assert _offered_to(client, polled, jid), "requeued to a fleet that never claims it"
    else:
        assert (row.state, row.termination_reason) == (JobState.FAILED, "cwd_unreachable")
        twin = _job(
            client, state="queued", worker=None, excluded_workers_json=json.dumps(want), **placement
        )
        assert _offered_to(client, polled, twin) == [], "failed although a worker would take it"


# --- 3 ---------------------------------------------------------------------------------

finite = st.floats(allow_nan=False, allow_infinity=False)


@SETTINGS
@given(
    reason=st.text(st.characters(blacklist_categories=("Cs",)), max_size=20).filter(
        lambda s: s != "cwd_missing"
    ),
    required_gb=st.none() | finite,
    free_gb=st.none() | finite,
    foreign_pids=st.lists(st.integers(-(2**63), 2**63 - 1), max_size=5),
    foreign_vram_gb=finite,
)
def test_any_other_reason_is_gpu_contention_and_its_figures_are_reported_as_sent(
    client, events_path, reason, required_gb, free_gb, foreign_pids, foreign_vram_gb
):
    _fresh(client)
    _heartbeat(client, "desktop", {"mount_roots": [], "tags": [], "gpu": True})
    jid = _job(client, state="assigned", worker="desktop", cwd="/home/u/p")
    before = len(_read_events(events_path))

    r = client.post(
        f"/jobs/{jid}/refuse-admission",
        json={
            "reason": reason,
            "required_gb": required_gb,
            "free_gb": free_gb,
            "foreign_pids": foreign_pids,
            "foreign_vram_gb": foreign_vram_gb,
        },
    )

    assert r.status_code == 200, r.text
    row = _row(client, jid)
    assert (row.state, row.worker, row.termination_reason) == (JobState.QUEUED, None, None)
    assert row.excluded_workers_json in (None, "[]")  # gpu contention never excludes
    new = _read_events(events_path)[before:]
    assert [e["event"] for e in new] == ["admission_blocked"]
    assert new[0]["job_id"] == jid
    assert new[0]["payload"] == {
        "worker": "desktop",
        "required_gb": required_gb,
        "free_gb": free_gb,
        "foreign_pids": foreign_pids,
        "foreign_vram_gb": foreign_vram_gb,
    }


# --- 4 ---------------------------------------------------------------------------------


@pytest.mark.parametrize("state", [s.value for s in JobState if s is not JobState.ASSIGNED])
@pytest.mark.parametrize(
    "payload", [CWD_MISSING, {"required_gb": 8.0, "free_gb": 1.0}], ids=["cwd", "gpu"]
)
def test_a_refusal_of_a_job_that_is_not_assigned_is_refused_and_changes_nothing(
    client, events_path, state, payload
):
    _heartbeat(client, "desktop", {"mount_roots": [], "tags": [], "gpu": True})
    _heartbeat(client, "laptop", {"mount_roots": [], "tags": [], "gpu": True})
    jid = _job(client, state=state, worker="desktop", cwd="/home/u/p", signal="preempt")
    # The positive control: the same request on an ASSIGNED job is accepted.
    control = _job(client, state="assigned", worker="desktop", cwd="/home/u/p")
    before_row = _row(client, jid)
    before_events = _read_events(events_path)

    r = client.post(f"/jobs/{jid}/refuse-admission", json=payload)

    assert r.status_code == 409, r.text
    assert r.json()["detail"] == (
        f"job {jid} is in state {state}; can't refuse-admission (must be 'assigned')"
    )
    after = _row(client, jid)
    cols = ("state", "worker", "signal", "excluded_workers_json", "finished_at")
    assert [getattr(after, c) for c in cols] == [getattr(before_row, c) for c in cols]
    assert _read_events(events_path) == before_events

    ok = client.post(f"/jobs/{control}/refuse-admission", json=payload)
    assert ok.status_code == 200, ok.text
    assert ok.json()["state"] == "queued"
