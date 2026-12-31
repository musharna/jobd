"""`adopt_job`, read back whole: the response, the stored row and the event.

The nightly mutation run (#189) left 51 mutants of `jobd.broker.adopt.adopt_job`
alive. Its tests (tests/test_adopt.py) checked a status code and a substring of
each refusal, three fields of the `job_adopted` event and a few of the
response, so the full reason a refusal gives, a worker that is not online, the
label a differently typed project keeps, the GPU requirement a VRAM claim alone
sets, which parts of a process's identity make an adoption a duplicate, the
clock both timestamps come from, and most of the event could change unseen.

Here each result is compared whole:

- `adopt.datetime.now(UTC)` returns `T`; `now()` without a zone returns a
  different time, so a row stamped from the wrong clock is caught.
- The row is read back for every column `adopt_job` writes: `requires_json`
  only shows there (`_to_info` reads unparseable JSON as "no requirements").
- Every refusal is asserted with its status and full detail, with no row and
  no event left behind, beside the valid input that succeeds in the same test.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select, update

from jobd.broker import adopt
from jobd.db import Job, Worker
from jobd.events import EVENTS_FILENAME
from jobd.procident import ADOPT_WORKER_TAG

T = datetime(2026, 6, 1, 12, 0, 0)  # adopt's now(UTC), stored naive
LOCAL = T + timedelta(hours=5)  # what now() without a zone would stamp
T_ISO = "2026-06-01T12:00:00+00:00"


class _FrozenClock(datetime):
    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        return T.replace(tzinfo=tz) if tz is not None else LOCAL


@pytest.fixture(autouse=True)
def _frozen(monkeypatch):
    monkeypatch.setattr(adopt, "datetime", _FrozenClock)


GPU = {"arch": "any", "os": "any", "gpu": True, "needs": [], "idempotent": False}
GPU_JSON = '{"arch":"any","os":"any","gpu":true,"needs":[],"idempotent":false}'

# The response to `_adopt(client)` against `_worker(client)`, every field.
ADOPTED = {
    "project": "project-a",
    "project_label": None,
    "profile": None,
    "host_pin": "w1",
    "priority": 55,
    "state": "running",
    "cmd": ["python", "train.py"],
    "cwd": "/work/run",
    "preemptible": False,
    "worker": "w1",
    "submitted_at": T_ISO,
    "started_at": T_ISO,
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
    "adopt_pid": 4242,
    "adopt_start_ticks": 1000,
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

# The same adoption as stored: every column `adopt_job` passes to `Job(...)`.
STORED = {
    "project": "project-a",
    "project_label": None,
    "host_pin": "w1",
    "priority": 55,
    "state": "running",
    "cmd_json": '["python", "train.py"]',
    "cwd": "/work/run",
    "preemptible": False,
    "vram_gb": 0.0,
    "worker": "w1",
    "submitted_at": T,
    "started_at": T,
    "requires_json": "{}",
    "submitted_via": None,
    "adopt_pid": 4242,
    "adopt_start_ticks": 1000,
}

NOT_ADVERTISED = (
    "worker 'w1' (jobd {version}) does not advertise 'jobd-adopt': it predates "
    "adoption or is not on Linux. Upgrade that worker first."
)


def _worker(client, host="w1", *, tags=(ADOPT_WORKER_TAG,), version=None) -> None:
    body = {
        "host": host,
        "free_vram_gb": 0,
        "unregistered_vram_gb": 0,
        "free_ram_gb": 8,
        "idle_cpus": 4,
        "tags": list(tags),
        "version": version,
    }
    r = client.post("/heartbeat", json=body)
    assert r.status_code == 200, r.text


def _set_worker(client, host="w1", **values) -> None:
    with client.app.state.SessionLocal() as s:
        s.execute(update(Worker).where(Worker.host == host).values(**values))
        s.commit()


def _adopt(client, **over):
    body = {
        "pid": 4242,
        "start_ticks": 1000,
        "host": "w1",
        "project": "project-a",
        "cmd": ["python", "train.py"],
        "cwd": "/work/run",
        **over,
    }
    return client.post("/adopt", json=body)


def _stored(client, job_id: int) -> dict:
    with client.app.state.SessionLocal() as s:
        row = s.execute(select(Job).where(Job.id == job_id)).scalar_one()
        return {k: getattr(row, k) for k in STORED}


def _job_ids(client) -> list[int]:
    with client.app.state.SessionLocal() as s:
        return list(s.execute(select(Job.id).order_by(Job.id)).scalars())


def _events(logs_dir, after: int = 0) -> list[dict]:
    """Every event written after the first `after`, without its timestamp."""
    path = logs_dir / EVENTS_FILENAME
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line][after:]
    for r in rows:
        r.pop("ts")
    return rows


def _mark(logs_dir) -> int:
    """How many events exist now, so a test reads only what its adoption wrote."""
    return len(_events(logs_dir))


def _adopted_event(job_id, project="project-a", **payload) -> dict:
    return {
        "source": "broker",
        "event": "job_adopted",
        "job_id": job_id,
        "project": project,
        "payload": {"worker": "w1", "pid": 4242, "start_ticks": 1000, "vram_gb": 0.0, **payload},
    }


# ----------------------------------------------------------------- what it makes


def test_adopt_returns_stores_and_emits_every_field_it_was_given(client, logs_dir):
    _worker(client)
    before = _mark(logs_dir)

    r = _adopt(client, project="PROJECT-A", vram_gb=0.5, submitted_via="cli")

    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    assert r.json() == {
        **ADOPTED,
        "id": jid,
        "project_label": "PROJECT-A",
        "vram_gb": 0.5,
        "requires": GPU,
        "submitted_via": "cli",
    }
    assert _stored(client, jid) == {
        **STORED,
        "project_label": "PROJECT-A",
        "vram_gb": 0.5,
        "requires_json": GPU_JSON,
        "submitted_via": "cli",
    }
    assert _events(logs_dir, before) == [_adopted_event(jid, vram_gb=0.5)]


@pytest.mark.parametrize(
    ("typed", "project", "label", "priority"),
    [
        ("project-a", "project-a", None, 55),
        ("PROJECT-A", "project-a", "PROJECT-A", 55),
        ("brand-new", "brand-new", None, 40),
    ],
    ids=["registered-spelling", "folded-onto-registered", "unknown"],
)
def test_the_typed_name_is_kept_only_when_it_differs_from_the_project(
    client, logs_dir, typed, project, label, priority
):
    _worker(client)
    before = _mark(logs_dir)

    r = _adopt(client, project=typed)

    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    expected = {"project": project, "project_label": label, "priority": priority}
    assert r.json() == {**ADOPTED, "id": jid, **expected}
    assert _stored(client, jid) == {**STORED, **expected}
    assert _events(logs_dir, before) == [_adopted_event(jid, project)]


def test_a_cwd_inside_a_registered_root_names_the_project_a_submit_would(rooted_client, logs_dir):
    """The identity a submit from that cwd gets: the root's project and its
    priority, with the name the caller typed kept as the label."""
    _worker(rooted_client)
    before = _mark(logs_dir)

    r = _adopt(rooted_client, project="brand-new", cwd="/home/user/beta/run")

    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    expected = {"project": "beta", "project_label": "brand-new", "priority": 78}
    assert r.json() == {**ADOPTED, "id": jid, "cwd": "/home/user/beta/run", **expected}
    assert _stored(rooted_client, jid) == {**STORED, "cwd": "/home/user/beta/run", **expected}
    assert _events(logs_dir, before) == [_adopted_event(jid, "beta")]


@pytest.mark.parametrize(
    ("gpu", "vram_gb", "requires", "requires_json"),
    [
        (False, 0, None, "{}"),
        (True, 0, GPU, GPU_JSON),
        (False, 0.5, GPU, GPU_JSON),
        (True, 2, GPU, GPU_JSON),
    ],
    ids=["neither", "gpu-flag", "vram-only", "both"],
)
def test_a_gpu_flag_or_any_vram_claim_marks_the_job_as_needing_a_gpu(
    client, logs_dir, gpu, vram_gb, requires, requires_json
):
    _worker(client)
    before = _mark(logs_dir)

    r = _adopt(client, gpu=gpu, vram_gb=vram_gb)

    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    assert r.json() == {**ADOPTED, "id": jid, "vram_gb": vram_gb, "requires": requires}
    assert _stored(client, jid) == {**STORED, "vram_gb": vram_gb, "requires_json": requires_json}
    assert _events(logs_dir, before) == [_adopted_event(jid, vram_gb=vram_gb)]


# ------------------------------------------------------------- what it refuses


def test_a_host_with_no_registered_worker_is_refused_with_the_whole_reason(client, logs_dir):
    _worker(client, "w2")
    before = _mark(logs_dir)

    r = _adopt(client, host="w1")

    assert (r.status_code, r.json()) == (
        404,
        {
            "detail": "no worker registered as 'w1'; adoption needs the jobd worker running "
            "on the host that owns the process (pass --host if its JOBD_WORKER_HOST "
            "differs from the hostname)"
        },
    )
    assert (_job_ids(client), _events(logs_dir, before)) == ([], [])
    # Positive control: the host that IS registered adopts.
    ok = _adopt(client, host="w2")
    assert ok.status_code == 200, ok.text
    assert (ok.json()["worker"], ok.json()["host_pin"]) == ("w2", "w2")


@pytest.mark.parametrize("state", ["stale", "offline"])
def test_a_worker_that_is_not_online_is_refused_naming_its_state(client, logs_dir, state):
    """The sweeper marks a silent worker `stale`, then `offline`: nothing on that
    host is known to be watching, so the claim is not recorded."""
    _worker(client)
    _set_worker(client, state=state)
    before = _mark(logs_dir)

    r = _adopt(client)

    assert (r.status_code, r.json()) == (
        409,
        {"detail": f"worker 'w1' is {state}; nothing would watch the process"},
    )
    assert (_job_ids(client), _events(logs_dir, before)) == ([], [])
    # Positive control: its next heartbeat brings it back online, and it adopts.
    _worker(client)
    ok = _adopt(client)
    assert ok.status_code == 200, ok.text
    assert ok.json() == {**ADOPTED, "id": ok.json()["id"]}


@pytest.mark.parametrize(
    ("version", "shown"), [(None, "unknown"), ("0.5.12", "0.5.12")], ids=["no-version", "version"]
)
def test_a_worker_without_the_adopt_tag_is_refused_naming_its_version(
    client, logs_dir, version, shown
):
    _worker(client, tags=(), version=version)
    before = _mark(logs_dir)

    r = _adopt(client)

    assert (r.status_code, r.json()) == (409, {"detail": NOT_ADVERTISED.format(version=shown)})
    assert (_job_ids(client), _events(logs_dir, before)) == ([], [])
    # Positive control: the same worker, advertising the tag, adopts.
    _worker(client, version=version)
    ok = _adopt(client)
    assert ok.status_code == 200, ok.text
    assert ok.json() == {**ADOPTED, "id": ok.json()["id"]}


def test_a_worker_row_with_no_tags_recorded_is_refused_like_one_with_none(client, logs_dir):
    """`tags_json` empty is read as no tags, the way the scheduler reads it,
    not handed to `json.loads` (a 500)."""
    _worker(client)
    _set_worker(client, tags_json="")
    before = _mark(logs_dir)

    r = _adopt(client)

    assert (r.status_code, r.json()) == (409, {"detail": NOT_ADVERTISED.format(version="unknown")})
    assert (_job_ids(client), _events(logs_dir, before)) == ([], [])
    # Positive control: a heartbeat records its tags again, and it adopts.
    _worker(client)
    ok = _adopt(client)
    assert ok.status_code == 200, ok.text
    assert ok.json() == {**ADOPTED, "id": ok.json()["id"]}


def test_only_the_same_running_process_on_the_same_host_is_a_duplicate(client, logs_dir):
    """A process is (host, pid, start ticks), and only a RUNNING adoption of it
    blocks another. Each part is varied alone, and each variant is a different
    process that is adopted; so is the same process once its job has ended."""
    _worker(client, "w1")
    _worker(client, "w2")
    first = _adopt(client)
    assert first.status_code == 200, first.text
    first_id = first.json()["id"]
    before = _mark(logs_dir)

    dup = _adopt(client)

    assert (dup.status_code, dup.json()) == (
        409,
        {"detail": f"pid 4242 on 'w1' is already adopted as job {first_id}"},
    )
    assert (_job_ids(client), _events(logs_dir, before)) == ([first_id], [])

    for over in ({"start_ticks": 1001}, {"pid": 4243}, {"host": "w2"}):
        r = _adopt(client, **over)
        assert r.status_code == 200, (over, r.text)
        assert (r.json()["worker"], r.json()["adopt_pid"], r.json()["adopt_start_ticks"]) == (
            over.get("host", "w1"),
            over.get("pid", 4242),
            over.get("start_ticks", 1000),
        )

    # The remedy docs/adoption.md gives: the worker stays silent past the
    # dead-worker window, the sweep orphans the job, and once the worker is back
    # the process, untouched, is adopted again as a new job.
    _set_worker(client, last_heartbeat=datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=2))
    client.app.state.sweep_once()
    gone = client.get(f"/jobs/{first_id}").json()
    assert (gone["state"], gone["termination_reason"]) == ("orphaned", "worker_died")
    _worker(client)
    earlier = _job_ids(client)
    again = _adopt(client)
    assert again.status_code == 200, again.text
    assert again.json() == {**ADOPTED, "id": again.json()["id"]}
    assert again.json()["id"] not in earlier
