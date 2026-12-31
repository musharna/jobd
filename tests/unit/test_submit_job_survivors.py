"""`submit_job`, read back whole: the response, the stored row and every event.

The nightly mutation run (#189) left mutants of `jobd.broker.submit.submit_job`
alive because its tests checked a field or two of each result: a key's presence
in the dry-run plan, a substring of a warning, one event by name. So a column
the job was built without, a dry-run key spelled wrong, the separator between
two warnings or the kind of a typed warning event could change unseen.

Here each result is compared whole:

- `submit.datetime.now(UTC)` returns `T`; `now()` without a zone returns a
  different time, so a row or response stamped from the wrong clock is caught.
- Every refusal is asserted with its status and full detail, beside the valid
  input that succeeds in the same test.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest
from sqlalchemy import select, update

from jobd.broker import state as broker_state
from jobd.broker import submit
from jobd.db import Job
from jobd.events import EVENTS_FILENAME

T = datetime(2026, 6, 1, 12, 0, 0)  # submit's now(UTC), stored naive
LOCAL = T + timedelta(hours=5)  # what now() without a zone would stamp
T_ISO = "2026-06-01T12:00:00+00:00"


class _FrozenClock(datetime):
    @classmethod
    def now(cls, tz=None):  # type: ignore[override]
        return T.replace(tzinfo=tz) if tz is not None else LOCAL


@pytest.fixture(autouse=True)
def _frozen(monkeypatch):
    monkeypatch.setattr(submit, "datetime", _FrozenClock)
    # The H-1 cascade stamps finished_at with its own clock.
    monkeypatch.setattr(broker_state, "datetime", _FrozenClock)


def _worker(client, host, **fields) -> None:
    body = {
        "host": host,
        "free_vram_gb": 0,
        "unregistered_vram_gb": 0,
        "free_ram_gb": 30,
        "idle_cpus": 8,
        **fields,
    }
    r = client.post("/heartbeat", json=body)
    assert r.status_code == 200, r.text


def _row(client, job_id: int) -> Job:
    with client.app.state.SessionLocal() as s:
        return s.execute(select(Job).where(Job.id == job_id)).scalar_one()


def _job_count(client) -> int:
    with client.app.state.SessionLocal() as s:
        return len(s.execute(select(Job.id)).all())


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
    """How many events exist now, so a test reads only what its submit wrote."""
    return len(_events(logs_dir))


def _event(name, job_id, project, **payload) -> dict:
    return {
        "source": "broker",
        "event": name,
        "job_id": job_id,
        "project": project,
        "payload": payload,
    }


def _submitted(job_id, project, *, priority, host_pin="any", preemptible=False, warning=None):
    return _event(
        "job_submitted",
        job_id,
        project,
        priority=priority,
        host_pin=host_pin,
        preemptible=preemptible,
        warning=warning,
    )


UNKNOWN = "project 'brand-new' has no entry in projects.yaml; using global defaults"
# The ETA block of a queued job with no history: what a submit that read its
# own ETA context reports.
NO_HISTORY_ETA = {
    "eta_p50_s": None,
    "eta_p90_s": None,
    "eta_remaining_p50_s": None,
    "eta_remaining_p90_s": None,
    "eta_start_p50_s": None,
    "eta_basis": "insufficient-history-N=0",
    "eta_clipped": False,
}


def _gpu_desktop(client, **fields) -> None:
    """One online GPU worker that can hold the plain submit below."""
    _worker(
        client,
        "desktop",
        gpu=True,
        free_vram_gb=20,
        tags=["R"],
        **fields,
    )


EVERY_FIELD = {
    "cmd": ["python", "train.py", "--lr", "0.1"],
    "cwd": "/work/run",
    "project": "project-a",
    "profile": "small",  # ram_gb 2, cpus 2, preemptible, fast_path
    "host_pin": "desktop",
    "env": {"SEED": "7"},
    "session_id": "sess-1",
    "requires": {"gpu": True, "needs": ["R"]},
    "vram_gb": 3.5,
    "max_wall_s": 3600,
    "idle_timeout_s": 600,
    "checkpoint_grace_s": 30,
    "scheduling_timeout_s": 7200,
    "max_retries": 2,
    "retry_delay_s": 5,
    "submitted_via": "mcp",
}
REQUIRES = {"arch": "any", "os": "any", "gpu": True, "needs": ["R"], "idempotent": False}


def test_a_plain_submit_stores_and_returns_every_field_it_was_given(client, logs_dir):
    _gpu_desktop(client)
    before = _mark(logs_dir)

    r = client.post("/submit", json=EVERY_FIELD)

    assert r.status_code == 200, r.text
    info = r.json()
    jid = info["id"]
    assert info == {
        "id": jid,
        "project": "project-a",
        "project_label": None,
        "profile": "small",
        "host_pin": "desktop",
        "priority": 55,
        "state": "queued",
        "cmd": ["python", "train.py", "--lr", "0.1"],
        "cwd": "/work/run",
        "preemptible": True,
        "worker": None,
        "submitted_at": T_ISO,
        "started_at": None,
        "finished_at": None,
        "exit_code": None,
        "vram_gb": 3.5,
        "ram_gb": 2.0,
        "cpus": 2,
        "env": {"SEED": "***"},
        "requires": REQUIRES,
        "warning": None,
        "depends_on": [],
        "depends_on_any_exit": False,
        "session_id": "sess-1",
        "fast_path": True,
        "max_wall_s": 3600,
        "idle_timeout_s": 600,
        "checkpoint_grace_s": 30,
        "scheduling_timeout_s": 7200,
        "attempt": 0,
        "max_retries": 2,
        "retry_delay_s": 5,
        "dispatch_seq": 0,
        "not_before": None,
        "termination_reason": None,
        "peak_vram_gb": None,
        "peak_vram_method": None,
        "peak_ram_gb": None,
        "vram_history": None,
        "ram_history": None,
        "signal": None,
        "adopt_pid": None,
        "adopt_start_ticks": None,
        "array_id": None,
        "array_index": None,
        "array_size": None,
        "submitted_via": "mcp",
        **NO_HISTORY_ETA,
    }
    row = _row(client, jid)
    assert json.loads(row.env_json) == {"SEED": "7"}  # the response masks it
    assert row.requires_json == json.dumps(REQUIRES, separators=(",", ":"))
    assert (row.submitted_at, row.warning, row.warning_at) == (T, None, None)
    assert _events(logs_dir, before) == [
        _submitted(jid, "project-a", priority=55, host_pin="desktop", preemptible=True)
    ]


def test_a_submit_with_no_requirements_stores_the_empty_object(client):
    """`requires_json` is `{}` for no requirements, the value every reader
    treats as "none" (`Job.requires`, `_to_info`)."""
    r = client.post("/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-b"})

    assert r.status_code == 200, r.text
    info = r.json()
    assert (info["requires"], info["cpus"], info["ram_gb"], info["vram_gb"]) == (None, 1, 0, 0)
    assert (info["fast_path"], info["preemptible"], info["profile"]) == (False, False, None)
    assert _row(client, info["id"]).requires_json == "{}"


@pytest.mark.parametrize(
    ("given", "stored"),
    [({}, True), ({"fast_path": False}, False)],
    ids=["from-profile", "explicit-false-wins"],
)
def test_fast_path_comes_from_the_request_before_the_profile(client, given, stored):
    r = client.post(
        "/submit",
        json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a", "profile": "small", **given},
    )
    assert r.status_code == 200, r.text
    assert r.json()["fast_path"] is stored


@pytest.mark.parametrize(
    ("given", "vram"),
    [({}, 28.0), ({"vram_gb": 6}, 6.0)],
    ids=["from-profile", "explicit-wins"],
)
def test_vram_comes_from_the_request_before_the_profile(client, given, vram):
    r = client.post(
        "/submit",
        json={
            "cmd": ["true"],
            "cwd": "/tmp",
            "project": "project-a",
            "profile": "gpu-heavy",
            **given,
        },
    )
    assert r.status_code == 200, r.text
    info = r.json()
    assert (info["vram_gb"], info["ram_gb"], info["cpus"]) == (vram, 22.0, 8)


def _set(client, job_id: int, **values) -> None:
    with client.app.state.engine.begin() as conn:
        conn.execute(update(Job).where(Job.id == job_id).values(**values))


def _warned(job_id, project, text, *typed) -> list[dict]:
    """The events of one warned submit, in the order they are written."""
    return [
        _event("submit_warning", job_id, project, warning_text=text),
        *(_event(kind, job_id, project, warning_text=w) for kind, w in typed),
    ]


def test_an_unknown_project_and_an_unknown_host_are_two_warnings_joined(client, logs_dir):
    _worker(client, "desktop")
    before = _mark(logs_dir)
    preflight = "unsatisfiable host_pin 'ghost': not in known workers ['desktop']"
    text = f"{UNKNOWN}; {preflight}"

    r = client.post(
        "/submit",
        json={"cmd": ["true"], "cwd": "/tmp", "project": "brand-new", "host_pin": "ghost"},
    )

    assert r.status_code == 200, r.text
    info = r.json()
    jid = info["id"]
    assert (info["warning"], info["priority"], info["host_pin"]) == (text, 40, "ghost")
    row = _row(client, jid)
    assert (row.warning, row.warning_at) == (text, T)
    assert _events(logs_dir, before) == [
        _submitted(jid, "brand-new", priority=40, host_pin="ghost", warning=text),
        *_warned(
            jid,
            "brand-new",
            text,
            ("unknown_project", UNKNOWN),
            ("preflight_warning", preflight),
        ),
    ]


def _saturated_busy_desktop(client) -> int:
    """desktop is the only GPU worker, foreign processes hold its VRAM, and a
    job is running on it. Returns that job's id."""
    _worker(client, "desktop", gpu=True, free_vram_gb=1.5, unregistered_vram_gb=6)
    busy = client.post("/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-b"})
    assert busy.status_code == 200, busy.text
    _set(client, busy.json()["id"], state="running", worker="desktop")
    return busy.json()["id"]


def test_every_routing_warning_is_its_own_event_in_order(client, logs_dir):
    busy = _saturated_busy_desktop(client)
    before = _mark(logs_dir)
    serial = f"will queue behind job {busy} on desktop"
    contention = (
        "GPU contention: all eligible workers saturated — desktop (6 GB held by foreign processes)"
    )
    vram = (
        "VRAM request 8 GB exceeds the usable free VRAM (free minus 1 GB margin) of "
        "every eligible worker: desktop 0.5 GB; it will queue until one frees up"
    )
    text = "; ".join([UNKNOWN, serial, contention, vram])

    r = client.post(
        "/submit",
        json={
            "cmd": ["true"],
            "cwd": "/tmp",
            "project": "brand-new",
            "requires": {"gpu": True},
            "vram_gb": 8,
        },
    )

    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    assert r.json()["warning"] == text
    assert (_row(client, jid).warning, _row(client, jid).warning_at) == (text, T)
    assert _events(logs_dir, before) == [
        _submitted(jid, "brand-new", priority=40, warning=text),
        *_warned(
            jid,
            "brand-new",
            text,
            ("unknown_project", UNKNOWN),
            ("serialization_warning", serial),
            ("gpu_contention_warning", contention),
            ("vram_fit_warning", vram),
        ),
    ]


def test_the_queue_behind_warning_counts_only_workers_that_meet_the_requirements(client):
    """desktop is busy and the only GPU worker; laptop is idle and has none. A
    GPU job can only wait for desktop; a job without requirements can use laptop."""
    _worker(client, "desktop", gpu=True, free_vram_gb=20)
    _worker(client, "laptop")
    busy = client.post("/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-b"})
    assert busy.status_code == 200, busy.text
    _set(client, busy.json()["id"], state="running", worker="desktop")

    gpu = client.post(
        "/submit",
        json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a", "requires": {"gpu": True}},
    )
    assert gpu.status_code == 200, gpu.text
    assert gpu.json()["warning"] == f"will queue behind job {busy.json()['id']} on desktop"

    cpu = client.post("/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a"})
    assert cpu.status_code == 200, cpu.text
    assert cpu.json()["warning"] is None


def _plan(would_route_to, would_use_worker, *, array_count=1, **validation) -> dict:
    """A dry-run response: a plain project-a submit's plan, with `validation`
    overriding the fields a test changes."""
    return {
        "state": "dry-run",
        "would_route_to": would_route_to,
        "would_use_worker": would_use_worker,
        "array_count": array_count,
        "vram_history": None,
        "ram_history": None,
        "validation": {
            "effective_project": "project-a",
            "effective_matched_root": None,
            "effective_priority": 55,
            "effective_host_pin": "any",
            "effective_preemptible": False,
            "effective_vram_gb": 0,
            "effective_vram_request_gb": 0.0,
            "effective_ram_gb": 0,
            "effective_cpus": 1,
            "effective_max_wall_s": None,
            "effective_idle_timeout_s": None,
            "effective_checkpoint_grace_s": None,
            "effective_scheduling_timeout_s": None,
            "effective_fast_path": False,
            "effective_requires": None,
            "warnings": [],
            **validation,
        },
    }


def test_the_dry_run_plan_reports_every_resolved_field_and_writes_nothing(client, logs_dir):
    _gpu_desktop(client)
    before = _mark(logs_dir)

    r = client.post("/submit", json={**EVERY_FIELD, "dry_run": True})

    assert r.status_code == 200, r.text
    assert r.json() == _plan(
        ["desktop"],
        "desktop",
        effective_host_pin="desktop",
        effective_preemptible=True,
        effective_vram_gb=3.5,
        effective_vram_request_gb=3.5,
        effective_ram_gb=2.0,
        effective_cpus=2,
        effective_max_wall_s=3600,
        effective_idle_timeout_s=600,
        effective_checkpoint_grace_s=30,
        effective_scheduling_timeout_s=7200,
        effective_fast_path=True,
        effective_requires=REQUIRES,
    )
    assert _job_count(client) == 0
    assert _events(logs_dir, before) == []


def test_the_dry_run_names_a_worker_only_when_exactly_one_is_eligible(client):
    dry = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a", "dry_run": True}

    assert client.post("/submit", json=dry).json() == _plan([], None)
    _worker(client, "laptop")
    assert client.post("/submit", json=dry).json() == _plan(["laptop"], "laptop")
    _worker(client, "desktop")
    # Host order, not registration order: the read is ordered (fixwave 2026-12-19).
    assert client.post("/submit", json=dry).json() == _plan(["desktop", "laptop"], None)


def test_the_dry_run_routes_on_the_jobs_requirements_and_pin(client):
    """laptop lacks the tag, desktop is outside the pin: each narrows the plan."""
    _worker(client, "desktop", tags=["R"])
    _worker(client, "laptop")
    _worker(client, "server", tags=["R"])
    dry = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a", "dry_run": True}
    needs_r = {"arch": "any", "os": "any", "gpu": None, "needs": ["R"], "idempotent": False}

    tagged = client.post("/submit", json={**dry, "requires": {"needs": ["R"]}})
    assert tagged.json() == _plan(["desktop", "server"], None, effective_requires=needs_r)
    pinned = client.post(
        "/submit", json={**dry, "requires": {"needs": ["R"]}, "host_pin": "server"}
    )
    assert pinned.json() == _plan(
        ["server"], "server", effective_requires=needs_r, effective_host_pin="server"
    )


def test_the_dry_run_counts_the_members_an_array_would_create(client):
    dry = {"cmd": ["run", "{i}"], "cwd": "/tmp", "project": "project-a", "dry_run": True}

    assert client.post("/submit", json={**dry, "count": 2}).json() == _plan([], None, array_count=2)
    swept = client.post(
        "/submit", json={**dry, "sweep": [{"key": "lr", "values": ["0.1", "0.01", "0.001"]}]}
    )
    assert swept.json() == _plan([], None, array_count=3)
    assert _job_count(client) == 0


def test_the_dry_run_publishes_the_warnings_as_a_list(client):
    busy = _saturated_busy_desktop(client)
    serial = f"will queue behind job {busy} on desktop"
    contention = (
        "GPU contention: all eligible workers saturated — desktop (6 GB held by foreign processes)"
    )

    r = client.post(
        "/submit",
        json={
            "cmd": ["true"],
            "cwd": "/tmp",
            "project": "brand-new",
            "requires": {"gpu": True},
            "dry_run": True,
        },
    )

    assert r.status_code == 200, r.text
    assert r.json() == _plan(
        ["desktop"],
        "desktop",
        effective_project="brand-new",
        effective_priority=40,
        effective_vram_request_gb=2.0,
        effective_requires={
            "arch": "any",
            "os": "any",
            "gpu": True,
            "needs": [],
            "idempotent": False,
        },
        warnings=[UNKNOWN, serial, contention],
    )
    assert _job_count(client) == 1  # the busy job only


def _members(client, ids) -> list[tuple]:
    rows = [_row(client, j) for j in ids]
    return [
        (r.array_id, r.array_index, r.array_size, json.loads(r.cmd_json), json.loads(r.env_json))
        for r in rows
    ]


def test_count_two_is_an_array_of_two_members(client, logs_dir):
    before = _mark(logs_dir)

    r = client.post(
        "/submit",
        json={
            "cmd": ["run", "--fold", "{i}"],
            "cwd": "/tmp",
            "project": "project-a",
            "env": {"FOLD": "{i}"},
            "count": 2,
        },
    )

    assert r.status_code == 200, r.text
    first, second = r.json()["job_ids"]
    assert r.json() == {
        "array_id": first,
        "count": 2,
        "job_ids": [first, second],
        "warnings": [],
        "vram_history": None,
        "ram_history": None,
    }
    assert _members(client, [first, second]) == [
        (first, 0, 2, ["run", "--fold", "0"], {"FOLD": "0"}),
        (first, 1, 2, ["run", "--fold", "1"], {"FOLD": "1"}),
    ]
    assert _events(logs_dir, before) == [
        _submitted(first, "project-a", priority=55),
        _submitted(second, "project-a", priority=55),
    ]


def test_a_sweep_is_an_array_over_the_product_of_its_axes(client):
    r = client.post(
        "/submit",
        json={
            "cmd": ["train", "--lr", "{lr}", "--seed", "{seed}", "--out", "o{i}"],
            "cwd": "/tmp",
            "project": "project-a",
            "sweep": [
                {"key": "lr", "values": ["0.1", "0.01"]},
                {"key": "seed", "values": ["1"]},
            ],
        },
    )

    assert r.status_code == 200, r.text
    first, second = r.json()["job_ids"]
    assert r.json() == {
        "array_id": first,
        "count": 2,
        "job_ids": [first, second],
        "warnings": [],
        "vram_history": None,
        "ram_history": None,
    }
    assert _members(client, [first, second]) == [
        (first, 0, 2, ["train", "--lr", "0.1", "--seed", "1", "--out", "o0"], {}),
        (first, 1, 2, ["train", "--lr", "0.01", "--seed", "1", "--out", "o1"], {}),
    ]


def test_an_array_publishes_its_warnings_and_warns_once_per_member(client, logs_dir):
    before = _mark(logs_dir)

    r = client.post(
        "/submit", json={"cmd": ["run", "{i}"], "cwd": "/tmp", "project": "brand-new", "count": 2}
    )

    assert r.status_code == 200, r.text
    first, second = r.json()["job_ids"]
    assert r.json() == {
        "array_id": first,
        "count": 2,
        "job_ids": [first, second],
        "warnings": [UNKNOWN],
        "vram_history": None,
        "ram_history": None,
    }
    for jid in (first, second):
        assert (_row(client, jid).warning, _row(client, jid).warning_at) == (UNKNOWN, T)
    per_member = [
        [
            _submitted(jid, "brand-new", priority=40, warning=UNKNOWN),
            *_warned(jid, "brand-new", UNKNOWN, ("unknown_project", UNKNOWN)),
        ]
        for jid in (first, second)
    ]
    assert _events(logs_dir, before) == per_member[0] + per_member[1]


def test_a_single_submit_is_not_an_array(client):
    """count 1 (the default) and a one-value sweep axis are the two ways to ask
    for one job; only the sweep makes it an array member."""
    plain = client.post(
        "/submit", json={"cmd": ["run", "{i}"], "cwd": "/tmp", "project": "project-a"}
    )
    assert plain.status_code == 200, plain.text
    info = plain.json()
    assert (info["cmd"], info["array_id"], info["array_index"], info["array_size"]) == (
        ["run", "{i}"],
        None,
        None,
        None,
    )
    one = client.post(
        "/submit",
        json={
            "cmd": ["run", "{lr}"],
            "cwd": "/tmp",
            "project": "project-a",
            "sweep": [{"key": "lr", "values": ["0.5"]}],
        },
    )
    assert one.status_code == 200, one.text
    (only,) = one.json()["job_ids"]
    assert one.json() == {
        "array_id": only,
        "count": 1,
        "job_ids": [only],
        "warnings": [],
        "vram_history": None,
        "ram_history": None,
    }
    assert _members(client, [only]) == [(only, 0, 1, ["run", "0.5"], {})]


def _plain(**over) -> dict:
    return {"cmd": ["true"], "cwd": "/tmp", "project": "project-a", **over}


def test_an_unknown_profile_is_refused_by_name_and_a_known_one_is_used(client):
    refused = client.post("/submit", json=_plain(profile="nope"))
    assert refused.status_code == 404
    assert refused.json() == {"detail": "unknown profile: nope"}
    assert _job_count(client) == 0

    used = client.post("/submit", json=_plain(profile="small"))
    assert used.status_code == 200, used.text
    assert (used.json()["profile"], used.json()["cpus"]) == ("small", 2)


def test_a_missing_parent_is_refused_and_an_existing_one_is_accepted(client):
    parent = client.post("/submit", json=_plain()).json()["id"]

    refused = client.post("/submit", json=_plain(depends_on=[parent, 999]))
    assert refused.status_code == 400
    assert refused.json() == {"detail": "depends_on refers to missing job: 999"}
    assert _job_count(client) == 1

    child = client.post("/submit", json=_plain(depends_on=[parent, parent]))
    assert child.status_code == 200, child.text
    assert (child.json()["state"], child.json()["depends_on"]) == ("queued", [parent, parent])
    assert _row(client, child.json()["id"]).depends_on_json == f"[{parent}, {parent}]"


def test_a_parent_already_failed_side_refuses_a_default_child_only(client):
    live = client.post("/submit", json=_plain()).json()["id"]
    dead = client.post("/submit", json=_plain()).json()["id"]
    assert client.post(f"/jobs/{dead}/cancel").status_code == 200

    refused = client.post("/submit", json=_plain(depends_on=[live, dead]))
    assert refused.status_code == 400
    assert refused.json() == {
        "detail": (
            f"depends_on parent {dead} is already cancelled (a failed-side terminal); a "
            "default-policy dependent would never dispatch. Resubmit the parent, or pass "
            "depends_on_any_exit to proceed on any terminal state."
        )
    }
    assert _job_count(client) == 2

    any_exit = client.post("/submit", json=_plain(depends_on=[dead], depends_on_any_exit=True))
    assert any_exit.status_code == 200, any_exit.text
    assert (any_exit.json()["state"], any_exit.json()["depends_on_any_exit"]) == ("queued", True)
    default = client.post("/submit", json=_plain(depends_on=[live]))
    assert default.status_code == 200, default.text
    assert (default.json()["state"], default.json()["depends_on_any_exit"]) == ("queued", False)


def test_a_windows_mount_cwd_must_be_pinned_to_one_host(client):
    _worker(client, "desktop")
    _worker(client, "laptop")

    refused = client.post("/submit", json=_plain(cwd="/mnt/c/work"))
    assert refused.status_code == 400
    assert refused.json() == {
        "detail": (
            "cwd '/mnt/c/work' is under /mnt/c/ (a Windows mount: each WSL host has its own) "
            "but host_pin='any' can route to more than one host. Pass --host <the machine "
            "whose C: drive holds it>, or stage the data under a cross-host path like /tmp "
            "or a project-scoped dir."
        )
    }
    assert _job_count(client) == 0

    pinned = client.post("/submit", json=_plain(cwd="/mnt/c/work", host_pin="desktop"))
    assert pinned.status_code == 200, pinned.text
    assert (pinned.json()["cwd"], pinned.json()["host_pin"]) == ("/mnt/c/work", "desktop")


def test_a_cwd_no_worker_mounts_is_refused_and_a_mounted_one_is_accepted(client):
    _worker(client, "desktop", mount_roots=["/home"])
    _worker(client, "laptop", mount_roots=["/home", "/data"])

    anywhere = client.post("/submit", json=_plain(cwd="/scratch/x"))
    assert anywhere.status_code == 400
    assert anywhere.json() == {
        "detail": (
            "cwd '/scratch/x' is under no known worker's mount_roots; no host can run it. "
            "Pass --host <the-host-that-has-it>, or stage under a shared path (e.g. /tmp)."
        )
    }
    pinned = client.post("/submit", json=_plain(cwd="/data/x", host_pin="desktop"))
    assert pinned.status_code == 400
    assert pinned.json() == {
        "detail": (
            "cwd '/data/x' is under no mount_root of host_pin='desktop' (roots: ['/home']). "
            "Pass --host <a-host-that-has-it>, or stage the data under a path that host "
            "advertises."
        )
    }
    assert _job_count(client) == 0

    mounted = client.post("/submit", json=_plain(cwd="/data/x"))
    assert mounted.status_code == 200, mounted.text
    assert (mounted.json()["cwd"], mounted.json()["warning"]) == ("/data/x", None)


def test_a_cwd_identity_is_stored_reported_and_emitted(rooted_logs):
    client, logs_dir = rooted_logs
    before = _mark(logs_dir)
    body = {"cmd": ["true"], "cwd": "/home/user/beta/sweeps", "project": "stage2_sweep"}

    plan = client.post("/submit", json={**body, "dry_run": True}).json()
    assert plan["validation"]["effective_project"] == "beta"
    assert plan["validation"]["effective_matched_root"] == "/home/user/beta"
    r = client.post("/submit", json=body)

    assert r.status_code == 200, r.text
    info = r.json()
    jid = info["id"]
    assert (info["project"], info["project_label"], info["priority"]) == (
        "beta",
        "stage2_sweep",
        78,
    )
    assert _events(logs_dir, before) == [
        _submitted(jid, "beta", priority=78),
        {
            **_event("cwd_identity_applied", jid, "beta"),
            "payload": {
                "project": "beta",
                "project_label": "stage2_sweep",
                "matched_root": "/home/user/beta",
            },
        },
    ]


def test_a_typed_name_that_is_registered_keeps_no_label_and_no_identity_event(rooted_logs):
    client, logs_dir = rooted_logs
    before = _mark(logs_dir)

    r = client.post("/submit", json={"cmd": ["true"], "cwd": "/home/user/beta", "project": "beta"})

    assert r.status_code == 200, r.text
    info = r.json()
    assert (info["project"], info["project_label"]) == ("beta", None)
    assert _row(client, info["id"]).project_label is None
    assert _events(logs_dir, before) == [_submitted(info["id"], "beta", priority=78)]


def _mid_submit(client, monkeypatch, states: dict[int, str], *, prune: bool = False) -> list:
    """After submit's validation read and before its insert, from another
    connection: move each job in `states` to its state, then, with `prune`,
    run the broker's retention prune at T with a 7-day window.
    `_serialization_warning` runs in that window (see
    tests/test_h1_real_race_regression.py). Returns a list that records that
    it fired."""
    real = submit._serialization_warning
    fired: list = []
    if prune:
        monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "7")

    def race_then_warn(*a, **kw):
        if not fired:
            fired.append(states)
            with client.app.state.engine.begin() as conn:
                for job_id, state in states.items():
                    conn.execute(update(Job).where(Job.id == job_id).values(state=state))
            if prune:
                fired.append(client.app.state.prune_old_jobs(T))
        return real(*a, **kw)

    monkeypatch.setattr(submit, "_serialization_warning", race_then_warn)
    return fired


def _completed_long_ago(client) -> int:
    """A job that completed 30 days before T: retention's to delete."""
    job_id = client.post("/submit", json=_plain()).json()["id"]
    _set(client, job_id, state="completed", finished_at=T - timedelta(days=30))
    return job_id


PRUNED_ONE = _event("jobs_pruned", None, None, count=1, retention_days=7)


def _cascaded(child, parent, parent_state="failed", project="project-a") -> dict:
    return _event(
        "job_cancelled",
        child,
        project,
        prior_state="queued",
        by="cascade",
        parent_job=parent,
        parent_state=parent_state,
    )


def test_a_parent_that_fails_mid_submit_cancels_the_child_after_its_submit_event(
    client, logs_dir, monkeypatch
):
    """The sweep passes over a live parent and cancels the child once for a
    parent named twice. The child of the live parent alone is the positive
    control."""
    live = client.post("/submit", json=_plain()).json()["id"]
    parent = client.post("/submit", json=_plain()).json()["id"]
    before = _mark(logs_dir)
    fired = _mid_submit(client, monkeypatch, {parent: "failed"})

    r = client.post("/submit", json=_plain(depends_on=[live, parent, parent]))

    assert fired
    assert r.status_code == 200, r.text
    child = r.json()["id"]
    row = _row(client, child)
    assert (row.state, row.finished_at, row.warning) == (
        "cancelled",
        T,
        f"parent_failed: {parent} → failed",
    )
    assert _events(logs_dir, before) == [
        _submitted(child, "project-a", priority=55),
        _cascaded(child, parent),
    ]

    kept = client.post("/submit", json=_plain(depends_on=[live]))
    assert kept.status_code == 200, kept.text
    assert (kept.json()["state"], _row(client, kept.json()["id"]).state) == ("queued", "queued")


def test_the_response_reports_the_child_the_sweep_cancelled(client, monkeypatch):
    """The sweep cancels with a table-level CAS while the session keeps its
    objects across commits (expire_on_commit=False), so the response, built
    from the job as inserted, said QUEUED for a row that said CANCELLED. The
    child of a live parent is the positive control."""
    live = client.post("/submit", json=_plain()).json()["id"]
    parent = client.post("/submit", json=_plain()).json()["id"]
    kept = client.post("/submit", json=_plain(depends_on=[live]))
    assert kept.status_code == 200, kept.text
    assert kept.json()["state"] == "queued"
    assert kept.json() == client.get(f"/jobs/{kept.json()['id']}").json()
    fired = _mid_submit(client, monkeypatch, {parent: "failed"})

    # One parent, the common shape: still the session's copy from the reject
    # loop when the sweep reads it.
    r = client.post("/submit", json=_plain(depends_on=[parent]))

    assert fired
    assert r.status_code == 200, r.text
    info = r.json()
    assert (info["state"], info["finished_at"], info["warning"]) == (
        "cancelled",
        T_ISO,
        f"parent_failed: {parent} → failed",
    )
    assert info == client.get(f"/jobs/{info['id']}").json()


def test_a_parent_pruned_mid_submit_does_not_end_the_sweep(client, logs_dir, monkeypatch):
    """Retention deletes `old` (completed long ago) while `parent` fails, both
    mid-submit: the sweep must pass over the missing parent and still cancel
    the child for the failed one. The child of a parent that stays live is the
    positive control."""
    old = _completed_long_ago(client)
    parent = client.post("/submit", json=_plain()).json()["id"]
    live = client.post("/submit", json=_plain()).json()["id"]
    before = _mark(logs_dir)
    fired = _mid_submit(client, monkeypatch, {parent: "failed"}, prune=True)

    r = client.post("/submit", json=_plain(depends_on=[old, parent]))

    assert fired == [{parent: "failed"}, 1]
    assert r.status_code == 200, r.text
    child = r.json()["id"]
    row = _row(client, child)
    assert (row.state, row.finished_at, row.warning) == (
        "cancelled",
        T,
        f"parent_failed: {parent} → failed",
    )
    assert _events(logs_dir, before) == [
        PRUNED_ONE,
        _submitted(child, "project-a", priority=55),
        _cascaded(child, parent),
    ]

    kept = client.post("/submit", json=_plain(depends_on=[live]))
    assert kept.status_code == 200, kept.text
    assert (kept.json()["state"], _row(client, kept.json()["id"]).state) == ("queued", "queued")


@pytest.mark.parametrize(
    ("fails", "state"),
    [(False, "queued"), (True, "cancelled")],
    ids=["its-only-parent", "named-around-a-failed-parent"],
)
def test_a_parent_pruned_mid_submit_that_the_session_still_holds(
    client, logs_dir, monkeypatch, fails, state
):
    """The reject loop leaves the last parent it read in the session. When
    retention pruned that row mid-submit, the sweep's session.refresh() raised
    InvalidRequestError (it caught ObjectDeletedError): /submit answered 500
    for a child it had committed, wrote no job_submitted, and swept no parent
    after it, so a child of a parent that failed meanwhile stayed QUEUED for
    good. A pruned parent counts as satisfied. The same parent before the
    prune is the positive control."""
    old = _completed_long_ago(client)
    doomed = client.post("/submit", json=_plain()).json()["id"]
    control = client.post("/submit", json=_plain(depends_on=[old]))
    assert control.status_code == 200, control.text
    assert control.json()["state"] == "queued"
    depends_on = [old, doomed, old] if fails else [old]
    states = {doomed: "failed"} if fails else {}
    before = _mark(logs_dir)
    fired = _mid_submit(client, monkeypatch, states, prune=True)

    r = client.post("/submit", json=_plain(depends_on=depends_on))

    assert fired == [states, 1]
    assert r.status_code == 200, r.text
    info = r.json()
    assert (info["state"], info["depends_on"]) == (state, depends_on)
    assert info == client.get(f"/jobs/{info['id']}").json()
    assert _events(logs_dir, before) == [
        PRUNED_ONE,
        _submitted(info["id"], "project-a", priority=55),
        *([_cascaded(info["id"], doomed)] if fails else []),
    ]


@pytest.mark.parametrize(
    ("state", "any_exit"),
    [("completed", False), ("failed", True)],
    ids=["parent-completed", "any-exit-child"],
)
def test_a_child_whose_dependency_is_still_satisfiable_stays_queued(
    client, logs_dir, monkeypatch, state, any_exit
):
    """Positive control for the race above: the sweep cancels only a
    default-policy child of a failed-side parent."""
    parent = client.post("/submit", json=_plain()).json()["id"]
    before = _mark(logs_dir)
    fired = _mid_submit(client, monkeypatch, {parent: state})

    r = client.post("/submit", json=_plain(depends_on=[parent], depends_on_any_exit=any_exit))

    assert fired
    assert r.status_code == 200, r.text
    child = r.json()["id"]
    assert (r.json()["state"], _row(client, child).state) == ("queued", "queued")
    assert _events(logs_dir, before) == [_submitted(child, "project-a", priority=55)]
