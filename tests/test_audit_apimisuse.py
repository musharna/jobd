"""API-misuse audit: calls in the wrong order, twice, with the wrong types or
after close, and whether the caller gets a clear error or silent corruption.

Every test drives the real code: the broker through `build_app` + TestClient,
the MCP tools over the real protocol against that broker, the loaders on real
files. Nothing here starts a broker service, a worker, a systemd scope or a
GPU process.

Each test carries a positive control (the legitimate call succeeds with an
exact value) beside the misuse it checks. A test marked
`xfail(strict=True)` reproduces a bug in the current code: it fails today for
the reason named in `raises=`, and turns into an XPASS (a suite failure) the
day the bug is fixed, so the marker has to be removed with the fix.
"""

from __future__ import annotations

import asyncio
import json
import signal
from pathlib import Path

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from mcp.client import Client

from jobd import client as jobd_client
from jobd import events as jobd_events
from jobd.app import build_app
from jobd.broker.joblog import job_log_path
from jobd.client import JobdClient
from jobd.config import load_project_overrides
from jobd.db import init_db, migrate
from jobd.mcp.server import build_server

# A failed `assert` or a `pytest.raises` that saw nothing: the two ways the
# xfail tests below fail for their stated reason (and not, say, a NameError).
_ASSERTION = (AssertionError, pytest.fail.Exception)

_HB = {
    "host": "w1",
    "free_vram_gb": 0,
    "unregistered_vram_gb": 0,
    "free_ram_gb": 8,
    "idle_cpus": 4,
}


def _submit(tc: TestClient, **overrides) -> int:
    body = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a", **overrides}
    r = tc.post("/submit", json=body)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _claim_and_start(tc: TestClient, job_id: int) -> dict[str, str]:
    """Claim `job_id` as worker w1 and report it started. Returns the run's
    report headers (what the real worker sends on /started and /complete)."""
    assert tc.post("/heartbeat", json=_HB).status_code == 200
    claim = tc.post("/next-job", json=_HB).json()
    assert claim is not None and claim["id"] == job_id, claim
    headers = {"X-Jobd-Worker": "w1", "X-Jobd-Dispatch": str(claim["dispatch_seq"])}
    r = tc.post(f"/jobs/{job_id}/started", headers=headers)
    assert r.status_code == 200 and r.json()["state"] == "running", r.text
    return headers


def _events_for(logs_dir: Path, job_id: int) -> list[tuple[str, object]]:
    rows = [json.loads(ln) for ln in (logs_dir / "events.jsonl").read_text().splitlines()]
    return [(r["event"], r["payload"].get("by")) for r in rows if r["job_id"] == job_id]


# ---------------------------------------------------------------------------
# Broker routes called in the wrong order or twice
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=_ASSERTION,
    reason="cancel then preempt on a running job overwrites signal=cancel with preempt, "
    "so the cancelled job is retried and re-runs",
)
def test_preempt_after_cancel_keeps_the_cancel_and_the_job_is_not_retried(client):
    # Positive control: a running job the user cancelled, whose workload then
    # exits 1 on its own, ends FAILED with no retry even though it has
    # max_retries=1 (`complete_job`: a pending cancel is the user's word that
    # this job is over).
    ctl = _submit(client, preemptible=True, max_retries=1)
    ctl_hdrs = _claim_and_start(client, ctl)
    assert client.post(f"/jobs/{ctl}/cancel").status_code == 200
    assert client.get(f"/jobs/{ctl}/signal").json() == {"signal": "cancel"}
    done = client.post(f"/jobs/{ctl}/complete", headers=ctl_hdrs, json={"exit_code": 1}).json()
    assert (done["state"], done["attempt"]) == ("failed", 0)

    # Misuse: the same sequence with a preempt between the cancel and the
    # workload's exit. The preempt answers 200 and replaces the user's cancel,
    # after which the retry rule no longer sees a pending cancel and requeues
    # the job: a job the user cancelled runs again.
    job = _submit(client, preemptible=True, max_retries=1)
    hdrs = _claim_and_start(client, job)
    assert client.post(f"/jobs/{job}/cancel").status_code == 200
    client.post(f"/jobs/{job}/preempt")
    assert client.get(f"/jobs/{job}/signal").json() == {"signal": "cancel"}
    done = client.post(f"/jobs/{job}/complete", headers=hdrs, json={"exit_code": 1}).json()
    assert (done["state"], done["attempt"]) == ("failed", 0), done


@pytest.mark.xfail(
    strict=True,
    raises=_ASSERTION,
    reason="a second cancel of a running job emits a second job_cancelled event "
    "(a queued job's second cancel emits none)",
)
def test_cancelling_a_running_job_twice_records_one_cancellation(client_logs):
    tc, logs_dir = client_logs
    # Positive control: cancel is idempotent for a queued job — the second call
    # answers 200, changes nothing and records nothing.
    queued = _submit(tc)
    first = tc.post(f"/jobs/{queued}/cancel")
    second = tc.post(f"/jobs/{queued}/cancel")
    assert (first.status_code, first.json()["state"]) == (200, "cancelled")
    assert (second.status_code, second.json()["state"]) == (200, "cancelled")
    assert [e for e in _events_for(logs_dir, queued) if e[0] == "job_cancelled"] == [
        ("job_cancelled", "user")
    ]

    # Misuse: the same double cancel on a running job. Both answer 200 with the
    # signal armed once; the event log (and jobd_events_total, which counts
    # every emit) should say it was cancelled once.
    running = _submit(tc)
    _claim_and_start(tc, running)
    for _ in range(2):
        r = tc.post(f"/jobs/{running}/cancel")
        assert (r.status_code, r.json()["state"]) == (200, "running")
    assert tc.get(f"/jobs/{running}/signal").json() == {"signal": "cancel"}
    cancels = [e for e in _events_for(logs_dir, running) if e[0] == "job_cancelled"]
    assert cancels == [("job_cancelled", "user_signal_pending")], cancels


def test_started_twice_records_one_start_and_cancel_after_complete_is_a_noop(client_logs):
    """A worker that re-sends /started, or a user who cancels a job that has
    already finished, must change nothing (both are retried in practice)."""
    tc, logs_dir = client_logs
    job = _submit(tc)
    hdrs = _claim_and_start(tc, job)
    again = tc.post(f"/jobs/{job}/started", headers=hdrs)
    assert (again.status_code, again.json()["state"]) == (200, "running")
    done = tc.post(f"/jobs/{job}/complete", headers=hdrs, json={"exit_code": 0}).json()
    assert (done["state"], done["exit_code"]) == ("completed", 0)
    late = tc.post(f"/jobs/{job}/cancel")
    assert (late.status_code, late.json()["state"]) == (200, "completed")
    assert tc.get(f"/jobs/{job}/signal").json() == {"signal": None}
    assert [e for e, _ in _events_for(logs_dir, job)] == [
        "job_submitted",
        "job_dispatched",
        "job_started",
        "job_completed",
    ]
    # A /started from a run that is not this claim is refused, not applied.
    stale = tc.post(f"/jobs/{job}/started", headers={**hdrs, "X-Jobd-Dispatch": "99"})
    assert stale.status_code == 409, stale.text


# ---------------------------------------------------------------------------
# Job arrays: sweep values substituted into a template
# ---------------------------------------------------------------------------


def _member_cmd(tc: TestClient, cmd: list[str], sweep: list[dict]) -> list[str]:
    r = tc.post("/submit", json={"cmd": cmd, "cwd": "/tmp", "project": "project-a", "sweep": sweep})
    assert r.status_code == 200, r.text
    (member,) = r.json()["job_ids"]
    return tc.get(f"/jobs/{member}").json()["cmd"]


@pytest.mark.xfail(
    strict=True,
    raises=_ASSERTION,
    reason="arrays.render_template re-scans substituted values, so a sweep value holding "
    "another axis's {key} expands or not depending on axis order",
)
def test_a_sweep_member_command_does_not_depend_on_axis_order(client):
    # Positive control: plain values land where their placeholders are, in
    # either axis order.
    plain_ab = [{"key": "lr", "values": ["0.1"]}, {"key": "seed", "values": ["7"]}]
    plain_ba = list(reversed(plain_ab))
    for sweep in (plain_ab, plain_ba):
        assert _member_cmd(client, ["echo", "{lr}", "{seed}"], sweep) == ["echo", "0.1", "7"]

    # Misuse: a value that itself looks like a placeholder. jobd.arrays says
    # "Order across keys is irrelevant because replacements are literal", but
    # with lr first the value "{seed}" is substituted again by the seed axis
    # ("1"), and with seed first it is left as written ("{seed}").
    ab = [{"key": "lr", "values": ["{seed}"]}, {"key": "seed", "values": ["1"]}]
    ba = list(reversed(ab))
    assert _member_cmd(client, ["echo", "{lr}"], ab) == _member_cmd(client, ["echo", "{lr}"], ba)


# ---------------------------------------------------------------------------
# Wrong types and out-of-range arguments to library functions
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=_ASSERTION,
    reason="job_log_path(logs_dir, 7.9) truncates to 7.log, another job's log, "
    "instead of raising ValueError as documented",
)
def test_job_log_path_refuses_a_non_integer_id_instead_of_naming_another_job(tmp_path):
    # Positive control: an int, and the str a path parameter arrives as, both
    # name the same file; a non-numeric string is refused with ValueError.
    assert job_log_path(tmp_path, 7) == tmp_path / "7.log"
    assert job_log_path(tmp_path, "7") == tmp_path / "7.log"
    with pytest.raises(ValueError, match="invalid literal for int"):
        job_log_path(tmp_path, "../7")
    # Misuse: a float. The docstring: "Raises ValueError if `job_id` is not an
    # integer — a caller that has lost track of what it is holding should fail
    # loudly rather than compose a path out of it." int(7.9) is 7.
    with pytest.raises(ValueError):
        job_log_path(tmp_path, 7.9)


@pytest.mark.xfail(
    strict=True,
    raises=_ASSERTION,
    reason="events.read_events(limit=0) returns one row: the limit is checked after "
    "the first row is appended",
)
def test_read_events_returns_no_more_rows_than_limit_even_for_zero(tmp_path):
    for n in range(3):
        jobd_events.append_event(tmp_path, {"ts": "2026-01-01T00:00:00+00:00", "n": n})
    # Positive control: limit=2 is the two newest rows, newest last.
    rows = jobd_events.read_events(tmp_path, match=lambda r: True, cutoff=None, limit=2)
    assert [r["n"] for r in rows] == [1, 2]
    # Misuse: "Return up to ``limit`` matching event rows". The broker's route
    # clamps to >= 1 before calling, but the function is public and limit=0 or
    # a negative limit hands back the newest row.
    for limit in (0, -1):
        rows = jobd_events.read_events(tmp_path, match=lambda r: True, cutoff=None, limit=limit)
        assert rows == [], (limit, rows)


@pytest.fixture
def _sigterm_restored(monkeypatch):
    """install_preemption_handler replaces SIGTERM and module state; put both back."""
    before = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(jobd_client, "_preempt_state", dict(jobd_client._preempt_state))
    yield
    signal.signal(signal.SIGTERM, before)


@pytest.mark.xfail(
    strict=True,
    raises=_ASSERTION,
    reason="time_remaining() returns the raw JOBD_CHECKPOINT_GRACE_S before SIGTERM, "
    "so a negative grace comes back negative despite 'never returns negative'",
)
def test_time_remaining_is_never_negative(monkeypatch, _sigterm_restored):
    # Positive control: the grace the worker exports is what a checkpoint_fn
    # sees before SIGTERM lands, and the handler is installed.
    monkeypatch.setenv("JOBD_CHECKPOINT_GRACE_S", "30")
    jobd_client.install_preemption_handler(lambda remaining: None)
    assert jobd_client.time_remaining() == 30.0
    assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
    # Misuse: a negative grace. The docstring: "Floors at 0; never returns
    # negative." The SIGTERM-side branch floors; the pre-SIGTERM branch does not.
    monkeypatch.setenv("JOBD_CHECKPOINT_GRACE_S", "-5")
    jobd_client.install_preemption_handler(lambda remaining: None)
    assert jobd_client.time_remaining() == 0.0


def _broker_with_overlay(tmp_path: Path, overlay: str, name: str):
    """build_app over the conftest projects (project-a at 55) with `overlay`
    as the runtime priority-override file."""
    (tmp_path / "projects.yaml").write_text(
        "projects:\n  project-a: { priority: 55 }\n  _default: { priority: 40 }\n"
    )
    (tmp_path / "profiles.yaml").write_text("profiles: {}\n")
    (tmp_path / "classifier.yaml").write_text("rules: []\n")
    path = tmp_path / f"{name}.yaml"
    path.write_text(overlay)
    return build_app(
        db_url=f"sqlite:///{tmp_path}/{name}.db",
        projects_path=tmp_path / "projects.yaml",
        profiles_path=tmp_path / "profiles.yaml",
        classifier_path=tmp_path / "classifier.yaml",
        logs_path=tmp_path / f"{name}-logs",
        project_overrides_path=path,
    )


@pytest.mark.xfail(
    strict=True,
    raises=OverflowError,
    reason="a .inf priority in the override overlay raises OverflowError out of "
    "load_project_overrides, so build_app (the broker) cannot start",
)
def test_an_infinite_priority_override_does_not_stop_the_broker_starting(tmp_path):
    # Positive control: an overlay overrides project-a's priority, and an entry
    # that is not a number ("nan", which int() refuses with ValueError) is
    # ignored as the loader's docstring promises — the broker starts.
    ok = _broker_with_overlay(tmp_path, "priorities:\n  project-a: 70\n  junk: .nan\n", "ok")
    assert TestClient(ok).get("/projects").json()["project-a"] == {"priority": 70}
    path = tmp_path / "direct.yaml"
    path.write_text("priorities:\n  project-a: 70\n  junk: .nan\n")
    assert load_project_overrides(path) == {"project-a": 70}
    # Misuse: YAML's `.inf` is a float that int() refuses with OverflowError,
    # which the loader's `except (TypeError, ValueError)` does not catch. The
    # overlay is optional runtime state: "a broker must always start from its
    # git baseline alone".
    bad = _broker_with_overlay(tmp_path, "priorities:\n  project-a: 70\n  junk: .inf\n", "bad")
    assert TestClient(bad).get("/projects").json()["project-a"] == {"priority": 70}


# ---------------------------------------------------------------------------
# MCP tools: the same argument twice
# ---------------------------------------------------------------------------


def _mcp_call(server, name: str, args: dict) -> tuple[bool, dict | str]:
    async def go():
        async with Client(server) as cl:
            return await cl.call_tool(name, args)

    r = asyncio.run(go())
    text = r.content[0].text
    try:
        return bool(r.is_error), json.loads(text)
    except json.JSONDecodeError:
        return bool(r.is_error), text


@pytest.mark.xfail(
    strict=True,
    raises=_ASSERTION,
    reason="jobd_list with a state named twice fetches it twice and returns every "
    "matching job twice",
)
def test_jobd_list_with_a_repeated_state_lists_each_job_once(app):
    c = JobdClient(base_url="http://testserver")
    c._client = TestClient(app)
    tc = c._client
    ids = [_submit(tc), _submit(tc)]
    server = build_server(client=c)
    # Positive control: one state, each queued job once, newest first.
    is_err, out = _mcp_call(server, "jobd_list", {"state": ["queued"]})
    assert not is_err, out
    assert [j["job_id"] for j in out["jobs"]] == sorted(ids, reverse=True)
    assert out["counts"] == {"queued": 2}
    # Misuse: the schema accepts ["queued", "queued"] (no uniqueItems). Either
    # refusing it as invalid_arguments or listing each job once is a clear
    # answer; listing each job twice beside counts {"queued": 2} is not.
    is_err, out = _mcp_call(server, "jobd_list", {"state": ["queued", "queued"]})
    if is_err:
        assert out["error"]["kind"] == "invalid_arguments", out
    else:
        assert [j["job_id"] for j in out["jobs"]] == sorted(ids, reverse=True), out["jobs"]


# ---------------------------------------------------------------------------
# Lifecycle: after close, and setup steps in the other order
# ---------------------------------------------------------------------------


def test_a_closed_client_refuses_to_send_and_says_why(app):
    c = JobdClient(base_url="http://testserver")
    c._client = TestClient(app)
    # Positive control: inside the context the client reaches the real broker.
    with c:
        assert c.get("/health").status_code == 200
        job = c.submit({"cmd": ["true"], "cwd": "/tmp", "project": "project-a"})
        assert c.status(job["id"])["state"] == "queued"
    # After close: a clear RuntimeError naming the closed client, raised before
    # anything is sent — not a BrokerUnreachable that would send the operator
    # to check the network, and not a silent success.
    with pytest.raises(RuntimeError, match="client has been closed"):
        c.status(job["id"])
    with pytest.raises(RuntimeError, match="client has been closed"):
        c.cancel(job["id"])
    # The cancel above never reached the broker.
    assert TestClient(app).get(f"/jobs/{job['id']}").json()["state"] == "queued"


def test_migrate_and_init_db_converge_in_either_order_and_when_repeated(tmp_path):
    """build_app runs init_db then migrate. Run in the other order, and each
    twice, on a database from before the capability columns, they must reach
    the schema a fresh database gets — not raise on a duplicate column/index."""
    fresh = sa.create_engine(f"sqlite:///{tmp_path}/fresh.db")
    init_db(fresh)
    migrate(fresh)

    old = sa.create_engine(f"sqlite:///{tmp_path}/old.db")
    with old.begin() as conn:
        conn.execute(
            sa.text(
                "CREATE TABLE jobs (id INTEGER PRIMARY KEY, project VARCHAR(100), "
                "host_pin VARCHAR(50), priority INTEGER, state VARCHAR(30), cmd_json TEXT, "
                "cwd TEXT, env_json TEXT, preemptible BOOLEAN, vram_gb FLOAT, ram_gb FLOAT, "
                "cpus INTEGER, worker VARCHAR(50), session_id VARCHAR(100), "
                "submitted_at DATETIME, started_at DATETIME, finished_at DATETIME, "
                "exit_code INTEGER, signal VARCHAR(30), profile VARCHAR(100))"
            )
        )
    migrate(old)
    migrate(old)
    init_db(old)
    init_db(old)

    def schema(engine) -> dict[str, set[str]]:
        insp = sa.inspect(engine)
        return {t: {c["name"] for c in insp.get_columns(t)} for t in insp.get_table_names()}

    def indexes(engine) -> set[str]:
        return {i["name"] for i in sa.inspect(engine).get_indexes("jobs")}

    assert schema(old) == schema(fresh)
    assert {"ix_jobs_project_label", "ix_jobs_project_finished_at"} <= indexes(old)
    # Control that the comparison can fail: the old table really was missing
    # columns before migrate (fresh has them, a bare pre-migration copy does not).
    bare = sa.create_engine(f"sqlite:///{tmp_path}/bare.db")
    with bare.begin() as conn:
        conn.execute(sa.text("CREATE TABLE jobs (id INTEGER PRIMARY KEY)"))
    assert schema(bare)["jobs"] != schema(fresh)["jobs"]
