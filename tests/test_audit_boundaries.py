"""Boundary values at jobd's public entry points: zero, one, the maximum and one
past it, empty collections, very long and unencodable strings, NaN/inf and
negative numbers.

Each test holds the legitimate value beside the edge it probes, so a test that
passes cannot be passing because the path under test was never reached.

Tests marked `xfail(strict=True)` reproduce a real defect in the current code;
each names its failure with `raises=` so that it can only "pass as xfail" for
the stated reason. When the defect is fixed the test XPASSes, strict mode turns
that into a failure, and the marker is removed. Each one asserts what a caller
needs (the broker keeps answering, a sweep keeps running) rather than how the
fix must be written, where more than one fix is reasonable.

Nothing here starts a broker process, a worker, a systemd scope or a GPU
process: the broker is the in-process ASGI app (`build_app`) behind Starlette's
TestClient, and the worker paths are called as functions.
"""

from __future__ import annotations

import json
import math
import threading
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from job_cli.cli import _fmt_duration_short, _parse_array_token, exit_for
from jobd import arrays, ctest_eta, envnum, timewindow
from jobd.broker import sweeper
from jobd.broker.vram_peaks import peak_fields
from jobd.db import Job, Worker
from jobd.estimator import CMD_HEAD_MAX, _quantile, cmd_head
from jobd.matcher import GPU_IMPLICIT_FLOOR_GB, vram_request_gb
from jobd.models import JobRequires
from jobd.worker import job_worker

SUBMIT = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a"}
HEARTBEAT = {
    "host": "h1",
    "free_vram_gb": 8,
    "unregistered_vram_gb": 0,
    "free_ram_gb": 16,
    "idle_cpus": 4,
}
# A lone UTF-16 surrogate. JSON may carry it as the escape \ud800 (RFC 8259
# allows any \uXXXX), Python's json module decodes it to a str holding U+D800,
# and nothing that encodes UTF-8 can write it back: not SQLite's driver and not
# the broker's JSON response renderer.
LONE_SURROGATE = "\ud800"


@pytest.fixture
def api(app) -> TestClient:
    """The standard broker, answering a crash with its 500 instead of raising
    it into the test, so a test can read the status a real client would see."""
    return TestClient(app, raise_server_exceptions=False)


def _post_raw(api: TestClient, path: str, body: dict):
    """POST `body` as the JSON text `json.dumps` writes (ASCII, so a lone
    surrogate travels as its \\uXXXX escape). httpx's own `json=` encodes to
    UTF-8 first and cannot send one at all."""
    return api.post(path, content=json.dumps(body), headers={"content-type": "application/json"})


def _job_ids(api: TestClient) -> list[int]:
    r = api.get("/jobs")
    assert r.status_code == 200, f"GET /jobs answered {r.status_code}: {r.text[:200]}"
    return sorted(j["id"] for j in r.json())


# --------------------------------------------------------------------------
# Lone surrogates: accepted by the strict JSON reader, refused by every writer
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="/submit stores a cmd arg holding a lone surrogate, answers 500, and "
    "every later GET /jobs and GET /jobs/{id} answers 500",
)
def test_a_cmd_arg_with_a_lone_surrogate_does_not_break_the_job_list(api):
    # Control: a non-ASCII argument that UTF-8 can hold round-trips exactly.
    ok = _post_raw(api, "/submit", {**SUBMIT, "cmd": ["echo", "é ✓"]})
    assert ok.status_code == 200, ok.text
    control_id = ok.json()["id"]
    assert api.get(f"/jobs/{control_id}").json()["cmd"] == ["echo", "é ✓"]
    assert _job_ids(api) == [control_id]

    bad = _post_raw(api, "/submit", {**SUBMIT, "cmd": ["echo", LONE_SURROGATE]})

    # Whatever /submit decided, the queue must still be listable...
    listed = api.get("/jobs")
    assert listed.status_code == 200, f"GET /jobs answered {listed.status_code} after the submit"
    assert api.get(f"/jobs/{control_id}").status_code == 200
    # ...and the submit itself is a refusal or an accepted job, never a 500.
    assert bad.status_code in (200, 422), bad.status_code
    expected = [control_id] + ([bad.json()["id"]] if bad.status_code == 200 else [])
    assert sorted(j["id"] for j in listed.json()) == expected


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="/submit accepts an env value holding a lone surrogate; /next-job then "
    "claims the job (state 'assigned') and answers 500, so no worker ever gets it",
)
def test_an_env_value_with_a_lone_surrogate_does_not_strand_a_claimed_job(api):
    # Control: a claim delivers the job's real env to the worker.
    ok = _post_raw(api, "/submit", {**SUBMIT, "env": {"GREETING": "héllo"}})
    assert ok.status_code == 200, ok.text
    claimed = api.post("/next-job", json=HEARTBEAT)
    assert claimed.status_code == 200, claimed.text
    assert claimed.json()["id"] == ok.json()["id"]
    assert claimed.json()["env"] == {"GREETING": "héllo"}

    bad = _post_raw(api, "/submit", {**SUBMIT, "env": {"GREETING": LONE_SURROGATE}})
    assert bad.status_code in (200, 422), bad.status_code

    nxt = api.post("/next-job", json={**HEARTBEAT, "host": "h2"})
    assert nxt.status_code == 200, f"/next-job answered {nxt.status_code}: {nxt.text[:200]}"
    delivered = nxt.json()
    # A job may only be 'assigned' to h2 if h2 was actually handed it.
    stranded = [
        j["id"]
        for j in api.get("/jobs").json()
        if j["state"] == "assigned" and j["worker"] == "h2"
        and (delivered is None or j["id"] != delivered["id"])
    ]  # fmt: skip
    assert stranded == []


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="/heartbeat stores a tag holding a lone surrogate (200), and every "
    "later GET /workers answers 500",
)
def test_a_worker_tag_with_a_lone_surrogate_does_not_break_the_worker_list(api):
    ok = _post_raw(api, "/heartbeat", {**HEARTBEAT, "tags": ["cuda-8gb", "é"]})
    assert ok.status_code == 200, ok.text
    workers = api.get("/workers")
    assert workers.status_code == 200, workers.text
    assert [(w["host"], w["tags"]) for w in workers.json()] == [("h1", ["cuda-8gb", "é"])]

    bad = _post_raw(api, "/heartbeat", {**HEARTBEAT, "host": "h2", "tags": [LONE_SURROGATE]})
    assert bad.status_code in (200, 422), bad.status_code

    after = api.get("/workers")
    assert after.status_code == 200, f"GET /workers answered {after.status_code}"
    hosts = sorted(w["host"] for w in after.json())
    assert hosts == (["h1", "h2"] if bad.status_code == 200 else ["h1"])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="POST /events stores a payload holding a lone surrogate (204), and "
    "every later GET /events answers 500",
)
def test_an_event_payload_with_a_lone_surrogate_does_not_break_the_event_feed(api):
    ok = _post_raw(
        api, "/events", {"source": "hook", "event": "audit-probe", "payload": {"k": "é"}}
    )
    assert ok.status_code == 204, ok.text
    before = api.get("/events", params={"event": "audit-probe"})
    assert before.status_code == 200, before.text
    assert [r["payload"] for r in before.json()] == [{"k": "é"}]

    bad = _post_raw(
        api, "/events", {"source": "hook", "event": "audit-probe", "payload": {"k": LONE_SURROGATE}}
    )
    assert bad.status_code in (204, 422), bad.status_code

    after = api.get("/events", params={"event": "audit-probe"})
    assert after.status_code == 200, f"GET /events answered {after.status_code}"
    assert after.json()[0]["payload"] == {"k": "é"}


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="/submit answers 500 (a retryable server error, not a 422) when a "
    "plain string field holds a lone surrogate: SQLite's driver cannot encode it",
)
@pytest.mark.parametrize(
    "field",
    [
        {"cwd": LONE_SURROGATE},
        {"project": LONE_SURROGATE},
        {"host_pin": LONE_SURROGATE},
        {"session_id": LONE_SURROGATE},
        {"requires": {"arch": LONE_SURROGATE}},
        {"requires": {"needs": [LONE_SURROGATE]}},
    ],
    ids=["cwd", "project", "host_pin", "session_id", "requires.arch", "requires.needs"],
)
def test_a_string_field_with_a_lone_surrogate_is_not_a_server_error(api, field):
    # Control: the same field with an encodable non-ASCII value is accepted.
    benign = json.loads(json.dumps(field).replace("\\ud800", "\\u00e9"))
    ok = _post_raw(api, "/submit", {**SUBMIT, **benign})
    assert ok.status_code == 200, ok.text

    bad = _post_raw(api, "/submit", {**SUBMIT, **field})
    assert bad.status_code in (200, 422), f"/submit answered {bad.status_code}"
    assert _job_ids(api) == [ok.json()["id"]] + (
        [bad.json()["id"]] if bad.status_code == 200 else []
    )


# --------------------------------------------------------------------------
# cuda-Ngb tier tags: the number inside the tag is unbounded
# --------------------------------------------------------------------------


def test_cuda_tier_tag_resolution_at_zero_one_and_the_largest_float():
    def tags(*t: str) -> JobRequires:
        return JobRequires(needs=list(t))

    # 0 and negatives are no tier; a bare gpu=True then falls to the floor.
    assert vram_request_gb(0, tags("cuda-0gb")) == 0.0
    assert vram_request_gb(0, JobRequires(gpu=True, needs=["cuda-0gb"])) == GPU_IMPLICIT_FLOOR_GB
    assert vram_request_gb(0, tags("cuda--8gb")) == 0.0
    assert vram_request_gb(0, tags("cuda-1gb")) == 1.0
    # The largest tag wins; an explicit request beats every tag.
    assert vram_request_gb(0, tags("cuda-8gb", "cuda-24gb", "cuda-12gb")) == 24.0
    assert vram_request_gb(0.5, tags("cuda-24gb")) == 0.5
    # Not a number between the affixes: ignored.
    assert vram_request_gb(0, tags("cuda-gb", "cuda-eightgb")) == 0.0
    # 309 digits is past float's range; 308 nines is still inside it.
    assert vram_request_gb(0, tags("cuda-" + "9" * 308 + "gb")) == float("9" * 308)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="matcher._vram_request_gb calls float() on a cuda-Ngb tag's number "
    "with no bound, so a 400-digit tag raises OverflowError and /submit answers 500",
)
def test_a_cuda_tier_tag_past_float_range_is_not_a_server_error(api):
    ok = _post_raw(api, "/submit", {**SUBMIT, "requires": {"needs": ["cuda-24gb"]}})
    assert ok.status_code == 200, ok.text

    huge = "cuda-" + "9" * 400 + "gb"
    bad = _post_raw(api, "/submit", {**SUBMIT, "requires": {"needs": [huge]}})
    assert bad.status_code in (200, 422), f"/submit answered {bad.status_code}"
    assert _job_ids(api) == [ok.json()["id"]] + (
        [bad.json()["id"]] if bad.status_code == 200 else []
    )


# --------------------------------------------------------------------------
# Numeric env knobs: parsed as numbers, then used where only some numbers fit
# --------------------------------------------------------------------------


def _finish(api: TestClient, job_id: int, *, ago: timedelta) -> None:
    with api.app.state.engine.begin() as conn:
        conn.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(state="completed", finished_at=datetime.now(UTC).replace(tzinfo=None) - ago)
        )


def _start_up_refuses(monkeypatch, name: str, value: str, check) -> bool:
    """True when the start-up check refuses `name=value`, naming the variable.
    Refusing at start-up is one acceptable answer to an unusable value."""
    monkeypatch.setenv(name, value)
    try:
        check()
    except ValueError as e:
        assert name in str(e), str(e)
        return True
    return False


def test_env_number_blank_zero_negative_and_unparseable(monkeypatch):
    name = "JOBD_AUDIT_BOUNDARY_KNOB"
    monkeypatch.delenv(name, raising=False)
    assert envnum.env_number(name, 7, int) == 7
    for blank in ("", "   ", "\t"):
        monkeypatch.setenv(name, blank)
        assert envnum.env_number(name, 7, int) == 7
    monkeypatch.setenv(name, "0")
    assert envnum.env_number(name, 7, int) == 0
    monkeypatch.setenv(name, " -1 ")
    assert envnum.env_number(name, 7, int) == -1
    monkeypatch.setenv(name, "1.5")
    with pytest.raises(ValueError) as e:
        envnum.env_number(name, 7, int)
    assert str(e.value) == (
        f"{name}='1.5' is not a whole number: write the bare number (a unit, where "
        "there is one, is in the name), or unset it for the default, 7"
    )


@pytest.mark.xfail(
    strict=True,
    raises=(ValueError, OverflowError),
    reason="JOBD_ENV_SCRUB_HOURS=nan, inf or 1e300 passes sweeper.check_env() (envnum "
    "accepts any float), then timedelta(hours=...) raises in every sweep's env scrub",
)
@pytest.mark.parametrize("value", ["nan", "inf", "1e300"])
def test_env_scrub_hours_that_no_timedelta_holds(api, monkeypatch, value):
    # Control: an ordinary window scrubs a job finished before it.
    monkeypatch.setenv("JOBD_ENV_SCRUB_HOURS", "1")
    jid = _post_raw(api, "/submit", {**SUBMIT, "env": {"TOKEN": "s3cret"}}).json()["id"]
    _finish(api, jid, ago=timedelta(hours=2))
    assert api.app.state.scrub_terminal_env() == 1
    # Negative disables, as documented, including the most negative float.
    monkeypatch.setenv("JOBD_ENV_SCRUB_HOURS", "-inf")
    assert api.app.state.scrub_terminal_env() == 0

    if _start_up_refuses(monkeypatch, "JOBD_ENV_SCRUB_HOURS", value, sweeper.check_env):
        return
    # Accepted at start-up, so every sweep must be able to use it.
    assert api.app.state.scrub_terminal_env() == 0


@pytest.mark.xfail(
    strict=True,
    raises=OverflowError,
    reason="JOBD_JOB_RETENTION_DAYS=1000000 passes check_env(), then "
    "now - timedelta(days=...) leaves datetime's range in every sweep's prune",
)
def test_job_retention_days_past_year_one(api, monkeypatch):
    # Control: one day prunes a job that finished two days ago.
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "1")
    jid = _post_raw(api, "/submit", SUBMIT).json()["id"]
    _finish(api, jid, ago=timedelta(days=2))
    assert api.app.state.prune_old_jobs() == 1
    assert _job_ids(api) == []

    if _start_up_refuses(monkeypatch, "JOBD_JOB_RETENTION_DAYS", "1000000", sweeper.check_env):
        return
    keep = _post_raw(api, "/submit", SUBMIT).json()["id"]
    _finish(api, keep, ago=timedelta(days=2))
    assert api.app.state.prune_old_jobs() == 0
    assert _job_ids(api) == [keep]


def _worker_state(api: TestClient, host: str) -> str:
    with api.app.state.engine.begin() as conn:
        return conn.execute(select(Worker.state).where(Worker.host == host)).scalar_one()


def _age_heartbeat(api: TestClient, host: str, seconds: float) -> None:
    then = datetime.now(UTC).replace(tzinfo=None) - timedelta(seconds=seconds)
    with api.app.state.engine.begin() as conn:
        conn.execute(update(Worker).where(Worker.host == host).values(last_heartbeat=then))


@pytest.mark.xfail(
    strict=True,
    raises=OverflowError,
    reason="JOBD_STALE_WORKER_THRESHOLD_S=10**11 passes check_env(), then "
    "now - timedelta(seconds=...) raises inside sweep_once's first transaction, "
    "so no sweep phase (reclaim, timeouts, prunes) ever runs",
)
def test_stale_worker_threshold_past_year_one(api, monkeypatch):
    # Control: 90 s of silence is past the 60 s threshold, short of offline (120 s).
    monkeypatch.setenv("JOBD_STALE_WORKER_THRESHOLD_S", "60")
    assert api.post("/heartbeat", json=HEARTBEAT).status_code == 200
    _age_heartbeat(api, "h1", 90)
    api.app.state.sweep_once()
    assert _worker_state(api, "h1") == "stale"

    big = str(10**11)  # about 3170 years
    if _start_up_refuses(monkeypatch, "JOBD_STALE_WORKER_THRESHOLD_S", big, sweeper.check_env):
        return
    assert api.post("/heartbeat", json={**HEARTBEAT, "host": "h2"}).status_code == 200
    _age_heartbeat(api, "h2", 90)
    api.app.state.sweep_once()
    assert _worker_state(api, "h2") == "online"


@pytest.mark.xfail(
    strict=True,
    raises=OverflowError,
    reason="JOBD_WORKER_DRAIN_GRACE_S=inf passes the worker's start-up check, then "
    "drain_in_flight's Thread.join(inf) raises before any job thread is joined",
)
def test_drain_grace_that_no_join_timeout_holds(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("JOBD_WORKER_CONFIG", raising=False)
    monkeypatch.setattr(job_worker, "_drain_hooks", {})
    monkeypatch.setattr(job_worker, "_drain_event", threading.Event())
    done = threading.Thread(target=lambda: None)
    done.start()
    done.join()

    # Control: a finite grace joins the (finished) thread and reports it.
    monkeypatch.setenv("JOBD_WORKER_DRAIN_GRACE_S", "0.01")
    job_worker._check_startup_config()
    assert job_worker._drain_grace_s() == 0.01
    assert job_worker.drain_in_flight([done], grace_s=job_worker._drain_grace_s()) == {
        "signaled": 0,
        "aborted": 0,
    }
    # Zero, negative and NaN all mean the default, as documented.
    for v in ("0", "-5", "nan"):
        monkeypatch.setenv("JOBD_WORKER_DRAIN_GRACE_S", v)
        assert job_worker._drain_grace_s() == job_worker.DRAIN_GRACE_DEFAULT_S

    if _start_up_refuses(
        monkeypatch, "JOBD_WORKER_DRAIN_GRACE_S", "inf", job_worker._check_startup_config
    ):
        return
    assert job_worker.drain_in_flight([done], grace_s=job_worker._drain_grace_s()) == {
        "signaled": 0,
        "aborted": 0,
    }


# --------------------------------------------------------------------------
# /submit bounds that hold today: each limit accepted, one past it refused
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "inside", "outside"),
    [
        ("max_wall_s", [1, 7 * 24 * 3600], [0, 7 * 24 * 3600 + 1, -1]),
        ("idle_timeout_s", [1, 24 * 3600], [0, 24 * 3600 + 1]),
        ("scheduling_timeout_s", [1, 7 * 24 * 3600], [0, 7 * 24 * 3600 + 1]),
        ("checkpoint_grace_s", [1, 300], [0, 301]),
        ("max_retries", [0, 20], [-1, 21]),
        ("retry_delay_s", [0, 24 * 3600], [-1, 24 * 3600 + 1]),
        ("vram_gb", [0, 0.0, 1e-9], [-1e-9, -1]),
    ],
)
def test_submit_numeric_field_edges(api, field, inside, outside):
    for v in inside:
        r = _post_raw(api, "/submit", {**SUBMIT, field: v})
        assert r.status_code == 200, (field, v, r.text)
        assert r.json()[field] == v
    n_ok = len(_job_ids(api))
    for v in outside:
        r = _post_raw(api, "/submit", {**SUBMIT, field: v})
        assert r.status_code == 422, (field, v, r.text)
        [err] = r.json()["detail"]
        assert err["loc"] == ["body", field]
    assert len(_job_ids(api)) == n_ok == len(inside)


def test_priority_delta_and_effective_priority_clamps_up_to_int64(api):
    # project-a is priority 55 in the shared fixture. The delta is clamped to
    # [-50, 50] (models.JobSubmit), then the sum to [0, 100] (config.py), so the
    # delta's own clamp shows only on the low side: 55 - 50 = 5, not 0.
    for delta, expected in [
        (0, 55), (1, 56), (44, 99), (45, 100), (46, 100), (2**63 - 1, 100),
        (-1, 54), (-50, 5), (-51, 5), (-55, 5), (-(2**63), 5),
    ]:  # fmt: skip
        r = _post_raw(api, "/submit", {**SUBMIT, "priority_delta": delta})
        assert r.status_code == 200, (delta, r.text)
        assert r.json()["priority"] == expected, delta
    r = _post_raw(api, "/submit", {**SUBMIT, "priority_delta": 2**63})
    assert r.status_code == 422, r.text


def test_array_count_and_sweep_product_at_their_cap(api):
    r = _post_raw(api, "/submit", {**SUBMIT, "count": 1000, "cmd": ["echo", "{i}"]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["count"] == 1000
    assert len(body["job_ids"]) == 1000
    assert api.get(f"/jobs/{body['job_ids'][-1]}").json()["cmd"] == ["echo", "999"]
    assert _post_raw(api, "/submit", {**SUBMIT, "count": 1001}).status_code == 422
    assert _post_raw(api, "/submit", {**SUBMIT, "count": 0}).status_code == 422

    def axes(*sizes):
        return [{"key": f"k{n}", "values": [str(v) for v in range(s)]} for n, s in enumerate(sizes)]

    assert _post_raw(api, "/submit", {**SUBMIT, "sweep": axes(10, 10, 10)}).status_code == 200
    over = _post_raw(api, "/submit", {**SUBMIT, "sweep": axes(7, 11, 13)})  # 1001
    assert over.status_code == 422
    assert "sweep expands to 1001 members; cap is 1000" in over.text
    # An axis with no values, or an empty key, is refused; one value is one member.
    assert _post_raw(api, "/submit", {**SUBMIT, "sweep": axes(0)}).status_code == 422
    one = _post_raw(api, "/submit", {**SUBMIT, "sweep": [{"key": "x", "values": [""]}]})
    assert one.status_code == 200
    assert one.json()["count"] == 1


def test_output_tail_zero_negative_and_past_the_file(api, client_logs):
    _, logs = client_logs
    jid = _post_raw(api, "/submit", SUBMIT).json()["id"]
    logs.mkdir(parents=True, exist_ok=True)
    (logs / f"{jid}.log").write_bytes(b"abcdef")
    assert api.get(f"/jobs/{jid}/output", params={"tail": 6}).json()["tail"] == "abcdef"
    assert api.get(f"/jobs/{jid}/output", params={"tail": 1}).json()["tail"] == "f"
    assert api.get(f"/jobs/{jid}/output", params={"tail": 0}).json()["tail"] == ""
    assert api.get(f"/jobs/{jid}/output", params={"tail": -1}).json()["tail"] == ""
    assert api.get(f"/jobs/{jid}/output", params={"tail": 2**63 - 1}).json()["tail"] == "abcdef"


def test_events_limit_is_clamped_to_one_through_ten_thousand(api):
    for n in range(3):
        _post_raw(api, "/events", {"source": "hook", "event": "audit-limit", "payload": {"n": n}})
    q = {"event": "audit-limit"}
    assert [r["payload"]["n"] for r in api.get("/events", params=q).json()] == [0, 1, 2]
    assert [r["payload"]["n"] for r in api.get("/events", params={**q, "limit": 1}).json()] == [2]
    assert [r["payload"]["n"] for r in api.get("/events", params={**q, "limit": 0}).json()] == [2]
    assert [r["payload"]["n"] for r in api.get("/events", params={**q, "limit": -5}).json()] == [2]


# --------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------


def test_relative_window_at_one_zero_and_the_last_hour_before_year_one():
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    assert timewindow.relative_window("1", "h", now) == timedelta(hours=1)
    assert timewindow.relative_window("1", "w", now) == timedelta(weeks=1)
    with pytest.raises(ValueError, match="^must be positive$"):
        timewindow.relative_window("0", "h", now)
    with pytest.raises(ValueError, match="^must be digits followed by h, d or w$"):
        timewindow.relative_window("", "h", now)
    with pytest.raises(ValueError, match="^must be digits followed by h, d or w$"):
        timewindow.relative_window("-1", "h", now)
    last = (now - datetime(1, 1, 1, tzinfo=UTC)) // timedelta(hours=1)
    assert now - timewindow.relative_window(str(last), "h", now) >= datetime(1, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="^must not reach back before year 1$"):
        timewindow.relative_window(str(last + 1), "h", now)
    with pytest.raises(ValueError, match="^must not reach back before year 1$"):
        timewindow.relative_window("9" * 5000, "d", now)


def test_quantile_on_zero_one_and_two_samples():
    assert _quantile([], 0.5) == 0.0
    assert _quantile([7.0], 0.9) == 7.0
    assert _quantile([1.0, 3.0], 0.0) == 1.0
    assert _quantile([1.0, 3.0], 0.5) == 2.0
    assert _quantile([1.0, 3.0], 1.0) == 3.0
    assert _quantile([0.0, 10.0, 20.0], 0.9) == pytest.approx(18.0)


def test_cmd_head_on_empty_and_truncation_edges():
    assert cmd_head([]) == ""
    assert cmd_head([""]) == ""
    assert cmd_head(["python"]) == "python"
    assert cmd_head(["python", "-m"]) == "python"
    assert cmd_head(["python", "-u", "-m", "pkg.mod"]) == "python -m pkg.mod"
    assert cmd_head(["bash", "-c", "x" * 500]) == "bash -c"
    name = "a" * (CMD_HEAD_MAX + 1)
    assert cmd_head([name]) == "a" * CMD_HEAD_MAX
    assert cmd_head(["/x/" + "b" * CMD_HEAD_MAX]) == "b" * CMD_HEAD_MAX
    assert len(cmd_head(["python", "c" * 200 + ".py"])) == CMD_HEAD_MAX


def test_array_rendering_on_empty_and_single_inputs():
    assert arrays.render_template("", {"i": "0"}) == ""
    assert arrays.render_template("{i}{i}", {"i": "12"}) == "1212"
    assert arrays.render_template("{}{ i}{I}", {"i": "1"}) == "{}{ i}{I}"
    assert arrays.render_template("{i}", {}) == "{i}"
    assert arrays.render_cmd([], {"i": "0"}) == []
    assert arrays.render_env({}, {"i": "0"}) == {}
    assert arrays.index_subs(0) == {"i": "0"}
    assert arrays.sweep_member_subs([("x", ["a"])]) == [{"x": "a", "i": "0"}]
    assert arrays.sweep_member_subs([("x", ["a", "b"]), ("y", ["1"])]) == [
        {"x": "a", "y": "1", "i": "0"},
        {"x": "b", "y": "1", "i": "1"},
    ]
    assert arrays.sweep_member_subs([("x", [])]) == []


def test_ctest_regex_and_cost_file_edges(tmp_path, monkeypatch):
    assert ctest_eta._extract_regex(["ctest", "-R"]) is None
    assert ctest_eta._extract_regex(["ctest", "-R", ""]) == ""
    assert ctest_eta._extract_regex(["ctest", "-Rfoo"]) == "foo"
    assert ctest_eta._extract_regex(["ctest"]) is None

    temp = tmp_path / "build" / "Testing" / "Temporary"
    temp.mkdir(parents=True)
    (temp / "CTestCostData.txt").write_text(
        "only two\n"            # too few fields: skipped
        "a 0 5.0\n"             # count 0: parsed, never predicted
        "b 1 2.5\n"
        "c d 2 1.5\n"           # a name with a space
        "e x 9\n"               # non-integer count: skipped
        "---\n"
        "f 1 100\n"             # past the separator: ignored
    )  # fmt: skip
    assert ctest_eta._parse_cost_file(temp / "CTestCostData.txt") == [
        ("a", 0, 5.0),
        ("b", 1, 2.5),
        ("c d", 2, 1.5),
    ]
    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")
    pred = ctest_eta.predict_ctest(["ctest", "-R", "."], str(tmp_path))
    assert pred == ctest_eta.CtestPrediction(sum_cost_s=4.0, n_tests=2)
    assert ctest_eta.predict_ctest(["ctest", "-R", "^a$"], str(tmp_path)) is None
    assert ctest_eta.predict_ctest([], str(tmp_path)) is None
    monkeypatch.setenv("JOBD_CTEST_PARSE", "0")
    assert ctest_eta.predict_ctest(["ctest", "-R", "."], str(tmp_path)) is None


def test_peak_fields_at_zero_negative_and_non_finite():
    assert peak_fields(1, None, None) == {}
    assert peak_fields(1, 0.0, "process") == {"peak_vram_gb": 0.0, "peak_vram_method": "process"}
    assert peak_fields(1, 1e308, "card") == {"peak_vram_gb": 1e308, "peak_vram_method": "card"}
    for bad in (-1e-9, math.inf, -math.inf, math.nan):
        assert peak_fields(1, bad, "process") == {}
    assert peak_fields(1, 1.0, None) == {}
    assert peak_fields(1, None, "process") == {}
    assert peak_fields(1, 1.0, "") == {}


def test_cli_exit_status_at_zero_one_byte_wrap_and_signals():
    assert exit_for("completed", None) == 0
    assert exit_for("completed", 0) == 0
    assert exit_for("failed", None) == 1
    assert exit_for("failed", 0) == 1
    assert exit_for("failed", 1) == 1
    assert exit_for("failed", 255) == 255
    assert exit_for("failed", 256) == 1  # would read as 0 to the shell
    assert exit_for("failed", 257) == 257
    assert exit_for("failed", -15) == 143
    assert exit_for("cancelled", None) == 1
    with pytest.raises(ValueError, match="^exit_for: 'running' is not a terminal state$"):
        exit_for("running", None)


def test_cli_array_token_and_duration_edges():
    assert _parse_array_token("A0") == 0
    assert _parse_array_token("a1") == 1
    assert _parse_array_token("A") is None
    assert _parse_array_token("") is None
    assert _parse_array_token("A-1") is None
    assert _parse_array_token("A" + "9" * 4300) == int("9" * 4300)
    assert _parse_array_token("A" + "9" * 4301) is None

    assert _fmt_duration_short(None) is None
    assert _fmt_duration_short(-5) == "0s"
    assert _fmt_duration_short(0) == "0s"
    assert _fmt_duration_short(59.4) == "59s"
    assert _fmt_duration_short(59.5) == "1m"
    assert _fmt_duration_short(3599) == "59m"
    assert _fmt_duration_short(3600) == "1h00m"
    assert _fmt_duration_short(86399) == "23h59m"
    assert _fmt_duration_short(86400) == "1d0h"
