"""Exact replies of `jobd_submit`, the MCP tool that submits a job.

Its tests checked a field or two of each reply (`job_id`, `state`, `"hint" in
out`, `out.get("clamped")`), so the nightly mutation run left 56 of its 263
mutants alive (#189). The async reply's `host_pin` and `queued_at`; a finished
wait's `duration_s`, `log_returned_bytes`, empty `log_tail` fallback and the
8 KiB tail it asks the broker for; a timed-out wait's hint and `clamped` flag;
an array wait's `count`, `job_ids`, warnings, hint and `clamped` flag; the
90 s default wait and the edge of the 270 s clamp: each could be dropped,
misspelled or moved without a test noticing. Every test here compares the
whole reply, and the requests the tool made: the body it posted, how many
times it polled, and when it gave up, on a fake clock.

The respx broker answers with the real broker's field names (`id`,
`submitted_at`, `worker`). The last two tests drive the in-process broker app
instead, so the reply is also checked against what the broker recorded.
"""

from __future__ import annotations

import json
from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest
import respx

import jobd.mcp.tools as tools_mod
from jobd.client import JobdClient
from jobd.mcp.schemas import SUBMIT_INPUT
from jobd.mcp.tools import MAX_WAIT_S, POLL_INTERVAL_S, jobd_submit

URL = "http://broker.test"
SUBMITTED = "2026-01-01T12:00:00+00:00"
STARTED = "2026-01-01T12:01:00+00:00"
FINISHED = "2026-01-01T12:03:30+00:00"  # 150 s after STARTED
WARNING = "no desktop worker has sent a heartbeat in 24h"
HINT = "call jobd_status to keep polling"
ARRAY_HINT = "call jobd_status on individual members to keep polling"

ARGS = {"command": "python train.py", "project": "Proj_A", "cwd": "/work", "host": "desktop"}
# What the tool posts for ARGS: the command wrapped for bash, `host` as host_pin.
BODY = {
    "cmd": ["bash", "-c", "python train.py"],
    "cwd": "/work",
    "project": "Proj_A",
    "host_pin": "desktop",
    "submitted_via": "mcp",
}


def _job(**over) -> dict:
    """Job 7 as POST /submit and GET /jobs/{id} send it, in the broker's names
    (`id`, `worker`, `submitted_at`). No value equals the reply's fallback."""
    j = {
        "id": 7,
        "project": "proj-a",
        "project_label": "Proj_A",
        "host_pin": "desktop",
        "priority": 55,
        "state": "queued",
        "cmd": ["bash", "-c", "python train.py"],
        "cwd": "/work",
        "worker": None,
        "submitted_at": SUBMITTED,
        "started_at": None,
        "finished_at": None,
        "exit_code": None,
        "warning": WARNING,
    }
    j.update(over)
    return j


# The reply to an async submit of job 7: six fields under the MCP's names, and the warning.
REPLY = {
    "job_id": 7,
    "state": "queued",
    "project": "proj-a",
    "project_label": "Proj_A",
    "host_pin": "desktop",
    "queued_at": SUBMITTED,
    "warning": WARNING,
}
RUNNING = _job(state="running", worker="gpu-box", started_at=STARTED)
FAILED = _job(
    state="failed", worker="gpu-box", started_at=STARTED, finished_at=FINISHED, exit_code=3
)
# GET /jobs/{id}/output for a log longer than the 8 KiB asked for.
OUTPUT = {
    "tail": "epoch 9\nloss=nan\n",
    "size_bytes": 50000,
    "returned_bytes": 8192,
    "truncated": True,
    "pruned": False,
    "pruned_at": None,
}
TIMED_OUT = {**REPLY, "state": "running", "timed_out": True, "hint": HINT}

ARRAY = {"array_id": 12, "count": 3, "job_ids": [12, 13, 14], "warnings": ["queues behind job 9"]}
PAIR = {"array_id": 12, "count": 2, "job_ids": [12, 13], "warnings": []}


def _member(job_id: int, state: str, exit_code: int | None = None) -> dict:
    return _job(id=job_id, state=state, exit_code=exit_code)


class _Clock:
    """The tool module's clock. `sleep` runs `on_sleep`, then moves the clock on."""

    def __init__(self) -> None:
        self.now = 0.0
        self.on_sleep = lambda: None

    def sleep(self, seconds: float) -> None:
        self.on_sleep()
        self.now += seconds

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    c = _Clock()
    monkeypatch.setattr(tools_mod, "time", SimpleNamespace(sleep=c.sleep, monotonic=c.monotonic))
    return c


def _replies(*replies: dict):
    """A route side effect: each reply in turn, the last one repeating."""
    calls: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=replies[min(len(calls), len(replies)) - 1])

    return answer


def _broker(submit: dict, polls: dict[int, list[dict]] | None = None, output: dict = OUTPUT):
    """The three routes `jobd_submit` calls. Returns (submit route, {job id: status
    route}, output route); a request to any other URL fails the test."""
    submit_route = respx.post(f"{URL}/submit").mock(return_value=httpx.Response(200, json=submit))
    status = {
        job_id: respx.get(f"{URL}/jobs/{job_id}").mock(side_effect=_replies(*replies))
        for job_id, replies in (polls or {}).items()
    }
    output_route = respx.get(url__regex=rf"^{URL}/jobs/\d+/output").mock(
        return_value=httpx.Response(200, json=output)
    )
    return submit_route, status, output_route


def _submit(**args) -> dict:
    return jobd_submit(JobdClient(base_url=URL), {**ARGS, **args})


# --- one job, no wait ----------------------------------------------------------


@respx.mock
def test_an_async_submit_replies_with_the_jobs_identity_and_its_warning(clock):
    submit, _, output = _broker(_job())
    assert _submit() == REPLY
    assert json.loads(submit.calls.last.request.content) == BODY
    assert (output.call_count, clock.now) == (0, 0.0)


@pytest.mark.parametrize(
    "job",
    [_job(warning=None), _job(warning=""), {k: v for k, v in _job().items() if k != "warning"}],
    ids=["null", "empty", "absent"],
)
@respx.mock
def test_an_async_reply_has_no_warning_key_when_the_broker_sent_no_warning(job, clock):
    _broker(job)
    assert _submit() == {k: v for k, v in REPLY.items() if k != "warning"}


# --- dry run and arrays without wait ---------------------------------------------


@respx.mock
def test_a_dry_run_returns_the_brokers_plan_as_sent_and_never_polls(clock):
    plan = {
        "state": "dry-run",
        "would_route_to": ["desktop"],
        "would_use_worker": "desktop",
        "validation": {"effective_priority": 55, "effective_host_pin": "desktop", "warnings": []},
    }
    submit, _, output = _broker(plan)
    # wait=true too: a dry run queues no job, so there is nothing to wait for.
    assert _submit(dry_run=True, wait=True) == plan
    assert json.loads(submit.calls.last.request.content) == {**BODY, "dry_run": True}
    assert (output.call_count, clock.now) == (0, 0.0)


@respx.mock
def test_an_array_submit_without_wait_returns_the_brokers_summary_as_sent(clock):
    _, _, output = _broker(ARRAY)
    assert _submit(extra={"count": 3}) == ARRAY
    assert (output.call_count, clock.now) == (0, 0.0)


# --- arrays with wait ------------------------------------------------------------


@respx.mock
def test_an_array_wait_returns_each_members_outcome_the_tally_and_the_warnings(clock):
    _broker(
        ARRAY,
        polls={
            12: [_member(12, "completed", 0)],
            13: [_member(13, "running"), _member(13, "failed", 3)],
            14: [_member(14, "running"), _member(14, "completed", 0)],
        },
    )
    assert _submit(extra={"count": 3}, wait=True, wait_timeout_s=60) == {
        "array_id": 12,
        "count": 3,
        "job_ids": [12, 13, 14],
        "states": {"completed": 2, "failed": 1},
        "all_completed": False,
        "members": [
            {"job_id": 12, "state": "completed", "exit_code": 0},
            {"job_id": 13, "state": "failed", "exit_code": 3},
            {"job_id": 14, "state": "completed", "exit_code": 0},
        ],
        "warnings": ["queues behind job 9"],
    }
    assert clock.now == POLL_INTERVAL_S


@respx.mock
def test_an_array_whose_members_all_completed_says_so_and_leaves_out_no_warnings(clock):
    _broker(PAIR, polls={12: [_member(12, "completed", 0)], 13: [_member(13, "completed", 0)]})
    assert _submit(extra={"count": 2}, wait=True) == {
        "array_id": 12,
        "count": 2,
        "job_ids": [12, 13],
        "states": {"completed": 2},
        "all_completed": True,
        "members": [
            {"job_id": 12, "state": "completed", "exit_code": 0},
            {"job_id": 13, "state": "completed", "exit_code": 0},
        ],
    }
    assert clock.now == 0.0


@respx.mock
def test_an_array_wait_that_times_out_reports_each_members_last_state(clock):
    _, status, _ = _broker(
        ARRAY,
        polls={
            12: [_member(12, "completed", 0)],
            13: [_member(13, "running")],
            14: [_member(14, "queued")],
        },
    )
    assert _submit(extra={"count": 3}, wait=True, wait_timeout_s=10) == {
        "array_id": 12,
        "count": 3,
        "job_ids": [12, 13, 14],
        "states": {"completed": 1, "running": 1, "queued": 1},
        "all_completed": False,
        "members": [
            {"job_id": 12, "state": "completed", "exit_code": 0},
            {"job_id": 13, "state": "running", "exit_code": None},
            {"job_id": 14, "state": "queued", "exit_code": None},
        ],
        "warnings": ["queues behind job 9"],
        "timed_out": True,
        "hint": ARRAY_HINT,
    }
    # Rounds at 0, 2, ..., 10 s, then one last read of each member still out.
    assert clock.now == 10.0
    assert [status[j].call_count for j in (12, 13, 14)] == [1, 7, 7]


def _pair_still_running(**extra) -> dict:
    return {
        "array_id": 12,
        "count": 2,
        "job_ids": [12, 13],
        "states": {"running": 2},
        "all_completed": False,
        "members": [
            {"job_id": 12, "state": "running", "exit_code": None},
            {"job_id": 13, "state": "running", "exit_code": None},
        ],
        "timed_out": True,
        "hint": ARRAY_HINT,
        **extra,
    }


@pytest.mark.parametrize(
    "requested,clamp", [(MAX_WAIT_S, {}), (MAX_WAIT_S + 1, {"clamped": True})], ids=["270", "271"]
)
@respx.mock
def test_an_array_wait_is_clamped_to_270_s_and_says_so_only_past_it(requested, clamp, clock):
    _broker(PAIR, polls={12: [_member(12, "running")], 13: [_member(13, "running")]})
    assert _submit(extra={"count": 2}, wait=True, wait_timeout_s=requested) == _pair_still_running(
        **clamp
    )
    assert clock.now == MAX_WAIT_S


@respx.mock
def test_an_array_wait_without_a_timeout_waits_the_schemas_default_90_s(clock):
    assert SUBMIT_INPUT["properties"]["wait_timeout_s"]["default"] == 90
    _broker(PAIR, polls={12: [_member(12, "running")], 13: [_member(13, "running")]})
    assert _submit(extra={"count": 2}, wait=True) == _pair_still_running()
    assert clock.now == 90.0


# --- one job with wait -------------------------------------------------------------


@respx.mock
def test_a_wait_returns_the_async_reply_plus_the_outcome_and_an_8_kib_log_tail(clock):
    _, status, output = _broker(_job(), polls={7: [RUNNING, RUNNING, FAILED]})
    assert _submit(wait=True, wait_timeout_s=60) == {
        **REPLY,
        "state": "failed",
        "exit_code": 3,
        "duration_s": 150.0,
        "log_tail": "epoch 9\nloss=nan\n",
        "log_size_bytes": 50000,
        "log_returned_bytes": 8192,
        "log_truncated": True,
    }
    assert (status[7].call_count, clock.now) == (3, 2 * POLL_INTERVAL_S)
    assert output.call_count == 1
    asked = output.calls.last.request.url
    assert (asked.path, dict(asked.params)) == ("/jobs/7/output", {"tail": "8192"})


@respx.mock
def test_a_log_reply_without_a_tail_gives_an_empty_log_tail(clock):
    _broker(_job(), polls={7: [FAILED]}, output={"size_bytes": 0})
    assert _submit(wait=True) == {
        **REPLY,
        "state": "failed",
        "exit_code": 3,
        "duration_s": 150.0,
        "log_tail": "",
        "log_size_bytes": 0,
        "log_returned_bytes": None,
        "log_truncated": None,
    }


@respx.mock
def test_a_wait_that_times_out_replies_with_the_last_state_and_a_hint(clock):
    _, status, output = _broker(_job(), polls={7: [RUNNING]})
    assert _submit(wait=True, wait_timeout_s=10) == TIMED_OUT
    # Polls at 0, 2, ..., 10 s; no log is read for a job that is still running.
    assert (status[7].call_count, clock.now, output.call_count) == (6, 10.0, 0)


@pytest.mark.parametrize(
    "requested,clamp", [(MAX_WAIT_S, {}), (MAX_WAIT_S + 1, {"clamped": True})], ids=["270", "271"]
)
@respx.mock
def test_a_wait_is_clamped_to_270_s_and_says_so_only_past_it(requested, clamp, clock):
    _broker(_job(), polls={7: [RUNNING]})
    assert _submit(wait=True, wait_timeout_s=requested) == {**TIMED_OUT, **clamp}
    assert clock.now == MAX_WAIT_S


@respx.mock
def test_a_wait_without_a_timeout_waits_the_schemas_default_90_s(clock):
    assert SUBMIT_INPUT["properties"]["wait_timeout_s"]["default"] == 90
    _, status, _ = _broker(_job(), polls={7: [RUNNING]})
    assert _submit(wait=True) == TIMED_OUT
    assert (status[7].call_count, clock.now) == (46, 90.0)


@respx.mock
def test_a_job_finished_at_submit_is_read_once_and_never_polled(clock):
    # A child whose parent failed while the submit was in flight (#229).
    cancelled = _job(state="cancelled", finished_at=FINISHED, warning="parent_failed: 3 → failed")
    never_ran = {**OUTPUT, "tail": "", "size_bytes": 0, "returned_bytes": 0, "truncated": False}
    _, status, output = _broker(cancelled, polls={7: [cancelled]}, output=never_ran)
    assert _submit(wait=True) == {
        **REPLY,
        "state": "cancelled",
        "warning": "parent_failed: 3 → failed",
        "exit_code": None,
        "duration_s": None,
        "log_tail": "",
        "log_size_bytes": 0,
        "log_returned_bytes": 0,
        "log_truncated": False,
    }
    assert (status[7].call_count, output.call_count, clock.now) == (1, 1, 0.0)


# --- the real broker ------------------------------------------------------------------

_HB = {
    "free_vram_gb": 0,
    "unregistered_vram_gb": 0,
    "free_ram_gb": 8,
    "idle_cpus": 4,
    "mount_roots": ["/tmp"],
}
_CAPS = {"arch": "x86_64", "os": "linux", "gpu": False, "tags": [], "host_aliases": []}


def _on(tc) -> JobdClient:
    """A JobdClient whose requests go to the in-process broker app."""
    c = JobdClient(base_url="http://testserver")
    c._client = tc  # TestClient is an httpx.Client
    return c


def _run_next(tc, runs: dict[int | None, tuple[bytes, int]]) -> dict:
    """Worker w1 claims the next job, starts it, and ends it with the output and
    exit code `runs` holds for its array index (None for a single job)."""
    job = tc.post("/next-job", json={"host": "w1", **_HB}).json()
    output, exit_code = runs[job["array_index"]]
    hdr = {"X-Jobd-Worker": "w1"}
    assert tc.post(f"/jobs/{job['id']}/started", headers=hdr).status_code == 200
    assert tc.post(f"/jobs/{job['id']}/log", content=output, headers=hdr).status_code == 200
    r = tc.post(f"/jobs/{job['id']}/complete", json={"exit_code": exit_code}, headers=hdr)
    assert r.status_code == 200, r.text
    return job


def test_a_wait_on_the_real_broker_replies_with_what_the_broker_recorded(client, clock):
    assert client.post("/heartbeat", json={"host": "w1", **_HB, **_CAPS}).status_code == 200
    ran: list[dict] = []

    def the_worker_runs_it() -> None:  # the first poll saw it queued
        if not ran:
            ran.append(_run_next(client, {None: (b"epoch 1\nepoch 2\n", 3)}))

    clock.on_sleep = the_worker_runs_it
    args = {"command": "python train.py", "project": "Project_A", "cwd": "/tmp", "wait": True}
    out = jobd_submit(_on(client), args)

    (claimed,) = ran
    job = client.get(f"/jobs/{claimed['id']}").json()
    assert job["cmd"] == ["bash", "-c", "python train.py"]
    started, finished = (datetime.fromisoformat(job[k]) for k in ("started_at", "finished_at"))
    assert out == {
        "job_id": claimed["id"],
        "state": "failed",
        "project": "project-a",
        "project_label": "Project_A",
        "host_pin": "any",
        "queued_at": job["submitted_at"],
        "exit_code": 3,
        "duration_s": (finished - started).total_seconds(),
        "log_tail": "epoch 1\nepoch 2\n",
        "log_size_bytes": 16,
        "log_returned_bytes": 16,
        "log_truncated": False,
    }
    assert clock.now == POLL_INTERVAL_S


def test_an_array_wait_on_the_real_broker_reports_each_members_outcome(client, clock):
    assert client.post("/heartbeat", json={"host": "w1", **_HB, **_CAPS}).status_code == 200
    ran: list[dict] = []

    def the_worker_runs_both() -> None:
        while len(ran) < 2:
            ran.append(_run_next(client, {0: (b"0\n", 0), 1: (b"1\n", 4)}))

    clock.on_sleep = the_worker_runs_both
    args = {
        "command": "echo {i}",
        "project": "Project_A",
        "cwd": "/tmp",
        "wait": True,
        "extra": {"count": 2},
    }
    out = jobd_submit(_on(client), args)

    by_index = {job["array_index"]: job["id"] for job in ran}
    first, second = by_index[0], by_index[1]
    assert out == {
        "array_id": first,
        "count": 2,
        "job_ids": [first, second],
        "states": {"completed": 1, "failed": 1},
        "all_completed": False,
        "members": [
            {"job_id": first, "state": "completed", "exit_code": 0},
            {"job_id": second, "state": "failed", "exit_code": 4},
        ],
    }
    assert clock.now == POLL_INTERVAL_S
