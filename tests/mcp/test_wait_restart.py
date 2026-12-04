"""jobd_submit(wait=true) polls through a broker restart.

The wait loop polls GET /jobs/{id}. One poll that hit a restarting broker (a
release deploy, a host reboot) used to raise out of the tool while the job ran
on and succeeded. It now polls through the gap and raises only if the broker
is still gone at its deadline.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
import respx

import jobd.mcp.tools as tools_mod
from jobd.client import BrokerServerError, BrokerUnreachable, JobdClient
from jobd.mcp.tools import jobd_status, jobd_submit

URL = "http://broker.test"
DOWN = "down"


def _info(job_id: int, state: str, exit_code: int | None = None) -> dict:
    return {
        "job_id": job_id,
        "state": state,
        "exit_code": exit_code,
        "started_at": "t",
        "finished_at": None,
    }


def _replies(job_id: int, *script):
    """GET /jobs/{id} side effect: one scripted reply per poll, the last repeating."""
    calls: list[int] = []

    def reply(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        r = script[min(len(calls), len(script)) - 1]
        if r == DOWN:
            raise httpx.ConnectError("connection refused", request=request)
        if isinstance(r, int):
            return httpx.Response(r, text=f"status {r}")
        return httpx.Response(200, json=_info(job_id, *r))

    return reply, calls


@pytest.fixture
def clock(monkeypatch):
    now = [0.0]

    def sleep(s: float) -> None:
        now[0] += s

    monkeypatch.setattr(tools_mod, "time", SimpleNamespace(sleep=sleep, monotonic=lambda: now[0]))
    return now


def _submit(job_ids: list[int] | None = None, timeout_s: int = 120) -> dict:
    if job_ids is None:
        body = {"job_id": 7, "state": "queued", "project": "p", "host_pin": "any"}
    else:
        body = {"array_id": 1, "count": len(job_ids), "job_ids": job_ids, "warnings": []}
    respx.post(f"{URL}/submit").mock(return_value=httpx.Response(200, json=body))
    respx.get(url__regex=rf"{URL}/jobs/\d+/output").mock(
        return_value=httpx.Response(
            200,
            json={"tail": "", "size_bytes": 0, "returned_bytes": 0, "truncated": False},
        )
    )
    args = {"command": "x", "project": "p", "cwd": "/x", "wait": True}
    args["wait_timeout_s"] = timeout_s
    return jobd_submit(JobdClient(base_url=URL), args)


@respx.mock
def test_submit_wait_polls_through_a_broker_restart(clock):
    reply, calls = _replies(7, ("running",), DOWN, 503, 502, DOWN, ("completed", 0))
    respx.get(f"{URL}/jobs/7").mock(side_effect=reply)
    out = _submit()
    assert out["state"] == "completed", "a restarting broker must not end the wait"
    assert out["exit_code"] == 0
    assert len(calls) == 6


@respx.mock
def test_submit_wait_raises_if_the_broker_is_still_gone_at_the_deadline(clock):
    reply, calls = _replies(7, ("running",), DOWN)
    respx.get(f"{URL}/jobs/7").mock(side_effect=reply)
    # Not a "timed out, still running" answer built from a stale poll.
    with pytest.raises(BrokerUnreachable):
        _submit(timeout_s=60)
    assert len(calls) > 2, "raised on the first failed poll instead of polling through"
    assert clock[0] >= 60


@respx.mock
def test_a_real_server_error_still_raises_at_once(clock):
    reply, calls = _replies(7, ("running",), 500, ("completed", 0))
    respx.get(f"{URL}/jobs/7").mock(side_effect=reply)
    with pytest.raises(BrokerServerError):
        _submit()
    assert len(calls) == 2, "a 500 is an answer, not a restart; it must not be retried"

    # Positive control, same harness: a 503 is retried.
    reply, calls = _replies(7, ("running",), 503, ("completed", 0))
    respx.get(f"{URL}/jobs/7").mock(side_effect=reply)
    assert _submit()["state"] == "completed"


@respx.mock
def test_array_wait_polls_through_a_broker_restart(clock):
    r7, _ = _replies(7, ("running",), DOWN, ("completed", 0))
    r8, _ = _replies(8, ("running",), DOWN, 503, ("failed", 2))
    respx.get(f"{URL}/jobs/7").mock(side_effect=r7)
    respx.get(f"{URL}/jobs/8").mock(side_effect=r8)
    out = _submit(job_ids=[7, 8])
    assert "timed_out" not in out
    assert sorted(m["state"] for m in out["members"]) == ["completed", "failed"]


@respx.mock
def test_a_wait_that_never_reaches_the_broker_fails_at_once(clock):
    """A first poll that reaches nothing is a wrong JOBD_URL or a broker that is
    down, not a restart in progress: raise now, as the CLI does, instead of
    retrying silently for the whole wait (PR #200 review)."""
    reply, calls = _replies(7, DOWN, ("completed", 0))
    respx.get(f"{URL}/jobs/7").mock(side_effect=reply)
    with pytest.raises(BrokerUnreachable):
        jobd_status(JobdClient(base_url=URL), {"job_id": 7, "wait": True, "wait_timeout_s": 60})
    assert len(calls) == 1
    assert clock[0] == 0.0

    # The same for an array member's first poll.
    r7, _ = _replies(7, ("completed", 0))
    r8, calls8 = _replies(8, DOWN, ("completed", 0))
    respx.get(f"{URL}/jobs/7").mock(side_effect=r7)
    respx.get(f"{URL}/jobs/8").mock(side_effect=r8)
    with pytest.raises(BrokerUnreachable):
        _submit(job_ids=[7, 8])
    assert len(calls8) == 1

    # Positive control: once the broker has answered, the same outage is ridden out.
    reply, _ = _replies(7, ("running",), DOWN, ("completed", 0))
    respx.get(f"{URL}/jobs/7").mock(side_effect=reply)
    out = jobd_status(JobdClient(base_url=URL), {"job_id": 7, "wait": True, "wait_timeout_s": 60})
    assert out["state"] == "completed"
