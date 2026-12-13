"""`jobd_status`: whether it waits, how long by default, and when it says `clamped`.

The nightly mutation run (#189) left nine of its mutants alive and one that
timed out:

- 4 inverts the `wait` check. A call without `wait` then polls until the
  deadline on the real clock, so mutmut recorded a timeout, not a kill.
- 15, 17 and 20 change the 90 s default wait to `None` (a `wait=true` call
  without `wait_timeout_s` dies in `int(None)`) or to 91 s. No test waited
  without giving a timeout.
- 37 moves the clamp's edge from `> 270` to `>= 270`, and 38 to 41 rename the
  `clamped` key or change its value: no test asked for exactly 270 s, or read
  `clamped` exactly.

Every test runs on a fake clock that the tool's own `time` name reads, counts
the polls, and compares the whole reply. The last one reads a real job from
the in-process broker without waiting.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

import jobd.mcp.tools as tools_mod
from jobd.client import JobdClient
from jobd.mcp.tools import MAX_WAIT_S, POLL_INTERVAL_S, jobd_status

URL = "http://broker.test"
RUNNING = {"job_id": 7, "state": "running", "duration_s": None}


@pytest.fixture
def clock(monkeypatch):
    now = [0.0]

    def sleep(s: float) -> None:
        now[0] += s

    monkeypatch.setattr(tools_mod, "time", SimpleNamespace(sleep=sleep, monotonic=lambda: now[0]))
    return now


def _broker(state: str = "running") -> respx.Route:
    return respx.get(f"{URL}/jobs/7").mock(
        return_value=httpx.Response(200, json={"id": 7, "state": state})
    )


@respx.mock
def test_without_wait_it_reads_once_and_returns(clock):
    route = _broker()
    out = jobd_status(JobdClient(base_url=URL), {"job_id": 7})
    assert out == RUNNING
    assert route.call_count == 1 and clock[0] == 0.0


@respx.mock
def test_with_wait_and_no_timeout_it_waits_90_seconds(clock):
    route = _broker()
    out = jobd_status(JobdClient(base_url=URL), {"job_id": 7, "wait": True})
    assert out == {**RUNNING, "timed_out": True}
    # A poll at 0 s and one every POLL_INTERVAL_S up to the 90 s deadline.
    assert clock[0] == 90.0
    assert route.call_count == int(90 / POLL_INTERVAL_S) + 1


@respx.mock
@pytest.mark.parametrize(
    ("requested", "clamped"),
    [(MAX_WAIT_S - 1, False), (MAX_WAIT_S, False), (MAX_WAIT_S + 1, True)],
)
def test_clamped_is_said_only_past_the_cap(clock, requested, clamped):
    _broker()
    out = jobd_status(
        JobdClient(base_url=URL), {"job_id": 7, "wait": True, "wait_timeout_s": requested}
    )
    expected = {**RUNNING, "timed_out": True}
    if clamped:
        expected["clamped"] = True
    assert out == expected
    # 269 s ends on the poll at 270 s; 271 s is cut to the cap. None runs past it.
    assert clock[0] == MAX_WAIT_S


@respx.mock
def test_a_finished_job_returns_at_once_even_with_wait(clock):
    route = _broker("completed")
    out = jobd_status(
        JobdClient(base_url=URL), {"job_id": 7, "wait": True, "wait_timeout_s": MAX_WAIT_S + 30}
    )
    # Clamped is about the request, so it is reported even though no wait ran.
    assert out == {"job_id": 7, "state": "completed", "duration_s": None, "clamped": True}
    assert route.call_count == 1 and clock[0] == 0.0


def test_a_real_job_read_without_waiting(app, clock):
    tc = TestClient(app)
    jc = JobdClient(base_url="http://testserver")
    jc._client = tc
    job = tc.post("/submit", json={"cmd": ["true"], "project": "p", "cwd": "/tmp"}).json()["id"]
    out = jobd_status(jc, {"job_id": job})
    assert out["job_id"] == job and out["state"] == "queued", out
    assert "timed_out" not in out and "clamped" not in out, out
    assert clock[0] == 0.0
