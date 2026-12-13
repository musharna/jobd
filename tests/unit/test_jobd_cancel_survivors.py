"""`jobd_cancel`: the whole reply, and when it says a SIGTERM is pending.

The nightly mutation run (#189) left four mutants alive:

- 24, 25 rename `"assigned"` in the in-flight check. The tool's contract (its
  docstring) is that a cancel reply still `running` or `assigned` means a
  cancel signal is pending, whatever else the reply carries. The tests of an
  assigned job always gave the reply `signal: "cancel"` as well, which answers
  the same on its own, so the `assigned` half was never read. Today's broker
  does stamp that field in the same transaction; a reply without it is the
  case the state check is there for.
- 38, 39 rename the reply's `job_id` key, which no test read.

Each test compares the tool's whole reply, and the reply that says no signal
was sent sits beside ones that say it was. The last test drives the
in-process broker with a claimed, assigned job.
"""

from __future__ import annotations

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from jobd.client import JobdClient
from jobd.mcp.tools import jobd_cancel

URL = "http://broker.test"


def _cancel(prior: str, reply: dict) -> tuple[dict, respx.Route]:
    respx.get(f"{URL}/jobs/7").mock(
        return_value=httpx.Response(200, json={"id": 7, "state": prior})
    )
    route = respx.post(f"{URL}/jobs/7/cancel").mock(
        return_value=httpx.Response(200, json={"id": 7, **reply})
    )
    return jobd_cancel(JobdClient(base_url=URL), {"job_id": 7, "reason": "superseded"}), route


@respx.mock
@pytest.mark.parametrize(
    ("prior", "reply", "signal_sent"),
    [
        # In flight, no signal field: the state alone says a SIGTERM is pending.
        ("assigned", {"state": "assigned"}, "cancel"),
        ("running", {"state": "running"}, "cancel"),
        # In flight with the field, as today's broker replies.
        ("assigned", {"state": "assigned", "signal": "cancel"}, "cancel"),
        # A worker-gone orphan is pending only when the broker armed the signal.
        ("orphaned", {"state": "orphaned", "signal": "cancel"}, "cancel"),
        ("orphaned", {"state": "orphaned"}, None),
        # A queued job is moved straight to cancelled: nothing to signal.
        ("queued", {"state": "cancelled"}, None),
        ("completed", {"state": "completed"}, None),
    ],
)
def test_the_reply_is_whole_and_signal_sent_follows_the_cancel_reply(prior, reply, signal_sent):
    out, route = _cancel(prior, reply)
    assert out == {
        "job_id": 7,
        "prior_state": prior,
        "new_state": reply["state"],
        "signal_sent": signal_sent,
    }
    assert [c.request.read() for c in route.calls] == [b'{"reason":"superseded"}']


def test_an_assigned_job_on_the_real_broker(app):
    tc = TestClient(app)
    jc = JobdClient(base_url="http://testserver")
    jc._client = tc
    job = tc.post("/submit", json={"cmd": ["true"], "project": "p", "cwd": "/tmp"}).json()["id"]
    hb = {
        "host": "box",
        "free_vram_gb": 0,
        "unregistered_vram_gb": 0,
        "free_ram_gb": 8,
        "idle_cpus": 4,
    }
    assert (
        tc.post("/heartbeat", json={**hb, "gpu": False, "mount_roots": ["/tmp"]}).status_code == 200
    )
    claim = tc.post("/next-job", json=hb).json()
    assert claim and claim["id"] == job, claim

    out = jobd_cancel(jc, {"job_id": job})
    assert out == {
        "job_id": job,
        "prior_state": "assigned",
        "new_state": "assigned",
        "signal_sent": "cancel",
    }
    assert tc.get(f"/jobs/{job}/signal").json() == {"signal": "cancel"}

    # Positive control: a queued job is cancelled outright, with no signal.
    queued = tc.post("/submit", json={"cmd": ["true"], "project": "p", "cwd": "/tmp"}).json()["id"]
    assert jobd_cancel(jc, {"job_id": queued}) == {
        "job_id": queued,
        "prior_state": "queued",
        "new_state": "cancelled",
        "signal_sent": None,
    }
