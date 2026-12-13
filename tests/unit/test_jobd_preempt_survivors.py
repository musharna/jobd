"""`jobd_preempt`: the whole reply.

No test read the reply's `job_id` key, so the nightly mutation run (#189) left
two mutants that rename it alive (15, 16). Both tests compare the whole reply:
one against a faked broker, one against the in-process broker with a claimed,
preemptible job, beside the refusal of a job that is not preemptible.
"""

from __future__ import annotations

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from jobd.client import BrokerRefusal, JobdClient
from jobd.mcp.tools import jobd_preempt

URL = "http://broker.test"


@respx.mock
def test_the_reply_is_whole():
    respx.get(f"{URL}/jobs/9").mock(
        side_effect=[
            httpx.Response(200, json={"id": 9, "state": "running"}),
            httpx.Response(200, json={"id": 9, "state": "preempted"}),
        ]
    )
    route = respx.post(f"{URL}/jobs/9/preempt").mock(
        return_value=httpx.Response(200, json={"id": 9, "state": "running", "signal": "preempt"})
    )
    out = jobd_preempt(JobdClient(base_url=URL), {"job_id": 9})
    assert out == {
        "job_id": 9,
        "prior_state": "running",
        "new_state": "preempted",
        "signal_sent": "preempt",
    }
    assert route.call_count == 1


def _claimed(tc: TestClient, host: str, **submit) -> int:
    job = tc.post(
        "/submit", json={"cmd": ["true"], "project": "p", "cwd": "/tmp", **submit}
    ).json()["id"]
    hb = {
        "host": host,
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
    assert tc.post(f"/jobs/{job}/started").json()["state"] == "running"
    return job


def test_a_preemptible_job_on_the_real_broker_and_one_that_is_not(app):
    tc = TestClient(app)
    jc = JobdClient(base_url="http://testserver")
    jc._client = tc

    pinned = _claimed(tc, "box-a")
    with pytest.raises(BrokerRefusal) as exc:
        jobd_preempt(jc, {"job_id": pinned})
    assert exc.value.status_code == 409, exc.value
    assert exc.value.detail == (
        f"job {pinned} is not preemptible (submit with --preemptible or set project default)"
    )
    assert tc.get(f"/jobs/{pinned}/signal").json() == {"signal": None}

    job = _claimed(tc, "box-b", preemptible=True)
    assert jobd_preempt(jc, {"job_id": job}) == {
        "job_id": job,
        "prior_state": "running",
        "new_state": "running",
        "signal_sent": "preempt",
    }
    assert tc.get(f"/jobs/{job}/signal").json() == {"signal": "preempt"}
