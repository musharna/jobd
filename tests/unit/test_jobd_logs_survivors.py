"""`jobd_logs`: the 8 KiB default tail, and the reply under its MCP names.

Every test of this tool passed `tail_bytes`, so the nightly mutation run (#189)
left three mutants of its default alive: `None` (10, 12), which makes a call
without `tail_bytes` die in `int(None)`, and 8193 (15). The tests here call
the tool with and without the argument, check the `tail` the broker was asked
for, and compare the whole reply; the last one reads a real job's log back
from the in-process broker.
"""

from __future__ import annotations

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from jobd.client import JobdClient
from jobd.mcp.tools import jobd_logs

URL = "http://broker.test"
BROKER_REPLY = {"tail": "done\n", "size_bytes": 20000, "returned_bytes": 5, "truncated": True}


@respx.mock
@pytest.mark.parametrize(
    ("args", "tail"),
    [({}, "8192"), ({"tail_bytes": 100}, "100"), ({"tail_bytes": "64"}, "64")],
)
def test_the_tail_asked_for_and_the_reply(args, tail):
    route = respx.get(f"{URL}/jobs/7/output").mock(
        return_value=httpx.Response(200, json=BROKER_REPLY)
    )
    out = jobd_logs(JobdClient(base_url=URL), {"job_id": 7, **args})
    assert dict(route.calls.last.request.url.params) == {"tail": tail}
    assert out == {
        "log_tail": "done\n",
        "size_bytes": 20000,
        "returned_bytes": 5,
        "truncated": True,
    }


def test_a_real_jobs_log_with_the_default_tail(app, tmp_path):
    tc = TestClient(app)
    jc = JobdClient(base_url="http://testserver")
    jc._client = tc
    job = tc.post("/submit", json={"cmd": ["true"], "project": "p", "cwd": "/tmp"}).json()["id"]
    body = b"x" * 9000 + b"\nlast line\n"
    log = tmp_path / "logs" / f"{job}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(body)

    out = jobd_logs(jc, {"job_id": job})
    assert out == {
        "log_tail": body[-8192:].decode(),
        "size_bytes": len(body),
        "returned_bytes": 8192,
        "truncated": True,
        "pruned": False,
        "pruned_at": None,
    }
    # Positive control: a tail longer than the log returns all of it.
    whole = jobd_logs(jc, {"job_id": job, "tail_bytes": 20000})
    assert whole["log_tail"] == body.decode() and whole["truncated"] is False, whole
