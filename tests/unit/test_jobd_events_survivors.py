"""`jobd_events`: every filter the agent gives reaches the broker, by its name.

The tests of this tool sent only `limit`, so the nightly mutation run (#189)
left 20 mutants alive that drop `project`, `event`, `job_id` or `source`, pass
`None` for one, or read it from a misspelled key: the agent asked for one
job's events and got everyone's. The first test pins the exact query sent for
each filter alone and all together; the second runs the same calls against
the in-process broker and compares the events each filter returns.
"""

from __future__ import annotations

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from jobd.client import JobdClient
from jobd.mcp.tools import jobd_events

URL = "http://broker.test"
FILTERS = {
    "since": "2h",
    "project": "proj-a",
    "event": "job_submitted",
    "job_id": 7,
    "source": "broker",
}


@respx.mock
@pytest.mark.parametrize("keys", [[k] for k in FILTERS] + [list(FILTERS), []])
def test_each_filter_is_sent_under_its_own_name(keys):
    route = respx.get(f"{URL}/events").mock(return_value=httpx.Response(200, json=[{"n": 1}]))
    args = {k: FILTERS[k] for k in keys}
    out = jobd_events(JobdClient(base_url=URL), args)
    assert out == {"events": [{"n": 1}]}
    sent = dict(route.calls.last.request.url.params)
    assert sent == {"limit": "200", **{k: str(v) for k, v in args.items()}}, sent


def test_the_real_broker_filters_on_what_the_tool_sends(app):
    tc = TestClient(app)
    jc = JobdClient(base_url="http://testserver")
    jc._client = tc
    a = tc.post("/submit", json={"cmd": ["true"], "project": "pa", "cwd": "/tmp"}).json()["id"]
    b = tc.post("/submit", json={"cmd": ["true"], "project": "pb", "cwd": "/tmp"}).json()["id"]
    assert tc.post(f"/jobs/{b}/cancel").status_code == 200

    def seen(**args) -> list[tuple[str, int]]:
        rows = jobd_events(jc, args)["events"]
        return sorted((r["event"], r["job_id"]) for r in rows if r.get("job_id") in (a, b))

    # Unregistered projects, so each submit also records its two warnings.
    submitted = ["job_submitted", "submit_warning", "unknown_project"]
    everything = seen()
    # Positive control: unfiltered, both jobs' events are there.
    assert everything == sorted(
        [(e, a) for e in submitted] + [(e, b) for e in submitted] + [("job_cancelled", b)]
    ), everything

    assert seen(job_id=a) == [(e, a) for e in submitted]
    assert seen(project="pb") == sorted([(e, b) for e in submitted] + [("job_cancelled", b)])
    assert seen(event="job_cancelled") == [("job_cancelled", b)]
    assert seen(source="broker") == everything
    assert seen(source="worker") == []
