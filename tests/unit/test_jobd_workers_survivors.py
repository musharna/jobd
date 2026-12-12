"""`jobd_workers`: the whole reply, for every shape of the broker's answer.

The nightly mutation run (#189) left eleven mutants alive:

- 7, 9: the tool takes the broker's list, or a dict carrying `workers`; a
  dict without the key falls back to an empty fleet. No test sent a dict, so
  the fallback could become `None`, which dies in `list(None)`.
- 36 to 42: a warning names a worker by its `host`, or `?` when it has none.
  No test had a worker without a host or read a warning whole.
- 50, 51: no test read the healthy reply's `workers` key.

Each test compares the whole reply; the healthy fleet sits beside the
degraded one, and the last test reads a real fleet from the in-process broker.
"""

from __future__ import annotations

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from jobd.client import JobdClient
from jobd.mcp.tools import jobd_workers

URL = "http://broker.test"
EMPTY = {"workers": [], "fleet_health": "empty", "warnings": ["no workers registered"]}


def _reply(body) -> dict:
    respx.get(f"{URL}/workers").mock(return_value=httpx.Response(200, json=body))
    return jobd_workers(JobdClient(base_url=URL), {})


@respx.mock
@pytest.mark.parametrize("body", [[], {}, {"workers": []}])
def test_no_workers_in_any_shape_is_the_empty_fleet(body):
    assert _reply(body) == EMPTY


@respx.mock
@pytest.mark.parametrize("wrap", [lambda ws: ws, lambda ws: {"workers": ws}])
def test_healthy_and_degraded_fleets_whole(wrap):
    healthy = [{"host": "a", "state": "online"}, {"host": "b", "state": "online"}]
    assert _reply(wrap(healthy)) == {"workers": healthy, "fleet_health": "healthy", "warnings": []}

    respx.routes.clear()
    degraded = [
        {"host": "a", "state": "online"},
        {"host": "b", "state": "stale"},
        {"state": "offline"},  # no host: named "?"
        {"host": "c"},  # no state: nothing to warn about
    ]
    assert _reply(wrap(degraded)) == {
        "workers": degraded,
        "fleet_health": "degraded",
        "warnings": ["worker b stale", "worker ? offline"],
    }


def test_a_real_fleet(app):
    tc = TestClient(app)
    jc = JobdClient(base_url="http://testserver")
    jc._client = tc
    assert jobd_workers(jc, {}) == EMPTY

    hb = {
        "host": "box",
        "free_vram_gb": 0,
        "unregistered_vram_gb": 0,
        "free_ram_gb": 8,
        "idle_cpus": 4,
        "gpu": False,
        "mount_roots": ["/tmp"],
    }
    assert tc.post("/heartbeat", json=hb).status_code == 200
    out = jobd_workers(jc, {})
    assert out["fleet_health"] == "healthy" and out["warnings"] == [], out
    assert [(w["host"], w["state"]) for w in out["workers"]] == [("box", "online")], out
