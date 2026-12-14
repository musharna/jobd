"""Every integer the broker's HTTP API accepts fits SQLite's INTEGER.

JSON and Python integers are unbounded; SQLite's INTEGER is a signed 64-bit
integer. An integer past it reached a query and raised OverflowError where it
was bound: `GET /jobs/9223372036854775808`, a `depends_on` entry, a heartbeat's
`idle_cpus` or a `/complete` `exit_code` of 2**63 each answered 500 (found by
tests/property/test_entrypoint_fuzz.py). A 500 is also what a client retries.

The structural test walks the OpenAPI schema, so an integer added later without
the bound fails here, not in production. The route tests drive the real broker
at both edges of the range.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from jobd.models import INT64_MAX, INT64_MIN

TOO_BIG = INT64_MAX + 1
TOO_SMALL = INT64_MIN - 1


def _integers(node: Any, where: str, defs: dict, seen: tuple[str, ...] = ()) -> Iterator[tuple]:
    """(where, minimum, maximum) for every integer schema under `node`."""
    if not isinstance(node, dict):
        return
    if "$ref" in node:
        name = node["$ref"].rsplit("/", 1)[-1]
        if name not in seen:
            yield from _integers(defs[name], f"{where}<{name}>", defs, (*seen, name))
        return
    if node.get("type") == "integer":
        yield where, node.get("minimum"), node.get("maximum")
    for key in ("anyOf", "oneOf", "allOf"):
        for sub in node.get(key, []):
            yield from _integers(sub, where, defs, seen)
    for name, sub in node.get("properties", {}).items():
        yield from _integers(sub, f"{where}.{name}", defs, seen)
    for key, suffix in (("items", "[]"), ("additionalProperties", "{}")):
        yield from _integers(node.get(key), where + suffix, defs, seen)


def _api_integers(app) -> list[tuple]:
    schema = app.openapi()
    defs = schema.get("components", {}).get("schemas", {})
    found = []
    for path, operations in schema["paths"].items():
        for method, op in operations.items():
            for p in op.get("parameters", []):
                where = f"{method.upper()} {path} {p['in']}:{p['name']}"
                found += _integers(p.get("schema"), where, defs)
            body = op.get("requestBody", {}).get("content", {}).get("application/json", {})
            found += _integers(body.get("schema"), f"{method.upper()} {path} body", defs)
    return found


def test_every_integer_the_api_accepts_is_bounded_to_int64(app):
    found = _api_integers(app)
    # Not vacuous: job ids, depends_on, heartbeat counts, exit codes, ...
    assert len(found) > 40, found
    # FastAPI writes a body field's bounds as floats, and float(INT64_MAX) is
    # 2**63; the route tests below pin the exact edge.
    unbounded = [
        (where, lo, hi)
        for where, lo, hi in found
        if lo is None or hi is None or lo < float(INT64_MIN) or hi > float(INT64_MAX)
    ]
    assert unbounded == []


def _heartbeat(**over) -> dict:
    return {
        "host": "h1",
        "free_vram_gb": 0,
        "unregistered_vram_gb": 0,
        "free_ram_gb": 8,
        "idle_cpus": 4,
        **over,
    }


def _submit(client, **over):
    return client.post("/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "p", **over})


@pytest.mark.parametrize("job_id", [TOO_BIG, TOO_SMALL])
@pytest.mark.parametrize(
    ("method", "route"),
    [
        ("GET", "/jobs/{}"),
        ("GET", "/jobs/{}/signal"),
        ("GET", "/jobs/{}/output"),
        ("GET", "/wait/{}"),
        ("POST", "/jobs/{}/started"),
        ("POST", "/jobs/{}/cancel"),
        ("POST", "/jobs/{}/preempt"),
        ("POST", "/jobs/{}/checkpoint-complete"),
    ],
)
def test_a_job_id_past_int64_is_refused_and_the_last_one_is_looked_up(
    client, method, route, job_id
):
    r = client.request(method, route.format(job_id))
    assert r.status_code == 422, r.text
    assert r.json()["detail"][0]["loc"] == ["path", "job_id"]
    # Positive control: the edge of the range reaches the handler, which
    # answers for a job that does not exist (/wait in its event stream).
    edge = INT64_MAX if job_id > 0 else INT64_MIN
    r = client.request(method, route.format(edge))
    if route.startswith("/wait/"):
        assert (r.status_code, r.text.split()) == (
            200,
            ["event:", "error", "data:", "no", "such", "job"],
        )
    else:
        assert r.status_code == 404, r.text


def test_depends_on_past_int64_is_refused_and_the_last_one_is_looked_up(client):
    r = _submit(client, depends_on=[TOO_BIG])
    assert r.status_code == 422, r.text
    assert r.json()["detail"][0]["loc"] == ["body", "depends_on", 0]
    r = _submit(client, depends_on=[INT64_MAX])
    assert r.status_code == 400, r.text
    assert r.json()["detail"] == f"depends_on refers to missing job: {INT64_MAX}"
    assert client.get("/jobs").json() == []


@pytest.mark.parametrize("field", ["idle_cpus", "max_concurrent", "running"])
def test_heartbeat_count_past_int64_is_refused_and_the_last_one_is_stored(client, field):
    r = client.post("/heartbeat", json=_heartbeat(**{field: TOO_BIG}))
    assert r.status_code == 422, r.text
    assert client.get("/workers").json() == []
    r = client.post("/heartbeat", json=_heartbeat(**{field: INT64_MAX}))
    assert r.status_code == 200, r.text
    [worker] = client.get("/workers").json()
    assert worker[field] == INT64_MAX


def test_exit_code_past_int64_is_refused_and_the_job_keeps_its_state(client):
    job_id = _submit(client).json()["id"]
    assert client.post("/heartbeat", json=_heartbeat()).status_code == 200
    job = client.post("/next-job", json=_heartbeat()).json()
    assert job["id"] == job_id
    r = client.post(f"/jobs/{job_id}/complete", json={"exit_code": TOO_BIG})
    assert r.status_code == 422, r.text
    assert client.get(f"/jobs/{job_id}").json()["state"] == "assigned"
    r = client.post(f"/jobs/{job_id}/complete", json={"exit_code": 3})
    assert r.status_code == 200, r.text
    assert (r.json()["state"], r.json()["exit_code"]) == ("failed", 3)
