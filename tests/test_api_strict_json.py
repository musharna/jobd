"""The broker reads request bodies as JSON, which has no NaN or Infinity.

Python's `json.loads`, which FastAPI reads bodies with, accepts the tokens
`NaN`, `Infinity` and `-Infinity`; the JSON the broker writes back refuses them.
So a body carrying one got past every model that allows non-finite floats and
broke the response instead (found by tests/property/test_entrypoint_fuzz.py):

- `/submit` with `"vram_gb": Infinity` inserted the job, then answered 500, so
  a client that retried queued it twice, and the job could never be placed;
- a refusal whose offending input was `NaN` could not be written either, so a
  422 became a 500;
- `POST /events` with a `NaN` in its payload was stored in events.jsonl, and
  from then on every `GET /events` (`job audit`, `jobd_events`) answered 500.

Python writes these tokens by default (`json.dumps(float("nan"))`), so a hook
or a script that builds its body with the standard library sends them.
"""

from __future__ import annotations

import json

import pytest

from tests.route_table import broker_route_set


def _raw(client, method: str, path: str, text: str):
    return client.request(
        method, path, content=text.encode(), headers={"content-type": "application/json"}
    )


def _is_json_invalid(r) -> bool:
    return r.status_code == 422 and r.json()["detail"][0]["type"] == "json_invalid"


SUBMIT = {"cmd": ["true"], "cwd": "/tmp", "project": "p"}


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_a_submit_with_a_non_finite_number_is_refused_before_a_job_exists(client, token):
    body = json.dumps({**SUBMIT, "vram_gb": 0}).replace('"vram_gb": 0', f'"vram_gb": {token}')
    r = _raw(client, "POST", "/submit", body)
    assert _is_json_invalid(r), r.text
    assert token in r.json()["detail"][0]["ctx"]["error"]
    assert client.get("/jobs").json() == []
    # Positive control: the same body with a number queues the job.
    r = client.post("/submit", json={**SUBMIT, "vram_gb": 4})
    assert r.status_code == 200, r.text
    assert [j["id"] for j in client.get("/jobs").json()] == [r.json()["id"]]


def test_a_non_finite_number_inside_a_string_is_ordinary_text(client):
    r = client.post("/submit", json={**SUBMIT, "cmd": ["echo", "NaN", "Infinity"]})
    assert r.status_code == 200, r.text
    assert r.json()["cmd"] == ["echo", "NaN", "Infinity"]


def test_an_event_with_a_non_finite_number_is_refused_and_reading_events_still_works(
    client_logs,
):
    client, logs = client_logs
    r = _raw(client, "POST", "/events", '{"source":"hook","event":"x","payload":{"v":NaN}}')
    assert _is_json_invalid(r), r.text
    assert not (logs / "events.jsonl").exists()
    r = client.post("/events", json={"source": "hook", "event": "x", "payload": {"v": 1.5}})
    assert r.status_code == 204, r.text
    r = client.get("/events")
    assert r.status_code == 200, r.text
    assert [(e["event"], e["payload"]) for e in r.json()] == [("x", {"v": 1.5})]


def test_an_events_line_holding_nan_from_an_older_broker_is_skipped(client_logs):
    client, logs = client_logs
    assert (
        client.post("/events", json={"source": "hook", "event": "a", "payload": {}}).status_code
        == 204
    )
    with (logs / "events.jsonl").open("a") as f:
        f.write(json.dumps({"ts": "2026-12-14T00:00:00+00:00", "source": "hook",
                            "event": "poisoned", "payload": {"v": float("nan")}}) + "\n")  # fmt: skip
    assert (
        client.post("/events", json={"source": "hook", "event": "b", "payload": {}}).status_code
        == 204
    )
    r = client.get("/events")
    assert r.status_code == 200, r.text
    assert [e["event"] for e in r.json()] == ["a", "b"]


def test_every_route_with_a_json_body_refuses_nan(app, client):
    schema = app.openapi()
    with_body = sorted(
        (method.upper(), path)
        for path, ops in schema["paths"].items()
        for method, op in ops.items()
        if "application/json" in op.get("requestBody", {}).get("content", {})
    )
    assert len(with_body) >= 12, with_body
    assert {f"{m} {p}" for m, p in with_body} <= broker_route_set(app)
    for method, path in with_body:
        url = path.replace("{job_id}", "1").replace("{name}", "p")
        r = _raw(client, method, url, '{"x": NaN}')
        assert _is_json_invalid(r), (method, path, r.status_code, r.text)
        # Positive control: ordinary JSON reaches the route's own validation.
        r = _raw(client, method, url, '{"x": 1}')
        assert not _is_json_invalid(r), (method, path, r.text)
