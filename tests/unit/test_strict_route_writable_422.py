"""A 422 for a lone surrogate is sent, on every broker route, never a 500.

The request models refuse a string holding a lone UTF-16 surrogate (jobd.models),
and FastAPI's default 422 echoes the refused value as `input`. A surrogate has no
UTF-8 encoding, so that 422 could not be written: the refusal reached the client as
a 500. `StrictJSONRoute` now sends such an error without `input`, typed
`string_unicode` and located at the string, the shape POST /events gives.

Unit tests: the app runs in-process under TestClient.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

SUBMIT = {"cmd": ["echo", "hi"], "cwd": "/tmp", "project": "project-a"}


@pytest.fixture
def lenient(app) -> TestClient:
    """Sees a server error as a 500 response instead of re-raising it."""
    return TestClient(app, raise_server_exceptions=False)


def _post(client: TestClient, path: str, body: dict):
    # json.dumps writes the surrogate as the escape \udXXX, as a stdlib client does.
    return client.post(path, content=json.dumps(body), headers={"content-type": "application/json"})


@pytest.mark.parametrize(
    ("change", "loc"),
    [
        ({"cmd": ["echo", "\ud800"]}, ["body", "cmd", 1]),
        ({"env": {"A": "x\udcff"}}, ["body", "env", "A"]),
        ({"env": {"A\udcff": "1"}}, ["body", "env", "A\\udcff"]),
        ({"project": "p\ud800"}, ["body", "project"]),
    ],
)
def test_a_submit_refused_for_a_lone_surrogate_is_a_writable_422(lenient, change, loc):
    r = _post(lenient, "/submit", {**SUBMIT, **change})
    assert r.status_code == 422, r.text
    [err] = r.json()["detail"]
    assert err["type"] == "string_unicode", err
    assert err["loc"] == loc, err
    assert "lone surrogate" in err["msg"], err
    assert "input" not in err
    assert lenient.get("/jobs").json() == []

    # Positive control: the same request with real non-ASCII text is queued.
    ok = _post(lenient, "/submit", {**SUBMIT, "cmd": ["echo", "é"], "env": {"A": "日本"}})
    assert ok.status_code == 200, ok.text
    assert [j["cmd"] for j in lenient.get("/jobs").json()] == [["echo", "é"]]


def test_a_422_with_nothing_unwritable_is_sent_unchanged(lenient):
    """Every other refusal keeps FastAPI's own shape, `input` included."""
    r = _post(lenient, "/submit", {**SUBMIT, "cmd": []})
    assert r.status_code == 422, r.text
    [err] = r.json()["detail"]
    assert err["loc"] == ["body", "cmd"]
    assert err["input"] == []
