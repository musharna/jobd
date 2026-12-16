"""Request models refuse text that is not Unicode, and a sweep over the cap is
refused with the cap named, however far over it is.

A JSON body may spell a lone UTF-16 surrogate as an escape (`"\\ud800"`); the
standard library's `json.dumps` writes one for any str that holds it, such as a
file name that is not UTF-8 read through `surrogateescape`. `json.loads` gives
it back as a one-character str, and pydantic's plain `str` passes it through.
Such a string cannot be encoded as UTF-8, so nothing the broker writes back can
carry it, and the broker stored it anyway:

- a `cmd` argument inserted the job and then failed the submit (500), and every
  later `GET /jobs` failed too, for every caller, until the row was pruned;
- an `env` value queued a job whose claim answered 500 after marking it
  assigned, so no worker ever received it;
- a heartbeat tag made `GET /workers` fail for every worker;
- an event payload made `GET /events` fail.

The broker under test is the real one, in process, on a throwaway SQLite file.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, ValidationError

from jobd import models

SUBMIT = {"cmd": ["echo", "hi"], "cwd": "/tmp", "project": "project-a"}
HEARTBEAT = {"host": "h1", "free_vram_gb": 0, "unregistered_vram_gb": 0, "free_ram_gb": 8,
             "idle_cpus": 4}  # fmt: skip
ADOPT = {"pid": 4242, "start_ticks": 1, "host": "h1", "project": "p", "cmd": ["x"],
         "cwd": "/tmp"}  # fmt: skip
EVENT = {"source": "hook", "event": "x"}

# Both halves of the surrogate range: a high one never encodes; a low one in
# U+DC80..U+DCFF is what `surrogateescape` makes of a non-UTF-8 byte.
LONE = ["\ud800", "\udcff"]

# (model, valid body, change that puts LONE[k] somewhere, the loc pydantic reports)
CASES: dict[str, tuple[type[BaseModel], dict[str, Any], Any, tuple[Any, ...]]] = {
    "submit cmd arg": (models.JobSubmit, SUBMIT, lambda s: {"cmd": ["echo", s]}, ("cmd",)),
    "submit cwd": (models.JobSubmit, SUBMIT, lambda s: {"cwd": "/tmp/" + s}, ("cwd",)),
    "submit project": (models.JobSubmit, SUBMIT, lambda s: {"project": s}, ("project",)),
    "submit profile": (models.JobSubmit, SUBMIT, lambda s: {"profile": s}, ("profile",)),
    "submit host_pin": (models.JobSubmit, SUBMIT, lambda s: {"host_pin": s}, ("host_pin",)),
    "submit session_id": (models.JobSubmit, SUBMIT, lambda s: {"session_id": s}, ("session_id",)),
    "submit env value": (models.JobSubmit, SUBMIT, lambda s: {"env": {"A": s}}, ("env",)),
    "submit env name": (models.JobSubmit, SUBMIT, lambda s: {"env": {"A" + s: "1"}}, ("env",)),
    "submit requires.needs": (
        models.JobSubmit,
        SUBMIT,
        lambda s: {"requires": {"needs": [s]}},
        ("requires",),
    ),
    "submit requires.arch": (
        models.JobSubmit,
        SUBMIT,
        lambda s: {"requires": {"arch": s}},
        ("requires",),
    ),
    "submit sweep value": (
        models.JobSubmit,
        SUBMIT,
        lambda s: {"sweep": [{"key": "lr", "values": ["0.1", s]}], "cmd": ["echo", "{lr}"]},
        ("sweep", 0, "values"),
    ),
    "adopt cmd": (models.JobAdopt, ADOPT, lambda s: {"cmd": [s]}, ("cmd",)),
    "adopt cwd": (models.JobAdopt, ADOPT, lambda s: {"cwd": s}, ("cwd",)),
    "adopt project": (models.JobAdopt, ADOPT, lambda s: {"project": s}, ("project",)),
    "heartbeat host": (models.WorkerHeartbeat, HEARTBEAT, lambda s: {"host": s}, ("host",)),
    "heartbeat tag": (models.WorkerHeartbeat, HEARTBEAT, lambda s: {"tags": ["gpu", s]}, ("tags",)),
    "heartbeat alias": (
        models.WorkerHeartbeat,
        HEARTBEAT,
        lambda s: {"host_aliases": [s]},
        ("host_aliases",),
    ),
    "heartbeat mount root": (
        models.WorkerHeartbeat,
        HEARTBEAT,
        lambda s: {"mount_roots": [s]},
        ("mount_roots",),
    ),
    "heartbeat version": (
        models.WorkerHeartbeat,
        HEARTBEAT,
        lambda s: {"version": s},
        ("version",),
    ),
    "next-job tag": (models.NextJobQuery, HEARTBEAT, lambda s: {"tags": [s]}, ("tags",)),
    "refusal cwd": (models.AdmissionRefusal, {}, lambda s: {"cwd": s}, ("cwd",)),
    "refusal reason": (models.AdmissionRefusal, {}, lambda s: {"reason": s}, ("reason",)),
    "event project": (models.EventIngest, EVENT, lambda s: {"project": s}, ("project",)),
    "event payload value": (
        models.EventIngest,
        EVENT,
        lambda s: {"payload": {"a": [1, {"b": s}]}},
        ("payload",),
    ),
    "event payload key": (
        models.EventIngest,
        EVENT,
        lambda s: {"payload": {"a": {s: 1}}},
        ("payload",),
    ),
}


@pytest.mark.parametrize("lone", LONE, ids=["high", "low"])
@pytest.mark.parametrize("case", list(CASES))
def test_a_request_string_that_is_not_unicode_is_refused_with_its_field_named(case, lone):
    model, body, change, loc = CASES[case]

    with pytest.raises(ValidationError) as refused:
        model.model_validate({**body, **change(lone)})

    [err] = refused.value.errors()
    assert err["loc"] == loc, err
    assert "lone surrogate" in err["msg"], err
    if loc == ("requires",):  # checked by the request: the message names the path
        assert "requires.needs[0]" in err["msg"] or "requires.arch" in err["msg"], err
    # The message itself must be writable, or the refusal could not be sent.
    err["msg"].encode("utf-8")

    # Positive control: the same place holding real non-ASCII text is accepted,
    # astral-plane characters (a surrogate PAIR in JSON) included.
    for text in ("é", "日本", "\U0001f600"):
        model.model_validate({**body, **change(text)})


# A length-constrained str goes through pydantic-core's own UTF-8 check, which
# already refused these before the request models checked text themselves. Kept
# so that check is not lost if a constraint is dropped.
ALREADY_REFUSED = {
    "cancel reason": (models.CancelRequest, {}, lambda s: {"reason": s}, ("reason",)),
    "event name": (models.EventIngest, EVENT, lambda s: {"event": "x" + s}, ("event",)),
    "adopt host": (models.JobAdopt, ADOPT, lambda s: {"host": s}, ("host",)),
    "sweep key": (
        models.JobSubmit,
        SUBMIT,
        lambda s: {"sweep": [{"key": s, "values": ["1"]}]},
        ("sweep", 0, "key"),
    ),
}


@pytest.mark.parametrize("lone", LONE, ids=["high", "low"])
@pytest.mark.parametrize("case", list(ALREADY_REFUSED))
def test_a_constrained_request_string_that_is_not_unicode_stays_refused(case, lone):
    model, body, change, loc = ALREADY_REFUSED[case]
    with pytest.raises(ValidationError) as refused:
        model.model_validate({**body, **change(lone)})
    assert [e["loc"] for e in refused.value.errors()] == [loc]
    model.model_validate({**body, **change("é")})


def _raw_post(client: TestClient, path: str, body: dict[str, Any]):
    # json.dumps escapes the surrogate as \udXXX, as any stdlib-built client does.
    content = json.dumps(body)
    return client.post(path, content=content, headers={"content-type": "application/json"})


@pytest.fixture
def lenient(app) -> TestClient:
    """A client that sees a server error as a response instead of re-raising it."""
    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize("lone", LONE, ids=["high", "low"])
def test_a_refused_submit_stores_nothing_and_the_job_list_stays_readable(lenient, lone):
    for change in ({"cmd": ["echo", lone]}, {"env": {"A": lone}}, {"project": lone}):
        r = _raw_post(lenient, "/submit", {**SUBMIT, **change})
        assert not r.is_success, (change, r.status_code, r.text)
        listed = lenient.get("/jobs")
        assert listed.status_code == 200, (change, listed.text)
        assert listed.json() == [], change

    # Positive control: non-ASCII text that IS Unicode is queued, listed and claimed
    # with its value intact.
    ok = _raw_post(lenient, "/submit", {**SUBMIT, "cmd": ["echo", "é"], "env": {"A": "日本"}})
    assert ok.status_code == 200, ok.text
    assert lenient.post("/heartbeat", json=HEARTBEAT).status_code == 200
    claimed = lenient.post("/next-job", json=HEARTBEAT)
    assert claimed.status_code == 200, claimed.text
    assert (claimed.json()["cmd"], claimed.json()["env"]) == (["echo", "é"], {"A": "日本"})
    assert [j["cmd"] for j in lenient.get("/jobs").json()] == [["echo", "é"]]


@pytest.mark.parametrize("lone", LONE, ids=["high", "low"])
def test_a_refused_heartbeat_registers_nothing_and_the_worker_list_stays_readable(lenient, lone):
    r = _raw_post(lenient, "/heartbeat", {**HEARTBEAT, "host": "h2", "tags": ["gpu", lone]})
    assert not r.is_success, (r.status_code, r.text)
    assert lenient.post("/heartbeat", json={**HEARTBEAT, "tags": ["ü"]}).status_code == 200

    workers = lenient.get("/workers")
    assert workers.status_code == 200, workers.text
    assert [(w["host"], w["tags"]) for w in workers.json()] == [("h1", ["ü"])]


@pytest.mark.parametrize("lone", LONE, ids=["high", "low"])
def test_a_refused_event_is_not_recorded_and_the_event_feed_stays_readable(lenient, lone):
    r = _raw_post(lenient, "/events", {**EVENT, "event": "bad", "payload": {"a": lone}})
    assert not r.is_success, (r.status_code, r.text)
    ok = _raw_post(lenient, "/events", {**EVENT, "event": "good", "payload": {"a": "ß"}})
    assert ok.is_success, ok.text

    feed = lenient.get("/events")
    assert feed.status_code == 200, feed.text
    names = [e["event"] for e in feed.json()]
    assert "good" in names and "bad" not in names, names


# -- the sweep cap ------------------------------------------------------------


def _submit_with_axes(sizes: list[int]) -> models.JobSubmit:
    axes = [
        {"key": f"k{n}", "values": [str(v) for v in range(size)]} for n, size in enumerate(sizes)
    ]
    return models.JobSubmit(**SUBMIT, sweep=axes)


def test_a_sweep_far_over_the_cap_is_refused_with_the_cap_named():
    """2**15000 has 4516 digits, past the 4300 Python will turn into a string, so
    the refusal's f-string raised its own ValueError and the 422 said "Exceeds the
    limit (4300 digits) for integer string conversion" instead of naming the cap."""
    with pytest.raises(ValidationError) as refused:
        _submit_with_axes([2] * 15000)

    [err] = refused.value.errors()
    assert err["msg"] == (
        f"Value error, sweep expands to more than {models.INT64_MAX} members; cap is 1000"
    )

    # Positive controls on both sides of the cap: the exact count is still named
    # when it is printable, and exactly 1000 members is accepted.
    with pytest.raises(ValidationError, match=r"sweep expands to 1001 members; cap is 1000"):
        _submit_with_axes([7, 11, 13])
    with pytest.raises(ValidationError, match=r"sweep expands to 2000 members; cap is 1000"):
        _submit_with_axes([1000, 1, 2])
    assert len(_submit_with_axes([10, 10, 10]).sweep) == 3
    assert len(_submit_with_axes([1000] + [1] * 5000).sweep) == 5001
