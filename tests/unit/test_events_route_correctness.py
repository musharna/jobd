"""Correctness review of jobd.broker.routes.events (POST + GET /events).

Each regression test here was seen to fail on the unfixed route, for the reason
its docstring names, and carries a positive control that the legitimate path
still works. The property tests at the bottom hold the route's main invariants
(the filter is exactly the documented predicate; `limit` is clamped to
[1, 10000]; whatever POST accepts, GET can return) against the real broker,
in process, on a throwaway SQLite file and logs directory.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import jobd.config as jobd_config
from jobd.app import build_app
from jobd.broker.projects import projects_mutation_lock
from jobd.models import INT64_MAX, INT64_MIN


def _events_file(logs_dir: Path) -> Path:
    return logs_dir / "events.jsonl"


def _write_line(logs_dir: Path, line: str) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    with _events_file(logs_dir).open("a") as f:
        f.write(line + "\n")


def _row(
    *,
    event: str = "job_submitted",
    source: str | None = "broker",
    job_id: object = 1,
    project: object = "project-a",
    ts: str | None = None,
    payload: dict | None = None,
) -> dict:
    row: dict = {
        "ts": ts if ts is not None else datetime.now(UTC).isoformat(),
        "event": event,
        "job_id": job_id,
        "project": project,
        "payload": payload if payload is not None else {},
    }
    if source is not None:
        row["source"] = source
    return row


def _post_raw(client: TestClient, body: str):
    # A raw body: `json=` would let httpx re-encode, and a lone surrogate is
    # exactly what has to reach the broker as the escape `\ud800`.
    return client.post("/events", content=body, headers={"content-type": "application/json"})


# --- A lone UTF-16 surrogate in a payload poisoned every later GET ----------


def test_post_refuses_a_payload_string_holding_a_lone_surrogate(client, tmp_path):
    """POST /events took `{"k": "\\ud800"}` (204) and wrote it; every later GET
    /events then answered 500, because the response is UTF-8 and a lone
    surrogate has no UTF-8 encoding. One hook's bad string took down the whole
    event stream until the row aged out of the read window. It is now refused
    at ingest with a 422 naming where it was, and nothing is written."""
    logs_dir = tmp_path / "logs"

    bad = _post_raw(client, '{"source": "hook", "event": "x", "payload": {"k": "\\ud800"}}')
    assert bad.status_code == 422, bad.text
    detail = bad.json()["detail"]
    assert detail[0]["type"] == "string_unicode"
    assert detail[0]["loc"] == ["body", "payload", "k"]
    assert not _events_file(logs_dir).exists() or "ud800" not in _events_file(logs_dir).read_text()

    # Positive control: the same shape with a real (astral, surrogate-PAIR
    # escaped) character is valid JSON text and round-trips.
    good = _post_raw(client, '{"source": "hook", "event": "x", "payload": {"k": "\\ud83d\\ude00"}}')
    assert good.status_code == 204, good.text
    got = client.get("/events")
    assert got.status_code == 200
    assert [r["payload"] for r in got.json()] == [{"k": "\U0001f600"}]


@pytest.mark.parametrize(
    ("payload_json", "loc"),
    [
        ('{"\\udc80": 1}', ["body", "payload", "\\udc80"]),
        # Only the surrogate is escaped in the reported key; valid text stays.
        ('{"ok": {"ü\\udc80": 1}}', ["body", "payload", "ok", "ü\\udc80"]),
        ('{"a": ["ok", {"b": "x\\udfff"}]}', ["body", "payload", "a", 1, "b"]),
        ('{"a": [[["\\ud800\\ud800"]]]}', ["body", "payload", "a", 0, 0, 0]),
    ],
)
def test_post_refuses_a_lone_surrogate_in_a_key_or_nested_value(client, payload_json, loc):
    """The surrogate is found in a key (named in `loc` escaped, so the 422
    itself can be written) and at any depth of lists and objects."""
    resp = _post_raw(client, '{"source": "hook", "event": "x", "payload": ' + payload_json + "}")
    assert resp.status_code == 422, resp.text
    assert resp.json()["detail"][0]["loc"] == loc
    assert "input" not in resp.json()["detail"][0]
    # Positive control: GET still serves (nothing poisoned was written).
    assert client.get("/events").json() == []


def test_post_refusal_does_not_recurse_on_a_deeply_nested_payload(client):
    """The scan is iterative: a payload nested as deep as the JSON decoder
    allows is walked without RecursionError (which would be a 500)."""
    depth = 400
    body = '{"source": "hook", "event": "x", "payload": {"k": ' + "[" * depth
    body += '"\\ud800"' + "]" * depth + "}}"
    resp = _post_raw(client, body)
    assert resp.status_code == 422, resp.text
    ok = '{"source": "hook", "event": "x", "payload": {"k": ' + "[" * depth + "1" + "]" * depth
    assert _post_raw(client, ok + "}}").status_code == 204


def test_get_skips_a_stored_row_holding_a_lone_surrogate(client, tmp_path, caplog):
    """A row written before ingest refused them (or by any other writer) made
    the WHOLE GET /events a 500. It is now skipped like a malformed line, with
    a warning naming how many were skipped, and the rest of the page serves."""
    logs_dir = tmp_path / "logs"
    _write_line(logs_dir, json.dumps(_row(event="before", job_id=1)))
    _write_line(logs_dir, json.dumps(_row(event="poison", job_id=2, payload={"k": "\ud800"})))
    _write_line(logs_dir, json.dumps(_row(event="after", job_id=3)))

    with caplog.at_level(logging.WARNING, logger="jobd"):
        resp = client.get("/events")
    assert resp.status_code == 200, resp.text
    assert [r["event"] for r in resp.json()] == ["before", "after"]
    assert any("not valid Unicode" in r.getMessage() for r in caplog.records)

    # The skip applies only to rows the filters would have returned: a filter
    # that excludes the bad row neither reports nor needs to skip it.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="jobd"):
        resp = client.get("/events", params={"job_id": 3})
    assert [r["event"] for r in resp.json()] == ["after"]
    assert not any("not valid Unicode" in r.getMessage() for r in caplog.records)


def test_a_skipped_surrogate_row_does_not_count_toward_limit(client, tmp_path):
    """`limit` counts rows returned, so a skipped row must not use one up."""
    logs_dir = tmp_path / "logs"
    _write_line(logs_dir, json.dumps(_row(event="older", job_id=1)))
    _write_line(logs_dir, json.dumps(_row(event="poison", job_id=2, project="\udfff")))
    resp = client.get("/events", params={"limit": 1})
    assert resp.status_code == 200, resp.text
    assert [r["event"] for r in resp.json()] == ["older"]


# --- A non-string `project` in a stored row crashed the project filter -------


@pytest.mark.parametrize("bad_project", [["project-a"], {"name": "project-a"}])
def test_project_filter_skips_a_row_whose_project_is_not_a_string(client, tmp_path, bad_project):
    """`row.get("project") not in project_names` hashes the row's value; a list
    or object there (any writer other than the broker, or a hand edit) raised
    TypeError: unhashable type, a 500 for the whole listing. Such a row matches
    no project name, so it is skipped and the rest of the page serves."""
    logs_dir = tmp_path / "logs"
    _write_line(logs_dir, json.dumps(_row(event="good", project="project-a")))
    _write_line(logs_dir, json.dumps(_row(event="bad", project=bad_project)))

    resp = client.get("/events", params={"project": "project-a"})
    assert resp.status_code == 200, resp.text
    assert [r["event"] for r in resp.json()] == ["good"]
    # Without the project filter the row is not filtered at all, so it serves.
    assert [r["event"] for r in client.get("/events").json()] == ["good", "bad"]


# --- The project fold read the shared projects dict without the lock ---------


def test_project_fold_holds_the_projects_lock_against_a_concurrent_writer(
    client, tmp_path, monkeypatch
):
    """GET /events?project= folds the name with canonical_project_name, which
    iterates `state["projects"]`. POST /projects/{name} inserts into that same
    dict under `projects_mutation_lock`; the read did not take the lock, so an
    insert landing mid-iteration raised "dictionary changed size during
    iteration", a 500.

    The writer is modelled exactly as the real one behaves: it inserts only
    when it can take the lock. It is given its chance in the middle of the
    fold's iteration (the second project_key call, the first inside the loop).
    Unfixed, the lock is free there, the insert lands and the iteration raises;
    fixed, the read holds the lock and the writer waits its turn.
    """
    state = client.app.state.shared
    real_project_key = jobd_config.project_key
    calls = {"n": 0, "inserted": False}

    def project_key_with_a_writer_in_between(name: str) -> str:
        calls["n"] += 1
        if calls["n"] == 2 and projects_mutation_lock.acquire(blocking=False):
            try:
                state["projects"]["late-arrival"] = jobd_config.ProjectEntry(priority=10)
                calls["inserted"] = True
            finally:
                projects_mutation_lock.release()
        return real_project_key(name)

    monkeypatch.setattr(jobd_config, "project_key", project_key_with_a_writer_in_between)
    _write_line(tmp_path / "logs", json.dumps(_row(event="folded", project="project-a")))

    # Positive control in the same request: `Project_A` folds onto the
    # registered `project-a`, so the row written under it is found.
    resp = client.get("/events", params={"project": "Project_A"})
    assert resp.status_code == 200, resp.text
    assert [r["event"] for r in resp.json()] == ["folded"]
    assert calls["n"] >= 2, "the fold never iterated, so the race was never offered"
    assert calls["inserted"] is False


def test_project_fold_does_not_hold_the_lock_after_the_request(client, tmp_path):
    """The lock taken for the fold is released, so the writers still run."""
    _write_line(tmp_path / "logs", json.dumps(_row(event="e", project="project-a")))
    assert client.get("/events", params={"project": "PROJECT_A"}).status_code == 200
    assert not projects_mutation_lock.locked()
    assert client.post("/projects/project-a", json={"priority": 60}).status_code == 200


# --- Filters, clamping and `since`: table-driven edges ------------------------


def test_since_blank_after_strip_is_a_400_and_empty_is_no_filter(client, tmp_path):
    _write_line(tmp_path / "logs", json.dumps(_row(event="e")))
    assert client.get("/events", params={"since": "   "}).status_code == 400
    # `since=` (empty) is the same as no since at all.
    resp = client.get("/events", params={"since": ""})
    assert resp.status_code == 200
    assert [r["event"] for r in resp.json()] == ["e"]


@pytest.mark.parametrize("since", ["9999-12-31T23:59:59-23:59", "0001-01-01T00:00:00+23:59"])
def test_since_at_the_edges_of_datetime_is_answered(client, tmp_path, since):
    """Comparing a row's ts with a cutoff whose UTC instant lies outside
    datetime's range must not overflow."""
    _write_line(tmp_path / "logs", json.dumps(_row(event="e")))
    resp = client.get("/events", params={"since": since})
    assert resp.status_code == 200, resp.text
    expected = [] if since.startswith("9999") else ["e"]
    assert [r["event"] for r in resp.json()] == expected


@pytest.mark.parametrize(
    ("limit", "status"),
    [(INT64_MIN, 200), (INT64_MAX, 200), (INT64_MAX + 1, 422), ("1.5", 422), ("x", 422)],
)
def test_limit_bounds(client, tmp_path, limit, status):
    _write_line(tmp_path / "logs", json.dumps(_row(event="e")))
    resp = client.get("/events", params={"limit": limit})
    assert resp.status_code == status, resp.text
    if status == 200:
        assert [r["event"] for r in resp.json()] == ["e"]


def test_job_id_filter_is_int64_bounded(client):
    assert client.get("/events", params={"job_id": INT64_MAX + 1}).status_code == 422
    assert client.get("/events", params={"job_id": INT64_MAX}).status_code == 200


def test_ingest_forwards_the_envelope_and_payload_verbatim(client, tmp_path):
    resp = client.post(
        "/events",
        json={
            "source": "mcp",
            "event": "ünïcødé-event",
            "job_id": 7,
            "project": "Project_A",
            "payload": {"logs_dir": "/x", "nested": {"a": [1, None, True]}, "": "empty"},
        },
    )
    assert resp.status_code == 204
    assert resp.content == b""
    (row,) = [json.loads(x) for x in _events_file(tmp_path / "logs").read_text().splitlines()]
    assert row["source"] == "mcp"
    assert row["event"] == "ünïcødé-event"
    assert row["job_id"] == 7
    # Ingest does NOT fold the project: rows keep what the caller sent, which
    # is why the GET filter matches the typed spelling as well as the fold.
    assert row["project"] == "Project_A"
    assert row["payload"] == {"logs_dir": "/x", "nested": {"a": [1, None, True]}, "": "empty"}
    got = client.get("/events", params={"project": "project-a"}).json()
    assert [r["event"] for r in got] == []
    got = client.get("/events", params={"project": "Project_A"}).json()
    assert [r["event"] for r in got] == ["ünïcødé-event"]


# --- Property-based invariants ------------------------------------------------

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=60,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

_NAMES = st.sampled_from(["a", "b", "project-a", "Project_A", "ü"])
_SOURCES = st.sampled_from(["broker", "worker", "hook", "mcp"])
_ROWS = st.lists(
    st.fixed_dictionaries(
        {
            "event": _NAMES,
            "source": st.none() | _SOURCES,
            "job_id": st.none() | st.integers(0, 3),
            "project": st.none() | _NAMES,
        }
    ),
    max_size=25,
)


def _fresh(tmp_path: Path, n: int) -> tuple[TestClient, Path]:
    root = tmp_path / f"ex{n}"
    root.mkdir()
    for name, body in {
        "projects.yaml": "projects:\n  project-a: { priority: 55 }\n  _default: { priority: 40 }\n",
        "profiles.yaml": "profiles: {}\n",
        "classifier.yaml": "rules: []\n",
    }.items():
        (root / name).write_text(body)
    app = build_app(
        db_url=f"sqlite:///{root}/jobd.db",
        projects_path=root / "projects.yaml",
        profiles_path=root / "profiles.yaml",
        classifier_path=root / "classifier.yaml",
        logs_path=root / "logs",
    )
    return TestClient(app), root / "logs"


@pytest.fixture
def fresh(tmp_path):
    counter = iter(range(10**6))
    return lambda: _fresh(tmp_path, next(counter))


@PROPS
@given(
    rows=_ROWS,
    project=st.none() | _NAMES,
    event=st.none() | _NAMES,
    job_id=st.none() | st.integers(0, 3),
    source=st.none() | _SOURCES,
    limit=st.integers(-5, 30),
)
def test_get_is_exactly_the_documented_filter(fresh, rows, project, event, job_id, source, limit):
    """GET /events returns the newest `clamp(limit, 1, 10000)` rows that carry
    `source` and pass every given filter, oldest-first; `project` matches the
    typed spelling or its registered fold, nothing else."""
    client, logs_dir = fresh()
    logs_dir.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows):
        _write_line(logs_dir, json.dumps(_row(**r, payload={"i": i})))

    names = None
    if project is not None:
        names = {project}
        if jobd_config.project_key(project) == "project_a":
            names.add("project-a")
    expected = [
        i
        for i, r in enumerate(rows)
        if r["source"] is not None
        and (names is None or r["project"] in names)
        and (event is None or r["event"] == event)
        and (job_id is None or r["job_id"] == job_id)
        and (source is None or r["source"] == source)
    ]
    expected = expected[-max(1, min(10000, limit)) :]

    params = {
        k: v
        for k, v in {
            "project": project,
            "event": event,
            "job_id": job_id,
            "source": source,
            "limit": limit,
        }.items()
        if v is not None
    }
    resp = client.get("/events", params=params)
    assert resp.status_code == 200, resp.text
    assert [r["payload"]["i"] for r in resp.json()] == expected


_JSON_TEXT = st.text(st.characters(codec="utf-8"), max_size=8)
_JSON = st.recursive(
    st.none() | st.booleans() | st.integers(INT64_MIN, INT64_MAX) | _JSON_TEXT,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(_JSON_TEXT, inner, max_size=3),
    max_leaves=8,
)
_RESERVED = {"ts", "source", "event", "job_id", "project"}


@PROPS
@given(
    payload=st.dictionaries(_JSON_TEXT.filter(lambda k: k not in _RESERVED), _JSON, max_size=4),
    poison=st.booleans(),
)
def test_whatever_post_accepts_get_returns(fresh, payload, poison):
    """POST /events either refuses a payload (422, nothing written) or writes
    it, and GET then returns it unchanged. A payload holding a lone surrogate
    anywhere is the one refused here."""
    client, logs_dir = fresh()
    if poison:
        payload = {**payload, "zz": [payload, "\udc00"]}
    body = json.dumps({"source": "hook", "event": "prop", "payload": payload})
    resp = _post_raw(client, body)
    got = client.get("/events")
    assert got.status_code == 200, got.text
    if poison:
        assert resp.status_code == 422, resp.text
        assert got.json() == []
    else:
        assert resp.status_code == 204, resp.text
        assert [r["payload"] for r in got.json()] == [payload]


@PROPS
@given(stored=st.lists(st.booleans(), max_size=12), limit=st.integers(1, 15))
def test_bad_stored_rows_never_break_the_page(fresh, stored, limit):
    """Rows that cannot be sent (a lone surrogate) or cannot be filtered (a
    non-string project) are skipped one by one: the page is exactly the good
    rows, as if the bad ones were not there."""
    client, logs_dir = fresh()
    logs_dir.mkdir(parents=True, exist_ok=True)
    good = []
    for i, ok in enumerate(stored):
        if ok:
            good.append(i)
            _write_line(logs_dir, json.dumps(_row(project="project-a", payload={"i": i})))
        elif i % 2:
            _write_line(logs_dir, json.dumps(_row(project="project-a", payload={"i": "\ud800"})))
        else:
            _write_line(logs_dir, json.dumps(_row(project=[i], payload={"i": i})))
    resp = client.get("/events", params={"project": "project-a", "limit": limit})
    assert resp.status_code == 200, resp.text
    assert [r["payload"]["i"] for r in resp.json()] == good[-limit:]


def test_since_cutoff_and_filter_compose(client, tmp_path):
    """Rows older than `since` are excluded even when they match; within the
    window the filters still apply."""
    logs_dir = tmp_path / "logs"
    old = (datetime.now(UTC) - timedelta(days=3)).isoformat()
    _write_line(logs_dir, json.dumps(_row(event="old", ts=old)))
    _write_line(logs_dir, json.dumps(_row(event="new")))
    _write_line(logs_dir, json.dumps(_row(event="other", source="hook")))
    resp = client.get("/events", params={"since": "1d", "source": "broker"})
    assert resp.status_code == 200
    assert [r["event"] for r in resp.json()] == ["new"]
