"""Serialization audit: what jobd writes and reads back, end to end.

Every surface that turns a value into bytes and back again is driven through the
real code: the broker's HTTP routes (JSON bodies in, JSON responses out), the
SQLite rows they land in (`cmd_json`, `env_json`, `requires_json`), the
`events.jsonl` audit log, the `projects.yaml` family, the `/wait` SSE stream and
the `job` CLI that reads it. Values cover unicode, None, nested containers,
integers past 2**63, NaN, and the escapes JSON and SSE treat specially.

Tests marked `xfail(strict=True)` reproduce a real bug: each passes once the bug
is fixed (strict, so the fix cannot go unnoticed) and each names the failure
it currently produces. Nothing here starts a broker process, worker, scope or
GPU probe: the broker is `build_app` under Starlette's TestClient, and the CLI's
HTTP client is pointed at that same in-process app.

The lone-surrogate cases matter because they are what a real caller sends.
`os.fsdecode` gives a lone surrogate for a file name that is not UTF-8 (a cwd,
an argv entry), and both `json.dumps` and httpx escape it as `\\udcff` on the
wire, which strict JSON accepts. A JSON response is encoded as UTF-8, which
cannot hold a lone surrogate.
"""

from __future__ import annotations

import json
import re
import sqlite3

import httpx
import pytest
import yaml
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import update
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from jobd import events as events_mod
from jobd import strict_json
from jobd.broker.jobinfo import ENV_REDACTED_PLACEHOLDER
from jobd.broker.projects import _persist_projects
from jobd.client import JobdClient
from jobd.config import (
    ProjectEntry,
    load_effective_projects,
    load_project_overrides,
    load_projects,
)
from jobd.db import Job
from jobd.models import JobInfo, JobRequires, JobState, _as_utc_iso

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

JSON_HEADERS = {"content-type": "application/json"}
WORKER = {
    "host": "w1",
    "free_vram_gb": 0,
    "unregistered_vram_gb": 0,
    "free_ram_gb": 64,
    "idle_cpus": 8,
}


@pytest.fixture
def http(app):
    """A client that returns a 500 as a response instead of raising it, so a
    test can assert on the status a real caller would see."""
    return TestClient(app, raise_server_exceptions=False)


def _raw_post(http: TestClient, path: str, body: str) -> httpx.Response:
    """POST a JSON body written by hand, so it can carry `\\udXXX` escapes that
    `json.dumps` would also write but that a test cannot build as a dict."""
    return http.post(path, content=body.encode("ascii"), headers=JSON_HEADERS)


def _job_rows(tmp_path) -> list[tuple]:
    with sqlite3.connect(tmp_path / "jobd.db") as conn:
        return conn.execute("SELECT id, state, worker, cmd_json, env_json FROM jobs").fetchall()


def _submit(http: TestClient, **over) -> httpx.Response:
    body = {"cmd": ["echo", "ok"], "cwd": "/tmp", "project": "project-a"} | over
    return http.post("/submit", json=body)


def _claim(http: TestClient) -> httpx.Response:
    assert http.post("/heartbeat", json=WORKER).status_code == 200
    return http.post("/next-job", json=WORKER)


def _sse_events(raw: bytes) -> list[tuple[str | None, str | None, str]]:
    """(event, id, data) per event, parsed as the SSE spec says: lines end at
    CRLF, CR or LF and nowhere else; data lines join with LF."""
    out: list[tuple[str | None, str | None, str]] = []
    event = ev_id = None
    data: list[str] = []
    for line in re.split(r"\r\n|\r|\n", raw.decode("utf-8")):
        if not line:
            if event is not None or data:
                out.append((event, ev_id, "\n".join(data)))
            event = ev_id = None
            data = []
        elif line.startswith("event: "):
            event = line[7:]
        elif line.startswith("id: "):
            ev_id = line[4:]
        elif line.startswith("data: "):
            data.append(line[6:])
        elif line == "data":
            data.append("")
    return out


def _finished_job_with_log(client, logs_dir, content: bytes) -> int:
    job_id = client.post(
        "/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a"}
    ).json()["id"]
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / f"{job_id}.log").write_bytes(content)
    with client.app.state.engine.begin() as conn:
        conn.execute(
            update(Job).where(Job.id == job_id).values(state=JobState.COMPLETED.value, exit_code=0)
        )
    return job_id


def _cli_wait_output(client, logs_dir, monkeypatch, capsys, content: str) -> tuple[int, str]:
    """Run `job wait`'s stream reader against the bytes the real broker's /wait
    sends for a finished job whose log is `content`; return (rc, stdout)."""
    job_id = _finished_job_with_log(client, logs_dir, content.encode("utf-8"))
    wire = client.get(f"/wait/{job_id}").content

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=wire, headers={"content-type": "text/event-stream"})

    def _make() -> JobdClient:
        c = JobdClient(base_url="http://broker.test")
        c._client = httpx.Client(transport=httpx.MockTransport(handler))
        return c

    monkeypatch.setattr(cli_mod, "_client", _make)
    capsys.readouterr()
    rc = cli_mod._wait_for_exit(job_id)
    return rc, capsys.readouterr().out


# --------------------------------------------------------------------------
# events.jsonl: POST /events -> file -> GET /events
# --------------------------------------------------------------------------

RICH_PAYLOAD = {
    "text": "héllo ✓ 日本語 🚀",
    "escapes": 'quote " backslash \\ newline \n tab \t nul-free',
    "none": None,
    "nested": {"list": [1, {"deep": None}, [True, False]], "empty": {}},
    "big": 2**70,
    "negative_big": -(2**65),
    "float": 0.1,
    "zero": -0.0,
    "line_sep": "a b c",
}


def test_event_payload_round_trips_exactly_and_non_finite_numbers_are_refused(
    client_logs,
):
    client, logs_dir = client_logs
    r = client.post(
        "/events",
        json={
            "source": "hook",
            "event": "rich",
            "job_id": 7,
            "project": "p",
            "payload": RICH_PAYLOAD,
        },
    )
    assert r.status_code == 204

    # The file line is pure ASCII JSON (ensure_ascii), one object per line.
    raw = (logs_dir / "events.jsonl").read_bytes()
    assert raw.count(b"\n") == 1
    assert raw.isascii()

    rows = client.get("/events", params={"event": "rich"}).json()
    assert len(rows) == 1
    row = rows[0]
    assert row["payload"] == RICH_PAYLOAD
    assert row["payload"]["big"] == 2**70
    assert isinstance(row["payload"]["big"], int)
    assert (row["source"], row["event"], row["job_id"], row["project"]) == ("hook", "rich", 7, "p")

    # Negative: NaN / Infinity in a body are refused, and nothing is written.
    for token in ("NaN", "Infinity", "-Infinity"):
        bad = f'{{"source":"hook","event":"bad","payload":{{"v":{token}}}}}'
        assert client.post("/events", content=bad, headers=JSON_HEADERS).status_code == 422
    assert (logs_dir / "events.jsonl").read_bytes() == raw


def test_events_reader_rejoins_lines_split_across_chunks_and_skips_malformed(tmp_path):
    rows = [
        {"ts": "2026-01-01T00:00:00+00:00", "source": "hook", "event": f"e{i}", "s": "ü" * i}
        for i in range(6)
    ]
    # Raw UTF-8 (not ensure_ascii), as a line written by hand or an older writer
    # would be: a 3-byte chunk splits multibyte characters and lines everywhere.
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    lines.insert(3, '{"ts": "2026-01-01T00:00:00+00:00", "truncated')
    lines.insert(5, '{"source": "hook", "event": "nan", "v": NaN}')
    (tmp_path / "events.jsonl").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

    reversed_lines = list(events_mod._iter_lines_reverse(tmp_path / "events.jsonl", chunk_size=3))
    assert reversed_lines == list(reversed(lines))

    got = events_mod.read_events(tmp_path, match=lambda r: True, cutoff=None, limit=100)
    # Positive: every well-formed row comes back exactly, oldest first.
    assert got == rows
    # Negative: the truncated line and the NaN line were dropped, not repaired.
    assert [r["event"] for r in got] == ["e0", "e1", "e2", "e3", "e4", "e5"]


def test_append_event_writes_non_json_values_with_str(tmp_path):
    from datetime import UTC, datetime
    from pathlib import PurePosixPath

    when = datetime(2026, 3, 4, 5, 6, 7, tzinfo=UTC)
    events_mod.append_event(
        tmp_path,
        {
            "ts": "2026-03-04T05:06:07+00:00",
            "source": "broker",
            "at": when,
            "path": PurePosixPath("/a/b"),
            "ok": "plain",
        },
    )
    (row,) = events_mod.read_events(tmp_path, match=lambda r: True, cutoff=None, limit=10)
    assert row["at"] == "2026-03-04 05:06:07+00:00"
    assert row["path"] == "/a/b"
    assert row["ok"] == "plain"


@pytest.mark.xfail(
    strict=True,
    reason="POST /events accepts a payload string holding a lone surrogate (204), and "
    "every later GET /events that reaches the row is a 500 (UnicodeEncodeError)",
)
def test_a_lone_surrogate_event_payload_cannot_break_get_events(http, tmp_path):
    good = http.post("/events", json={"source": "hook", "event": "good", "payload": {"k": "ok"}})
    assert good.status_code == 204
    assert [r["event"] for r in http.get("/events").json()] == ["good"]

    r = _raw_post(
        http, "/events", '{"source":"hook","event":"bad","payload":{"path":"/d/\\udcff"}}'
    )
    assert r.status_code in (204, 422)

    after = http.get("/events")
    assert after.status_code == 200, f"GET /events is now {after.status_code}"
    events = [row["event"] for row in after.json()]
    assert events in (["good"], ["good", "bad"])


@pytest.mark.xfail(
    strict=True,
    reason="events.jsonl line that is valid JSON but not an object (e.g. `42`) makes "
    "read_events raise TypeError, so GET /events is a 500 instead of skipping it",
)
def test_a_non_object_events_line_is_skipped_like_a_malformed_one(http, tmp_path):
    assert http.post("/events", json={"source": "hook", "event": "good"}).status_code == 204
    logs = tmp_path / "logs" / "events.jsonl"
    assert http.get("/events").status_code == 200  # positive control
    with logs.open("a") as f:
        f.write("42\n")
    r = http.get("/events")
    assert r.status_code == 200
    assert [row["event"] for row in r.json()] == ["good"]


# --------------------------------------------------------------------------
# Job rows: submit -> SQLite JSON columns -> JobInfo -> worker claim
# --------------------------------------------------------------------------

ODD_CMD = [
    "python3",
    "-c",
    'print("héllo ✓ 日本語 🚀")\n',
    "",
    "back\\slash",
    'a "quoted" arg',
    "{i} {not-a-sweep}",
    "tab\tand sep",
    "-" * 300,
]


def test_cmd_cwd_and_env_round_trip_through_the_db_and_the_claim(client, tmp_path):
    env = {"TOKEN": "s3cr3t ✓", "EMPTY": "", "JSON": '{"a": [1, null]}'}
    r = client.post(
        "/submit",
        json={"cmd": ODD_CMD, "cwd": "/srv/données/日本", "project": "project-a", "env": env},
    )
    assert r.status_code == 200, r.text
    info = r.json()
    job_id = info["id"]
    assert info["cmd"] == ODD_CMD
    assert info["cwd"] == "/srv/données/日本"
    # Read surfaces mask env values but keep the keys.
    assert info["env"] == {k: ENV_REDACTED_PLACEHOLDER for k in env}

    # The row holds the command as JSON that decodes to exactly the same list.
    ((_, state, worker, cmd_json, env_json),) = _job_rows(tmp_path)
    assert (state, worker) == ("queued", None)
    assert json.loads(cmd_json) == ODD_CMD
    assert json.loads(env_json) == env

    got = client.get(f"/jobs/{job_id}").json()
    assert got["cmd"] == ODD_CMD
    assert got["cwd"] == "/srv/données/日本"

    # The worker's claim is the one surface that carries the real values.
    claim = _claim(client)
    assert claim.status_code == 200
    claimed = claim.json()
    assert claimed["id"] == job_id
    assert claimed["cmd"] == ODD_CMD
    assert claimed["env"] == env
    assert JobInfo.model_validate_json(claim.content).env == env

    # Negative: a NUL is refused at the door and leaves no row.
    bad = client.post("/submit", json={"cmd": ["echo", "a\x00b"], "cwd": "/tmp", "project": "p"})
    assert bad.status_code == 422
    assert len(_job_rows(tmp_path)) == 1


def test_timestamps_serialize_with_an_explicit_utc_offset():
    from datetime import UTC, datetime, timedelta, timezone

    naive = datetime(2026, 1, 2, 3, 4, 5, 600000)
    assert _as_utc_iso(naive) == "2026-01-02T03:04:05.600000+00:00"
    assert _as_utc_iso(naive.replace(tzinfo=UTC)) == "2026-01-02T03:04:05.600000+00:00"
    plus2 = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone(timedelta(hours=2)))
    assert _as_utc_iso(plus2) == "2026-01-02T03:04:05+02:00"
    assert _as_utc_iso(None) is None

    info = JobInfo(
        id=1,
        project="p",
        profile=None,
        host_pin="any",
        priority=40,
        state=JobState.QUEUED,
        cmd=["x"],
        cwd="/",
        preemptible=False,
        worker=None,
        submitted_at=naive,
        started_at=None,
        finished_at=None,
        exit_code=None,
    )
    dumped = json.loads(info.model_dump_json())
    assert dumped["submitted_at"] == "2026-01-02T03:04:05.600000+00:00"
    assert dumped["started_at"] is None
    back = JobInfo.model_validate_json(info.model_dump_json())
    assert back.submitted_at == naive.replace(tzinfo=UTC)


def test_submitted_at_from_the_api_is_aware_utc(client):
    from datetime import UTC, datetime

    info = client.post("/submit", json={"cmd": ["x"], "cwd": "/tmp", "project": "p"}).json()
    ts = datetime.fromisoformat(info["submitted_at"])
    assert ts.utcoffset().total_seconds() == 0
    assert abs((datetime.now(UTC) - ts).total_seconds()) < 3600


def test_requires_round_trips_through_requires_json_and_bad_rows_read_as_none():
    req = JobRequires(
        arch="x86_64", os="linux", gpu=False, needs=["cuda-8gb", "ü"], idempotent=True
    )
    stored = req.model_dump_json()
    assert json.loads(stored) == {
        "arch": "x86_64",
        "os": "linux",
        "gpu": False,
        "needs": ["cuda-8gb", "ü"],
        "idempotent": True,
    }
    assert Job(requires_json=stored).requires == req
    # gpu=None (no preference) is distinct from gpu=False (must not) and survives.
    assert Job(requires_json=JobRequires(gpu=None).model_dump_json()).requires.gpu is None
    assert Job(requires_json=JobRequires(gpu=False).model_dump_json()).requires.gpu is False
    for bad in ("", "{}", "null", "[]", "{not json", '{"gpu": "maybe"}', '{"extra_key": 1}'):
        assert Job(requires_json=bad).requires is None, bad


def test_submit_requires_round_trips_through_the_api(client):
    body = {
        "cmd": ["x"],
        "cwd": "/tmp",
        "project": "p",
        "requires": {"gpu": False, "needs": ["fast-disk"], "arch": "arm64"},
    }
    info = client.post("/submit", json=body).json()
    assert info["requires"] == {
        "arch": "arm64",
        "os": "any",
        "gpu": False,
        "needs": ["fast-disk"],
        "idempotent": False,
    }
    assert client.get(f"/jobs/{info['id']}").json()["requires"] == info["requires"]


@pytest.mark.xfail(
    strict=True,
    reason="POST /submit with a cmd arg holding a lone surrogate inserts the job, answers "
    "500, and every later GET /jobs (and GET /jobs/{id}) is a 500",
)
def test_a_lone_surrogate_in_cmd_cannot_poison_the_job_list(http, tmp_path):
    ok = _submit(http)
    assert ok.status_code == 200  # positive control
    assert http.get("/jobs").status_code == 200

    r = _raw_post(
        http, "/submit", '{"cmd":["cat","/data/\\udcff.bin"],"cwd":"/tmp","project":"project-a"}'
    )
    listing = http.get("/jobs")
    assert listing.status_code == 200, f"GET /jobs is now {listing.status_code}"
    if r.status_code == 422:
        assert len(_job_rows(tmp_path)) == 1, "a refused submit left a row"
    else:
        assert r.status_code == 200, f"submit answered {r.status_code}"
        assert r.json()["cmd"] == ["cat", "/data/\udcff.bin"]


@pytest.mark.xfail(
    strict=True,
    reason="POST /submit with an env value holding a lone surrogate is accepted (200); the "
    "worker's /next-job then commits the claim (assigned) and answers 500, so the worker "
    "never receives the job it now owns",
)
def test_a_lone_surrogate_in_env_cannot_strand_a_claimed_job(http, tmp_path):
    r = _raw_post(
        http,
        "/submit",
        '{"cmd":["true"],"cwd":"/tmp","project":"project-a","env":{"F":"/d/\\udcff"}}',
    )
    if r.status_code == 422:
        assert _job_rows(tmp_path) == []
        # Positive control: the same env with a valid value is claimable.
        assert _submit(http, env={"F": "/d/ÿ"}).status_code == 200
        claim = _claim(http)
        assert claim.status_code == 200
        assert claim.json()["env"] == {"F": "/d/ÿ"}
        return
    assert r.status_code == 200, r.text
    claim = _claim(http)
    assert claim.status_code == 200, (
        f"/next-job answered {claim.status_code}; rows: {_job_rows(tmp_path)}"
    )
    assert claim.json()["env"] == {"F": "/d/\udcff"}


@pytest.mark.xfail(
    strict=True,
    reason="a lone surrogate in a submit's project or cwd, or a heartbeat's host, is a 500 "
    "(UnicodeEncodeError binding the SQLite parameter) instead of a 422",
)
@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/submit", '{"cmd":["true"],"cwd":"/tmp","project":"p\\ud800"}'),
        ("/submit", '{"cmd":["true"],"cwd":"/data/\\udcff","project":"project-a"}'),
        (
            "/heartbeat",
            '{"host":"w\\udcff","free_vram_gb":0,"unregistered_vram_gb":0,'
            '"free_ram_gb":1,"idle_cpus":1}',
        ),
    ],
    ids=["submit-project", "submit-cwd", "heartbeat-host"],
)
def test_a_lone_surrogate_in_a_stored_string_is_not_a_server_error(http, path, body):
    # Positive control: the same request with a valid character succeeds.
    valid = body.replace("\\ud800", "é").replace("\\udcff", "é")
    assert _raw_post(http, path, valid.replace("é", "e")).status_code == 200
    r = _raw_post(http, path, body)
    assert r.status_code in (200, 422), f"{path} answered {r.status_code}"
    assert http.get("/jobs").status_code == 200


# --------------------------------------------------------------------------
# Heartbeat rows: tags / aliases / pid inventory written as JSON, read back
# --------------------------------------------------------------------------


def test_heartbeat_lists_round_trip_into_get_workers(client, tmp_path):
    hb = WORKER | {
        "host": "gpu-box",
        "host_aliases": ["gpu-box.lan", "ünïcode"],
        "tags": ["cuda", "cuda-24gb", "日本"],
        "mount_roots": ["/mnt/données", "/"],
        "in_flight_pids": {"5": [100, 101], "9": []},
        "version": "0.5.70",
    }
    assert client.post("/heartbeat", json=hb).status_code == 200
    (w,) = client.get("/workers").json()
    assert w["host"] == "gpu-box"
    assert w["host_aliases"] == ["gpu-box.lan", "ünïcode"]
    assert w["tags"] == ["cuda", "cuda-24gb", "日本"]
    assert w["mount_roots"] == ["/mnt/données", "/"]
    with sqlite3.connect(tmp_path / "jobd.db") as conn:
        (pids_json,) = conn.execute("SELECT in_flight_pids_json FROM workers").fetchone()
    # JSON object keys are strings on disk; they decode back to the job ids.
    assert {int(k): v for k, v in json.loads(pids_json).items()} == {5: [100, 101], 9: []}

    # Negative: a pid-inventory key that is not a job id is refused, not stored.
    bad = client.post("/heartbeat", json=hb | {"in_flight_pids": {"x": [1]}})
    assert bad.status_code == 422
    with sqlite3.connect(tmp_path / "jobd.db") as conn:
        assert conn.execute("SELECT in_flight_pids_json FROM workers").fetchone() == (pids_json,)


# --------------------------------------------------------------------------
# YAML: projects.yaml, the priority overlay
# --------------------------------------------------------------------------

_names = st.text(st.characters(blacklist_categories=("Cs",)), min_size=1, max_size=12)


@settings(max_examples=300, deadline=None, suppress_health_check=list(HealthCheck))
@given(overrides=st.dictionaries(_names, st.integers(0, 100), max_size=5))
def test_priority_overlay_round_trips_any_project_name(tmp_path_factory, overrides):
    path = tmp_path_factory.mktemp("overlay") / "project-priorities.yaml"
    state = {
        "base_priorities": {},
        "projects": {name: ProjectEntry(priority=p) for name, p in overrides.items()},
        "paths": {"project_overrides": path},
    }
    _persist_projects(state)
    assert load_project_overrides(path) == overrides


def test_priority_overlay_writes_only_deltas_and_yaml_lookalike_names_stay_strings(tmp_path):
    path = tmp_path / "project-priorities.yaml"
    names = ["2024", "yes", "null", "~", "1.5", "a: b", "#c", " pad ", "日本"]
    state = {
        "base_priorities": {"same": 50, **{n: 10 for n in names}},
        "projects": {
            "same": ProjectEntry(priority=50),
            **{n: ProjectEntry(priority=70) for n in names},
        },
        "paths": {"project_overrides": path},
    }
    _persist_projects(state)
    loaded = load_project_overrides(path)
    assert loaded == {n: 70 for n in names}
    assert all(type(k) is str for k in loaded)
    # Negative: the unchanged project is not written.
    assert "same" not in yaml.safe_load(path.read_text())["priorities"]


def test_quoted_numeric_project_names_load_as_strings(tmp_path):
    p = tmp_path / "projects.yaml"
    p.write_text("projects:\n  '2024': {priority: 70}\n  plain: {priority: 60}\n")
    loaded = load_projects(p)
    assert {k: v.priority for k, v in loaded.items()} == {"2024": 70, "plain": 60, "_default": 40}
    effective, baseline = load_effective_projects(p, tmp_path / "overlay.yaml")
    assert {k: v.priority for k, v in effective.items()} == {
        "2024": 70,
        "plain": 60,
        "_default": 40,
    }
    assert baseline == {"2024": 70, "plain": 60, "_default": 40}

    # A hand-edited overlay with the key unquoted still names the same project.
    overlay = tmp_path / "overlay.yaml"
    overlay.write_text("priorities:\n  2024: 90\n  plain: '75'\n  bad: high\n")
    assert load_project_overrides(overlay) == {"2024": 90, "plain": 75}
    effective, _ = load_effective_projects(p, overlay)
    assert {k: v.priority for k, v in effective.items()} == {
        "2024": 90,
        "plain": 75,
        "_default": 40,
    }


@pytest.mark.xfail(
    strict=True,
    raises=AttributeError,
    reason="an unquoted YAML project key that is not a string (2024, yes, 1.5, null) is kept "
    "as int/bool/float/None, and loading the config raises AttributeError ('casefold') "
    "instead of a ValueError naming projects.yaml or reading the name as text",
)
@pytest.mark.parametrize("key", ["2024", "yes", "1.5", "null"])
def test_an_unquoted_non_string_project_key_is_read_or_refused_cleanly(tmp_path, key):
    p = tmp_path / "projects.yaml"
    p.write_text(f"projects:\n  {key}: {{priority: 70}}\n  plain: {{priority: 60}}\n")
    try:
        effective, _ = load_effective_projects(p, tmp_path / "overlay.yaml")
    except ValueError as e:
        assert "projects.yaml" in str(e)
        return
    assert all(isinstance(name, str) for name in effective), list(effective)
    assert effective["plain"].priority == 60


# --------------------------------------------------------------------------
# strict_json: the reader every request body goes through
# --------------------------------------------------------------------------


def test_strict_json_keeps_everything_json_has_and_refuses_what_it_lacks():
    doc = (
        '{"a": [1, -0.0, 1e300, 12345678901234567890123], "b": null, "c": "\\u00e9\\ud83d\\ude80"}'
    )
    assert strict_json.loads(doc) == {
        "a": [1, -0.0, 1e300, 12345678901234567890123],
        "b": None,
        "c": "é🚀",
    }
    assert strict_json.loads(doc.encode()) == strict_json.loads(doc)
    assert strict_json.decode_str('{"x": 1}') == {"x": 1}
    for token in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(json.JSONDecodeError, match=f"{token} is not valid JSON"):
            strict_json.loads(f'{{"v": {token}}}')
        with pytest.raises(json.JSONDecodeError, match=f"{token} is not valid JSON"):
            strict_json.decode_str(f"[{token}]")


# --------------------------------------------------------------------------
# /wait SSE stream -> `job wait` / `job submit --wait` / `job logs -f`
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "content",
    ["hello\nworld\n", "no trailing newline", "héllo ✓ 🚀\n\n\nend", "a b\x0cc\x85d\n", ""],
)
def test_wait_stream_carries_the_log_exactly_for_an_sse_spec_reader(client_logs, content):
    client, logs_dir = client_logs
    job_id = _finished_job_with_log(client, logs_dir, content.encode("utf-8"))
    events = _sse_events(client.get(f"/wait/{job_id}").content)
    assert "".join(d for e, _, d in events if e == "log") == content
    assert events[-1][0] == "terminal"
    assert json.loads(events[-1][2]) == {"state": "completed", "exit_code": 0}


@pytest.mark.xfail(
    strict=True,
    reason="/wait splits log data on a bare CR (sse-starlette), so an SSE reader gets LF: "
    "a progress bar's carriage returns arrive as newlines",
)
def test_wait_stream_carries_carriage_returns(client_logs):
    client, logs_dir = client_logs
    plain = _finished_job_with_log(client, logs_dir, b"line\n")
    assert _sse_events(client.get(f"/wait/{plain}").content)[0][2] == "line\n"  # control
    job_id = _finished_job_with_log(client, logs_dir, b"50%\r100%\r\n")
    events = _sse_events(client.get(f"/wait/{job_id}").content)
    assert "".join(d for e, _, d in events if e == "log") == "50%\r100%\r\n"


@pytest.mark.xfail(
    strict=True,
    reason="`job wait` echoes every SSE data line with its own newline, so each log event "
    "that ends in a newline prints an extra blank line, and one that does not gets a "
    "newline the job never wrote",
)
@pytest.mark.parametrize(
    "content", ["hello\nworld\n", "partial"], ids=["newline-end", "no-newline"]
)
def test_job_wait_prints_the_log_as_written(client_logs, monkeypatch, capsys, content):
    client, logs_dir = client_logs
    rc, out = _cli_wait_output(client, logs_dir, monkeypatch, capsys, content)
    assert rc == 0  # positive control: the verdict is read correctly
    assert out.startswith(content.rstrip("\n"))
    assert out == content


@pytest.mark.xfail(
    strict=True,
    reason="`job wait` reads the SSE stream with httpx iter_lines, which also breaks lines "
    "at U+2028/U+2029/FF/VT/NEL/FS/GS/RS; the text after one is not a `data:` field "
    "and is silently dropped from the output",
)
@pytest.mark.parametrize("sep", [" ", "\x0c", "\x85"], ids=["U+2028", "form-feed", "NEL"])
def test_job_wait_keeps_text_after_a_unicode_line_separator(client_logs, monkeypatch, capsys, sep):
    client, logs_dir = client_logs
    content = f"before{sep}after\n"
    rc, out = _cli_wait_output(client, logs_dir, monkeypatch, capsys, content)
    assert rc == 0
    assert out.startswith("before")  # positive control: the line's start arrives
    assert "after" in out, f"lost: {out!r}"


# --------------------------------------------------------------------------
# `job audit --format json`: NDJSON from GET /events
# --------------------------------------------------------------------------


def test_job_audit_json_prints_one_parseable_object_per_event(client_logs, monkeypatch):
    client, _ = client_logs
    payloads = [{"msg": "two\nlines ✓", "n": None}, {"deep": {"x": [1, 2, {"y": "日本"}]}}]
    for i, payload in enumerate(payloads):
        r = client.post("/events", json={"source": "hook", "event": f"e{i}", "payload": payload})
        assert r.status_code == 204

    def _make() -> JobdClient:
        c = JobdClient(base_url="http://testserver")
        c._client = client
        return c

    monkeypatch.setattr(cli_mod, "_client", _make)
    result = CliRunner().invoke(cli_mod.app, ["audit", "--format", "json", "--source", "hook"])
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert len(lines) == 2
    rows = [json.loads(line) for line in lines]
    assert [r["event"] for r in rows] == ["e0", "e1"]
    assert [r["payload"] for r in rows] == payloads

    # Negative: an unknown format is refused before any request.
    bad = CliRunner().invoke(cli_mod.app, ["audit", "--format", "csv"])
    assert bad.exit_code == 2
