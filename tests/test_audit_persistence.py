"""Persistence audit: state written by one run or version and read by another.

Covers the broker's on-disk state end to end through the real `build_app`:

* the SQLite database a pre-migration broker left behind, opened by this one;
* `events.jsonl`, as later appends and reads find it after a torn write or a
  line that is valid JSON but not an event object;
* the runtime priority overlay (`project-priorities.yaml`), across a restart,
  a stale temp file, a write that fails and a file that does not parse;
* `CTestCostData.txt`, a file another program (CTest) writes and the broker
  reads for every queued job's ETA.

Each bug found is kept as a strict xfail pinned to the exception the bug
raises (`raises=`), so the test reports a failure if it starts failing for any
other reason, and an XPASS (a failure under strict) once the bug is fixed.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys

import pytest
import yaml
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from jobd import events as jevents
from jobd.app import build_app
from jobd.ctest_eta import predict_ctest
from jobd.db import init_db, migrate

# The schema of a broker from before every additive column, as
# tests/unit/test_migrate_survivors.py and tests/test_db.py write it.
OLD_JOBS = (
    "CREATE TABLE jobs (id INTEGER PRIMARY KEY, project TEXT, profile TEXT, "
    "host_pin TEXT, priority INTEGER, state TEXT, cmd_json TEXT, cwd TEXT, "
    "env_json TEXT DEFAULT '{}', preemptible BOOLEAN DEFAULT 0, vram_gb REAL DEFAULT 0, "
    "ram_gb REAL DEFAULT 0, cpus INTEGER DEFAULT 1, worker TEXT, session_id TEXT, "
    "submitted_at DATETIME, started_at DATETIME, finished_at DATETIME, "
    "exit_code INTEGER, signal TEXT)"
)
OLD_WORKERS = (
    "CREATE TABLE workers (id INTEGER PRIMARY KEY, host TEXT UNIQUE, "
    "host_aliases_json TEXT DEFAULT '[]', last_heartbeat DATETIME, "
    "free_vram_gb REAL DEFAULT 0, unregistered_vram_gb REAL DEFAULT 0, "
    "free_ram_gb REAL DEFAULT 0, idle_cpus INTEGER DEFAULT 0)"
)

HB = {
    "host": "desktop",
    "free_vram_gb": 0.0,
    "unregistered_vram_gb": 0.0,
    "free_ram_gb": 28.0,
    "idle_cpus": 10,
}

# Copied byte for byte from the CTestCostData.txt that ctest 3.28.3 wrote for
# tests named `plain`, `café` (UTF-8 in CMakeLists.txt) and `naïve` (Latin-1 in
# CMakeLists.txt): CTest writes a test's name as the bytes it was given, so the
# file is not UTF-8 whenever one CMakeLists.txt is not.
CTEST_COST_NON_UTF8 = b"plain 1 0.0032447\ncaf\xc3\xa9 1 0.00209525\nna\xefve 1 0.00236971\n---\n"
CTEST_COST_ASCII = b"plain 1 0.0032447\ncafe 1 0.00209525\nnaive 1 0.00236971\n---\n"


def _app(tmp_path, *, overrides=None, db="jobd.db"):
    projects = tmp_path / "projects.yaml"
    if not projects.exists():
        projects.write_text(
            "projects:\n  project-a: { priority: 55 }\n  _default: { priority: 40 }\n"
        )
    return build_app(
        db_url=f"sqlite:///{tmp_path}/{db}",
        projects_path=projects,
        profiles_path=tmp_path / "no-profiles.yaml",
        classifier_path=tmp_path / "no-classifier.yaml",
        logs_path=tmp_path / "logs",
        project_overrides_path=overrides,
    )


def _indexed_columns(engine, table: str) -> set[tuple[str, ...]]:
    """The column tuples SQLite holds an explicit index on, read via PRAGMA."""
    with engine.connect() as conn:
        names = [r[1] for r in conn.exec_driver_sql(f"PRAGMA index_list({table})").all()]
        return {
            tuple(r[2] for r in conn.exec_driver_sql(f"PRAGMA index_info({n})").all())
            for n in names
            if not n.startswith("sqlite_autoindex")
        }


# --------------------------------------------------------------------------
# The database an older broker left behind
# --------------------------------------------------------------------------


def test_rows_an_old_broker_wrote_are_served_claimed_and_extended_after_upgrade(tmp_path):
    old = create_engine(f"sqlite:///{tmp_path}/jobd.db")
    with old.begin() as conn:
        conn.exec_driver_sql(OLD_JOBS)
        conn.exec_driver_sql(OLD_WORKERS)
        conn.exec_driver_sql(
            "INSERT INTO jobs (id, project, profile, host_pin, priority, state, cmd_json, cwd, "
            "env_json, preemptible, vram_gb, ram_gb, cpus, submitted_at) VALUES "
            "(1, 'project-a', NULL, 'any', 55, 'queued', '[\"echo\", \"hi\"]', '/tmp', "
            "'{\"A\": \"1\"}', 0, 0, 0, 1, '2026-12-01 10:00:00.000000')"
        )
        conn.exec_driver_sql(
            "INSERT INTO jobs (id, project, host_pin, priority, state, cmd_json, cwd, "
            "submitted_at, started_at, finished_at, exit_code, worker) VALUES "
            "(2, 'project-a', 'any', 55, 'completed', '[\"true\"]', '/tmp', "
            "'2026-12-01 09:00:00.000000', '2026-12-01 09:00:01.000000', "
            "'2026-12-01 09:00:05.000000', 0, 'old-host')"
        )
    old.dispose()

    client = TestClient(_app(tmp_path))

    done = client.get("/jobs/2").json()
    assert {
        k: done[k]
        for k in ("state", "cmd", "worker", "exit_code", "submitted_at", "finished_at", "env")
    } == {
        "state": "completed",
        "cmd": ["true"],
        "worker": "old-host",
        "exit_code": 0,
        "submitted_at": "2026-12-01T09:00:00+00:00",
        "finished_at": "2026-12-01T09:00:05+00:00",
        "env": {},
    }
    queued = client.get("/jobs/1").json()
    assert (queued["state"], queued["cmd"], queued["env"]) == (
        "queued",
        ["echo", "hi"],
        {"A": "***"},
    )
    # Columns the old schema lacked read as the defaults the migration gave them.
    assert (queued["attempt"], queued["max_retries"], queued["dispatch_seq"]) == (0, 0, 0)
    assert (queued["depends_on"], queued["requires"]) == ([], None)

    # The old queued row is dispatchable, with its env intact for the worker.
    assert client.post("/heartbeat", json=HB).status_code == 200
    claimed = client.post("/next-job", json=HB).json()
    assert (claimed["id"], claimed["state"], claimed["env"]) == (1, "assigned", {"A": "1"})
    # Negative: the old terminal row is never offered, so the queue is now empty.
    assert client.post("/next-job", json=HB).json() is None

    # New rows continue the old id sequence.
    new = client.post("/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a"})
    assert (new.status_code, new.json()["id"]) == (200, 3)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="migrate adds jobs.array_id and workers.state without the indexes create_all "
    "gives them, so an upgraded database scans whole tables where a fresh one seeks",
)
def test_an_upgraded_database_indexes_every_added_column_a_fresh_one_indexes(tmp_path):
    fresh = create_engine(f"sqlite:///{tmp_path}/fresh.db")
    init_db(fresh)
    migrate(fresh)
    upgraded = create_engine(f"sqlite:///{tmp_path}/old.db")
    with upgraded.begin() as conn:
        conn.exec_driver_sql(OLD_JOBS)
        conn.exec_driver_sql(OLD_WORKERS)
    # build_app's order: create_all (a no-op on existing tables), then migrate.
    init_db(upgraded)
    migrate(upgraded)

    # Positive control: the fresh schema indexes both columns, and the upgrade
    # does carry the indexes migrate already lists.
    assert {("array_id",), ("project_label",)} <= _indexed_columns(fresh, "jobs")
    assert ("state",) in _indexed_columns(fresh, "workers")
    assert {("project_label",), ("project", "finished_at")} <= _indexed_columns(upgraded, "jobs")

    assert ("array_id",) in _indexed_columns(upgraded, "jobs")
    assert ("state",) in _indexed_columns(upgraded, "workers")


# --------------------------------------------------------------------------
# events.jsonl
# --------------------------------------------------------------------------


def _ingest(client, event: str) -> None:
    r = client.post("/events", json={"source": "hook", "event": event, "payload": {"n": 1}})
    assert r.status_code == 204


def test_events_survive_rotation_and_a_garbage_line_for_a_later_reader(
    tmp_path, client_logs, monkeypatch
):
    client, logs_dir = client_logs
    line = len(json.dumps({"ts": "x" * 32, "source": "hook", "event": "e0", "job_id": None}))
    # Rotate after roughly three rows.
    monkeypatch.setenv("JOBD_EVENTS_MAX_BYTES", str(line * 3))
    for i in range(3):
        _ingest(client, f"e{i}")
    # A line a crash left complete but unparseable, then more rows.
    with (logs_dir / "events.jsonl").open("a") as f:
        f.write('{"ts": "2026-12-15T00:00:00+00:00", "source": "hook", "ev\n')
    for i in range(3, 6):
        _ingest(client, f"e{i}")
    assert (logs_dir / "events.jsonl.1").exists()

    rows = client.get("/events", params={"source": "hook"}).json()
    assert [r["event"] for r in rows] == ["e0", "e1", "e2", "e3", "e4", "e5"]
    assert all(r["payload"] == {"n": 1} for r in rows)
    # Negative: a filter that matches nothing returns nothing, not the garbage.
    assert client.get("/events", params={"event": "ev"}).json() == []


@pytest.mark.parametrize(
    ("line", "params"),
    [
        pytest.param(
            "5",
            {},
            marks=pytest.mark.xfail(
                strict=True,
                raises=TypeError,
                reason="a line of a JSON number in events.jsonl makes every GET /events a 500",
            ),
            id="number",
        ),
        pytest.param(
            "null",
            {},
            marks=pytest.mark.xfail(
                strict=True,
                raises=TypeError,
                reason="a line of JSON null in events.jsonl makes every GET /events a 500",
            ),
            id="null",
        ),
        pytest.param(
            '["source"]',
            {},
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="a JSON array line holding 'source' is served by GET /events as an "
                "event row, which every client then indexes by key",
            ),
            id="array",
        ),
        pytest.param(
            "[1]",
            {"since": "24h"},
            marks=pytest.mark.xfail(
                strict=True,
                raises=AttributeError,
                reason="any non-object line in events.jsonl makes every GET /events?since= a 500",
            ),
            id="array-since",
        ),
    ],
)
def test_a_line_that_is_json_but_not_an_object_is_skipped_like_a_malformed_one(
    client_logs, line, params
):
    client, logs_dir = client_logs
    _ingest(client, "before")
    # Positive control: the reader returns the event while the file is clean.
    assert [r["event"] for r in client.get("/events", params=params).json()] == ["before"]

    with (logs_dir / "events.jsonl").open("a") as f:
        f.write(line + "\n")
    _ingest(client, "after")

    r = client.get("/events", params=params)
    assert r.status_code == 200
    assert [row.get("event") if isinstance(row, dict) else row for row in r.json()] == [
        "before",
        "after",
    ]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="append_event writes after a torn last line without a newline, so the event "
    "after a partial write is glued to it and lost",
)
def test_the_event_after_a_torn_write_is_not_lost(tmp_path):
    first = {"ts": "2026-12-15T00:00:00+00:00", "source": "broker", "event": "first"}
    jevents.append_event(tmp_path, first)
    # Positive control: an append after a complete line reads back.
    got = jevents.read_events(tmp_path, match=lambda r: True, cutoff=None, limit=10)
    assert got == [first]

    # The broker died (or hit ENOSPC) part-way through the next line.
    with (tmp_path / "events.jsonl").open("a") as f:
        f.write('{"ts": "2026-12-15T00:00:01+00:00", "source": "broker", "ev')
    after = {"ts": "2026-12-15T00:00:02+00:00", "source": "broker", "event": "after"}
    jevents.append_event(tmp_path, after)

    got = jevents.read_events(tmp_path, match=lambda r: True, cutoff=None, limit=10)
    assert got == [first, after]


# --------------------------------------------------------------------------
# The runtime priority overlay
# --------------------------------------------------------------------------


def test_priorities_set_at_runtime_reach_the_next_run_and_only_deltas_are_stored(tmp_path):
    overlay = tmp_path / "state" / "project-priorities.yaml"
    # A temp file a crashed earlier write left behind is not read, and is replaced.
    overlay.parent.mkdir()
    stale_tmp = overlay.with_suffix(".yaml.tmp")
    stale_tmp.write_text("priorities: {project-a: 1}\n")

    first = TestClient(_app(tmp_path, overrides=overlay))
    assert first.get("/projects").json()["project-a"]["priority"] == 55
    assert first.post("/projects/project-a", json={"priority": 70}).status_code == 200
    assert first.post("/projects/new-one/nudge", json={"delta": 5}).status_code == 200
    assert first.post("/projects/_default", json={"priority": 40}).status_code == 200
    assert not stale_tmp.exists()
    assert yaml.safe_load(overlay.read_text()) == {"priorities": {"project-a": 70, "new-one": 45}}

    second = TestClient(_app(tmp_path, overrides=overlay))
    got = second.get("/projects").json()
    assert (got["project-a"]["priority"], got["new-one"]["priority"]) == (70, 45)
    assert got["_default"]["priority"] == 40

    # Negative: setting a project back to its baseline removes it from the overlay.
    assert second.post("/projects/project-a", json={"priority": 55}).status_code == 200
    assert yaml.safe_load(overlay.read_text()) == {"priorities": {"new-one": 45}}
    third = TestClient(_app(tmp_path, overrides=overlay))
    assert third.get("/projects").json()["project-a"]["priority"] == 55


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(b"priorities:\n  project-a: 60\n  proj", id="truncated-key"),
        pytest.param(b"priorities: {project-a: 60", id="truncated-flow"),
        pytest.param(b"\x00" * 64, id="nul-filled"),
        pytest.param(b"priorities:\n  caf\xe9: 60\n", id="not-utf8"),
    ],
)
@pytest.mark.xfail(
    strict=True,
    raises=(yaml.YAMLError, UnicodeDecodeError),
    reason="an overlay that does not parse (or decode) stops build_app at boot, though "
    "load_project_overrides documents a broker that always starts from its baseline",
)
def test_an_unreadable_overlay_does_not_stop_the_broker_booting(tmp_path, caplog, content):
    overlay = tmp_path / "project-priorities.yaml"
    # Positive control: the same path holding a valid overlay is applied.
    overlay.write_text("priorities:\n  project-a: 60\n")
    client = TestClient(_app(tmp_path, overrides=overlay))
    assert client.get("/projects").json()["project-a"]["priority"] == 60

    overlay.write_bytes(content)
    caplog.set_level("WARNING", logger="jobd.config")
    client = TestClient(_app(tmp_path, overrides=overlay))
    assert client.get("/projects").json()["project-a"]["priority"] == 55
    assert str(overlay) in caplog.text


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="set/nudge change the in-memory priority before persisting; when the overlay "
    "write fails the caller gets a 500 yet the change is live until the next restart",
)
def test_a_priority_write_that_fails_to_persist_does_not_take_effect(tmp_path):
    overlay = tmp_path / "state" / "project-priorities.yaml"
    client = TestClient(_app(tmp_path, overrides=overlay), raise_server_exceptions=False)
    # Positive control: a write that persists takes effect and is on disk.
    assert client.post("/projects/project-a", json={"priority": 60}).status_code == 200
    assert yaml.safe_load(overlay.read_text()) == {"priorities": {"project-a": 60}}

    # The overlay can no longer be replaced (a directory now sits at its path).
    overlay.unlink()
    overlay.mkdir()
    set_r = client.post("/projects/project-a", json={"priority": 90})
    nudge_r = client.post("/projects/project-a/nudge", json={"delta": 1})
    assert (set_r.status_code, nudge_r.status_code) == (500, 500)

    # What the scheduler uses must be what the next run will load: 60.
    assert client.get("/projects").json()["project-a"]["priority"] == 60


# --------------------------------------------------------------------------
# CTestCostData.txt, written by CTest and read for each job's ETA
# --------------------------------------------------------------------------


def _cost_file(cwd):
    path = cwd / "build" / "Testing" / "Temporary" / "CTestCostData.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason="ctest_eta._parse_cost_file reads CTestCostData.txt as strict UTF-8, so a "
    "non-UTF-8 test name makes /submit a 500 after queueing and GET /jobs a 500",
)
def test_a_cost_file_with_a_non_utf8_test_name_does_not_break_the_job_reads(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")
    proj = tmp_path / "proj"
    cost = _cost_file(proj)
    cost.write_bytes(CTEST_COST_ASCII)
    client = TestClient(_app(tmp_path))
    body = {"cmd": ["ctest", "-R", "plain"], "cwd": str(proj), "project": "project-a"}

    # Positive control: the same file with ASCII names gives the ctest ETA.
    first = client.post("/submit", json=body)
    assert first.status_code == 200
    got = client.get(f"/jobs/{first.json()['id']}").json()
    assert (got["eta_basis"], got["eta_p50_s"]) == ("ctest-cost-K=1", 0.0032447)

    cost.write_bytes(CTEST_COST_NON_UTF8)
    assert client.get(f"/jobs/{first.json()['id']}").status_code == 200
    second = client.post("/submit", json=body)
    assert (second.status_code, second.json()["id"]) == (200, 2)


@pytest.mark.skipif(shutil.which("ctest") is None or shutil.which("cmake") is None,
                    reason="needs CMake's ctest to write a real cost file")  # fmt: skip
@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason="predict_ctest raises on the CTestCostData.txt real ctest writes for a "
    "Latin-1 test name in CMakeLists.txt",
)
def test_predict_ctest_reads_the_cost_file_real_ctest_writes(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")

    def run_ctest(project, names: list[bytes]):
        src = project / "src"
        src.mkdir(parents=True)
        lines = [b"cmake_minimum_required(VERSION 3.10)", b"project(t NONE)", b"enable_testing()"]
        lines += [b'add_test(NAME "' + n + b'" COMMAND "' + sys.executable.encode() + b'" -c "")'
                  for n in names]  # fmt: skip
        (src / "CMakeLists.txt").write_bytes(b"\n".join(lines) + b"\n")
        build = project / "build"
        # `ctest` run inside the build tree: `--test-dir` needs CMake 3.20.
        for cmd, cwd in ((["cmake", "-S", "src", "-B", "build"], project), (["ctest"], build)):
            subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, timeout=120)
        return (build / "Testing" / "Temporary" / "CTestCostData.txt").read_bytes()

    # Positive control: ASCII names give one cost row per matching test.
    ascii_proj = tmp_path / "ascii"
    run_ctest(ascii_proj, [b"plain", b"plain2"])
    pred = predict_ctest(["ctest", "-R", "plain"], str(ascii_proj))
    assert pred is not None
    assert pred.n_tests == 2

    latin1_proj = tmp_path / "latin1"
    written = run_ctest(latin1_proj, [b"plain", b"na\xefve"])
    assert b"na\xefve 1 " in written  # what CTest really writes: the raw byte
    pred = predict_ctest(["ctest", "-R", "plain"], str(latin1_proj))
    assert pred is not None
    assert pred.n_tests == 1
