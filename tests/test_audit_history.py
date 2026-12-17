"""Regressions from history: one test per past bug, each able to fail if it returns.

Every test names the commit (or LESSONS.md line) that fixed the bug it guards,
drives the public entry point the bug was reached through, compares exact
values, and carries a positive control: the legitimate input on the same path
still gives the right answer, so a test cannot pass by refusing everything.

The tests marked ``xfail(strict=True)`` at the end are bugs of the same classes
that are still present (found by this audit while reading the code paths of the
fixes above). Each one passes the day its bug is fixed, which strict mode turns
into a failure so the mark is removed with the fix.

Unit tests only: the broker runs in-process through ``TestClient``, the CLI
through Typer's ``CliRunner``; no real broker service, worker, systemd scope or
GPU process is started.
"""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import typer
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from typer.testing import CliRunner

import job_cli.cli as cli_mod
import jobd.worker.job_worker as job_worker
from job_cli import fleet
from jobd import config, gpu_holder_probe
from jobd.app import build_app
from jobd.broker import sweeper
from jobd.broker.events import _parse_since
from jobd.broker.projects import _entry_to_yaml_dict
from jobd.client import JobdClient
from jobd.config import ProjectDefaults, ProjectEntry
from jobd.db import init_db
from jobd.matcher import WorkerSnapshot, vram_fit_warning
from jobd.mcp import skills, translate
from jobd.mcp.tools import ArgumentError, parse_when
from jobd.models import JobRequires, NextJobQuery
from jobd.timewindow import relative_window
from jobd.worker import capabilities
from tests.unit.cli_rig import TERMINAL, pinned_terminal

SUBMIT = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a"}
HEARTBEAT = {"free_vram_gb": 0, "unregistered_vram_gb": 0, "free_ram_gb": 8, "idle_cpus": 4}
ASK = {"free_vram_gb": 48, "unregistered_vram_gb": 0, "free_ram_gb": 64, "idle_cpus": 16}
NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)


def _cli(args: list[str]):
    with pinned_terminal():
        return CliRunner().invoke(cli_mod.app, args, env=TERMINAL)


def _in_process(app):
    """A `_client` factory whose JobdClient talks to the in-process broker."""

    def make() -> JobdClient:
        c = JobdClient(base_url="http://testserver")
        c._client = TestClient(app)
        return c

    return make


def _events(logs_dir: Path) -> list[dict]:
    path = logs_dir / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _app(tmp_path: Path, *, projects: str, profiles: str = "profiles: {}\n") -> object:
    (tmp_path / "projects.yaml").write_text(projects)
    (tmp_path / "profiles.yaml").write_text(profiles)
    (tmp_path / "classifier.yaml").write_text("rules: []\n")
    return build_app(
        db_url=f"sqlite:///{tmp_path}/history.db",
        projects_path=tmp_path / "projects.yaml",
        profiles_path=tmp_path / "profiles.yaml",
        classifier_path=tmp_path / "classifier.yaml",
        logs_path=tmp_path / "logs",
    )


# --------------------------------------------------------------------------
# Relative time windows: one parser for broker, MCP and CLI (#195, #212)
# --------------------------------------------------------------------------


def test_relative_window_unit_outside_hdw_is_a_value_error_not_a_key_error():
    """#212 (LESSONS 2026-12-09): a unit other than h, d or w raised a bare
    KeyError from the unit lookup instead of the documented ValueError."""
    with pytest.raises(ValueError) as refused:
        relative_window("5", "m", NOW)
    assert type(refused.value) is ValueError
    assert str(refused.value) == "must be digits followed by h, d or w"
    # Positive control: each documented unit gives its exact timedelta.
    assert relative_window("5", "h", NOW) == timedelta(hours=5)
    assert relative_window("3", "d", NOW) == timedelta(days=3)
    assert relative_window("2", "w", NOW) == timedelta(weeks=2)


def test_relative_window_count_int_cannot_read_is_named_for_its_shape():
    """LESSONS 2026-12-09: '' and 'abc' were reported as reaching back before
    year 1 (the overflow message), not as a count that is not digits."""
    for count in ("", "abc", "1.5", "-3"):
        with pytest.raises(ValueError) as refused:
            relative_window(count, "d", NOW)
        assert str(refused.value) == "must be digits followed by h, d or w", count
    with pytest.raises(ValueError) as zero:
        relative_window("0", "d", NOW)
    assert str(zero.value) == "must be positive"
    assert relative_window("1", "d", NOW) == timedelta(days=1)


def test_relative_window_upper_edge_is_refused_not_overflowed():
    """#195 (LESSONS 2026-12-02): `800000d` overflowed the date arithmetic past
    the deliberate error: HTTP 500, MCP internal_error, a CLI traceback."""
    with pytest.raises(ValueError) as refused:
        relative_window("800000", "d", NOW)
    assert type(refused.value) is ValueError
    assert str(refused.value) == "must not reach back before year 1"
    # A count int() refuses outright (over 4300 digits) is the same refusal.
    with pytest.raises(ValueError) as huge:
        relative_window("9" * 5000, "h", NOW)
    assert str(huge.value) == "must not reach back before year 1"
    # Positive control: the largest window that still fits is accepted exactly.
    days_back = (NOW.replace(tzinfo=None) - datetime(1, 1, 1)).days
    assert relative_window(str(days_back), "d", NOW) == timedelta(days=days_back)


def test_broker_since_filter_answers_400_on_an_overflowing_window():
    """#195: the broker's `since=` was one of the three copies that overflowed."""
    with pytest.raises(HTTPException) as refused:
        _parse_since("800000d")
    assert refused.value.status_code == 400
    assert refused.value.detail == ("invalid since='800000d': must not reach back before year 1")
    # Positive control: an ISO value without an offset is read as UTC.
    assert _parse_since("2026-04-26T10:00:00") == datetime(2026, 4, 26, 10, 0, tzinfo=UTC)


def test_get_events_with_an_overflowing_since_is_400_and_a_valid_one_200(client):
    """#195 through the real route: the overflow used to be an HTTP 500."""
    assert client.post("/submit", json=SUBMIT).status_code == 200
    bad = client.get("/events", params={"since": "800000d"})
    assert bad.status_code == 400, bad.text
    assert bad.json() == {"detail": "invalid since='800000d': must not reach back before year 1"}
    ok = client.get("/events", params={"since": "1h"})
    assert ok.status_code == 200
    assert [e["event"] for e in ok.json()] == ["job_submitted"]


# --------------------------------------------------------------------------
# MCP timestamp parsing (d9ac731, 15e1a68)
# --------------------------------------------------------------------------


def test_mcp_parse_when_offset_timestamp_outside_utc_is_an_argument_error():
    """d9ac731: `0001-01-01T00:00+05:00` is a valid local time whose UTC instant
    is before year 1; astimezone raised OverflowError, reported internal_error."""
    with pytest.raises(ArgumentError) as refused:
        parse_when("finished_after", "0001-01-01T00:00+05:00", NOW)
    assert str(refused.value) == (
        "finished_after='0001-01-01T00:00+05:00' is outside the years 1 to 9999 in UTC"
    )
    assert refused.value.hint == (
        "Pass ISO-8601 (2026-10-14T06:00:00Z; no offset means UTC) or a relative "
        "window (2h, 3d, 1w)."
    )
    # Positive control: an offset inside the range converts to UTC exactly.
    assert parse_when("finished_after", "2026-04-26T05:00+05:00", NOW) == datetime(
        2026, 4, 26, 0, 0, tzinfo=UTC
    )
    assert parse_when("finished_after", "2h", NOW) == NOW - timedelta(hours=2)


def test_mcp_translate_date_only_z_timestamp_is_unparsed_not_a_naive_midnight():
    """15e1a68 (LESSONS 2026-12-13): the `Z` -> `+00:00` rewrite turned
    `2026-04-26Z` into a NAIVE midnight, and xlate_job_info then raised
    TypeError subtracting it from an aware finished_at."""
    assert translate._parse_iso("2026-04-26Z") is None
    # Positive control: a full timestamp with Z is read aware, in UTC.
    parsed = translate._parse_iso("2026-04-26T10:00:00Z")
    assert parsed == datetime(2026, 4, 26, 10, 0, tzinfo=UTC)
    assert parsed.utcoffset() == timedelta(0)


# --------------------------------------------------------------------------
# MCP skills frontmatter (fecdba3)
# --------------------------------------------------------------------------


def test_skill_frontmatter_empty_block_is_named_empty_not_unclosed(tmp_path):
    """fecdba3: the closing `\\n---\\n` was searched for from index 4, past the
    newline an empty block's closing line shares, so `---\\n---\\n` read as
    "frontmatter has no closing '---' line"."""
    path = tmp_path / "SKILL.md"
    with pytest.raises(skills.SkillError) as refused:
        skills._parse_frontmatter(path, b"---\n---\nbody\n")
    assert str(refused.value) == f"{path}: frontmatter must be a YAML mapping, got NoneType"
    # Positive control: a filled block parses to its mapping.
    meta = skills._parse_frontmatter(path, b"---\nname: a\ndescription: b\n---\nbody\n")
    assert meta == {"name": "a", "description": "b"}


# --------------------------------------------------------------------------
# job fleet add's version check (fabd274)
# --------------------------------------------------------------------------


def test_fleet_version_check_refuses_a_trailing_newline_and_unicode_digits():
    """fabd274 (LESSONS 2026-12-14): `^\\d+\\.\\d+\\.\\d+$` with `match` accepted
    `0.5.28\\n` (`$` matches before a final newline) and `١.٢.٣` (`\\d` is any
    Unicode digit); both went over ssh and were refused only remotely."""
    for bad in ("0.5.28\n", "١.٢.٣", "0.5.28 ", "v0.5.28"):
        with pytest.raises(typer.BadParameter) as refused:
            fleet._resolve_version(None, bad)
        assert str(refused.value) == (
            f"refusing to install version {bad!r}: not a plain X.Y.Z. "
            "A version is pushed to the remote host as an install argument; "
            "anything else is rejected rather than passed along."
        )
    assert fleet._resolve_version(None, "0.5.28") == "0.5.28"


# --------------------------------------------------------------------------
# Config loaders (d68fdce, 8cb9a79, 2af7616)
# --------------------------------------------------------------------------


def test_config_empty_section_is_no_entries_not_a_boot_crash(tmp_path):
    """d68fdce (LESSONS 2026-12-12): `projects:` with every entry commented out
    is `{"projects": None}`, and `.get("projects", {})` crashed on it."""
    path = tmp_path / "projects.yaml"
    path.write_text("projects:\n  # a: {priority: 50}\n")
    assert config.load_projects(path) == {"_default": ProjectEntry(priority=40)}
    rules = tmp_path / "classifier.yaml"
    rules.write_text("rules:\n")
    assert config.load_classifier_rules(rules) == []
    # Positive control: an entry under the same key is loaded.
    path.write_text("projects:\n  a: {priority: 50}\n")
    assert config.load_projects(path) == {
        "a": ProjectEntry(priority=50),
        "_default": ProjectEntry(priority=40),
    }


def test_config_falsy_wrong_typed_section_is_refused_not_read_as_empty(tmp_path):
    """8cb9a79 (LESSONS 2026-12-12): the empty-section fix written as `or []`
    also read `rules: no` (YAML false) as "no rules" and booted without them."""
    rules = tmp_path / "classifier.yaml"
    rules.write_text("rules: no\n")
    with pytest.raises(ValueError) as refused:
        config.load_classifier_rules(rules)
    assert str(refused.value) == "classifier.yaml: `rules:` must be a list, got bool"
    projects = tmp_path / "projects.yaml"
    projects.write_text("projects: 0\n")
    with pytest.raises(ValueError) as refused_projects:
        config.load_projects(projects)
    assert str(refused_projects.value) == "projects.yaml: `projects:` must be a mapping, got int"
    # Positive control: an explicit empty list is no rules.
    rules.write_text("rules: []\n")
    assert config.load_classifier_rules(rules) == []


def test_config_document_that_is_not_a_mapping_is_refused_by_name(tmp_path):
    """2af7616 (#212): `yaml.safe_load(text) or {}` then `.get` raised
    AttributeError on a truthy scalar or list and read a falsy one as empty."""
    path = tmp_path / "profiles.yaml"
    for text, kind in (("1\n", "int"), ("[a]\n", "list"), ("0\n", "int"), ("false\n", "bool")):
        path.write_text(text)
        with pytest.raises(ValueError) as refused:
            config.load_profiles(path)
        assert str(refused.value) == f"profiles.yaml: the top level must be a mapping, got {kind}"
    # Positive control: an empty document (only a comment) is no profiles.
    path.write_text("# nothing yet\n")
    assert config.load_profiles(path) == {}


# --------------------------------------------------------------------------
# CLI parsers (188f637, da9959f, 8a49715, 8a49e25)
# --------------------------------------------------------------------------


def test_array_token_with_digits_int_cannot_read_is_not_an_array_id():
    """188f637 (LESSONS 2026-12-14): `isdigit()` is true of `²`, which int()
    refuses, so `job status A²` died with ValueError."""
    assert cli_mod._parse_array_token("A²") is None
    assert cli_mod._parse_array_token("A①") is None
    assert cli_mod._parse_array_token("A" + "7" * 4301) is None
    # Positive controls: both spellings of a real array id.
    assert cli_mod._parse_array_token("A42") == 42
    assert cli_mod._parse_array_token("a7") == 7
    assert cli_mod._parse_array_token("42") is None


def test_job_status_with_a_superscript_array_id_is_a_usage_error(app, monkeypatch):
    """188f637 at the command: `job status A²` died with a ValueError traceback."""
    monkeypatch.setattr(cli_mod, "_client", _in_process(app))
    r = _cli(["status", "A²"])
    assert r.exit_code == 2, r.output
    assert r.exception is None or isinstance(r.exception, SystemExit), r.exception
    assert r.stderr.strip() == "invalid target 'A²'; expected a job id or an array id like A42"
    # Positive control: a real job id on the same broker is printed.
    jid = TestClient(app).post("/submit", json=SUBMIT).json()["id"]
    ok = _cli(["status", str(jid)])
    assert ok.exit_code == 0, ok.output
    assert f"job {jid}" in ok.output


@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_status_interval_refuses_values_time_sleep_cannot_take(app, monkeypatch, value):
    """da9959f (LESSONS 2026-12-14): Click's FLOAT read `nan`/`inf` (and `-1`),
    which reached time.sleep after the first redraw as ValueError/OverflowError."""
    monkeypatch.setattr(cli_mod, "_client", _in_process(app))
    jid = TestClient(app).post("/submit", json=SUBMIT).json()["id"]  # stays queued
    r = _cli(["status", str(jid), "--watch", "--interval", value])
    assert r.exit_code == 2, (r.exception, r.output)
    assert r.exception is None or isinstance(r.exception, SystemExit), r.exception
    assert "--interval" in r.output
    # Positive control: the parser the option uses keeps a finite interval.
    assert cli_mod._finite_float(minimum=0.0)("2.5") == 2.5


def test_graph_dot_label_doubles_backslashes():
    """8a49715: a `\\` in a command escaped the label's closing quote (graphviz
    rejected the whole graph) or drew `\\n` as a line break."""
    jobs = [
        {"id": 1, "project": "p", "state": "completed", "cmd": ["echo", "a\\nb\\"]},
        {"id": 2, "project": "p", "state": "queued", "cmd": ["true"], "depends_on": [1]},
    ]
    assert cli_mod._render_dot(jobs, set()) == (
        "digraph jobs {\n"
        '  node [shape=box, style="rounded,filled"];\n'
        '  1 [label="1\\np\\ncompleted\\necho a\\\\nb\\\\", color=green];\n'
        '  2 [label="2\\np\\nqueued\\ntrue", color=gray];\n'
        "  1 -> 2;\n"
        "}\n"
    )


def test_projects_nudge_reads_a_negative_delta_as_the_number(app, monkeypatch):
    """8a49e25 (LESSONS 2026-12-11): Click read `-5` as an unknown option and
    exited 2, so the documented way to lower a priority never worked."""

    monkeypatch.setattr(cli_mod, "_client", _in_process(app))
    down = _cli(["projects", "nudge", "project-b", "-5"])
    assert down.exit_code == 0, down.output
    assert "project-b -> 75" in down.output
    assert TestClient(app).get("/projects").json()["project-b"] == {"priority": 75}
    # Positive control: a positive delta still lands.
    up = _cli(["projects", "nudge", "project-b", "5"])
    assert up.exit_code == 0, up.output
    assert TestClient(app).get("/projects").json()["project-b"] == {"priority": 80}


# --------------------------------------------------------------------------
# Broker request validation (8bb0685, 428cd42, a32f432, f419b5d, cf1cf2a, 003247e)
# --------------------------------------------------------------------------


def test_submit_body_with_a_nan_token_is_422_and_inserts_nothing(client):
    """8bb0685 (LESSONS 2026-12-14): `json.loads` accepted NaN/Infinity, so
    `vram_gb: Infinity` inserted a job and then answered 500."""
    body = json.dumps({**SUBMIT, "vram_gb": 1}).replace('"vram_gb": 1', '"vram_gb": Infinity')
    r = client.post("/submit", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422, r.text
    assert client.get("/jobs").json() == []
    ok = client.post("/submit", json={**SUBMIT, "vram_gb": 1})
    assert ok.status_code == 200, ok.text
    assert [(j["id"], j["vram_gb"]) for j in client.get("/jobs").json()] == [(1, 1.0)]


def test_submit_vram_spelled_inf_as_a_string_is_422_and_inserts_nothing(client):
    """428cd42 (LESSONS 2026-12-14): pydantic read `"inf"` into a float, so the
    job was queued and the response could not be written (500)."""
    r = client.post("/submit", json={**SUBMIT, "vram_gb": "inf"})
    assert r.status_code == 422, r.text
    [err] = r.json()["detail"]
    assert (err["loc"], err["type"]) == (["body", "vram_gb"], "finite_number")
    assert client.get("/jobs").json() == []
    assert client.post("/submit", json={**SUBMIT, "vram_gb": "2.5"}).json()["vram_gb"] == 2.5


def test_next_job_wait_spelled_inf_is_422_not_an_endless_poll(client):
    """428cd42: `/next-job` with `"wait_s": "inf"` long-polled forever."""
    # The model is checked first so that, with the bug back, this test fails at
    # once instead of hanging in the long poll until the suite's timeout.
    with pytest.raises(ValidationError):
        NextJobQuery.model_validate({"host": "h1", **ASK, "wait_s": "inf"})
    assert NextJobQuery.model_validate({"host": "h1", **ASK, "wait_s": "1.5"}).wait_s == 1.5
    r = client.post("/next-job", json={"host": "h1", **ASK, "wait_s": "inf"})
    assert r.status_code == 422, r.text
    [err] = r.json()["detail"]
    assert (err["loc"], err["type"]) == (["body", "wait_s"], "finite_number")
    ok = client.post("/next-job", json={"host": "h1", **ASK, "wait_s": 0})
    assert ok.status_code == 200 and ok.json() is None, ok.text


def test_a_job_id_past_sqlite_int64_is_422_not_an_overflow_500(client):
    """a32f432 (LESSONS 2026-12-14): 2**63 as a job id raised OverflowError
    where it was bound into the query."""
    for path in (f"/jobs/{2**63}", f"/jobs/{2**63}/signal"):
        r = client.get(path)
        assert r.status_code == 422, (path, r.status_code, r.text)
    dep = client.post("/submit", json={**SUBMIT, "depends_on": [2**63]})
    assert dep.status_code == 422, dep.text
    # Positive control: the type's own maximum is a valid, absent id.
    assert client.get(f"/jobs/{2**63 - 1}").status_code == 404


def test_heartbeat_inventory_key_that_is_not_a_job_id_is_422(client):
    """f419b5d (LESSONS 2026-12-14): keys were free strings filtered with
    `isdigit()`; `"²"` made the heartbeat a 500, `"abc"` was stored and broke
    every later GET /gpu-holders."""
    for key in ("²", "abc", "9" * 30):
        r = client.post("/heartbeat", json={"host": "h1", **HEARTBEAT,
                                            "in_flight_pids": {key: [4242]}})  # fmt: skip
        assert r.status_code == 422, (key, r.status_code, r.text)
    holders = client.get("/gpu-holders")
    assert holders.status_code == 200, holders.text
    # Positive control: a numeric key is accepted.
    ok = client.post("/heartbeat", json={"host": "h1", **HEARTBEAT, "in_flight_pids": {"7": []}})
    assert ok.status_code == 200, ok.text
    assert client.get("/gpu-holders").status_code == 200


def test_post_events_payload_key_named_logs_dir_is_kept_not_a_500(client_logs):
    """cf1cf2a (LESSONS 2026-12-14): the payload was forwarded as `**kwargs`
    and a key `logs_dir` collided with the writer's own parameter."""
    client, logs_dir = client_logs
    payload = {"logs_dir": "/elsewhere", "n": 1}
    r = client.post("/events", json={"source": "hook", "event": "hook_ran", "payload": payload})
    assert r.status_code == 204, r.text
    [row] = _events(logs_dir)
    assert (row["source"], row["event"], row["payload"]) == ("hook", "hook_ran", payload)
    # Positive control on the same route: an envelope key is still refused.
    bad = client.post("/events", json={"source": "hook", "event": "x", "payload": {"event": "y"}})
    assert bad.status_code == 422, bad.text


def test_events_ingest_with_a_nan_payload_is_refused_and_reads_stay_200(client_logs):
    """8bb0685: one NaN in an ingested event made every later GET /events 500."""
    client, _ = client_logs
    body = '{"source": "hook", "event": "hook_ran", "payload": {"x": NaN}}'
    r = client.post("/events", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422, r.text
    assert client.post("/events", json={"source": "hook", "event": "hook_ran",
                                        "payload": {"x": 1.5}}).status_code == 204  # fmt: skip
    read = client.get("/events")
    assert read.status_code == 200, read.text
    assert [(e["event"], e["payload"]) for e in read.json()] == [("hook_ran", {"x": 1.5})]


@pytest.mark.parametrize(
    "change",
    [
        {"cmd": ["echo", "a\x00b"]},
        {"cwd": "/tmp\x00x"},
        {"env": {"A=B": "1"}},
        {"env": {"A": "x\x00y"}},
    ],  # fmt: skip
    ids=["nul-in-cmd", "nul-in-cwd", "equals-in-env-name", "nul-in-env-value"],
)
def test_submit_refuses_a_job_no_process_can_be_started_with(client, change):
    """003247e (LESSONS 2026-12-14): Popen refuses NUL and `=` in an env name
    with ValueError, which the worker did not catch: the job sat `assigned`."""
    r = client.post("/submit", json={**SUBMIT, **change})
    assert r.status_code == 422, r.text
    assert client.get("/jobs").json() == []
    ok = client.post("/submit", json={**SUBMIT, "env": {"A": "1"}})
    assert ok.status_code == 200, ok.text


def test_in_memory_sqlite_is_refused_at_build_time(tmp_path, sample_projects_yaml,
                                                   sample_profiles_yaml, sample_classifier_yaml):  # fmt: skip
    """fcf7783 (LESSONS 2026-12-09): `sqlite:///:memory:` built a broker whose
    every request was a 500 (each thread got its own empty database)."""
    paths = {
        "projects_path": sample_projects_yaml,
        "profiles_path": sample_profiles_yaml,
        "classifier_path": sample_classifier_yaml,
        "logs_path": tmp_path / "logs",
    }
    with pytest.raises(ValueError) as refused:
        build_app(db_url="sqlite:///:memory:", **paths)
    assert str(refused.value).startswith(
        "'sqlite:///:memory:' is an in-memory SQLite database, which jobd cannot keep its jobs in."
    )
    app = build_app(db_url=f"sqlite:///{tmp_path}/file.db", **paths)
    c = TestClient(app)
    jid = c.post("/submit", json=SUBMIT).json()["id"]
    assert c.get(f"/jobs/{jid}").json()["state"] == "queued"


# --------------------------------------------------------------------------
# Auth (599d504)
# --------------------------------------------------------------------------


def test_tokenless_request_is_401_before_its_body_is_parsed(
    tmp_path, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml, monkeypatch
):
    """599d504 (LESSONS 2026-12-14): the bearer check ran as a dependency,
    after FastAPI had read and JSON-parsed the body, so a tokenless caller with
    a malformed body got 422 (its body parsed), not 401."""
    monkeypatch.delenv("JOBD_ALLOW_NO_AUTH", raising=False)
    monkeypatch.setenv("JOBD_API_TOKEN", "history-test-token")
    app = build_app(
        db_url=f"sqlite:///{tmp_path}/auth.db",
        projects_path=sample_projects_yaml,
        profiles_path=sample_profiles_yaml,
        classifier_path=sample_classifier_yaml,
        logs_path=tmp_path / "logs",
    )
    c = TestClient(app)
    junk = {"content-type": "application/json"}
    r = c.post("/submit", content=b"{not json", headers=junk)
    assert r.status_code == 401, r.text
    # Positive control: with the token the same body reaches the parser (422)
    # and a valid one is accepted.
    authed = {**junk, "authorization": "Bearer history-test-token"}
    assert c.post("/submit", content=b"{not json", headers=authed).status_code == 422
    ok = c.post("/submit", json=SUBMIT, headers={"authorization": "Bearer history-test-token"})
    assert ok.status_code == 200, ok.text


# --------------------------------------------------------------------------
# Broker read-side truth (71ef77f, 9e557bf)
# --------------------------------------------------------------------------


def test_get_projects_writes_escalate_to_arc_false():
    """71ef77f (LESSONS 2026-12-11): `escalate_to_arc` was tested for truth, so
    a project's explicit opt-out was dropped and read as inheriting the floor."""
    off = ProjectEntry(priority=50, defaults=ProjectDefaults(escalate_to_arc=False))
    assert _entry_to_yaml_dict(off) == {"priority": 50, "defaults": {"escalate_to_arc": False}}
    on = ProjectEntry(priority=50, defaults=ProjectDefaults(escalate_to_arc=True))
    assert _entry_to_yaml_dict(on) == {"priority": 50, "defaults": {"escalate_to_arc": True}}
    assert _entry_to_yaml_dict(ProjectEntry(priority=30)) == {"priority": 30}


def test_a_retry_hold_is_not_reported_once_the_job_is_cancelled(client):
    """9e557bf (LESSONS 2026-12-09): only a claim cleared a retry's not_before,
    so a job cancelled during its hold still reported "next attempt not
    before ...", and the time went out without its UTC offset."""
    jid = client.post("/submit", json={**SUBMIT, "max_retries": 1, "retry_delay_s": 3600}).json()[
        "id"
    ]
    client.post("/heartbeat", json={"host": "h1", **HEARTBEAT})
    claim = client.post("/next-job", json={"host": "h1", **ASK}).json()
    hdr = {"X-Jobd-Worker": "h1", "X-Jobd-Dispatch": str(claim["dispatch_seq"])}
    assert client.post(f"/jobs/{jid}/started", headers=hdr).status_code == 200
    r = client.post(f"/jobs/{jid}/complete", json={"exit_code": 1}, headers=hdr)
    assert r.status_code == 200, r.text
    held = client.get(f"/jobs/{jid}").json()
    # Positive control: while queued for its retry the hold is reported, in UTC.
    assert held["state"] == "queued"
    assert held["not_before"] is not None and held["not_before"].endswith("+00:00")
    assert client.post(f"/jobs/{jid}/cancel").status_code == 200
    gone = client.get(f"/jobs/{jid}").json()
    assert (gone["state"], gone["not_before"]) == ("cancelled", None)


# --------------------------------------------------------------------------
# Matcher (PR #205 review, LESSONS 2026-12-04)
# --------------------------------------------------------------------------


def test_vram_fit_warning_checks_an_explicit_small_request_with_no_gpu_flag():
    """LESSONS 2026-12-04: requests at or under the 2 GB floor were skipped to
    leave "the implicit floor" to gpu_contention_warning, which cannot tell it
    from an explicit `vram_gb=1`; with no gpu flag neither warning fired."""
    full = WorkerSnapshot(host="desk", host_aliases=[], free_vram_gb=1.5,
                          unregistered_vram_gb=0, free_ram_gb=64, idle_cpus=8, gpu=True)  # fmt: skip
    assert vram_fit_warning(None, "any", [full], vram_gb=1.0) == (
        "VRAM request 1 GB exceeds the usable free VRAM (free minus 1 GB margin) of every "
        "eligible worker: desk 0.5 GB; it will queue until one frees up"
    )
    # Positive control: a card with room gives no warning; a bare gpu=true
    # (the implicit floor) is still left to gpu_contention_warning.
    roomy = WorkerSnapshot(host="desk", host_aliases=[], free_vram_gb=12,
                           unregistered_vram_gb=0, free_ram_gb=64, idle_cpus=8, gpu=True)  # fmt: skip
    assert vram_fit_warning(None, "any", [roomy], vram_gb=1.0) is None
    assert vram_fit_warning(JobRequires(gpu=True), "any", [full], vram_gb=0) is None


# --------------------------------------------------------------------------
# GPU holder probe (cec2db6)
# --------------------------------------------------------------------------


def test_fuser_number_outside_the_pid_column_is_not_a_holder(monkeypatch):
    """cec2db6 (LESSONS 2026-12-10): every run of digits was read as a PID, so
    a holder named `python3.11` listed PID 11 (a kernel thread, which exists)."""
    live = os.getpid()  # a number /proc cannot filter out: this process exists
    stdout = f"  {live}"
    stderr = (
        "                     USER        PID ACCESS COMMAND\n"
        "/dev/nvidia0:\n"
        f"                     root      f.... node-{live}\n"
        f"                     {live}     f.... python3.{live}\n"
    )

    class Done:
        returncode = 0

    done = Done()
    done.stdout, done.stderr = stdout, stderr
    argv: list[list[str]] = []

    def fake_run(args, **kwargs):
        argv.append(list(args))
        return done

    monkeypatch.setattr(gpu_holder_probe, "_nvidia_dev_nodes", lambda: ["/dev/nvidia0"])
    monkeypatch.setattr(gpu_holder_probe.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(gpu_holder_probe.subprocess, "run", fake_run)
    assert gpu_holder_probe._fuser_nvidia_pids() == {live}
    assert argv == [["fuser", "-v", "/dev/nvidia0"]]
    # Control: with stdout empty there is no PID anywhere, only artifacts.
    done.stdout = ""
    assert gpu_holder_probe._fuser_nvidia_pids() == set()


# --------------------------------------------------------------------------
# Fail-loud start-up knobs (5ab48ff, 9d90791, ff221bf, 23902ac)
# --------------------------------------------------------------------------


def test_broker_sweep_knob_with_a_unit_refuses_start_up(monkeypatch):
    """5ab48ff (LESSONS 2026-12-14): `JOBD_JOB_RETENTION_DAYS=30d` read as the
    default, keeping history forever, without a word."""
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "30d")
    with pytest.raises(ValueError) as refused:
        sweeper.check_env()
    assert str(refused.value) == (
        "JOBD_JOB_RETENTION_DAYS='30d' is not a whole number: write the bare number (a unit, "
        "where there is one, is in the name), or unset it for the default, 0"
    )
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "30")
    sweeper.check_env()
    assert sweeper.job_retention_days() == 30


def test_worker_wall_knob_with_a_unit_refuses_start_up(monkeypatch, tmp_path):
    """9d90791 (LESSONS 2026-12-14): `JOBD_WORKER_MAX_WALL_S=4h` meant no wall
    cap at all."""
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(tmp_path / "worker.yaml"))
    (tmp_path / "worker.yaml").write_text("tags: [cpu]\n")
    monkeypatch.setenv("JOBD_WORKER_MAX_WALL_S", "4h")
    with pytest.raises(ValueError) as refused:
        job_worker._check_startup_config()
    assert str(refused.value).startswith("JOBD_WORKER_MAX_WALL_S='4h' is not a whole number")
    monkeypatch.setenv("JOBD_WORKER_MAX_WALL_S", "14400")
    job_worker._check_startup_config()
    assert job_worker._env_int("JOBD_WORKER_MAX_WALL_S") == 14400


def test_worker_yaml_quoted_false_gpu_is_refused_not_read_as_true(monkeypatch, tmp_path):
    """ff221bf (LESSONS 2026-12-14): an unusable worker.yaml read as "no
    overrides", so `gpu: false` vanished and the host took GPU jobs; and
    bool("false") is True."""
    cfg = tmp_path / "worker.yaml"
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(cfg))
    cfg.write_text('gpu: "false"\n')
    with pytest.raises(capabilities.WorkerConfigError) as refused:
        capabilities._load_config_overrides()
    assert (
        str(refused.value) == f"worker config {str(cfg)!r}: gpu must be true or false, got 'false'"
    )
    cfg.write_text("gpu: [unclosed\n")
    with pytest.raises(capabilities.WorkerConfigError) as unparsed:
        capabilities._load_config_overrides()
    assert str(unparsed.value).startswith(
        f"worker config {str(cfg)!r} (JOBD_WORKER_CONFIG) cannot be read: "
    )
    cfg.write_text("gpu: false\ntags: [cpu]\n")
    assert capabilities._load_config_overrides() == {"gpu": False, "tags": ["cpu"]}


def test_worker_start_up_check_does_not_probe_capabilities(monkeypatch, tmp_path):
    """23902ac (LESSONS 2026-12-14): the start-up config check called _caps(),
    which runs NVML's nvmlInit() (no timeout) before the subreaper and sweep."""
    cfg = tmp_path / "worker.yaml"
    cfg.write_text("gpu: false\n")
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(cfg))
    probes: list[str] = []

    def no_probe():
        probes.append("caps")
        raise AssertionError("start-up check probed capabilities (NVML)")

    monkeypatch.setattr(job_worker, "_caps", no_probe)
    monkeypatch.setattr(job_worker, "_detect_caps", no_probe)
    assert job_worker._check_startup_config() is None
    assert probes == []
    # Control: the check still reads worker.yaml and refuses a bad one.
    cfg.write_text("tags: cpu\n")
    with pytest.raises(capabilities.WorkerConfigError):
        job_worker._check_startup_config()
    assert probes == []


# ==========================================================================
# Bugs of the same classes found by this audit (strict xfail while open)
# ==========================================================================


@pytest.mark.xfail(
    strict=True,
    reason="load_project_overrides lets OverflowError from int(.inf) escape: broker boot crashes",
)
def test_priority_overlay_infinite_priority_is_skipped_not_a_boot_crash(tmp_path):
    """Class of #212/2af7616 (a config value a loader cannot convert): the
    overlay's contract is "malformed -> ignored, the broker always starts", and
    a non-int priority is skipped with a warning, but `except (TypeError,
    ValueError)` misses the OverflowError `int(float('inf'))` raises."""
    overlay = tmp_path / "project-priorities.yaml"
    # Positive control first: a NaN (ValueError) is skipped, a good entry kept.
    overlay.write_text("priorities:\n  a: .nan\n  b: 55\n")
    assert config.load_project_overrides(overlay) == {"b": 55}
    overlay.write_text("priorities:\n  a: .inf\n  b: 55\n")
    assert config.load_project_overrides(overlay) == {"b": 55}


@pytest.mark.xfail(
    strict=True,
    reason="profiles.yaml vram_gb .inf: /submit queues the job then answers 500",
)
def test_profile_with_infinite_vram_is_not_a_committed_job_behind_a_500(tmp_path):
    """Class of 428cd42 (a non-finite float reaching the job row): JobSubmit's
    vram_gb is Finite, but ProfileSpec's is a bare float and a profile's value
    is copied onto the job, so the row is committed and the response cannot be
    written. The client sees a 500 for a job that is queued (and retries)."""
    app = _app(
        tmp_path,
        projects="projects:\n  _default: {priority: 40}\n",
        profiles="profiles:\n  ok: {vram_gb: 4}\n  big: {vram_gb: .inf}\n",
    )
    c = TestClient(app, raise_server_exceptions=False)
    # Positive control: a finite profile is applied to the job.
    ok = c.post("/submit", json={**SUBMIT, "profile": "ok"})
    assert ok.status_code == 200 and ok.json()["vram_gb"] == 4.0, ok.text
    r = c.post("/submit", json={**SUBMIT, "profile": "big"})
    assert [j["profile"] for j in c.get("/jobs").json()] == ["ok"], "a job was committed"
    assert r.status_code in (400, 422), r.text


@pytest.mark.xfail(
    strict=True,
    reason="profiles.yaml entry with a `name:` key is a TypeError at boot (**cfg collides)",
)
def test_profile_entry_with_a_name_key_is_not_a_keyword_collision(tmp_path):
    """Class of cf1cf2a (user-controlled mapping forwarded as **kwargs into a
    call that names one of its keys itself): `ProfileSpec(name=name, **cfg)`
    raises "got multiple values for keyword argument 'name'" for a profile that
    repeats its own name, a field GET /resolve shows on every profile."""
    path = tmp_path / "profiles.yaml"
    path.write_text("profiles:\n  small: {cpus: 2}\n")
    assert config.load_profiles(path)["small"].cpus == 2  # positive control
    path.write_text("profiles:\n  small: {name: small, cpus: 2}\n")
    try:
        loaded = config.load_profiles(path)
    except ValueError as e:  # a refusal that names the file is an acceptable fix
        assert "profiles.yaml" in str(e)
    else:
        assert loaded["small"].name == "small" and loaded["small"].cpus == 2


@pytest.mark.parametrize("value", ["nan", "inf"])
def test_env_scrub_hours_that_no_timedelta_holds_is_refused_at_start_up(
    monkeypatch, tmp_path, value
):
    """Class of 5ab48ff/da9959f (a parse gate wider than its consumer): the
    sweep knobs are checked at start-up "so the broker refuses to start rather
    than fail every sweep", but float() read nan and inf, and
    `timedelta(hours=...)` raised on both, so the scrub that masks secrets at
    rest failed on every pass and never ran. Found by this audit as a strict
    xfail; fixed on main by 37bbaa1 (nan is refused at start-up, an infinite
    window is survived), so it is now a plain regression test."""
    engine = create_engine(f"sqlite:///{tmp_path}/scrub.db")
    init_db(engine)
    session_local = sessionmaker(engine)
    # Positive control: a finite setting passes the check and the scrub runs.
    monkeypatch.setenv("JOBD_ENV_SCRUB_HOURS", "24")
    sweeper.check_env()
    assert sweeper.scrub_terminal_env(session_local, tmp_path) == 0
    monkeypatch.setenv("JOBD_ENV_SCRUB_HOURS", value)
    try:
        sweeper.check_env()
    except ValueError as e:
        assert "JOBD_ENV_SCRUB_HOURS" in str(e)
        return
    # Not refused at start-up: then the pass it configures must still work.
    assert sweeper.scrub_terminal_env(session_local, tmp_path) == 0
