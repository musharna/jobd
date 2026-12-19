"""Contract audit: documented signature, schema and return shape vs behaviour.

Every test drives the real code path (the FastAPI broker in-process behind
TestClient, the MCP dispatcher bound to a JobdClient over that broker, the
public helpers directly) and pairs each refusal or bug assertion with a
positive control in the same test. No broker, worker, systemd scope or GPU
process is started outside the test harness.

Tests marked ``xfail(strict=True)`` reproduce a bug that is still in the
source; each fails today for the reason named, and turns into an XPASS (a
failure, under strict) the moment the bug is fixed, so the fix must drop the
marker.
"""

from __future__ import annotations

import re
import signal
import sys
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from job_cli.fleet import _bootstrap_script
from jobd import client as jobd_client
from jobd.arrays import render_cmd, render_template, sweep_member_subs
from jobd.broker.sweeper import prune_old_logs
from jobd.client import BrokerRefusal, JobdClient
from jobd.db import Job, Worker
from jobd.matcher import WorkerSnapshot, cwd_routability
from jobd.mcp.schemas import LIST_INPUT, LOGS_INPUT
from jobd.mcp.server import InvalidArguments, build_server
from jobd.mcp.tools import ArgumentError, parse_when
from tests.unit.cli_rig import TERMINAL, Broker, ok, pinned_terminal, use

REPO = Path(__file__).resolve().parent.parent


# --- rig --------------------------------------------------------------------


@pytest.fixture
def mcp_log_dir(tmp_path, monkeypatch):
    """Keep the MCP server's call log out of the developer's home."""
    d = tmp_path / "mcp-log"
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(d))
    return d


@pytest.fixture
def rig(app, mcp_log_dir):
    """(TestClient, JobdClient over it, MCP dispatch) on one real broker."""
    tc = TestClient(app)
    c = JobdClient(base_url="http://testserver")
    c._client = tc
    server = build_server(client=c)
    return tc, c, server._jobd_dispatch


def _hb(tc: TestClient, host: str, *, mount_roots: list[str] | None = None) -> int:
    body = {
        "host": host,
        "free_vram_gb": 0,
        "unregistered_vram_gb": 0,
        "free_ram_gb": 8,
        "idle_cpus": 4,
        "mount_roots": ["/tmp"] if mount_roots is None else mount_roots,
    }
    return tc.post("/heartbeat", json=body).status_code


def _submit(tc: TestClient, **over) -> dict:
    body = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a", **over}
    r = tc.post("/submit", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def _claim(tc: TestClient, host: str) -> dict:
    r = tc.post(
        "/next-job",
        json={
            "host": host,
            "free_vram_gb": 0,
            "unregistered_vram_gb": 0,
            "free_ram_gb": 8,
            "idle_cpus": 4,
            "mount_roots": ["/tmp"],
        },
    )
    assert r.status_code == 200, r.text
    assert r.json() is not None, "nothing to claim"
    return r.json()


def _snap(host: str, roots: list[str]) -> WorkerSnapshot:
    return WorkerSnapshot(
        host=host,
        host_aliases=[],
        free_vram_gb=0,
        unregistered_vram_gb=0,
        free_ram_gb=8,
        idle_cpus=4,
        mount_roots=roots,
    )


# --- contracts that hold (guards) -------------------------------------------


def test_cancel_reply_shape_for_queued_and_running_jobs(rig):
    """jobd_cancel documents {job_id, prior_state, new_state, signal_sent}:
    a queued job is cancelled outright (no signal), a running one gets a
    pending 'cancel' signal and stays running until the worker honours it."""
    tc, _, dispatch = rig
    assert _hb(tc, "box") == 200
    running = _submit(tc)["id"]
    _claim(tc, "box")
    queued = _submit(tc)["id"]

    assert dispatch("jobd_cancel", {"job_id": queued, "reason": "dup"}) == {
        "job_id": queued,
        "prior_state": "queued",
        "new_state": "cancelled",
        "signal_sent": None,
    }
    assert dispatch("jobd_cancel", {"job_id": running}) == {
        "job_id": running,
        "prior_state": "assigned",
        "new_state": "assigned",
        "signal_sent": "cancel",
    }
    assert tc.get(f"/jobs/{running}").json()["signal"] == "cancel"


def test_cancel_reason_over_500_chars_is_refused_and_500_is_accepted(client):
    """CancelRequest.reason has max_length=500 and extra='forbid'."""
    a = _submit(client)["id"]
    b = _submit(client)["id"]
    r = client.post(f"/jobs/{a}/cancel", json={"reason": "x" * 501})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "reason"]
    r = client.post(f"/jobs/{a}/cancel", json={"why": "typo'd key"})
    assert r.status_code == 422
    assert r.json()["detail"][0]["type"] == "extra_forbidden"
    assert client.get(f"/jobs/{a}").json()["state"] == "queued"  # refusals changed nothing

    r = client.post(f"/jobs/{b}/cancel", json={"reason": "x" * 500})
    assert r.status_code == 200
    assert r.json()["state"] == "cancelled"


def test_complete_with_non_terminal_or_unknown_final_state_is_400(client):
    """/complete names the allowed terminal set; a valid report lands."""
    assert _hb(client, "box") == 200
    _submit(client)
    job = _claim(client, "box")
    jid, seq = job["id"], job["dispatch_seq"]
    hdrs = {"X-Jobd-Worker": "box", "X-Jobd-Dispatch": str(seq)}

    r = client.post(f"/jobs/{jid}/complete", json={"final_state": "done"}, headers=hdrs)
    assert r.status_code == 400
    assert r.json()["detail"] == (
        "invalid final_state 'done'; must be one of ['cancelled', 'completed', "
        "'failed', 'orphaned', 'preempted', 'scheduling_timeout']"
    )
    r = client.post(f"/jobs/{jid}/complete", json={"final_state": "running"}, headers=hdrs)
    assert r.status_code == 400
    assert r.json()["detail"] == "final_state 'running' is not a terminal state"

    r = client.post(f"/jobs/{jid}/complete", json={"exit_code": 3}, headers=hdrs)
    assert r.status_code == 200
    assert (r.json()["state"], r.json()["exit_code"]) == ("failed", 3)


def test_jobinfo_and_workerinfo_timestamps_carry_a_utc_offset(client):
    """_as_utc_iso: every JobInfo/WorkerInfo datetime is ISO-8601 with +00:00."""
    assert _hb(client, "box") == 200
    jid = _submit(client)["id"]
    info = client.get(f"/jobs/{jid}").json()
    assert info["submitted_at"].endswith("+00:00"), info["submitted_at"]
    assert info["started_at"] is None and info["finished_at"] is None
    (w,) = client.get("/workers").json()
    assert w["last_heartbeat"].endswith("+00:00"), w["last_heartbeat"]
    assert datetime.fromisoformat(w["last_heartbeat"]).utcoffset().total_seconds() == 0


def test_get_events_limit_is_clamped_to_at_least_one_row(client_logs):
    """GET /events: 'limit defaults to 1000, clamped to [1, 10000]', newest-last."""
    client, _ = client_logs
    ids = [_submit(client)["id"] for _ in range(3)]
    full = client.get("/events", params={"event": "job_submitted"}).json()
    assert [e["job_id"] for e in full] == ids  # newest-last
    for limit in (0, -5):
        rows = client.get("/events", params={"event": "job_submitted", "limit": limit}).json()
        assert [e["job_id"] for e in rows] == [ids[-1]], limit
    rows = client.get("/events", params={"event": "job_submitted", "limit": 2}).json()
    assert [e["job_id"] for e in rows] == ids[1:]


def test_parse_when_reads_relative_and_iso_and_refuses_the_rest():
    now = datetime.fromisoformat("2026-10-14T06:00:00+00:00")
    assert parse_when("x", "2h", now).isoformat() == "2026-10-14T04:00:00+00:00"
    assert parse_when("x", " 1w ", now).isoformat() == "2026-10-07T06:00:00+00:00"
    assert parse_when("x", "2026-10-14T06:00:00Z").isoformat() == "2026-10-14T06:00:00+00:00"
    # No offset means UTC; an offset is converted to UTC.
    assert parse_when("x", "2026-10-14T06:00:00").isoformat() == "2026-10-14T06:00:00+00:00"
    assert parse_when("x", "2026-10-14T08:00:00+02:00").isoformat() == ("2026-10-14T06:00:00+00:00")
    for bad, msg in (("0h", "must be positive"), ("2y", "is not a timestamp"), ("", "timestamp")):
        with pytest.raises(ArgumentError, match=msg):
            parse_when("finished_after", bad, now)


def test_submit_extra_bounds_match_the_broker_model(rig):
    """schemas._extra_properties derives types/bounds from JobSubmit, so the
    MCP refuses what the broker would, before the round trip."""
    tc, _, dispatch = rig
    base = {"command": "echo hi", "project": "project-a", "cwd": "/tmp"}
    for bad in (
        {"max_retries": 21},
        {"checkpoint_grace_s": 301},
        {"count": 0},
        {"priority": 2**63},
    ):
        with pytest.raises(InvalidArguments):
            dispatch("jobd_submit", {**base, "extra": bad})
        # The broker agrees with the MCP on the same value.
        key = "priority_delta" if "priority" in bad else next(iter(bad))
        r = tc.post(
            "/submit",
            json={"cmd": ["true"], "cwd": "/tmp", "project": "p", key: next(iter(bad.values()))},
        )
        assert r.status_code == 422, (bad, r.text)
    assert tc.get("/jobs").json() == []  # nothing was queued by any refusal

    out = dispatch(
        "jobd_submit",
        {**base, "extra": {"max_retries": 20, "checkpoint_grace_s": 300, "priority": 5}},
    )
    info = tc.get(f"/jobs/{out['job_id']}").json()
    assert (info["max_retries"], info["checkpoint_grace_s"], info["priority"]) == (20, 300, 60)
    assert info["cmd"] == ["bash", "-c", "echo hi"]
    assert info["submitted_via"] == "mcp"


# --- bugs, reproduced -------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="matcher._covers / /next-job test mount_roots with str.startswith, so "
    "root /tmp 'covers' /tmpfoo/x and submit accepts an unroutable cwd",
)
def test_cwd_under_a_sibling_of_a_mount_root_is_not_covered(client):
    """cwd_routability's contract is 'under' a mount_root (its 400 says "is
    under no known worker's mount_roots"); config._path_is_within already
    compares component-wise for the same reason. /tmpfoo is not under /tmp."""
    worker = _snap("box", ["/tmp"])
    # Positive controls: under the root routes; an unrelated path hard-denies.
    assert cwd_routability("/tmp/proj", "any", [worker]) is None
    denied = cwd_routability("/srv/proj", "any", [worker])
    assert denied is not None and denied[0] is True
    assert _hb(client, "box") == 200
    assert (
        client.post("/submit", json={"cmd": ["true"], "cwd": "/tmp/x", "project": "p"}).status_code
        == 200
    )
    assert (
        client.post("/submit", json={"cmd": ["true"], "cwd": "/srv/x", "project": "p"}).status_code
        == 400
    )

    sibling = cwd_routability("/tmpfoo/proj", "any", [worker])
    assert sibling is not None and sibling[0] is True, sibling
    r = client.post("/submit", json={"cmd": ["true"], "cwd": "/tmpfoo/x", "project": "p"})
    assert r.status_code == 400, r.text

    # The claim path (/next-job) filters by mount_roots with the same test: a
    # queued row whose cwd is a sibling of the worker's root is not offered.
    with client.app.state.engine.begin() as conn:
        conn.execute(update(Job).values(state="cancelled"))
    ok = _submit(client, cwd="/tmp/z")["id"]  # older, so FIFO offers it first
    sib = _submit(client, cwd="/tmp/y")["id"]
    with client.app.state.engine.begin() as conn:
        conn.execute(update(Job).where(Job.id == sib).values(cwd="/tmpfoo/y"))
    assert _claim(client, "box")["id"] == ok  # positive control
    r = client.post(
        "/next-job",
        json={
            "host": "box",
            "free_vram_gb": 0,
            "unregistered_vram_gb": 0,
            "free_ram_gb": 8,
            "idle_cpus": 4,
            "mount_roots": ["/tmp"],
        },
    )
    assert r.json() is None, r.json()


@pytest.mark.xfail(
    strict=True,
    reason="POST /heartbeat accepts any host string, but DELETE /workers/{host} "
    "cannot address a host containing '/' or an empty host (404/405)",
)
def test_every_listed_worker_can_be_deleted_through_the_client(client):
    """jobd_worker_delete / `DELETE /workers/{host}`: 'Remove a worker from the
    broker registry'. Whatever GET /workers lists, once offline, must be
    removable through JobdClient.delete_worker (which encodes the host)."""
    c = JobdClient(base_url="http://testserver")
    c._client = client
    for host in ("plain", "a/b", ""):
        assert _hb(client, host) == 200
    listed = sorted(w["host"] for w in client.get("/workers").json())
    with client.app.state.engine.begin() as conn:  # the sweeper's offline mark
        conn.execute(update(Worker).values(state="offline"))

    # Positive control: an ordinary host deletes.
    assert c.delete_worker("plain") == {"ok": True, "deleted": "plain"}
    outcomes = {}
    for host in listed:
        if host == "plain":
            continue
        try:
            outcomes[host] = c.delete_worker(host)
        except BrokerRefusal as e:
            outcomes[host] = (e.status_code, e.detail)
    assert outcomes == {h: {"ok": True, "deleted": h} for h in listed if h != "plain"}
    assert client.get("/workers").json() == []


def test_jobd_list_repeated_state_does_not_duplicate_rows(rig):
    tc, _, dispatch = rig
    a = _submit(tc)["id"]
    b = _submit(tc)["id"]
    once = dispatch("jobd_list", {"state": ["queued"]})
    assert [j["job_id"] for j in once["jobs"]] == [b, a]
    assert once["counts"] == {"queued": 2}

    try:
        twice = dispatch("jobd_list", {"state": ["queued", "queued"]})
    except InvalidArguments:
        return  # refusing the repeat (uniqueItems) is an equally valid fix
    assert [j["job_id"] for j in twice["jobs"]] == [b, a]
    assert twice["counts"] == {"queued": 2}
    assert "truncated" not in twice


def test_jobd_logs_negative_tail_bytes_is_refused(rig, app):
    tc, _, dispatch = rig
    jid = _submit(tc)["id"]
    (app.state.shared["logs_dir"] / f"{jid}.log").write_text("hello world\n")
    # Positive control: a real tail.
    assert dispatch("jobd_logs", {"job_id": jid, "tail_bytes": 6}) == {
        "log_tail": "world\n",
        "size_bytes": 12,
        "returned_bytes": 6,
        "truncated": True,
        "pruned": False,
        "pruned_at": None,
    }
    assert LOGS_INPUT["properties"]["tail_bytes"]["maximum"] == 1048576
    with pytest.raises(InvalidArguments):
        dispatch("jobd_logs", {"job_id": jid, "tail_bytes": -1})


@pytest.mark.xfail(
    strict=True,
    reason="arrays.render_template substitutes keys in sequence, so a sweep "
    "value holding another key's placeholder ('{b}', '{i}') is rewritten again",
)
def test_sweep_value_is_substituted_literally_and_order_does_not_matter(client):
    """render_template: 'a literal {key} -> value replacement ... Order across
    keys is irrelevant because replacements are literal and non-overlapping'."""
    # Positive control: ordinary values.
    assert render_template("--lr {lr} --i {i}", {"lr": "0.1", "i": "0"}) == "--lr 0.1 --i 0"
    subs = sweep_member_subs([("a", ["{b}"]), ("b", ["x"])])
    assert subs == [{"a": "{b}", "b": "x", "i": "0"}]

    assert render_template("{a}", {"a": "{i}", "i": "0"}) == render_template(
        "{a}", {"i": "0", "a": "{i}"}
    )
    assert render_cmd(["echo", "{a}", "{b}"], subs[0]) == ["echo", "{b}", "x"]
    # End to end: the member's stored command.
    out = _submit(
        client,
        cmd=["echo", "{a}", "{b}"],
        sweep=[{"key": "a", "values": ["{b}"]}, {"key": "b", "values": ["x"]}],
    )
    (jid,) = out["job_ids"]
    assert client.get(f"/jobs/{jid}").json()["cmd"] == ["echo", "{b}", "x"]


@pytest.fixture
def sigterm_restored():
    before = signal.getsignal(signal.SIGTERM)
    saved = dict(jobd_client._preempt_state)
    yield
    signal.signal(signal.SIGTERM, before)
    jobd_client._preempt_state.update(saved)


def test_time_remaining_never_negative(monkeypatch, sigterm_restored):
    """time_remaining(): 'Floors at 0; never returns negative.'"""
    monkeypatch.setenv("JOBD_CHECKPOINT_GRACE_S", "30")
    jobd_client.install_preemption_handler(lambda remaining: None)
    assert jobd_client.time_remaining() == 30.0  # positive control
    monkeypatch.setenv("JOBD_CHECKPOINT_GRACE_S", "-5")
    jobd_client.install_preemption_handler(lambda remaining: None)
    assert jobd_client.time_remaining() == 0.0


@pytest.mark.xfail(
    strict=True,
    reason="GET /jobs/{id}/output writes pruned_at with a bare naive isoformat() "
    "(no offset) while every other broker timestamp carries +00:00",
)
def test_output_pruned_at_carries_a_utc_offset(client, app, monkeypatch):
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", "1")
    jid = _submit(client)["id"]
    keep = _submit(client)["id"]
    logs_dir = app.state.shared["logs_dir"]
    (logs_dir / f"{jid}.log").write_text("old\n")
    (logs_dir / f"{keep}.log").write_text("new\n")
    with app.state.engine.begin() as conn:
        conn.execute(
            update(Job)
            .where(Job.id == jid)
            .values(state="completed", finished_at=datetime(2026, 1, 1))
        )
    assert prune_old_logs(app.state.SessionLocal, logs_dir, now=datetime(2026, 6, 1, 12)) == 1

    # Positive control: an unpruned log reads normally.
    assert client.get(f"/jobs/{keep}/output").json()["tail"] == "new\n"
    body = client.get(f"/jobs/{jid}/output").json()
    assert (body["tail"], body["pruned"]) == ("", True)
    assert client.get(f"/jobs/{jid}").json()["finished_at"] == "2026-01-01T00:00:00+00:00"
    assert body["pruned_at"] == "2026-06-01T12:00:00+00:00"


@pytest.mark.xfail(
    strict=True,
    reason="docs/agent-cookbook.md says jobd_status 'includes state, worker'; the "
    "tool renames worker to host, so an agent reading `worker` gets nothing",
)
def test_cookbook_status_fields_exist_on_the_jobd_status_reply(rig):
    tc, _, dispatch = rig
    doc = (REPO / "docs" / "agent-cookbook.md").read_text()
    m = re.search(r"The status\s+includes ((?:`\w+`,?\s+)+)timing", doc)
    assert m is not None, "cookbook sentence moved; update this test"
    named = re.findall(r"`(\w+)`", m.group(1))
    assert named == ["state", "worker"]
    jid = _submit(tc)["id"]
    reply = dispatch("jobd_status", {"job_id": jid})
    assert reply["state"] == "queued"  # positive control: `state` is there
    assert "warning" in reply  # and so is the other field the sentence names
    assert [k for k in named if k not in reply] == []


def test_cookbook_array_filter_exists_on_jobd_list(rig):
    tc, _, dispatch = rig
    doc = (REPO / "docs" / "agent-cookbook.md").read_text()
    claims_filter = "`jobd_list` filtered to the array" in " ".join(doc.split())
    arr = dispatch(
        "jobd_submit",
        {"command": "echo {i}", "project": "project-a", "cwd": "/tmp", "extra": {"count": 2}},
    )
    other = _submit(tc)["id"]
    # Positive control: the filters jobd_list does have work.
    rows = dispatch("jobd_list", {"project": "project-a"})["jobs"]
    assert sorted(j["job_id"] for j in rows) == sorted([*arr["job_ids"], other])
    if claims_filter:
        assert any("array" in k for k in LIST_INPUT["properties"]), sorted(LIST_INPUT["properties"])


def test_jobd_list_array_id_lists_only_that_arrays_members(rig):
    tc, _, dispatch = rig
    sub = {"command": "echo {i}", "project": "project-a", "cwd": "/tmp"}
    arr = dispatch("jobd_submit", {**sub, "extra": {"count": 3}})
    sibling = dispatch("jobd_submit", {**sub, "extra": {"count": 2}})
    loose = _submit(tc)["id"]
    members = sorted(arr["job_ids"], reverse=True)
    # Positive control: unfiltered, every job is listed.
    every = dispatch("jobd_list", {})["jobs"]
    assert sorted(j["job_id"] for j in every) == sorted(
        [*arr["job_ids"], *sibling["job_ids"], loose]
    )

    out = dispatch("jobd_list", {"array_id": arr["array_id"]})
    assert [j["job_id"] for j in out["jobs"]] == members
    assert out["counts"] == {"queued": 3, "assigned": 0, "running": 0}
    assert "truncated" not in out
    # project still applies inside the array.
    assert dispatch("jobd_list", {"array_id": arr["array_id"], "project": "nope"})["jobs"] == []
    # limit cuts newest first and says how many it cut.
    out = dispatch("jobd_list", {"array_id": arr["array_id"], "limit": 2})
    assert [j["job_id"] for j in out["jobs"]] == members[:2]
    assert out["truncated"] == 1
    # state applies inside the array, and [] still means every state.
    dispatch("jobd_cancel", {"job_id": members[0]})
    out = dispatch("jobd_list", {"array_id": arr["array_id"], "state": ["cancelled"]})
    assert [j["job_id"] for j in out["jobs"]] == [members[0]]
    assert out["counts"] == {"cancelled": 1}
    out = dispatch("jobd_list", {"array_id": arr["array_id"], "state": []})
    assert [j["job_id"] for j in out["jobs"]] == members
    assert {s: n for s, n in out["counts"].items() if n} == {"queued": 2, "cancelled": 1}
    assert len(out["counts"]) == len(LIST_INPUT["properties"]["state"]["items"]["enum"])
    # A finished_at window applies too: only the cancelled member has finished.
    out = dispatch("jobd_list", {"array_id": arr["array_id"], "finished_after": "1h"})
    assert [j["job_id"] for j in out["jobs"]] == [members[0]]
    assert {s: n for s, n in out["counts"].items() if n} == {"cancelled": 1}
    assert out["window"]["finished_before"] is None
    out = dispatch("jobd_list", {"array_id": arr["array_id"], "finished_before": "1h"})
    assert out["jobs"] == []


def test_jobd_list_array_id_reads_past_one_broker_page(rig, monkeypatch):
    # An array fit one broker page only while JobSubmit's 1000-member cap and
    # the broker's page cap stayed equal; a page smaller than the array stands
    # in for either moving. The listing must page on, or refuse, never come
    # back short with counts that look whole (review of #390).
    from jobd.mcp import tools

    _, _, dispatch = rig
    sub = {"command": "echo {i}", "project": "project-a", "cwd": "/tmp"}
    arr = dispatch("jobd_submit", {**sub, "extra": {"count": 5}})
    members = sorted(arr["job_ids"], reverse=True)
    # Positive control: at the real page size the whole array is listed.
    whole = dispatch("jobd_list", {"array_id": arr["array_id"]})
    assert [j["job_id"] for j in whole["jobs"]] == members
    monkeypatch.setattr(tools, "_WINDOW_PAGE", 2)
    out = dispatch("jobd_list", {"array_id": arr["array_id"]})
    assert [j["job_id"] for j in out["jobs"]] == members
    assert out["counts"] == {"queued": 5, "assigned": 0, "running": 0}
    # Past the page bound it refuses rather than answering with part of it.
    monkeypatch.setattr(tools, "_WINDOW_MAX_PAGES", 2)
    with pytest.raises(ArgumentError, match="array scan passed 4 jobs"):
        dispatch("jobd_list", {"array_id": arr["array_id"]})


# --- the `job` CLI ----------------------------------------------------------


def _cli(args: list[str], *, input: str | None = None):
    """Invoke the Typer app with stdout/stderr apart and no colour."""
    with pinned_terminal():
        return CliRunner().invoke(cli_mod.app, args, input=input, env=TERMINAL)


@pytest.fixture
def cli_on_broker(client, monkeypatch):
    """The CLI's JobdClient pointed at the in-process broker."""

    class _Shared(JobdClient):
        def __exit__(self, *a) -> None:  # the TestClient outlives each command
            pass

    def _make() -> JobdClient:
        c = _Shared(base_url="http://testserver")
        c._client = client
        return c

    monkeypatch.setattr(cli_mod, "_client", _make)
    return client


def test_submit_stdin_refusal_mid_batch_reports_what_landed(cli_on_broker):
    """cli.py: 'A refusal mid-batch stops the batch and says so'."""
    client = cli_on_broker
    ok_run = _cli(
        ["submit", "-p", "project-a", "--cwd", "/tmp", "--stdin"], input="echo a\necho b\n"
    )
    assert ok_run.exit_code == 0, ok_run.output
    assert ok_run.stdout == "1\techo a\n2\techo b\n"
    assert "Submitted 2 jobs from stdin (ids 1..2)" in ok_run.stderr

    # The broker refuses a NUL byte in an argument with a 422.
    r = _cli(
        ["submit", "-p", "project-a", "--cwd", "/tmp", "--stdin"],
        input="echo c\necho \x00d\necho e\n",
    )
    assert [j["id"] for j in client.get("/jobs").json()] == [3, 2, 1]  # 'echo c' landed
    assert r.exit_code == 1
    assert r.stdout == "3\techo c\n"
    assert "Submitted 1 jobs from stdin (ids 3)" in r.stderr, (r.exception, r.stderr)
    assert "Stopped at a failing line; 1 later line(s) not submitted." in r.stderr


def test_submit_count_below_one_is_refused(cli_on_broker):
    """--count help: 'submit N array members from one template (1..1000)'."""
    client = cli_on_broker
    r = _cli(
        [
            "submit",
            "-p",
            "project-a",
            "--cwd",
            "/tmp",
            "--no-eta",
            "--count",
            "2",
            "--",
            "echo",
            "{i}",
        ]
    )
    assert r.exit_code == 0, r.output
    assert sorted(j["cmd"][1] for j in client.get("/jobs").json()) == ["0", "1"]
    # The broker refuses count=0 itself.
    body = {"cmd": ["true"], "cwd": "/tmp", "project": "p", "count": 0}
    assert client.post("/submit", json=body).status_code == 422

    for n in ("0", "-3"):
        r = _cli(
            [
                "submit",
                "-p",
                "project-a",
                "--cwd",
                "/tmp",
                "--no-eta",
                "--count",
                n,
                "--",
                "echo",
                "{i}",
            ]
        )
        assert r.exit_code in (1, 2), (n, r.exit_code, r.output)
    assert len(client.get("/jobs").json()) == 2  # nothing more was queued


class _Health(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - the stdlib's name
        body = b'{"status": "ok", "version": "9.9.9"}'
        self.send_response(200 if self.path == "/health" else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def healthy_broker_on_loopback(monkeypatch):
    """A real HTTP server answering /health as a healthy broker does."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Health)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    url = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(cli_mod, "BASE", url)
    yield url
    server.shutdown()
    server.server_close()
    t.join()


def test_ping_timeout_option_never_misreports_a_healthy_broker(healthy_broker_on_loopback):
    """ping: 'Exits 0 if /health returned status=ok, 2 otherwise'. A timeout
    httpx cannot use must be a usage error, not 'unreachable'."""
    r = _cli(["ping", "--timeout", "5"])
    assert r.exit_code == 0, r.output
    assert "health:  ok" in r.stdout
    for value in ("nan", "inf", "-1"):
        r = _cli(["ping", "--timeout", value])
        said_unreachable = "unreachable" in r.stdout + r.stderr
        assert not said_unreachable, (value, r.exit_code, r.stderr)
        assert r.exit_code == 2 and "--timeout" in r.stderr, (value, r.output)


@pytest.mark.xfail(
    strict=True,
    reason="JobdClient translates only 4xx/5xx; a 3xx (proxy redirect to https) "
    "reaches r.json() and main() lets JSONDecodeError out as a raw traceback",
)
def test_main_turns_a_redirecting_broker_into_a_diagnostic(monkeypatch):
    """main(): 'a down or erroring broker yields a one-line diagnostic + a
    clean exit code instead of a raw traceback'."""
    monkeypatch.setattr(sys, "argv", ["job", "list"])
    use(monkeypatch, Broker({("GET", "/jobs"): ok([]), ("GET", "/workers"): ok([])}))
    with pytest.raises(SystemExit) as ex:
        cli_mod.main()
    assert ex.value.code == 0  # positive control

    redirect = httpx.Response(
        301, headers={"location": "https://broker.test/jobs"}, text="<html>moved</html>"
    )
    use(monkeypatch, Broker({("GET", "/jobs"): redirect, ("GET", "/workers"): redirect}))
    with pytest.raises(SystemExit) as ex:
        cli_mod.main()
    assert ex.value.code in (1, 2)


@pytest.mark.xfail(
    strict=True,
    reason="fleet add --tags only reaches install-worker.sh, which just prints an "
    "export hint; worker.env never gets JOBD_WORKER_TAGS, so the tags are lost",
)
def test_fleet_add_tags_reach_the_worker_environment():
    """--tags help: 'Extra capability tags'; the worker reads extras only from
    JOBD_WORKER_TAGS, and the systemd unit loads worker.env."""
    script = _bootstrap_script(
        broker_url="http://b:8765",
        token="t",
        host_name="gpubox",
        version="0.5.70",
        tags="big-vram",
        systemd=True,
    )
    m = re.search(r"cat > ~/\.config/jobd/worker\.env <<'(\w+)'\n(.*?)\n\1\n", script, re.DOTALL)
    assert m is not None
    env_lines = m.group(2).splitlines()
    assert "JOBD_WORKER_HOST=gpubox" in env_lines  # positive control
    assert "EnvironmentFile=" in script
    assert "JOBD_WORKER_TAGS=big-vram" in env_lines


@pytest.mark.xfail(
    strict=True,
    reason="fleet status reuses _broker_version, whose error says 'pass --version "
    "X.Y.Z explicitly', but fleet status has no --version option",
)
def test_fleet_status_advice_names_an_option_it_has(monkeypatch):
    use(
        monkeypatch,
        Broker(
            {
                ("GET", "/health"): ok({"status": "ok", "version": "1.2.3"}),
                ("GET", "/workers"): ok([]),
            }
        ),
    )
    r = _cli(["fleet", "status"])
    assert (r.exit_code, r.stdout) == (0, "broker: 1.2.3\nno workers registered\n")

    use(
        monkeypatch, Broker({("GET", "/health"): ok({"status": "ok"}), ("GET", "/workers"): ok([])})
    )
    r = _cli(["fleet", "status"])
    assert r.exit_code == 2
    assert "pass --version X.Y.Z explicitly" in r.stderr
    follow = _cli(["fleet", "status", "--version", "1.2.3"])
    assert "No such option" not in follow.stderr, follow.stderr
