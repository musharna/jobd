"""End-to-end audit: the `job` CLI, the MCP server and the worker's HTTP calls,
all against ONE in-process broker.

Every other suite reaches one surface at a time: the CLI against a scripted
transport (tests/unit/cli_rig.py), the MCP tools against respx, the routes
through a bare TestClient. A disagreement between two of them -- a field one
side writes and the other misreads, a status the client raises before the
caller's own check runs -- passes all three. Here each test drives a public
entry point (`job_cli.cli.main`, `mcp.client.Client` over the real protocol,
the worker's own endpoints) into the same `build_app()` broker and asserts on
what the next surface reads back.

Nothing real is started: no uvicorn, no worker process, no systemd scope. The
worker's side is played over HTTP (heartbeat, /next-job, /started, /log,
/complete), which is exactly what the worker sends.

Tests marked xfail(strict=True) reproduce a bug found by this audit; each one
carries its positive control, so it fails for the stated reason and no other.
"""

from __future__ import annotations

import asyncio
import io
import itertools
import json
import sys
import types
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from mcp.client import Client
from sqlalchemy import update

import job_cli.cli as cli_mod
import jobd.broker.routes.jobs as jobs_routes
from jobd.app import build_app
from jobd.client import JobdClient
from jobd.db import Job
from jobd.mcp import tools as mcp_tools
from jobd.mcp.server import build_server

BROKER = "http://testserver"
WORKER = {
    "host": "w1",
    "free_vram_gb": 0,
    "unregistered_vram_gb": 0,
    "free_ram_gb": 8,
    "idle_cpus": 4,
    "arch": "x86_64",
    "os": "linux",
}


class Rig:
    """One broker; clients for every surface; the worker's side of the wire."""

    def __init__(self, app) -> None:
        self.app = app
        self.http = TestClient(app)

    # -- clients -------------------------------------------------------------

    def client(self, authorization: str | None = None) -> JobdClient:
        """A real JobdClient whose transport is this broker.

        The Authorization header is the one JobdClient built from
        JOBD_API_TOKEN, unless `authorization` overrides it.
        """
        c = JobdClient(base_url=BROKER)
        headers = {}
        if "authorization" in c._client.headers:
            headers["Authorization"] = c._client.headers["authorization"]
        if authorization is not None:
            headers["Authorization"] = authorization
        c._client.close()
        c._client = TestClient(self.app, headers=headers)
        return c

    # -- the worker's side ---------------------------------------------------

    def heartbeat(self, host: str = "w1", **extra) -> None:
        r = self.http.post("/heartbeat", json={**WORKER, "host": host, **extra})
        assert r.status_code == 200, r.text

    def claim(self, host: str = "w1", **extra) -> dict | None:
        r = self.http.post("/next-job", json={**WORKER, "host": host, **extra})
        assert r.status_code == 200, r.text
        return r.json()

    @staticmethod
    def fence(job: dict) -> dict[str, str]:
        return {"X-Jobd-Worker": job["worker"], "X-Jobd-Dispatch": str(job["dispatch_seq"])}

    def started(self, job: dict) -> dict:
        r = self.http.post(f"/jobs/{job['id']}/started", headers=self.fence(job))
        assert r.status_code == 200, r.text
        return r.json()

    def log(self, job: dict, data: bytes) -> None:
        r = self.http.post(f"/jobs/{job['id']}/log", headers=self.fence(job), content=data)
        assert r.status_code == 200, r.text
        assert r.json() == {"bytes": len(data)}

    def complete(self, job: dict, exit_code: int | None, **extra) -> dict:
        r = self.http.post(
            f"/jobs/{job['id']}/complete",
            headers=self.fence(job),
            json={"exit_code": exit_code, **extra},
        )
        assert r.status_code == 200, r.text
        return r.json()

    def run_next(self, exit_code: int | None, output: bytes = b"", **extra) -> dict:
        """Claim the next job as w1, launch it, stream `output`, report the exit."""
        job = self.claim()
        assert job is not None, "nothing was dispatchable"
        assert self.started(job)["state"] == "running"
        if output:
            self.log(job, output)
        return self.complete(job, exit_code, **extra)

    def submit(self, **body) -> dict:
        r = self.http.post("/submit", json={"cwd": "/tmp", "project": "project-a", **body})
        assert r.status_code == 200, r.text
        return r.json()

    def events(self, job_id: int) -> list[dict]:
        r = self.http.get("/events", params={"job_id": job_id})
        assert r.status_code == 200, r.text
        return r.json()

    def backdate(self, job_id: int, by: timedelta) -> None:
        past = datetime.now(UTC) - by
        with self.app.state.SessionLocal() as s:
            s.execute(
                update(Job).where(Job.id == job_id).values(submitted_at=past, last_enqueued_at=past)
            )
            s.commit()


@pytest.fixture
def rig(app) -> Rig:
    return Rig(app)


@pytest.fixture
def job(rig, monkeypatch, capsys):
    """Run the `job` console script (cli.main, with its error boundary) and
    return (exit status, stdout, stderr)."""
    monkeypatch.setattr(cli_mod, "_client", rig.client)

    def run(*argv: str, stdin: str | None = None) -> tuple[int, str, str]:
        monkeypatch.setattr(sys, "argv", ["job", *argv])
        if stdin is not None:
            monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
        with pytest.raises(SystemExit) as exited:
            cli_mod.main()
        out, err = capsys.readouterr()
        code = exited.value.code
        return (0 if code is None else code), out, err

    return run


@pytest.fixture
def mcp(rig, tmp_path, monkeypatch):
    """Call a jobd MCP tool over the real MCP protocol; return (is_error, payload)."""
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(tmp_path / "mcp-calls"))
    server = build_server(client=rig.client())

    def call(name: str, arguments: dict) -> tuple[bool, object]:
        async def go():
            async with Client(server) as c:
                return await c.call_tool(name, arguments)

        result = asyncio.run(go())
        text = result.content[0].text
        try:
            payload: object = json.loads(text)
        except ValueError:
            payload = text
        return result.is_error, payload

    return call


def list_line(job_id: int, state: str, cmd: str, project: str = "project-a") -> str:
    """One row of `job list`, in the CLI's own column layout."""
    return f"{job_id:>5}  {state:>10}  {project:>20}  {cmd}"


def sse_events(raw: str) -> list[dict]:
    """Parse an SSE body into [{id?, event, data}] (data lines joined by \\n)."""
    out = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        ev: dict = {"data": []}
        for line in block.split("\n"):
            field, _, value = line.partition(": ")
            if field == "data":
                ev["data"].append(value)
            elif field in ("id", "event"):
                ev[field] = value
        ev["data"] = "\n".join(ev["data"])
        out.append(ev)
    return out


# ---------------------------------------------------------------------------
# CLI <-> broker <-> worker
# ---------------------------------------------------------------------------


def test_cli_submit_runs_on_a_worker_and_reads_back_status_and_log(rig, job):
    rig.heartbeat()

    code, out, err = job(
        "submit", "-p", "project-a", "--cwd", "/tmp", "--no-eta", "--", "echo", "hi"
    )
    assert (code, err) == (0, "")
    submitted = json.loads(out)
    assert (submitted["id"], submitted["state"], submitted["cmd"]) == (1, "queued", ["echo", "hi"])
    assert (submitted["priority"], submitted["submitted_via"]) == (55, "cli")

    claimed = rig.claim()
    assert (claimed["id"], claimed["worker"], claimed["dispatch_seq"]) == (1, "w1", 1)
    # A second worker finds nothing: the claim is exclusive.
    rig.heartbeat("w2")
    assert rig.claim("w2") is None
    rig.started(claimed)
    rig.log(claimed, b"hi\nthere\n")
    assert rig.complete(claimed, 0)["state"] == "completed"

    code, out, err = job("status", "1")
    lines = out.splitlines()
    assert code == 0
    assert lines[0] == "job 1  state=completed  project=project-a  priority=55"
    assert lines[1] == "  host_pin=any  worker=w1  preemptible=False"
    assert lines[5:7] == ["  exit_code=0", "  cmd: echo hi"]

    assert job("logs", "1") == (0, "hi\nthere\n", "")
    assert job("logs", "1", "--tail", "6") == (
        0,
        "there\n",
        "[truncated: showing last 6 of 9 bytes]\n",
    )

    # Negative control: an unknown job is a refusal, not an empty record.
    assert job("status", "99") == (1, "", "broker refused (404): no such job: 99\n")
    assert job("logs", "99") == (1, "", "broker refused (404): no such job: 99\n")


def test_cli_exit_status_carries_the_jobs_outcome(rig, job):
    rig.heartbeat()
    for cmd in ("exit 3", "sleep 60", "true", "sleep 1"):
        rig.submit(cmd=["bash", "-c", cmd])
    assert rig.run_next(3, b"boom\n")["state"] == "failed"
    # SIGTERM death: Popen's -15, reported by a preempted run.
    assert rig.run_next(-15, final_state="preempted")["state"] == "preempted"
    assert rig.run_next(0)["state"] == "completed"

    # stdout (the log) is test_job_wait_prints_the_log_exactly_as_job_logs_does's.
    code, _, err = job("wait", "1")
    assert (code, err) == (3, "[terminal] {'state': 'failed', 'exit_code': 3}\n")
    assert job("status", "1")[0] == 3
    # 128+15, the shell's own spelling of a SIGTERM death -- not 241.
    assert job("wait", "2")[0] == 143
    assert job("status", "2")[0] == 143
    # Positive control: the completed job exits 0 from every reader.
    assert job("wait", "3")[0] == 0
    assert job("status", "3")[0] == 0

    code, out, err = job("cancel", "4", "--reason", "not needed")
    assert (code, err) == (0, "")
    assert json.loads(out)["state"] == "cancelled"
    assert job("wait", "4")[0] == 1
    cancelled = [e for e in rig.events(4) if e["event"] == "job_cancelled"]
    assert [e["payload"] for e in cancelled] == [
        {"prior_state": "queued", "by": "user", "reason": "not needed"}
    ]


def test_worker_reports_are_fenced_to_their_claim_through_a_retry(rig, job):
    rig.heartbeat()
    code, out, _ = job(
        "submit", "-p", "project-a", "--cwd", "/tmp", "--no-eta", "--retries", "1", "--", "false"
    )
    assert code == 0
    assert (json.loads(out)["max_retries"], json.loads(out)["attempt"]) == (1, 0)

    first = rig.claim()
    rig.started(first)
    requeued = rig.complete(first, 1)
    assert (requeued["state"], requeued["attempt"], requeued["worker"]) == ("queued", 1, None)
    retry = [e for e in rig.events(1) if e["event"] == "job_retry_scheduled"]
    assert [e["payload"] for e in retry] == [
        {"exit_code": 1, "attempt": 1, "max_retries": 1, "retry_delay_s": 0, "worker": "w1"}
    ]

    second = rig.claim()
    assert (second["id"], second["dispatch_seq"]) == (1, 2)
    # The first run's duplicate report is refused: it would end the retry.
    stale = rig.http.post("/jobs/1/complete", headers=rig.fence(first), json={"exit_code": 1})
    assert stale.status_code == 409
    assert stale.json()["detail"] == (
        "job 1 is on dispatch 2, not 1; refusing stale completion from an earlier claim"
    )
    # A report from a worker that does not own the claim is refused too.
    foreign = rig.http.post(
        "/jobs/1/log",
        headers={"X-Jobd-Worker": "w2", "X-Jobd-Dispatch": "2"},
        content=b"not mine\n",
    )
    assert foreign.status_code == 409
    assert foreign.json()["detail"] == (
        "job 1 is owned by worker 'w1', not 'w2'; refusing stale log append"
    )
    assert rig.http.get("/jobs/1").json()["state"] == "assigned"

    # Positive control: the owning claim's report lands, and is final.
    rig.started(second)
    assert rig.complete(second, 1)["state"] == "failed"
    code, out, _ = job("status", "1")
    assert code == 1
    assert "  retries  =1/1 used" in out.splitlines()
    # The refused foreign chunk never reached the job's log.
    assert job("logs", "1") == (0, "[no log captured for job 1]\n", "")


def test_a_failed_parent_cascades_through_submit_list_and_events(rig, job):
    rig.heartbeat()
    assert job("submit", "-p", "project-a", "--cwd", "/tmp", "--no-eta", "--", "make")[0] == 0
    code, out, _ = job(
        "submit",
        "-p",
        "project-a",
        "--cwd",
        "/tmp",
        "--no-eta",
        "--depends-on",
        "1",
        "--",
        "echo",
        "child",
    )
    assert (code, json.loads(out)["depends_on"]) == (0, [1])
    # The child is not dispatchable while its parent runs.
    parent = rig.claim()
    assert parent["id"] == 1
    assert rig.claim() is None
    rig.started(parent)
    assert rig.complete(parent, 2)["state"] == "failed"

    child = rig.http.get("/jobs/2").json()
    assert (child["state"], child["warning"]) == ("cancelled", "parent_failed: 1 → failed")
    cascade = [e for e in rig.events(2) if e["event"] == "job_cancelled"]
    assert [e["payload"] for e in cascade] == [
        {"prior_state": "queued", "by": "cascade", "parent_job": 1, "parent_state": "failed"}
    ]

    code, out, _ = job("list", "--all")
    lines = out.splitlines()
    assert code == 0
    assert lines[:3] == [
        list_line(2, "cancelled", "echo child"),
        "  deps: 1✗",
        "  ⚠ parent_failed: 1 → failed",
    ]
    assert lines[3] == list_line(1, "failed", "make")

    # A new default-policy child of the failed parent would never run: refused.
    code, out, err = job(
        "submit",
        "-p",
        "project-a",
        "--cwd",
        "/tmp",
        "--no-eta",
        "--depends-on",
        "1",
        "--",
        "echo",
        "late",
    )
    assert (code, out) == (1, "")
    assert err == (
        "broker refused (400): depends_on parent 1 is already failed (a failed-side "
        "terminal); a default-policy dependent would never dispatch. Resubmit the "
        "parent, or pass depends_on_any_exit to proceed on any terminal state.\n"
    )
    # Positive control: an any-exit child is accepted and runs.
    code, out, _ = job(
        "submit", "-p", "project-a", "--cwd", "/tmp", "--no-eta",
        "--depends-on", "1", "--depends-on-any-exit", "--", "echo", "cleanup",
    )  # fmt: skip
    assert (code, json.loads(out)["id"], json.loads(out)["state"]) == (0, 3, "queued")
    assert rig.claim()["id"] == 3


def test_an_array_fans_out_and_reports_its_members(rig, job):
    rig.heartbeat()
    code, out, err = job(
        "submit", "-p", "project-a", "--cwd", "/tmp", "--no-eta", "-n", "3", "--", "echo", "{i}"
    )
    assert code == 0
    assert json.loads(out) == {
        "array_id": 1,
        "count": 3,
        "job_ids": [1, 2, 3],
        "warnings": [],
        "vram_history": None,
    }
    assert err == "Submitted array A1: 3 jobs (ids 1..3)\n"
    commands = [rig.run_next(rc)["cmd"] for rc in (0, 0, 4)]
    assert commands == [["echo", "0"], ["echo", "1"], ["echo", "2"]]

    code, out, _ = job("status", "A1")
    assert code == 1  # a member failed
    assert out.splitlines() == [
        "array A1  3 members  3/3 terminal",
        "  completed=2  failed=1",
        "  #  0       1   completed  exit=0",
        "  #  1       2   completed  exit=0",
        "  #  2       3      failed  exit=4",
    ]
    code, out, _ = job("list", "--array", "A1")
    assert out.splitlines() == [
        list_line(1, "completed", "echo 0"),
        "  array: A1 #0/3",
        list_line(2, "completed", "echo 1"),
        "  array: A1 #1/3",
        list_line(3, "failed", "echo 2"),
        "  array: A1 #2/3",
    ]
    # Negative control: a plain job id is not an array.
    assert job("status", "A2") == (1, "", "no such array: A2\n")


def test_wait_stream_resumes_from_an_event_id(rig, monkeypatch):
    monkeypatch.setattr(jobs_routes, "WAIT_STREAM_CHUNK_BYTES", 4)
    rig.heartbeat()
    rig.submit(cmd=["x"])
    rig.run_next(0, b"abcdefgh\nij\n")

    with rig.http.stream("GET", "/wait/1") as s:
        whole = sse_events(s.read().decode())
    assert whole == [
        {"id": "4", "event": "log", "data": "abcd"},
        {"id": "8", "event": "log", "data": "efgh"},
        {"id": "12", "event": "log", "data": "\nij\n"},
        {"event": "terminal", "data": '{"state": "completed", "exit_code": 0}'},
    ]
    with rig.http.stream("GET", "/wait/1?offset=8") as s:
        resumed = sse_events(s.read().decode())
    assert resumed == whole[2:]
    # Negative control: an offset that is not a byte position is refused.
    assert rig.http.get("/wait/1?offset=-1").status_code == 422


def test_cli_error_boundary_and_bearer_token(rig, job, monkeypatch):
    monkeypatch.delenv("JOBD_ALLOW_NO_AUTH")
    monkeypatch.setenv("JOBD_API_TOKEN", "s3cret")
    code, out, err = job("submit", "-p", "project-a", "--cwd", "/tmp", "--no-eta", "--", "true")
    assert (code, json.loads(out)["id"], err) == (0, 1, "")
    assert job("status", "1")[0] == 0

    monkeypatch.setattr(cli_mod, "_client", lambda: rig.client(authorization="Bearer wrong"))
    assert job("status", "1") == (1, "", "broker refused (401): bad token\n")
    r = rig.http.get("/jobs/1")  # no Authorization header at all
    assert (r.status_code, r.json()) == (
        401,
        {"detail": "missing Authorization: Bearer <token> header"},
    )
    # A 5xx is exit 2, not 1: scripts tell "broker broken" from "refused".
    monkeypatch.setattr(cli_mod, "_client", rig.client)
    monkeypatch.delenv("JOBD_API_TOKEN")
    code, out, err = job("status", "1")
    assert (code, out) == (2, "")
    assert err.startswith("broker error (500) at ")
    assert err.endswith('JOBD_API_TOKEN unset on broker; refusing all requests"}\n')


def test_project_priority_writes_fold_persist_and_price_the_next_submit(rig, job, app, tmp_path):
    rig.heartbeat()  # an empty fleet prints a banner ahead of `job list`
    assert job("projects", "set", "PROJECT_A", "70") == (
        0,
        "PROJECT_A -> project-a -> 70  (folded onto registered spelling)\n",
        "",
    )
    assert job("projects", "nudge", "project-a", "-5") == (0, "project-a -> 65\n", "")
    code, out, _ = job("projects", "list")
    assert out.splitlines() == [
        f"{'project-b':>30}  {80:>3}",
        f"{'project-a':>30}  {65:>3}",
        f"{'_default':>30}  {40:>3}",
    ]

    code, out, err = job("submit", "-p", "Project_A", "--cwd", "/tmp", "--no-eta", "--", "true")
    body = json.loads(out)
    assert (code, body["project"], body["project_label"], body["priority"]) == (
        0,
        "project-a",
        "Project_A",
        65,
    )
    assert err == "project: Project_A -> project-a  (same name once case and -/_ are folded)\n"
    # The typed spelling still finds the job.
    code, out, _ = job("list", "--project", "Project_A")
    assert out.splitlines()[0] == list_line(1, "queued", "true")

    # The override is on disk, not only in this process: a restarted broker
    # over the same state directory prices project-a at 65 too.
    again = build_app(
        db_url=f"sqlite:///{tmp_path}/jobd.db",
        projects_path=app.state.shared["paths"]["projects"],
        profiles_path=app.state.shared["paths"]["profiles"],
        classifier_path=app.state.shared["paths"]["classifier"],
        logs_path=tmp_path / "logs",
    )
    projects = TestClient(again).get("/projects").json()
    assert projects["project-a"]["priority"] == 65
    # Negative control: the git-owned baseline file was not rewritten.
    assert "project-a: { priority: 55 }" in (tmp_path / "projects.yaml").read_text()


def test_stdin_batch_submits_each_line(rig, job):
    code, out, err = job(
        "submit", "-p", "project-a", "--cwd", "/tmp", "--stdin",
        stdin="echo a\n# a comment\n\necho b\n",
    )  # fmt: skip
    assert (code, out, err) == (
        0,
        "1\techo a\n2\techo b\n",
        "Submitted 2 jobs from stdin (ids 1..2)\n",
    )
    assert [rig.http.get(f"/jobs/{i}").json()["cmd"] for i in (1, 2)] == [
        ["bash", "-c", "echo a"],
        ["bash", "-c", "echo b"],
    ]
    # Negative control: a refusal of the first line submits nothing.
    code, out, err = job(
        "submit", "-p", "project-a", "--cwd", "/tmp", "--profile", "nope", "--stdin",
        stdin="echo c\necho d\n",
    )  # fmt: skip
    assert (code, out) == (1, "")
    assert "unknown profile: nope" in err
    assert rig.http.get("/jobs").headers["X-Total-Count"] == "2"


# ---------------------------------------------------------------------------
# MCP (real protocol) <-> broker <-> worker
# ---------------------------------------------------------------------------


def test_mcp_submit_cancel_and_events_round_trip(rig, mcp):
    rig.heartbeat()
    is_error, queued = mcp(
        "jobd_submit", {"command": "sleep 60", "project": "project-a", "cwd": "/tmp"}
    )
    assert not is_error
    assert {k: queued[k] for k in ("job_id", "state", "project", "project_label", "host_pin")} == {
        "job_id": 1,
        "state": "queued",
        "project": "project-a",
        "project_label": None,
        "host_pin": "any",
    }
    stored = rig.http.get("/jobs/1").json()
    assert (stored["cmd"], stored["submitted_via"]) == (["bash", "-c", "sleep 60"], "mcp")

    # Running: the cancel is a pending signal the worker reads and honours.
    job = rig.claim()
    rig.started(job)
    assert mcp("jobd_cancel", {"job_id": 1, "reason": "user asked"}) == (
        False,
        {"job_id": 1, "prior_state": "running", "new_state": "running", "signal_sent": "cancel"},
    )
    assert rig.http.get("/jobs/1/signal").json() == {"signal": "cancel"}
    rig.complete(job, -15, final_state="cancelled")
    is_error, status = mcp("jobd_status", {"job_id": 1})
    assert (status["state"], status["exit_code"], status["host"], status["signal"]) == (
        "cancelled",
        -15,
        "w1",
        None,
    )
    is_error, events = mcp("jobd_events", {"job_id": 1})
    assert [e["event"] for e in events["events"]] == [
        "job_submitted",
        "job_dispatched",
        "job_started",
        "job_cancelled",
        "job_completed",
    ]
    assert events["events"][3]["payload"] == {
        "prior_state": "running",
        "by": "user_signal_pending",
        "reason": "user asked",
    }

    # Positive control: a queued job is cancelled outright, no signal.
    mcp("jobd_submit", {"command": "true", "project": "project-a", "cwd": "/tmp"})
    assert mcp("jobd_cancel", {"job_id": 2}) == (
        False,
        {"job_id": 2, "prior_state": "queued", "new_state": "cancelled", "signal_sent": None},
    )
    # Negative control: an unknown job is an is_error not_found, not a crash.
    is_error, refused = mcp("jobd_cancel", {"job_id": 99})
    assert is_error
    assert refused["error"]["kind"] == "not_found"
    assert refused["error"]["message"] == "no such job: 99"


def test_mcp_submit_wait_returns_the_finished_run(rig, mcp, monkeypatch):
    """wait=true polls the broker while a worker runs the job between polls."""
    rig.heartbeat()
    polls: list[float] = []

    def worker_runs_between_polls(seconds: float) -> None:
        polls.append(seconds)
        if len(polls) == 1:
            rig.run_next(0, b"line 1\nline 2\n")

    # A clock that moves one second per reading: a regression that never sees
    # the outcome reaches the 60 s deadline in 60 polls, not 60 real seconds.
    ticks = itertools.count()
    monkeypatch.setattr(
        mcp_tools,
        "time",
        types.SimpleNamespace(
            monotonic=lambda: float(next(ticks)), sleep=worker_runs_between_polls
        ),
    )
    is_error, out = mcp(
        "jobd_submit",
        {
            "command": "echo hi",
            "project": "project-a",
            "cwd": "/tmp",
            "wait": True,
            "wait_timeout_s": 60,
        },
    )
    assert not is_error
    assert polls == [mcp_tools.POLL_INTERVAL_S]
    assert (out["job_id"], out["state"], out["exit_code"]) == (1, "completed", 0)
    assert (out["log_tail"], out["log_size_bytes"], out["log_truncated"]) == (
        "line 1\nline 2\n",
        14,
        False,
    )
    assert isinstance(out["duration_s"], float) and out["duration_s"] >= 0
    assert "timed_out" not in out

    # Negative control: a job nobody runs times out at the deadline with its
    # last state, rather than reporting an outcome.
    clock = iter(range(0, 10_000, 30))
    monkeypatch.setattr(
        mcp_tools,
        "time",
        types.SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda s: None),
    )
    is_error, out = mcp(
        "jobd_submit",
        {
            "command": "true",
            "project": "project-a",
            "cwd": "/tmp",
            "wait": True,
            "wait_timeout_s": 60,
        },
    )
    assert not is_error
    assert (out["job_id"], out["state"], out["timed_out"]) == (2, "queued", True)


def test_mcp_preempt_and_worker_delete_refusals_map_to_conflict(rig, mcp):
    rig.heartbeat()
    rig.submit(cmd=["a"], preemptible=False)
    rig.submit(cmd=["b"], preemptible=True)
    first = rig.claim()
    rig.started(first)
    second = rig.claim()
    rig.started(second)

    is_error, out = mcp("jobd_preempt", {"job_id": 1})
    assert is_error
    assert out["error"] == {
        "kind": "conflict",
        "message": "job 1 is not preemptible (submit with --preemptible or set project default)",
        # The specific hint (mcp/errors.py): the job is running, not terminal, and
        # no retry of the preempt can succeed.
        "hint": "The job was submitted without preemptible=true, so it cannot be preempted; "
        "retrying will not fix it. Stop it with jobd_cancel instead, and pass "
        "preemptible=true on future submits that should yield.",
    }
    assert rig.http.get("/jobs/1/signal").json() == {"signal": None}
    # Positive control: the preemptible one is signalled.
    assert mcp("jobd_preempt", {"job_id": 2}) == (
        False,
        {"job_id": 2, "prior_state": "running", "new_state": "running", "signal_sent": "preempt"},
    )
    assert rig.http.get("/jobs/2/signal").json() == {"signal": "preempt"}

    is_error, out = mcp("jobd_worker_delete", {"host": "w1"})
    assert is_error
    assert out["error"]["kind"] == "conflict"
    assert out["error"]["message"] == (
        "worker 'w1' is online — stop the worker process first, or wait for the "
        "sweeper to mark it offline"
    )


def test_mcp_list_counts_cover_the_whole_filtered_set(rig, mcp):
    rig.heartbeat()
    for i in range(4):
        rig.submit(cmd=[f"c{i}"])
    rig.run_next(0)  # job 1 completed; 2..4 queued

    is_error, out = mcp("jobd_list", {"limit": 2})
    assert not is_error
    assert [j["job_id"] for j in out["jobs"]] == [4, 3]
    assert out["counts"] == {"queued": 3, "assigned": 0, "running": 0}
    assert out["truncated"] == 1

    is_error, out = mcp("jobd_list", {"state": ["completed"]})
    assert [(j["job_id"], j["state"], j["host"], j["exit_code"]) for j in out["jobs"]] == [
        (1, "completed", "w1", 0)
    ]
    assert out["counts"] == {"completed": 1}
    assert "truncated" not in out

    # Negative control: an unknown state is refused before any broker call.
    is_error, out = mcp("jobd_list", {"state": ["done"]})
    assert is_error
    assert out["error"]["kind"] == "invalid_arguments"


# ---------------------------------------------------------------------------
# Bugs found by this audit (strict xfail: each fails today for its stated reason)
# ---------------------------------------------------------------------------

_NO_ROOT = (
    "cwd {!r} is under no known worker's mount_roots; no host can run it. "
    "Pass --host <the-host-that-has-it>, or stage under a shared path (e.g. /tmp)."
)


@pytest.mark.xfail(
    strict=True,
    reason="submit treats a mount_root as a text prefix: root /data 'covers' cwd /data2/run "
    "(matcher._covers), so an unrunnable cwd is queued instead of refused",
)
def test_submit_refuses_a_cwd_that_only_shares_a_text_prefix_with_a_mount_root(rig):
    rig.heartbeat(mount_roots=["/data"])
    # Positive control: a cwd under the root is accepted.
    assert (
        rig.http.post(
            "/submit", json={"cmd": ["true"], "cwd": "/data/run", "project": "project-a"}
        ).status_code
        == 200
    )
    # Control for the refusal itself: a cwd under no root is a 400.
    outside = rig.http.post(
        "/submit", json={"cmd": ["true"], "cwd": "/elsewhere/run", "project": "project-a"}
    )
    assert (outside.status_code, outside.json()["detail"]) == (
        400,
        _NO_ROOT.format("/elsewhere/run"),
    )

    sibling = rig.http.post(
        "/submit", json={"cmd": ["true"], "cwd": "/data2/run", "project": "project-a"}
    )
    assert (sibling.status_code, sibling.json().get("detail")) == (
        400,
        _NO_ROOT.format("/data2/run"),
    )


@pytest.mark.xfail(
    strict=True,
    reason="/next-job filters by mount_roots with str.startswith: a worker advertising /data "
    "is handed a job whose cwd is /data2/run",
)
def test_next_job_does_not_offer_a_cwd_outside_the_workers_mount_roots(rig):
    # Queued before any worker advertised roots, so submit had nothing to check.
    rig.submit(cmd=["inside"], cwd="/data/run")
    rig.submit(cmd=["sibling"], cwd="/data2/run")
    rig.submit(cmd=["outside"], cwd="/elsewhere/run")
    rig.heartbeat(mount_roots=["/data"])
    # Positive control: the job under the root is offered...
    first = rig.claim(mount_roots=["/data"])
    assert (first["id"], first["cwd"]) == (1, "/data/run")
    # ...and nothing else is: /data2 is not under /data, any more than /elsewhere.
    second = rig.claim(mount_roots=["/data"])
    assert second is None, (second["id"], second["cwd"])


@pytest.mark.xfail(
    strict=True,
    reason="jobd_list repeats each row once per duplicate in `state` (no uniqueItems, no "
    "dedup): state=[queued, queued] lists the one queued job twice",
)
def test_mcp_list_with_a_repeated_state_lists_each_job_once(rig, mcp):
    rig.submit(cmd=["true"])
    # Positive control: the single state lists the job once.
    is_error, once = mcp("jobd_list", {"state": ["queued"]})
    assert (is_error, [j["job_id"] for j in once["jobs"]], once["counts"]) == (
        False,
        [1],
        {"queued": 1},
    )
    is_error, twice = mcp("jobd_list", {"state": ["queued", "queued"]})
    assert is_error or [j["job_id"] for j in twice["jobs"]] == [1]


@pytest.mark.xfail(
    strict=True,
    reason="job list marks a dependency ⧖ (pending) whenever the parent is not on the "
    "printed page, so --state queued shows a completed parent as still pending",
)
def test_job_list_does_not_mark_an_off_page_completed_parent_pending(rig, job):
    rig.heartbeat()
    rig.submit(cmd=["parent"])
    assert rig.run_next(0)["state"] == "completed"
    rig.submit(cmd=["child"], depends_on=[1])

    # Positive control: with the parent on the page, the mark is right.
    _, out, _ = job("list")
    assert "  deps: 1✓" in out.splitlines()
    code, out, _ = job("list", "--state", "queued")
    lines = out.splitlines()
    assert (code, lines[0]) == (0, list_line(2, "queued", "child"))
    assert lines[1] == "  deps: 1✓"


@pytest.mark.xfail(
    strict=True,
    reason="job graph has no glyph or colour for scheduling_timeout: the ascii view draws "
    "'?' and the dot view a white node for a failed-side terminal job",
)
def test_job_graph_renders_a_scheduling_timeout_like_the_failure_it_is(rig, job):
    rig.heartbeat()
    rig.submit(cmd=["never"], scheduling_timeout_s=1, requires={"needs": ["no-such-tag"]})
    rig.submit(cmd=["false"])
    assert rig.run_next(1)["state"] == "failed"
    rig.backdate(1, timedelta(hours=1))
    rig.app.state.sweep_once()
    assert rig.http.get("/jobs/1").json()["state"] == "scheduling_timeout"

    _, ascii_out, _ = job("graph", "--since", "2h")
    _, dot_out, _ = job("graph", "--since", "2h", "--format", "dot")
    # Positive control: an ordinary failure has its glyph and colour.
    assert "[2 ✗ failed project-a] false" in ascii_out.splitlines()
    assert '  2 [label="2\\nproject-a\\nfailed\\nfalse", color=red];' in dot_out.splitlines()
    assert "[1 ? scheduling_timeout project-a] never" not in ascii_out.splitlines()
    assert "color=white" not in dot_out


@pytest.mark.xfail(
    strict=True,
    reason="job status A<id> --watch on an array with no members redraws '0 members' "
    "forever (`if jobs and all(...)`), where the non-watch form exits 1",
)
def test_status_watch_on_a_missing_array_exits_instead_of_polling_forever(rig, job, monkeypatch):
    rig.heartbeat()
    rig.submit(cmd=["echo", "{i}"], count=2)
    rig.run_next(0)
    rig.run_next(0)
    sleeps: list[float] = []

    def interrupt(seconds: float) -> None:
        sleeps.append(seconds)
        raise KeyboardInterrupt  # stands in for the user giving up on the redraw

    monkeypatch.setattr(cli_mod.time, "sleep", interrupt)
    # Positive controls: --watch on a finished array returns at once, and the
    # one-shot form says the missing array is missing.
    assert job("status", "A1", "--watch")[0] == 0
    assert job("status", "A99") == (1, "", "no such array: A99\n")
    assert sleeps == []

    code, _, err = job("status", "A99", "--watch")
    assert (code, err, sleeps) == (1, "no such array: A99\n", [])


@pytest.mark.xfail(
    strict=True,
    reason="job wait / logs -f print each SSE data line with its own newline, so every "
    "event boundary adds a newline: the log 'abcdefgh\\nij\\n' prints with a trailing "
    "blank line, and split across reads as 'abcd\\nefgh\\n\\nij\\n\\n'",
)
def test_job_wait_prints_the_log_exactly_as_job_logs_does(rig, job, monkeypatch):
    rig.heartbeat()
    rig.submit(cmd=["x"])
    rig.run_next(0, b"abcdefgh\nij\n")
    # Positive control: `job logs` reproduces the captured bytes.
    assert job("logs", "1") == (0, "abcdefgh\nij\n", "")

    code, out, _ = job("wait", "1")
    assert (code, out) == (0, "abcdefgh\nij\n")
    # A live job's log reaches /wait in several reads; the output must not change.
    monkeypatch.setattr(jobs_routes, "WAIT_STREAM_CHUNK_BYTES", 4)
    code, out, _ = job("wait", "1")
    assert (code, out) == (0, "abcdefgh\nij\n")


@pytest.mark.xfail(
    strict=True,
    reason="job submit --stdin: JobdClient.post raises BrokerRefusal on a 4xx before the "
    "batch's own status check runs, so a mid-batch refusal never reports what landed "
    "or how many lines were skipped",
)
def test_stdin_batch_accounts_for_a_mid_batch_refusal(rig, job):
    code, out, err = job(
        "submit", "-p", "project-a", "--cwd", "/tmp", "--stdin",
        stdin="echo a\necho \x00b\necho c\n",
    )  # fmt: skip
    # Positive control: the first line landed and the third was never sent.
    assert (code, out) == (1, "1\techo a\n")
    assert rig.http.get("/jobs").headers["X-Total-Count"] == "1"
    assert "Submitted 1 jobs from stdin (ids 1)" in err
    assert "Stopped at a failing line; 1 later line(s) not submitted." in err


@pytest.mark.xfail(
    strict=True,
    reason="jobd_logs accepts a negative tail_bytes (no schema minimum; the broker clamps it "
    "to 0) and answers with an empty log_tail marked truncated instead of refusing",
)
def test_mcp_logs_refuses_a_negative_tail_instead_of_returning_nothing(rig, mcp):
    rig.heartbeat()
    rig.submit(cmd=["x"])
    rig.run_next(0, b"abcdefgh\nij\n")
    # Positive control: a real tail.
    assert mcp("jobd_logs", {"job_id": 1, "tail_bytes": 4})[1]["log_tail"] == "\nij\n"

    is_error, out = mcp("jobd_logs", {"job_id": 1, "tail_bytes": -1})
    refused = is_error and out["error"]["kind"] == "invalid_arguments"
    whole = not is_error and out["log_tail"] == "abcdefgh\nij\n"
    assert refused or whole, out
