"""Defects found by a correctness review of `jobd.mcp.server` (2026-12-15).

Each test drives the failure beside the valid call it must not break:

- A NaN or Infinity number passed the server's schema validation (a JSON
  Schema `minimum` is false for NaN either way round, and `type: number` takes
  both) and reached httpx's strict JSON encoder, which raised `ValueError`:
  the agent got `internal_error`, "not caused by your arguments", for an
  argument. JSON has no NaN or Infinity, but the stdio transport's parser
  accepts the literals, so a client that writes them reaches the server.
- A call the client cancelled was written to the call log with no
  `error_kind`, which is how a success is logged.
- With no `HOME` and no passwd entry, `expanduser` returns `~/...` unchanged,
  and the call log created a directory literally named `~` in the server's
  working directory (often the user's checkout).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import pwd
import queue
import subprocess
import sys
import threading
from pathlib import Path

import anyio
import httpx
import pytest
import respx
from mcp import types
from mcp.client import Client

import jobd.mcp.server as server_mod
from jobd.client import JobdClient
from jobd.mcp.server import InvalidArguments, build_server

BROKER = "http://broker.test"
_SUBMIT = {"command": "true", "cwd": "/tmp", "project": "project-a"}


def _dispatch_to(client):
    """`_dispatch` of a server whose JobdClient talks to the in-process broker."""
    jc = JobdClient(base_url="http://testserver")
    jc._client = client
    return build_server(client=jc)._jobd_dispatch


# --- NaN / Infinity -----------------------------------------------------------


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_non_finite_vram_gb_is_invalid_arguments_and_a_finite_one_submits(
    client, tmp_path, monkeypatch, bad
):
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(tmp_path))
    dispatch = _dispatch_to(client)
    before = len(client.get("/jobs", params={"state_filter": "queued"}).json())

    with pytest.raises(InvalidArguments) as exc:
        dispatch("jobd_submit", {**_SUBMIT, "extra": {"vram_gb": bad}})

    msg = str(exc.value)
    assert msg.startswith("extra/vram_gb: "), msg
    assert "not a finite number" in msg, msg
    # Nothing was queued by the refused call.
    after = len(client.get("/jobs", params={"state_filter": "queued"}).json())
    assert after == before

    # Positive control: the same call with a finite value is queued, with it.
    ok = dispatch("jobd_submit", {**_SUBMIT, "extra": {"vram_gb": 2.5}})
    assert ok["state"] == "queued", ok
    assert client.get(f"/jobs/{ok['job_id']}").json()["vram_gb"] == 2.5


def test_a_non_finite_number_is_refused_wherever_it_sits_and_named_by_path():
    # A non-finite value where a string or an integer belongs was already
    # refused by its type; the message now says why for every position.
    for name, args, where in [
        ("jobd_submit", {**_SUBMIT, "extra": {"vram_gb": math.nan}}, "extra/vram_gb"),
        ("jobd_submit", {**_SUBMIT, "wait_timeout_s": math.inf}, "wait_timeout_s"),
        ("jobd_status", {"job_id": math.nan}, "job_id"),
        ("jobd_list", {"limit": -math.inf}, "limit"),
        ("jobd_submit", {**_SUBMIT, "needs": ["cuda", math.nan]}, "needs/1"),
    ]:
        with pytest.raises(InvalidArguments) as exc:
            server_mod._validate_arguments(name, args)
        assert f"{where}: " in str(exc.value), (name, str(exc.value))
        assert "not a finite number" in str(exc.value), (name, str(exc.value))
    # Positive controls: finite values at the same positions validate.
    server_mod._validate_arguments("jobd_submit", {**_SUBMIT, "extra": {"vram_gb": 0.0}})
    server_mod._validate_arguments("jobd_submit", {**_SUBMIT, "extra": {"vram_gb": 1e308}})
    server_mod._validate_arguments("jobd_status", {"job_id": 7})
    server_mod._validate_arguments("jobd_list", {"limit": 5})


class _Stdio:
    """`python -m jobd.mcp.server` on real pipes, spoken to in raw JSON lines.

    Raw lines because a Python MCP client serializes NaN as `null` before it
    reaches the wire; an agent's client is not obliged to.
    """

    def __init__(self, tmp_path: Path) -> None:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(tmp_path),
            # Nothing listens on the discard port: a call that passes
            # validation ends in a transport error, without a broker.
            "JOBD_URL": "http://127.0.0.1:9",
            "JOBD_MCP_LOG_DIR": str(tmp_path / "mcp-log"),
        }
        self.proc = subprocess.Popen(  # noqa: S603 — our own module, fixed argv
            [sys.executable, "-m", "jobd.mcp.server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            text=True,
        )
        self.lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.put(line)

    def send(self, raw: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(raw + "\n")
        self.proc.stdin.flush()

    def response(self, rid: int) -> dict:
        while True:
            msg = json.loads(self.lines.get(timeout=60))
            if msg.get("id") == rid:
                return msg

    def close(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.close()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def test_a_nan_literal_over_real_stdio_is_invalid_arguments_and_a_finite_value_passes(tmp_path):
    io = _Stdio(tmp_path)
    try:
        io.send(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": types.LATEST_PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "review", "version": "0"},
                    },
                }
            )
        )
        assert "result" in io.response(1)
        io.send('{"jsonrpc":"2.0","method":"notifications/initialized"}')

        def call(rid: int, vram: str) -> dict:
            # `vram` is spliced in as written, so `NaN` arrives as the literal.
            io.send(
                '{"jsonrpc":"2.0","id":' + str(rid) + ',"method":"tools/call","params":'
                '{"name":"jobd_submit","arguments":{"command":"true","cwd":"/tmp",'
                '"project":"p","extra":{"vram_gb":' + vram + "}}}}"
            )
            return io.response(rid)["result"]

        bad = call(2, "NaN")
        good = call(3, "2.5")
    finally:
        io.close()

    assert bad["isError"] is True, bad
    body = json.loads(bad["content"][0]["text"])
    assert body["error"]["kind"] == "invalid_arguments", body
    assert body["error"]["message"].startswith("extra/vram_gb: "), body

    # Positive control: the finite value passed validation and the call went
    # on to the (absent) broker, which is a transport error, not a refusal.
    assert good["isError"] is True, good
    assert good["content"][0]["text"].startswith("jobd transport error"), good


# --- a cancelled call in the call log ----------------------------------------


def test_a_call_the_client_cancels_is_logged_as_cancelled_and_the_next_as_a_success(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(tmp_path))
    entered = threading.Event()
    release = threading.Event()

    def slow(request):
        entered.set()
        release.wait(10)
        return httpx.Response(200, json={"id": 7, "state": "running"})

    with respx.mock(assert_all_called=True) as broker:
        broker.get(f"{BROKER}/jobs/7").mock(side_effect=slow)
        server = build_server(client=JobdClient(base_url=BROKER))

        async def go():
            async with Client(server) as c:
                with anyio.move_on_after(30) as scope:
                    async with anyio.create_task_group() as tg:

                        async def first():
                            await c.call_tool("jobd_status", {"job_id": 7})

                        tg.start_soon(first)
                        # Cancel once the handler is inside the broker call.
                        await anyio.to_thread.run_sync(entered.wait, 10)
                        tg.cancel_scope.cancel()
                assert not scope.cancelled_caught, "the first call never reached the broker"
                # Give the server a moment to process the cancel before the
                # abandoned dispatch thread is let go.
                for _ in range(200):
                    if (tmp_path / "calls.jsonl").exists():
                        break
                    await anyio.sleep(0.01)
                release.set()
                return await c.call_tool("jobd_status", {"job_id": 7})

        second = asyncio.run(go())

    assert second.is_error is False
    lines = [json.loads(x) for x in (tmp_path / "calls.jsonl").read_text().splitlines()]
    assert [(x["tool"], x["job_id"], x.get("error_kind")) for x in lines] == [
        ("jobd_status", 7, "cancelled"),
        ("jobd_status", 7, None),
    ], lines


# --- an unresolvable home directory ------------------------------------------


def _no_home(monkeypatch, cwd: Path) -> None:
    monkeypatch.delenv("JOBD_MCP_LOG_DIR", raising=False)
    monkeypatch.delenv("HOME", raising=False)

    def no_entry(uid):
        raise KeyError(f"getpwuid(): uid not found: {uid}")

    monkeypatch.setattr(pwd, "getpwuid", no_entry)
    monkeypatch.chdir(cwd)


def test_no_resolvable_home_writes_no_tilde_directory_into_the_cwd(tmp_path, monkeypatch):
    cwd = tmp_path / "checkout"
    cwd.mkdir()
    _no_home(monkeypatch, cwd)
    assert os.path.expanduser("~/x") == "~/x"  # the condition under test

    server_mod._log_call("jobd_status", {"job_id": 1}, None, 1.0)

    assert list(cwd.iterdir()) == [], list(cwd.iterdir())

    # Positive control: an explicit JOBD_MCP_LOG_DIR still logs, no HOME needed.
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(tmp_path / "log"))
    server_mod._log_call("jobd_status", {"job_id": 1}, None, 1.0)
    assert json.loads((tmp_path / "log" / "calls.jsonl").read_text())["job_id"] == 1


def test_a_resolvable_home_still_gets_the_default_call_log(tmp_path, monkeypatch):
    monkeypatch.delenv("JOBD_MCP_LOG_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    server_mod._log_call("jobd_list", {}, "not_found", 2.0)
    log = tmp_path / ".claude" / "state" / "jobd-mcp" / "calls.jsonl"
    entry = json.loads(log.read_text())
    assert (entry["tool"], entry["job_id"], entry["error_kind"]) == ("jobd_list", None, "not_found")


@respx.mock
def test_a_tool_call_without_a_home_still_returns_its_result(tmp_path, monkeypatch):
    respx.get(f"{BROKER}/jobs/7").mock(
        return_value=httpx.Response(200, json={"id": 7, "state": "running"})
    )
    cwd = tmp_path / "checkout"
    cwd.mkdir()
    _no_home(monkeypatch, cwd)
    server = build_server(client=JobdClient(base_url=BROKER))

    async def go():
        async with Client(server) as c:
            return await c.call_tool("jobd_status", {"job_id": 7})

    result = asyncio.run(go())
    assert result.is_error is False
    assert json.loads(result.content[0].text)["state"] == "running"
    assert list(cwd.iterdir()) == []
