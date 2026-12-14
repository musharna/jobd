"""What `_run` and `main` do when the MCP server starts, observed in-process (#189).

The nightly mutation run reported all 19 of `_run`'s mutants and `main`'s one
as "no tests": the only test that starts the server runs `python -m
jobd.mcp.server` in a subprocess (tests/mcp/test_audit_2026_11_10.py), which
drives the real stdio transport but which mutmut cannot attribute to a
function. So the ready line on stderr and what `server.run` is handed were
observed by nothing it could count.

Here `stdio_server` is a stand-in that yields two sentinels and the real
`Server.run` is replaced on the built instance by a recorder, so no stdio is
read and no broker is contacted (`JobdClient()` makes no request when built).
Expected text is spelled out here, not read from `jobd.mcp.server`.
"""

from __future__ import annotations

import asyncio
import contextlib

from mcp.server.models import InitializationOptions

import jobd.mcp.server as server_mod
from jobd import __version__

READ, WRITE = object(), object()


def _rig(monkeypatch) -> list[tuple]:
    """Patch the transport and record every `server.run(...)` call."""
    runs: list[tuple] = []
    real_build = server_mod.build_server

    def build(*args, **kwargs):
        assert (args, kwargs) == ((), {})
        server = real_build()

        async def run(*run_args, **run_kwargs):
            runs.append((server, run_args, run_kwargs))

        server.run = run
        return server

    @contextlib.asynccontextmanager
    async def fake_stdio_server():
        yield READ, WRITE

    monkeypatch.setattr(server_mod, "build_server", build)
    monkeypatch.setattr(server_mod, "stdio_server", fake_stdio_server)
    return runs


def _assert_ran_once_on_the_stdio_pair(runs: list[tuple]) -> None:
    assert len(runs) == 1
    server, args, kwargs = runs[0]
    assert kwargs == {}
    assert len(args) == 3
    assert args[0] is READ
    assert args[1] is WRITE
    opts = args[2]
    assert isinstance(opts, InitializationOptions)
    assert opts.server_name == "jobd"
    assert opts.server_version == __version__
    assert opts.instructions.startswith("Cross-session job queue.\n")
    assert opts == server.create_initialization_options()


def test_run_prints_the_broker_url_to_stderr_and_serves_the_stdio_pair(monkeypatch, capsys):
    monkeypatch.setenv("JOBD_URL", "http://broker.test:8765")
    runs = _rig(monkeypatch)

    assert asyncio.run(server_mod._run()) is None

    out, err = capsys.readouterr()
    assert out == ""  # stdout is the MCP channel; nothing else may be written there
    assert err == "jobd-mcp ready (JOBD_URL=http://broker.test:8765)\n"
    _assert_ran_once_on_the_stdio_pair(runs)


def test_run_says_unset_when_no_broker_url_is_set(monkeypatch, capsys):
    monkeypatch.delenv("JOBD_URL", raising=False)
    # Lowercase is a different variable; it must not be read as the URL.
    monkeypatch.setenv("jobd_url", "http://lowercase.test")
    runs = _rig(monkeypatch)

    asyncio.run(server_mod._run())

    out, err = capsys.readouterr()
    assert out == ""
    assert err == "jobd-mcp ready (JOBD_URL=unset)\n"
    _assert_ran_once_on_the_stdio_pair(runs)


def test_main_runs_the_server_coroutine_to_completion(monkeypatch):
    seen: list[str] = []

    async def fake_run() -> None:
        await asyncio.sleep(0)
        seen.append("ran")

    monkeypatch.setattr(server_mod, "_run", fake_run)

    assert server_mod.main() is None
    assert seen == ["ran"]
