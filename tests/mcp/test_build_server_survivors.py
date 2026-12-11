"""What `build_server` hands an MCP client, compared whole (#189).

The nightly mutation run left 47 of `build_server`'s mutants alive. The tests
around it checked a keyword of a transport error, that annotations were "not
None" (in a subprocess, which mutmut never attributes to a function), and no
test sent a broker 5xx, an internal fault or a kind-less error payload through
`_call`, or read what `_call` reports to the call log. So every expected value
below is spelled out here, not read from `jobd.mcp.server` (a message read from
the code under test agrees with it whatever it says), and each error case runs
beside a call that succeeds in the same session.

Everything goes through `mcp.client.Client`, which speaks the real protocol to
the `Server` in-process; the broker is `respx`, so nothing is started.
"""

from __future__ import annotations

import asyncio
import json
import threading

import httpx
import pytest
import respx
from mcp.client import Client

import jobd.mcp.server as server_mod
from jobd import __version__
from jobd.client import JobdClient
from jobd.mcp.server import build_server

BROKER = "http://broker.test"

# The positive control every error case runs beside.
GOOD_CALL = ("jobd_status", {"job_id": 7})
GOOD_PAYLOAD = {"state": "running", "job_id": 7, "duration_s": None}

INTERNAL_ERROR_HINT = (
    "An unexpected failure inside jobd-mcp or an unparseable broker reply — not "
    "caused by your arguments. The server's stderr has the traceback; retrying may "
    "not help."
)


class _FaultyClient(JobdClient):
    """A real client, except that job 13 raises a fault no handler expects."""

    def status(self, job_id: int) -> dict:
        if job_id == 13:
            raise RuntimeError("synthetic fault for job 13")
        return super().status(job_id)


class _Clock:
    """Stands in for `jobd.mcp.server.time`: each call spans exactly 250 ms.

    `_call` reads `time.monotonic()` once before the dispatch and once in its
    `finally`, so the n-th call sees 100*n and then 100*n + 0.25.
    """

    def __init__(self) -> None:
        self.reads = 0

    def monotonic(self) -> float:
        n, second = divmod(self.reads, 2)
        self.reads += 1
        return 100.0 * (n + 1) + (0.25 if second else 0.0)

    def time(self) -> float:
        return 1_800_000_000.0


def _session(server, calls):
    async def go():
        async with Client(server) as client:
            return [await client.call_tool(name, args) for name, args in calls]

    return asyncio.run(go())


@pytest.fixture
def call_log(monkeypatch):
    """Every `_log_call(name, arguments, error_kind, ms)` that `_call` makes."""
    records: list[tuple] = []
    monkeypatch.setattr(server_mod, "time", _Clock())
    monkeypatch.setattr(server_mod, "_log_call", lambda *a: records.append(a))
    return records


def _broker_with_job_7():
    respx.get(f"{BROKER}/jobs/7").mock(
        return_value=httpx.Response(200, json={"id": 7, "state": "running"})
    )


def test_initialize_reports_name_version_and_instructions():
    server = build_server(client=JobdClient(base_url=BROKER))

    async def go():
        async with Client(server) as client:
            return client.server_info, client.instructions

    info, instructions = asyncio.run(go())

    assert (info.name, info.version) == ("jobd", __version__)
    assert __version__  # an empty version would match an empty report
    # The text is the module's constant, which build_server does not own; what
    # it owns is passing it through, so compare whole and pin the opening.
    assert instructions == server_mod._INSTRUCTIONS
    assert instructions.startswith("Cross-session job queue.\n\nTool names below are written bare")


# (read_only, destructive, idempotent, open_world) per tool, in the order
# tools/list gives them, from the audit 2026-11-10 B4 split: reads are
# read-only, cancel/preempt/worker_delete end something, submit is additive and
# runs an arbitrary command.
EXPECTED_ANNOTATIONS = {
    "jobd_submit": (False, False, False, True),
    "jobd_status": (True, False, None, False),
    "jobd_logs": (True, False, None, False),
    "jobd_cancel": (False, True, True, False),
    "jobd_preempt": (False, True, False, False),
    "jobd_list": (True, False, None, False),
    "jobd_events": (True, False, None, False),
    "jobd_workers": (True, False, None, False),
    "jobd_worker_delete": (False, True, True, False),
}


def test_every_tool_is_listed_with_its_exact_annotations():
    server = build_server(client=JobdClient(base_url=BROKER))

    async def go():
        async with Client(server) as client:
            return await client.list_tools()

    tools = asyncio.run(go()).tools

    got = {}
    for tool in tools:
        ann = tool.annotations
        assert ann is not None, tool.name
        assert ann.title is None, tool.name
        got[tool.name] = (
            ann.read_only_hint,
            ann.destructive_hint,
            ann.idempotent_hint,
            ann.open_world_hint,
        )
    assert got == EXPECTED_ANNOTATIONS
    assert [tool.name for tool in tools] == list(EXPECTED_ANNOTATIONS)


# Each case: how the broker is set up, the failing call, the text the client
# gets, and the error_kind `_call` hands the call log.
def _no_setup():
    pass


def _job_404():
    respx.get(f"{BROKER}/jobs/8").mock(
        return_value=httpx.Response(404, json={"detail": "job 8 not found"})
    )


def _job_with_kindless_error_body():
    # A 200 whose body carries an `error` dict with no `kind` (a proxy, a
    # broker bug): jobd_status passes it through, so it is a refused call of
    # unknown kind.
    respx.get(f"{BROKER}/jobs/9").mock(
        return_value=httpx.Response(200, json={"error": {"message": "proxy says no"}})
    )


def _job_500():
    respx.get(f"{BROKER}/jobs/10").mock(return_value=httpx.Response(500, text="boom"))


def _worker_404():
    respx.delete(f"{BROKER}/workers/gone-host").mock(
        return_value=httpx.Response(404, json={"detail": "worker gone-host not found"})
    )


def _job_connect_error():
    # The client calls a bare ConnectError kind "network", with no hint.
    respx.get(f"{BROKER}/jobs/11").mock(side_effect=httpx.ConnectError("refused"))


def _job_connect_timeout():
    respx.get(f"{BROKER}/jobs/12").mock(side_effect=httpx.ConnectTimeout("timed out"))


ERROR_CASES = [
    pytest.param(
        _job_404,
        ("jobd_status", {"job_id": 8}),
        json.dumps(
            {
                "error": {
                    "kind": "not_found",
                    "message": "job 8 not found",
                    "hint": "Job id does not exist. List recent jobs with jobd_list.",
                }
            }
        ),
        "not_found",
        id="broker-refusal",
    ),
    pytest.param(
        # The same 404, explained in the terms of the tool's resource: a worker.
        _worker_404,
        ("jobd_worker_delete", {"host": "gone-host"}),
        json.dumps(
            {
                "error": {
                    "kind": "not_found",
                    "message": "worker gone-host not found",
                    "hint": "No worker is registered under that host. List them with jobd_workers.",
                }
            }
        ),
        "not_found",
        id="broker-refusal-for-a-worker",
    ),
    pytest.param(
        _job_with_kindless_error_body,
        ("jobd_status", {"job_id": 9}),
        json.dumps({"error": {"message": "proxy says no"}, "duration_s": None}),
        "unknown",
        id="error-payload-without-kind",
    ),
    pytest.param(
        _job_500,
        ("jobd_status", {"job_id": 10}),
        "jobd transport error: broker 500: boom",
        "transport",
        id="broker-5xx",
    ),
    pytest.param(
        _job_connect_error,
        ("jobd_status", {"job_id": 11}),
        "jobd transport error (network): ConnectError: refused (JOBD_URL=http://broker.test)",
        "transport_network",
        id="unreachable-without-hint",
    ),
    pytest.param(
        _job_connect_timeout,
        ("jobd_status", {"job_id": 12}),
        "jobd transport error (timeout): ConnectTimeout: timed out (JOBD_URL=http://broker.test)"
        "\nhint: the connection was dropped rather than refused, which points at a firewall, "
        "a tailnet ACL, or routing — not at the broker. If the host answers ping but this "
        "port times out, the broker is likely healthy and simply unreachable from here",
        "transport_timeout",
        id="unreachable-with-hint",
    ),
    pytest.param(
        _no_setup,
        ("jobd_status", {"job_id": 13}),
        json.dumps(
            {
                "error": {
                    "kind": "internal_error",
                    "message": "RuntimeError: synthetic fault for job 13",
                    "hint": INTERNAL_ERROR_HINT,
                }
            }
        ),
        "internal_error",
        id="internal-error",
    ),
    pytest.param(
        _no_setup,
        ("jobd_nope", {"job_id": 14}),
        "unknown tool: jobd_nope",
        "unknown_tool",
        id="unknown-tool",
    ),
    pytest.param(
        _no_setup,
        ("jobd_status", {"job_id": "seven"}),
        json.dumps(
            {
                "error": {
                    "kind": "invalid_arguments",
                    "message": "job_id: 'seven' is not of type 'integer'",
                    "hint": "Check the inputSchema for jobd_status: allowed keys, "
                    "required fields and types.",
                }
            }
        ),
        "invalid_arguments",
        id="invalid-arguments",
    ),
    pytest.param(
        # Schema-valid, but the tool finds the value unusable (t.ArgumentError).
        _no_setup,
        (
            "jobd_list",
            {
                "finished_after": "2026-10-14T06:00:00Z",
                "finished_before": "2026-10-14T05:00:00Z",
            },
        ),
        json.dumps(
            {
                "error": {
                    "kind": "invalid_arguments",
                    "message": "empty window: finished_after 2026-10-14T06:00:00+00:00 is "
                    "not before finished_before 2026-10-14T05:00:00+00:00",
                    "hint": "finished_after is the start (inclusive), finished_before "
                    "the end (exclusive).",
                }
            }
        ),
        "invalid_arguments",
        id="schema-valid-but-unusable-argument",
    ),
]


@pytest.mark.parametrize("setup,bad_call,expected_text,expected_kind", ERROR_CASES)
@respx.mock
def test_each_failure_is_an_exact_error_result_and_logged_by_kind(
    setup, bad_call, expected_text, expected_kind, call_log
):
    _broker_with_job_7()
    setup()
    server = build_server(client=_FaultyClient(base_url=BROKER))

    bad, good = _session(server, [bad_call, GOOD_CALL])

    assert bad.is_error is True
    assert [(c.type, c.text) for c in bad.content] == [("text", expected_text)]
    # Positive control, same server and session: a valid call still succeeds.
    assert good.is_error is False
    assert [c.type for c in good.content] == ["text"]
    assert json.loads(good.content[0].text) == GOOD_PAYLOAD
    # The call log: tool, the arguments as sent, the kind (None on success),
    # and the 250 ms each call spans on the stand-in clock.
    assert call_log == [
        (bad_call[0], bad_call[1], expected_kind, 250.0),
        ("jobd_status", {"job_id": 7}, None, 250.0),
    ]


@respx.mock
def test_only_an_error_dict_makes_a_payload_a_refusal(call_log):
    """A record whose `error` field is a string is data, not a refusal.

    Refusals are recognised by shape, `{"error": {...}}`; a string there must
    pass through as a success rather than crash the classification.
    """
    _broker_with_job_7()
    respx.get(f"{BROKER}/jobs/5").mock(
        return_value=httpx.Response(200, json={"id": 5, "state": "failed", "error": "OOM"})
    )
    _job_with_kindless_error_body()
    server = build_server(client=JobdClient(base_url=BROKER))

    string_error, dict_error = _session(
        server, [("jobd_status", {"job_id": 5}), ("jobd_status", {"job_id": 9})]
    )

    assert string_error.is_error is False
    assert json.loads(string_error.content[0].text) == {
        "state": "failed",
        "error": "OOM",
        "job_id": 5,
        "duration_s": None,
    }
    assert dict_error.is_error is True
    assert call_log == [
        ("jobd_status", {"job_id": 5}, None, 250.0),
        ("jobd_status", {"job_id": 9}, "unknown", 250.0),
    ]


@respx.mock
def test_a_call_without_arguments_is_dispatched_with_an_empty_dict(call_log):
    """`tools/call` may omit `arguments`; the tool then gets `{}`, not None."""
    respx.get(f"{BROKER}/workers").mock(return_value=httpx.Response(200, json=[]))
    server = build_server(client=JobdClient(base_url=BROKER))

    async def go():
        async with Client(server) as client:
            return [await client.call_tool("jobd_workers"), await client.call_tool("jobd_status")]

    workers, status = asyncio.run(go())

    assert workers.is_error is False
    assert json.loads(workers.content[0].text) == {
        "workers": [],
        "fleet_health": "empty",
        "warnings": ["no workers registered"],
    }
    assert status.is_error is True
    assert json.loads(status.content[0].text) == {
        "error": {
            "kind": "invalid_arguments",
            "message": "<arguments>: 'job_id' is a required property",
            "hint": "Check the inputSchema for jobd_status: allowed keys, required fields "
            "and types.",
        }
    }
    assert call_log == [
        ("jobd_workers", {}, None, 250.0),
        ("jobd_status", {}, "invalid_arguments", 250.0),
    ]


class _ThreadRecordingClient(JobdClient):
    """A real client that notes which thread each status request ran on."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.threads: list[int] = []

    def status(self, job_id: int) -> dict:
        self.threads.append(threading.get_ident())
        return super().status(job_id)


@respx.mock
def test_the_blocking_client_runs_off_the_event_loop_thread(tmp_path, monkeypatch):
    """The dispatch is handed to a worker thread (audit 2026-09-02).

    The client is blocking httpx; run on the event loop's thread, one slow
    request (a `wait=true` holds it up to 270 s) stalls every other request on
    the stdio session. Checked by thread identity, not by a wall-clock budget.
    """
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(tmp_path))
    _broker_with_job_7()
    client = _ThreadRecordingClient(base_url=BROKER)
    server = build_server(client=client)
    loop_threads: list[int] = []

    async def go():
        loop_threads.append(threading.get_ident())
        async with Client(server) as cl:
            return await cl.call_tool(*GOOD_CALL)

    result = asyncio.run(go())

    assert result.is_error is False
    assert json.loads(result.content[0].text) == GOOD_PAYLOAD
    assert len(client.threads) == 1
    assert client.threads[0] != loop_threads[0]
    assert len((tmp_path / "calls.jsonl").read_text().splitlines()) == 1


@respx.mock
def test_an_internal_error_prints_its_traceback_to_stderr(capsys, call_log):
    _broker_with_job_7()
    server = build_server(client=_FaultyClient(base_url=BROKER))

    good, bad = _session(server, [GOOD_CALL, ("jobd_status", {"job_id": 13})])

    assert good.is_error is False
    assert json.loads(good.content[0].text) == GOOD_PAYLOAD
    assert bad.is_error is True
    err = capsys.readouterr().err
    assert err.startswith("Traceback (most recent call last):\n"), err
    assert err.endswith("RuntimeError: synthetic fault for job 13\n"), err
    assert err.count("Traceback (most recent call last):") == 1, err


@respx.mock
def test_the_call_log_file_gets_one_exact_line_per_call(tmp_path, monkeypatch):
    """The same records through the real `_log_call`, read back from disk."""
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(server_mod, "time", _Clock())
    _broker_with_job_7()
    _job_404()
    server = build_server(client=JobdClient(base_url=BROKER))

    good, bad = _session(server, [GOOD_CALL, ("jobd_status", {"job_id": 8})])

    assert (good.is_error, bad.is_error) == (False, True)
    lines = (tmp_path / "calls.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [
        {"ts": 1_800_000_000.0, "tool": "jobd_status", "job_id": 7, "ms": 250.0},
        {
            "ts": 1_800_000_000.0,
            "tool": "jobd_status",
            "job_id": 8,
            "ms": 250.0,
            "error_kind": "not_found",
        },
    ]
