"""stdio MCP server for jobd."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, validators
from mcp import types
from mcp.server import Server, ServerRequestContext
from mcp.server.stdio import stdio_server

from jobd import __version__
from jobd.client import BrokerRefusal, BrokerServerError, BrokerUnreachable, JobdClient
from jobd.mcp import skills
from jobd.mcp import tools as t
from jobd.mcp.errors import map_broker_refusal
from jobd.mcp.schemas import (
    CANCEL_INPUT,
    EVENTS_INPUT,
    LIST_INPUT,
    LOGS_INPUT,
    PREEMPT_INPUT,
    STATUS_INPUT,
    SUBMIT_INPUT,
    WORKER_DELETE_INPUT,
    WORKERS_INPUT,
)

# (name, description, inputSchema, handler, resource). `resource` is what the
# tool's ids refer to, so a broker 404/409 can be explained in the right terms —
# a hard-coded "Job id does not exist" on a worker delete sent agents to
# jobd_list for a worker (audit 2026-09-22 L12).
_TOOLS = [
    (
        "jobd_submit",
        "Submit a job to the jobd broker. Default async; pass wait=true to block up to wait_timeout_s (server clamps to 270).",
        SUBMIT_INPUT,
        t.jobd_submit,
        "job",
    ),
    (
        "jobd_status",
        "The full JobInfo record for one job_id: state, exit_code, timings, host, and the scheduling internals — depends_on + cascade policy (depends_on_any_exit), pending cancel/preempt signal, resolved profile, requires (gpu/tags/idempotent), host pin, fast_path, timeouts, termination_reason. Use for a quick state check AND for debugging why a job routed/failed/stalled. Pass wait=true to block until terminal or wait_timeout_s.",
        STATUS_INPUT,
        t.jobd_status,
        "job",
    ),
    (
        "jobd_logs",
        "Tail the captured stdout/stderr of a job (workers stream output to the broker's per-job log as it runs). Returns log_tail (last tail_bytes, default 8 KiB, max 1 MiB) plus size_bytes/returned_bytes/truncated — works for running AND finished jobs. Use to check progress mid-run, diagnose a failure's traceback, or grab a job's final output.",
        LOGS_INPUT,
        t.jobd_logs,
        "job",
    ),
    (
        "jobd_cancel",
        "Cancel a job (queued → cancelled; running → SIGTERM via worker signal poll, ~2s).",
        CANCEL_INPUT,
        t.jobd_cancel,
        "job",
    ),
    (
        "jobd_preempt",
        "Preempt a running/assigned preemptible job (worker SIGTERMs with grace; final state 'preempted'). Refused if not preemptible or not running.",
        PREEMPT_INPUT,
        t.jobd_preempt,
        "job",
    ),
    (
        "jobd_list",
        "List jobs on the broker with per-state counts. Defaults to the active set (queued/assigned/running); filter by state (e.g. ['failed']), project, or a finished_at window (finished_after/finished_before) to find past runs. Each row is a compact summary: job_id, project, state, host, exit_code, queued_at, started_at, finished_at, duration_s — call jobd_status for a job's full record. Use to answer 'what is running / queued right now?', 'what failed overnight?', or to locate a job id you've lost.",
        LIST_INPUT,
        t.jobd_list,
        "job",
    ),
    (
        "jobd_events",
        "The broker's event stream — the surface that explains WHY, not just what. /jobs says a job is queued; only this says it has been skipped 400 times because no worker advertises cuda-32gb, or that its dependency was cancelled, or that a watchdog killed it. Filter by since (2h/3d/1w), event type, job_id, project, or source (broker|worker). Use when a job is not doing what you expect and jobd_status alone does not explain it.",
        EVENTS_INPUT,
        t.jobd_events,
        "job",
    ),
    (
        "jobd_workers",
        "Fleet snapshot: every registered worker with state (online/stale/offline), live capacity ad (free_vram_gb, unregistered_vram_gb, free_ram_gb, idle_cpus), capability tags (cuda tiers, arch/os), slot usage (running/max_concurrent), and last_heartbeat — plus an overall health rollup (healthy|degraded|empty). Use before submitting GPU work to see what's free, or to diagnose why a job isn't being dispatched.",
        WORKERS_INPUT,
        t.jobd_workers,
        "worker",
    ),
    # NOTE: there is deliberately no `jobd_job_get`. It existed until 2026-07-12
    # and was a byte-identical duplicate of jobd_status — both called
    # GET /jobs/{id} and returned the same translated dict — while its
    # description told the model it returned "everything jobd_status returns
    # PLUS scheduling internals". That was false: jobd_status already returns
    # the full JobInfo. Two names for one operation, one of them lying about the
    # difference, cost a ninth of the tool budget and actively misdirected tool
    # selection. jobd_status's description now carries the accurate half.
    (
        "jobd_worker_delete",
        "Remove a worker from the broker registry. The broker refuses (409) if the worker is still online — caller stops the worker process or waits for the heartbeat sweeper first.",
        WORKER_DELETE_INPUT,
        t.jobd_worker_delete,
        "worker",
    ),
]


# MCP tool annotations (audit 2026-11-10 B4: none were set, so a client could
# not tell jobd_list from jobd_cancel). Hints, not enforcement. Read tools say
# read-only; cancel/preempt/worker_delete say destructive (they end a run or
# drop a registration); submit is additive and open-world (it runs an
# arbitrary command). Keyed by name and checked against _TOOLS below.
_READ_ONLY = types.ToolAnnotations(
    read_only_hint=True, destructive_hint=False, open_world_hint=False
)
_ANNOTATIONS: dict[str, types.ToolAnnotations] = {
    "jobd_submit": types.ToolAnnotations(
        read_only_hint=False, destructive_hint=False, idempotent_hint=False, open_world_hint=True
    ),
    "jobd_status": _READ_ONLY,
    "jobd_logs": _READ_ONLY,
    "jobd_list": _READ_ONLY,
    "jobd_events": _READ_ONLY,
    "jobd_workers": _READ_ONLY,
    "jobd_cancel": types.ToolAnnotations(
        read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
    ),
    "jobd_preempt": types.ToolAnnotations(
        read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=False
    ),
    "jobd_worker_delete": types.ToolAnnotations(
        read_only_hint=False, destructive_hint=True, idempotent_hint=True, open_world_hint=False
    ),
}
if set(_ANNOTATIONS) != {entry[0] for entry in _TOOLS}:
    raise RuntimeError(
        "_ANNOTATIONS and _TOOLS disagree: "
        f"{sorted(set(_ANNOTATIONS) ^ {entry[0] for entry in _TOOLS})}"
    )


class UnknownTool(Exception):
    """The requested tool name is not registered."""


class InvalidArguments(Exception):
    """The call's arguments do not satisfy the tool's inputSchema."""

    def __init__(self, message: str, hint: str) -> None:
        super().__init__(message)
        self.hint = hint


def _is_finite_number(checker: Any, instance: Any) -> bool:
    # JSON has no NaN or Infinity, but the stdio transport's parser accepts the
    # literals, and JSON Schema's `number` takes them: a `minimum` is false for
    # NaN either way round. One passed validation and reached httpx's strict
    # encoder as an `internal_error` (review 2026-12-15); the broker's own
    # models refuse non-finite floats too.
    if isinstance(instance, float) and not math.isfinite(instance):
        return False
    return Draft202012Validator.TYPE_CHECKER.is_type(instance, "number")


_Validator = validators.extend(
    Draft202012Validator,
    type_checker=Draft202012Validator.TYPE_CHECKER.redefine("number", _is_finite_number),
)

# One validator per tool, built from the SAME schema object advertised in
# tools/list — so what an agent is told and what is enforced cannot diverge.
# mcp 2.x does not validate tool arguments; 1.x did. Without this layer every
# schema was documentation only (audit 2026-09-22 H2/M3/L9/M6).
_VALIDATORS: dict[str, Draft202012Validator] = {}
for _entry in _TOOLS:
    Draft202012Validator.check_schema(_entry[2])
    _VALIDATORS[_entry[0]] = _Validator(_entry[2])


def _validate_arguments(name: str, arguments: dict) -> None:
    errors = sorted(_VALIDATORS[name].iter_errors(arguments), key=lambda e: list(e.path))
    if not errors:
        return
    parts = []
    for e in errors:
        where = "/".join(str(p) for p in e.path) or "<arguments>"
        message = e.message
        if isinstance(e.instance, float) and not math.isfinite(e.instance):
            # Not "nan is not of type 'number'": say why it is not a number.
            message = f"{e.instance!r} is not a finite number (JSON has no NaN or Infinity)"
        parts.append(f"{where}: {message}")
    schema = _VALIDATORS[name].schema
    props = schema.get("properties", {})
    # A key sent at the wrong nesting level is the common agent mistake (e.g.
    # `depends_on` at the top level instead of inside `extra`). Point at the
    # right level, derived from the schema rather than a hand-kept list.
    moves = []
    for k in arguments:
        if k in props:
            continue
        for parent, sub in props.items():
            if isinstance(sub, dict) and k in sub.get("properties", {}):
                moves.append(f"`{k}` belongs under `{parent}`")
    for parent, sub in props.items():
        val = arguments.get(parent)
        if isinstance(sub, dict) and isinstance(val, dict):
            for k in val:
                if k not in sub.get("properties", {}) and k in props:
                    moves.append(f"`{parent}.{k}` belongs at the top level")
    hint = f"Check the inputSchema for {name}: allowed keys, required fields and types."
    if moves:
        hint = "; ".join(moves) + ". " + hint
    raise InvalidArguments("; ".join(parts), hint)


def _error_result(kind: str, message: str, hint: str) -> types.CallToolResult:
    payload = {"error": {"kind": kind, "message": message, "hint": hint}}
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=json.dumps(payload))],
        is_error=True,
    )


def _log_call(name: str, arguments: dict | None, error_kind: str | None, ms: float) -> None:
    # Telemetry must never outrank the payload (audit 2026-07-15 Q-2): this is
    # invoked from a `finally` on the tool-call hot path, so an unguarded
    # OSError here (read-only HOME, full disk, sandboxed MCP process) would
    # replace every ALREADY-COMPUTED successful broker result with a logging
    # failure. Swallow filesystem errors; the call log is best-effort.
    try:
        configured = os.environ.get("JOBD_MCP_LOG_DIR")
        log_dir = Path(configured or os.path.expanduser("~/.claude/state/jobd-mcp"))
        if not configured and not log_dir.is_absolute():
            # No HOME and no passwd entry: expanduser hands `~/...` back
            # unchanged, and mkdir made a directory named `~` in whatever the
            # cwd was, often the user's checkout (review 2026-12-15). With no
            # home there is no default log to write.
            return
        log_dir.mkdir(parents=True, exist_ok=True)
        entry: dict[str, Any] = {
            "ts": time.time(),
            "tool": name,
            "job_id": (arguments or {}).get("job_id"),
            "ms": round(ms, 1),
        }
        if error_kind:
            entry["error_kind"] = error_kind
        with (log_dir / "calls.jsonl").open("a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass


_INSTRUCTIONS = """\
Cross-session job queue.

Tool names below are written bare (jobd_list); your client lists each tool
under its own prefix (e.g. mcp__jobd__jobd_list), so call it by that name.

WHEN TO USE THIS SERVER:

Heavy / long-running compute (use when user wants to launch work that should outlive the current session):
- "run this overnight", "kick off training", "submit this job"
- Any command expected to run >5 minutes or use significant CPU/GPU/memory
- Anything the user wants babysat across sessions

GPU work (use when the work needs a specific GPU or arch):
- Pass --gpu and --needs cuda, --needs cuda-8gb, --needs cuda-24gb
- Routing matches against worker tags. A cuda-Ngb tag also reserves N GB of
  free VRAM when vram_gb is unset, so the tag equal to a card's size never
  fits that card: to use a whole 24 GB card, set extra.vram_gb (about 20)

Status / monitoring (use when user asks about prior jobs):
- "is job N done?", "what jobs are running", "show me the logs from job M"
- Tools: jobd_status, jobd_logs, jobd_list, jobd_workers

Job control (use when user wants to cancel, preempt, or inspect a specific job):
- "cancel job N", "preempt job M", "show full info for job N"
- Tools: jobd_cancel, jobd_preempt, jobd_status

NOT FOR:
- Quick (<30s) commands that block the session naturally — just use Bash
- Interactive workflows that need stdin (jobd is batch-only)
- Cron-like scheduling (use the schedule skill instead)

Use submitted_via="mcp" (auto-set) so observability can distinguish MCP-driven submissions from CLI-driven.
"""


def build_server(client: JobdClient | None = None) -> Server:
    client = client or JobdClient()

    def _dispatch(name: str, arguments: dict) -> dict:
        """Synchronous tool dispatch: validate, run, map BrokerRefusal → error.

        UnknownTool / InvalidArguments / transport errors propagate so the
        caller surfaces them as is_error=True, each under its own kind.
        """
        for tname, _, _, fn, resource in _TOOLS:
            if tname == name:
                _validate_arguments(name, arguments)
                try:
                    return fn(client, arguments)
                except BrokerRefusal as e:
                    return {"error": map_broker_refusal(e, resource=resource)}
        raise UnknownTool(f"unknown tool: {name}")

    # mcp 2.x removed the @server.list_tools() / @server.call_tool() decorators.
    # Handlers are constructor arguments now, take (ctx, params), and must return
    # a Result object — a bare list is rejected.
    async def _list(
        ctx: ServerRequestContext,
        params: types.PaginatedRequestParams | None,
    ) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(
                    name=name,
                    description=desc,
                    input_schema=schema,
                    annotations=_ANNOTATIONS[name],
                )
                for name, desc, schema, _, _ in _TOOLS
            ]
        )

    async def _call(
        ctx: ServerRequestContext,
        params: types.CallToolRequestParams,
    ) -> types.CallToolResult:
        name = params.name
        arguments = params.arguments or {}
        t0 = time.monotonic()
        error_kind: str | None = None
        try:
            # Off the event loop: `_dispatch` drives a BLOCKING httpx client,
            # and a `jobd_submit wait=true` can hold it for up to 270 s. Run
            # inline, that stalled every other request on the stdio session
            # (audit 2026-09-02). UnknownTool / InvalidArguments are raised
            # inside the thread too and propagate through `to_thread` unchanged.
            payload = await asyncio.to_thread(_dispatch, name, arguments)
            refused = (
                isinstance(payload, dict)
                and "error" in payload
                and isinstance(payload["error"], dict)
            )
            if refused:
                error_kind = payload["error"].get("kind") or "unknown"
            # A broker refusal (not_found, conflict, invalid_submit, ...) is a
            # failed call like a schema error, so it sets isError the same way
            # (audit 2026-11-10 J-L: it used to come back as a success with an
            # `error` body). The body is unchanged.
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=json.dumps(payload))],
                is_error=refused,
            )
        except (BrokerUnreachable, BrokerServerError) as e:
            # Under 1.x an exception raised here was converted by the MCP layer
            # into isError=true. 2.x removed that conversion, so the result has
            # to be built explicitly — otherwise a broker outage propagates as a
            # protocol-level crash instead of the documented is_error response
            # (tests/mcp/walkthrough.md step 11).
            # Name WHICH transport failure, and pass the client's hint through.
            # An agent cannot ssh to the host to check whether the broker is
            # actually down, so it depends on this steer more than a human
            # operator does: from a bare "timed out" the obvious inference is
            # "the broker is down", which is precisely wrong for a dropped
            # packet and can lead an agent to restart a service that is fine.
            kind = getattr(e, "kind", None)
            hint = getattr(e, "hint", "")
            error_kind = f"transport_{kind}" if kind else "transport"
            text = f"jobd transport error ({kind}): {e}" if kind else f"jobd transport error: {e}"
            if hint:
                text = f"{text}\nhint: {hint}"
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=text)],
                is_error=True,
            )
        except UnknownTool as e:
            # Its own exception type: this used to be `except ValueError`, which
            # also caught every ValueError raised INSIDE a tool (int("abc"), a
            # non-JSON broker reply) and labelled them unknown_tool (audit
            # 2026-09-22 L8). Classify by origin, not by builtin type.
            error_kind = "unknown_tool"
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=str(e))],
                is_error=True,
            )
        except (InvalidArguments, t.ArgumentError) as e:
            # Raised by schema validation BEFORE the tool runs, or by a tool
            # that found a schema-valid value unusable (an unparseable
            # timestamp): certainly the caller's arguments. Same shape as a
            # broker 422.
            error_kind = "invalid_arguments"
            return _error_result(error_kind, str(e), e.hint)
        except asyncio.CancelledError:
            # The client cancelled the request (or the session closed under
            # it). No result goes back, and the call log recorded it with no
            # `error_kind` — exactly as it records a success (review
            # 2026-12-15). The dispatch thread runs on to its end; only this
            # await is abandoned.
            error_kind = "cancelled"
            raise
        except Exception as e:  # noqa: BLE001 — the last-resort classification
            # Anything else is a failure inside this server or a malformed
            # broker reply — NOT the caller's arguments (those were validated).
            # Uncaught, mcp 2.x reports a bare protocol-level "Internal server
            # error" and the call log records it as a SUCCESS (audit 2026-09-22
            # M5). Fail loud: named kind, exception type, traceback on stderr.
            error_kind = "internal_error"
            traceback.print_exc(file=sys.stderr)
            return _error_result(
                error_kind,
                f"{type(e).__name__}: {e}",
                "An unexpected failure inside jobd-mcp or an unparseable broker "
                "reply — not caused by your arguments. The server's stderr has the "
                "traceback; retrying may not help.",
            )
        finally:
            _log_call(name, arguments, error_kind, (time.monotonic() - t0) * 1000)

    server = Server(
        "jobd",
        # Reported in initialize's serverInfo; it was "" (audit 2026-11-10 B4).
        version=__version__,
        instructions=_INSTRUCTIONS,
        on_list_tools=_list,
        on_call_tool=_call,
    )
    server._jobd_dispatch = _dispatch  # type: ignore[attr-defined]
    # Usage guidance ships as Agent Skills (clients that support the skills
    # extension list them as jobd:<name>); the SKILL.md files live in
    # jobd/mcp/skill_files/ and load at build so a malformed one fails here.
    skills.register(server, skills.load_skills())

    return server


async def _run() -> None:
    server = build_server()
    print(f"jobd-mcp ready (JOBD_URL={os.environ.get('JOBD_URL', 'unset')})", file=sys.stderr)
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def main() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    main()
