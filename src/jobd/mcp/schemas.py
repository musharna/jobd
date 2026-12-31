"""JSON schemas for the MCP tools (per spec §3; the authoritative tool list is
server._TOOLS, parity-tested against the broker's live route table)."""

from __future__ import annotations

from typing import Any

from jobd.mcp.tools import _EVENTS_LIMIT_DEFAULT, _EVENTS_LIMIT_MAX
from jobd.models import KNOWN_EVENTS, JobRequires, JobState, JobSubmit

# Every schema below is CLOSED (additionalProperties: false) and the server
# validates each call against it before the tool runs (server._dispatch). Until
# 2026-09-22 the schemas were advertisement only: nothing checked them, so a
# key the tool did not read was silently dropped while the call reported
# success — top-level `depends_on`/`env`/`priority` (audit H2), typos inside
# `extra` (M3), a bare string where a list was expected (L9, iterated into
# characters), an unknown state name (M6). One validation layer closes the
# class; per-key copies would only close the instances someone remembered.


def _extra_properties() -> tuple[dict[str, Any], dict[str, Any]]:
    """`extra`'s properties, DERIVED from the broker's own models.

    The accepted set is exactly what `translate.xlate_submit_payload` forwards:
    every JobSubmit passthrough field, `priority` (-> priority_delta), and the
    flat requires fields arch/os/idempotent (-> requires.*). Types and bounds
    come from the pydantic JSON schema, so the MCP rejects what the broker
    would reject, before a round trip. Returns (properties, $defs).
    """
    from jobd.mcp.translate import _REQUIRES_FLAT_STR, _SUBMIT_PASSTHROUGH

    sub = JobSubmit.model_json_schema()
    req = JobRequires.model_json_schema()["properties"]
    props: dict[str, Any] = {
        k: sub["properties"][k] for k in _SUBMIT_PASSTHROUGH if k not in _NOT_IN_EXTRA
    }
    props["priority"] = sub["properties"]["priority_delta"]
    for k in (*_REQUIRES_FLAT_STR, "idempotent"):
        props[k] = req[k]
    return props, sub.get("$defs", {})


# JobSubmit passthrough fields that are deliberately NOT accepted in `extra`.
_NOT_IN_EXTRA: dict[str, str] = {
    "dry_run": "a first-class top-level argument",
    "submitted_via": "always 'mcp' on this surface; set by the server",
}

_EXTRA_PROPERTIES, _SUBMIT_DEFS = _extra_properties()

# A value compared by exact equality against a worker's host, alias or tag,
# which are never blank or padded (the worker strips aliases and
# JOBD_WORKER_TAGS; a hostname holds no whitespace). A blank or padded one
# matched no worker, so the job sat QUEUED forever (2026-12-15). The pattern
# says "starts and ends with a non-whitespace character": `(?![\s\S])` pins
# the true end of the string because Python's `$`, which the validator runs,
# also matches before a trailing newline, so "laptop\n" would have passed.
_TRIMMED = "^\\S(?:[\\s\\S]*\\S)?(?![\\s\\S])"

SUBMIT_INPUT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["command", "project", "cwd"],
    "$defs": _SUBMIT_DEFS,
    "properties": {
        "command": {
            "type": "string",
            # An empty or blank command queued a job that ran nothing and
            # "completed" (audit 2026-11-10 J-L).
            "pattern": "\\S",
            "description": "Shell command run by the worker shell. Must not be blank.",
        },
        "project": {
            "type": "string",
            "description": (
                "Scheduling identity. A registered projects.yaml name (matched "
                "case- and -/_-insensitively) prices at its priority; an "
                "unregistered name is priced by the project whose roots: contain "
                "cwd, else by _default. The result's project_label carries the "
                "name as typed when the two differ."
            ),
        },
        "cwd": {
            "type": "string",
            "description": "Absolute path; broker validates against worker mount_roots.",
        },
        "needs": {
            "type": "array",
            "items": {"type": "string", "pattern": _TRIMMED},
            "description": "Tool tags (R, python3, cuda). A cuda-Ngb tag picks a card of at least N GB and, with no extra.vram_gb, reserves N GB free, so it never fits a card of exactly N GB.",
        },
        "gpu": {
            "type": "boolean",
            "default": False,
            "description": (
                "true = pin to a GPU-capable worker. false or omitted = no GPU "
                "preference (any worker, GPU or not) — the same as leaving off the "
                "CLI's --gpu. Forbidding GPU workers (CLI --no-gpu) is not offered here."
            ),
        },
        "host": {
            "type": "string",
            # Forwarded verbatim as host_pin (and, being != "any", it overrides
            # the project's default pin).
            "pattern": _TRIMMED,
            "description": (
                "Host alias pin (laptop, desktop-vm), exactly as the worker "
                "registers it: no surrounding whitespace. Omit for no pin."
            ),
        },
        "wait": {
            "type": "boolean",
            "default": False,
            "description": "Sync mode: block until terminal or timeout. For an array submit (count/sweep), waits on every member under one shared deadline and returns an aggregate {array_id, count, job_ids, states, all_completed, members:[{job_id, state, exit_code}]}.",
        },
        "wait_timeout_s": {
            "type": "integer",
            "default": 90,
            "minimum": 0,
            "description": "Seconds, 0 or more; permissive — server clamps to 270.",
        },
        "dry_run": {
            "type": "boolean",
            "default": False,
            "description": "Preview mode: run full validation + routing decision (profile, project defaults, cwd, depends_on, preflight, gpu_contention) and return the would-be plan WITHOUT queueing. Response has state='dry-run', would_route_to (list[host]), would_use_worker (host or null), validation (resolved fields + warnings). Per dry-run convention 2026-05-18.",
        },
        "extra": {
            "type": "object",
            "description": "Escape hatch: idempotent (bool), depends_on (int[]), depends_on_any_exit (bool), priority (int delta), max_wall_s (int), idle_timeout_s (int), max_retries (int, default 0: re-run up to N times on a plain non-zero exit or an out-of-memory kill), retry_delay_s (int), scheduling_timeout_s (int 1..604800 — give up and terminate the job as 'scheduling_timeout' if it is still QUEUED after N seconds; omit to wait indefinitely for a capable worker), checkpoint_grace_s (int 1..300), vram_gb (float — explicit GPU VRAM the job needs at dispatch; falls back to cuda-Ngb tier-tag max, then to 2 GB floor for --gpu jobs), ram_gb (float — RAM the job needs at dispatch; without it a worker with 1 GB free takes the job), count (int 1..1000 — submit a job array of N members, with `{i}` in the command replaced by the 0-based index; response is {array_id, count, job_ids, warnings} instead of a single job), sweep (list of {key, values[]} — parameter-sweep axes; broker fans out the cartesian product, substituting `{key}` per member plus `{i}`; mutually exclusive with count; product capped at 1000), profile (str), env (dict), preemptible (bool), session_id (str), arch (str — pin to a worker CPU arch), os (str — pin to a worker OS).",
            "properties": _EXTRA_PROPERTIES,
            "additionalProperties": False,
        },
    },
}

STATUS_INPUT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["job_id"],
    "properties": {
        "job_id": {"type": "integer"},
        "wait": {"type": "boolean", "default": False},
        "wait_timeout_s": {
            "type": "integer",
            "default": 90,
            "minimum": 0,
            "description": "Seconds, 0 or more. Server clamps to 270.",
        },
    },
}

LOGS_INPUT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["job_id"],
    "properties": {
        "job_id": {
            "type": "integer",
            "description": "Numeric job id whose captured output to read.",
        },
        "tail_bytes": {
            "type": "integer",
            "default": 8192,
            # A negative tail reached the broker, which clamps it to 0, so the
            # reply was an empty log_tail marked truncated: a job's output
            # looked like nothing (2026-12-19). 0 still asks for the size alone.
            "minimum": 0,
            "maximum": 1048576,
            "description": "How many bytes from the END of the log to return, 0 to 1048576 (1 MiB). 0 returns only size_bytes. Raise for context, lower for a quick liveness peek.",
        },
    },
}

CANCEL_INPUT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["job_id"],
    "properties": {
        "job_id": {"type": "integer"},
        "reason": {
            "type": "string",
            "description": "Why — recorded on the broker's job_cancelled event (see jobd_events).",
        },
    },
}

PREEMPT_INPUT = {
    "type": "object",
    "additionalProperties": False,
    "required": ["job_id"],
    "properties": {
        "job_id": {"type": "integer"},
    },
}

LIST_INPUT = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "state": {
            "type": "array",
            "items": {"type": "string", "enum": [s.value for s in JobState]},
            # jobd_list fetches one page per listed state and concatenates
            # them, so a repeated state listed each of its jobs twice (2026-12-15).
            "uniqueItems": True,
            "default": ["queued", "assigned", "running"],
            "description": "States to include — any of: queued, assigned, running, completed, failed, cancelled, preempted, orphaned, scheduling_timeout. Omit for the active set (queued/assigned/running); pass [] for all states.",
        },
        "project": {
            "type": "string",
            "description": "Restrict to one project's jobs (the --project value used at submit).",
        },
        # The CLI's `job list --array` and the cookbook's "jobd_list filtered to
        # the array" had no MCP equivalent: the closed schema refused the key,
        # so an agent could not watch the sweep it had just submitted (2026-12-19).
        "array_id": {
            "type": "integer",
            "description": "Restrict to one job array's members: the array_id jobd_submit returned for a count/sweep submit (the CLI's --array A<id>). state, project, the finished_at window and limit still apply; raise limit to see an array larger than it.",
        },
        "limit": {
            "type": "integer",
            "default": 50,
            "maximum": 200,
            "description": "Max jobs returned (newest first; clamped to [1,200]). `counts` still covers every job matching the filters; a `truncated` field reports how many were cut.",
        },
        "finished_after": {
            "type": "string",
            "description": "Only jobs with finished_at at or after this: ISO-8601 (no offset = UTC) or relative (2h, 3d, 1w = that long ago). With a window and no state, every terminal state is included and counts cover the window exactly.",
        },
        "finished_before": {
            "type": "string",
            "description": "Only jobs with finished_at before this (exclusive); same formats as finished_after.",
        },
    },
}

WORKERS_INPUT = {"type": "object", "additionalProperties": False, "properties": {}}

WORKER_DELETE_INPUT = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "host": {"type": "string", "description": "Worker host identifier."},
    },
    "required": ["host"],
}

EVENTS_INPUT = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "since": {
            "type": "string",
            "description": "Relative window (2h, 3d, 1w) or an ISO-8601 timestamp. Default: all retained.",
        },
        "event": {
            "type": "string",
            # DERIVED from models.KNOWN_EVENTS (audit 2026-07-15 Q-1): the old
            # hand-typed list was stale within a day of shipping — 7 real event
            # types (job_resurrected among them) simply weren't advertised, so
            # an agent debugging a resurrected job was told the filter value
            # didn't exist. KNOWN_EVENTS itself is completeness-tested against
            # every emit site in the source (AST sweep), closing the loop.
            "description": (
                "Filter to one event type. Known types: "
                + ", ".join(sorted(KNOWN_EVENTS))
                + ". Hook-ingested events may carry custom names beyond these."
            ),
        },
        "job_id": {"type": "integer", "description": "Only events for this job."},
        "project": {"type": "string", "description": "Only events for this project."},
        "source": {
            "type": "string",
            # broker-emitted rows + every EventIngest source the broker accepts.
            # The old ["broker","worker"] enum FORBADE filtering to hook/mcp
            # events even though the broker records and filters them fine.
            "enum": ["broker", "worker", "hook", "mcp"],
            "description": "Which side emitted the event.",
        },
        "limit": {
            "type": "integer",
            "default": _EVENTS_LIMIT_DEFAULT,
            "minimum": 1,
            "maximum": _EVENTS_LIMIT_MAX,
            "description": (
                f"Max rows, newest-last (1..{_EVENTS_LIMIT_MAX}). Narrow with since, "
                "event or job_id rather than raising it."
            ),
        },
    },
}
