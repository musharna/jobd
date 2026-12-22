"""Map broker BrokerRefusal exceptions to structured tool-result errors.

Each entry: (status_code, regex on detail) → (kind, hint).
Order matters — first match wins.
"""

from __future__ import annotations

import json
import re

from jobd.client import BrokerRefusal

# Regexes are matched against the broker's REAL detail strings (app.py /submit
# validation + matcher.cwd_routability) — audit 2026-07-05 A7 found the old
# "unknown parent job" / "no eligible worker" rules matched nothing the broker
# ever emits, while the actual mount-root hard-fails fell through to "unknown".
# A hint is either one string, or a {resource: hint} dict for statuses whose
# meaning depends on what the tool acts on — a 404 from jobd_worker_delete is a
# missing WORKER, and telling an agent to look for it with jobd_list (a job
# listing) was wrong (audit 2026-09-22 L12). Every dict must cover RESOURCES.
#
# A detail-specific rule is anchored at the start (\A) because the broker
# ECHOES caller text: "invalid since='cwd x is under /mnt/c/'" from /events, a
# cwd in the cwd refusals. An unanchored search let a phrase the agent typed
# pick the kind (review 2026-12-15), and `cwd .* is under` rescanned to the end
# of the detail from every "cwd " in it, so a long echoed value made one call
# quadratic. Every message these rules exist for starts with its phrase.
RESOURCES = ("job", "worker")

_RULES: list[tuple[int, re.Pattern, str, str | dict[str, str]]] = [
    (
        400,
        re.compile(r"\Acwd .* is under /mnt/[a-z]/", re.I),
        "cwd_outside_mount_roots",
        "Pass host=<the machine whose Windows drive holds it> (a top-level jobd_submit "
        "argument), or move cwd off that drive.",
    ),
    (
        400,
        # matcher.cwd_routability: "cwd '…' is under no mount_root of
        # host_pin='…'" / "cwd '…' is under no known worker's mount_roots".
        re.compile(r"\Acwd .* is under no (mount_root|known worker)", re.I),
        "cwd_outside_mount_roots",
        "No worker advertises a mount root covering this cwd. Pass host=<a host "
        "that has it> (top-level jobd_submit argument), or stage the data under a "
        "shared path.",
    ),
    (
        400,
        # app.py /submit: "depends_on refers to missing job: N".
        re.compile(r"\Adepends_on refers to missing job", re.I),
        "unknown_parent",
        "Verify the parent job_id with jobd_status before depending on it.",
    ),
    (
        400,
        # app.py /submit: "depends_on parent N is already <state> (a
        # failed-side terminal)".
        re.compile(r"\Adepends_on parent \d+ is already", re.I),
        "parent_failed",
        "The parent already reached a failed-side terminal state. Resubmit the "
        "parent, or pass depends_on_any_exit=true to proceed on any exit.",
    ),
    (
        400,
        re.compile(r"required|missing|invalid|must be", re.I),
        "invalid_submit",
        "Broker rejected the request. Read the message for the missing/invalid field.",
    ),
    # Catch-all for a 400 none of the specific rules above recognise. Without this a
    # broker validation message we have not seen before degrades an agent to
    # kind="unknown" — which is exactly the hole the 401/403/422 gap left.
    (
        400,
        re.compile(r".*"),
        "bad_request",
        "The broker rejected the request as invalid. The message says why; fix the "
        "arguments rather than retrying them unchanged.",
    ),
    (
        404,
        # broker/submit.py: "unknown profile: X" — jobd_submit's extra.profile names
        # no profile the broker loaded. The catch-all's job hint sent the agent to
        # jobd_list for a missing JOB id (review 2026-12-15).
        re.compile(r"\Aunknown profile: "),
        "not_found",
        "No profile by that name is defined on the broker (its profiles.yaml). Check "
        "the spelling of extra.profile, or drop it and set the resources it would "
        "have supplied (vram_gb, gpu, needs) directly.",
    ),
    (
        404,
        re.compile(r".*"),
        "not_found",
        {
            "job": "Job id does not exist. List recent jobs with jobd_list.",
            "worker": "No worker is registered under that host. List them with jobd_workers.",
        },
    ),
    (
        409,
        # routes/jobs.py preempt: "job N is not preemptible (submit with
        # --preemptible ...)". The job is running; the catch-all called it
        # possibly terminal, and no retry can ever succeed (review 2026-12-15).
        re.compile(r"\Ajob \d+ is not preemptible\b"),
        "conflict",
        "The job was submitted without preemptible=true, so it cannot be preempted; "
        "retrying will not fix it. Stop it with jobd_cancel instead, and pass "
        "preemptible=true on future submits that should yield.",
    ),
    (
        409,
        # routes/jobs.py preempt: "job N is <state> — preempt only applies to
        # running/assigned jobs". <state> is as often queued as terminal.
        re.compile(r"\Ajob \d+ is \w+ — preempt only applies to running/assigned jobs"),
        "conflict",
        "Preempt applies only to a running or assigned job; this one is queued or "
        "already finished (the message names its state). Cancel a queued job with "
        "jobd_cancel; a finished one needs nothing.",
    ),
    (
        409,
        re.compile(r".*"),
        "conflict",
        {
            "job": "State conflict — the job may already be terminal.",
            "worker": "The worker is still online. Stop its process (or wait for the "
            "heartbeat sweeper to mark it offline), then retry; jobd_workers shows its state.",
        },
    ),
    # --- Transport/auth/validation statuses. -------------------------------------
    # These are status-level, not detail-level: the broker's message is not worth
    # regexing, and an agent that gets kind="unknown" here has nothing to act on.
    # 401/403/422 previously fell straight through to the "unknown" fallback (audit
    # 2026-07-12), so an LLM holding a bad token was told only "Unmapped broker 401".
    (
        401,
        re.compile(r".*"),
        "auth_failed",
        "The broker rejected the bearer token. JOBD_API_TOKEN is unset, wrong, or "
        "stale — check the env of the MCP server process (not the shell you launched "
        "it from). This is a configuration problem; retrying will not fix it.",
    ),
    (
        403,
        re.compile(r".*"),
        "forbidden",
        "The broker's tailnet ACL rejected this request's source IP. The MCP server "
        "must reach the broker over Tailscale (100.64.0.0/10) or loopback — not over "
        "the LAN or a docker bridge. Retrying will not fix it.",
    ),
    (
        422,
        re.compile(r".*"),
        "invalid_arguments",
        "The broker rejected the request body as malformed — a tool argument has the "
        "wrong type or an unknown field. Re-read the tool's input schema; the message "
        "names the offending field. Retrying the same arguments will not fix it.",
    ),
]

# Statuses the client can raise as a BrokerRefusal (any 4xx; see JobdClient._request)
# that we accept as legitimately unmapped. Everything else MUST resolve to a real kind.
#
# This is the deny-list pattern that fixed the /submit field drift: coverage is
# DERIVED and the exceptions are named, so adding a new broker status without mapping
# it FAILS a test rather than silently degrading an agent to kind="unknown". Forgetting
# is what fails. See tests/mcp/test_error_model.py.
_DELIBERATELY_UNMAPPED: dict[int, str] = {
    405: "method not allowed — a client bug, not something an agent can act on",
    413: "payload too large — only reachable via /log, which no MCP tool calls",
    429: "not emitted: the broker has no rate limiter today",
}


def map_broker_refusal(e: BrokerRefusal, *, resource: str = "job") -> dict:
    """Return {kind, message, hint} for a BrokerRefusal.

    `resource` names what the calling tool's ids refer to (server._TOOLS).
    """
    if resource not in RESOURCES:
        raise ValueError(f"unknown resource {resource!r}; expected one of {RESOURCES}")
    detail = e.detail or ""
    # A REAL FastAPI 422 carries `detail` as a list of error dicts, not a
    # string — regex.search() then raises TypeError, so a malformed tool body
    # crashed this mapper instead of returning kind="invalid_arguments".
    # Found by the first run of the real-broker contract test (audit
    # 2026-07-15 T-LOW-5): the synthetic tests had only ever fed it strings.
    if not isinstance(detail, str):
        detail = json.dumps(detail)
    for status, regex, kind, hint in _RULES:
        if e.status_code == status and regex.search(detail):
            text = hint[resource] if isinstance(hint, dict) else hint
            return {"kind": kind, "message": detail, "hint": text}
    return {
        "kind": "unknown",
        "message": detail,
        "hint": f"Unmapped broker {e.status_code}: {detail[:120]}",
    }
