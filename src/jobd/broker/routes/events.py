"""Observability ingest/read: POST+GET /events.

Stage-3 split (backlog 2026-07-15): endpoint bodies are VERBATIM from
app.py's build_app — build_router unpacks BrokerDeps into the same local
names the closures always captured, so the move is byte-identical at the
body level and the whole suite passes unchanged.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from fastapi import APIRouter, Response
from fastapi.exceptions import RequestValidationError

from jobd import events as _events
from jobd.broker.context import BrokerDeps
from jobd.broker.events import _emit_payload, _parse_since
from jobd.broker.projects import projects_mutation_lock
from jobd.broker.routes.strict import StrictJSONRoute
from jobd.config import canonical_project_name
from jobd.models import EventIngest, Int64

log = logging.getLogger("jobd")

# One UTF-16 surrogate code point. JSON's `\uXXXX` escape can spell one on its
# own, Python's decoder keeps it, and it has no UTF-8 encoding, so a response
# that carries one cannot be written. Pydantic refuses it in a `str` field
# (`string_unicode`); the free-form `payload` is `Any` and is not checked.
_SURROGATE = re.compile("[\ud800-\udfff]")


def _lone_surrogate_loc(value: Any) -> tuple[str | int, ...] | None:
    """Location of the first string in a decoded JSON value, key or value,
    that holds a lone surrogate; None when every string is valid Unicode.

    Iterative, so a payload nested as deep as the JSON decoder allows cannot
    exhaust the stack. A key in the location has its surrogates written as
    `\\uXXXX`, so the location can itself be sent back in a response.
    """
    stack: list[tuple[tuple[str | int, ...], Any]] = [((), value)]
    while stack:
        loc, v = stack.pop()
        if isinstance(v, str):
            if _SURROGATE.search(v):
                return loc
        elif isinstance(v, dict):
            children: list[tuple[tuple[str | int, ...], Any]] = []
            for k, item in v.items():
                if _SURROGATE.search(k):
                    return (*loc, k.encode("utf-8", "backslashreplace").decode("utf-8"))
                children.append(((*loc, k), item))
            stack.extend(reversed(children))
        elif isinstance(v, list):
            stack.extend(reversed([((*loc, i), item) for i, item in enumerate(v)]))
    return None


def build_router(deps: BrokerDeps) -> APIRouter:
    router = APIRouter(route_class=StrictJSONRoute)
    logs_dir = deps.logs_dir
    state = deps.state

    @router.post("/events", status_code=204)
    def ingest_event(body: EventIngest):
        """Generic audit-event ingester for non-broker sources.

        Source is allowlisted to {worker, hook, mcp} by the Pydantic Literal —
        `source="broker"` yields 422, preserving the single-writer property for
        broker-emitted events. Broker stamps `ts` server-side via _emit_event.

        A payload string (key or value) holding a lone UTF-16 surrogate is
        refused with the same 422 `string_unicode` error Pydantic gives the
        typed fields: written, it made every later GET /events a 500.
        """
        bad = _lone_surrogate_loc(body.payload)
        if bad is not None:
            raise RequestValidationError(
                [
                    {
                        "type": "string_unicode",
                        "loc": ("body", "payload", *bad),
                        "msg": "Input should be a valid string: a lone UTF-16 surrogate "
                        "has no UTF-8 encoding",
                    }
                ]
            )
        _emit_payload(
            logs_dir,
            body.event,
            source=body.source,
            job_id=body.job_id,
            project=body.project,
            payload=body.payload,
        )
        return Response(status_code=204)

    @router.get("/events")
    def get_events(
        since: str | None = None,
        project: str | None = None,
        event: str | None = None,
        job_id: Int64 | None = None,
        source: str | None = None,
        limit: Int64 = 1000,
    ):
        """Return filtered event-stream rows from events.jsonl (newest-last).

        Filters: since (relative `Nh|Nd|Nw` or ISO-8601), project, event,
        job_id, source. limit defaults to 1000, clamped to [1, 10000].

        Rows missing the `source` field (legacy pre-schema-v2) are skipped
        silently with a per-request INFO log. Malformed JSON lines and rows
        with unparseable `ts` are skipped defensively, as are rows that cannot
        be sent (a string holding a lone surrogate; one WARNING per request
        counts them) or filtered (a `project` that is not a string): one bad
        row costs that row, never the page.
        """
        limit = max(1, min(10000, int(limit)))
        cutoff = _parse_since(since) if since else None
        # Broker-emitted rows carry the CANONICAL project (submit folds the
        # typed spelling onto the registered one), so the filter folds too, or
        # a query for `Project_A` finds nothing written after the fold landed
        # (audit 2026-09-02 C-1). The typed spelling is kept as well: rows
        # ingested by hooks/workers may carry whatever the caller sent.
        project_names: set[str] | None = None
        if project is not None:
            # Under the writers' lock: the fold iterates `state["projects"]`,
            # which POST /projects/{name} inserts into under this lock, and an
            # insert landing mid-iteration raised "dictionary changed size
            # during iteration", a 500.
            with projects_mutation_lock:
                canonical = canonical_project_name(state["projects"], project)
            project_names = {project, canonical}

        def _match(row: dict) -> bool:
            # Rows missing `source` are legacy (pre-schema-v2) — excluded, same
            # as before. The reverse-reader handles the ts/cutoff early-stop.
            if "source" not in row:
                return False
            # Only a string can be a project name; anything else (a list from a
            # foreign writer or a hand edit) is unhashable, and `in` raised.
            # Read only when filtering: an unfiltered read must not index a row
            # here, before the reader's later checks have seen it.
            if project_names is not None:
                row_project = row.get("project")
                if not (isinstance(row_project, str) and row_project in project_names):
                    return False
            if event is not None and row.get("event") != event:
                return False
            if job_id is not None and row.get("job_id") != job_id:
                return False
            if source is not None and row.get("source") != source:  # noqa: SIM103 — parallel guard-clause filter
                return False
            return True

        rows = _events.read_events(logs_dir, match=_match, cutoff=cutoff, limit=limit)
        # One walk of the whole page in the common case, not one call per row.
        if _lone_surrogate_loc(rows) is None:
            return rows
        # A row JSON cannot carry. Read again, skipping such rows one by one,
        # so each costs only itself and not a place in `limit`.
        unsendable = 0

        def _match_sendable(row: dict) -> bool:
            nonlocal unsendable
            if not _match(row):
                return False
            if _lone_surrogate_loc(row) is not None:
                unsendable += 1
                return False
            return True

        rows = _events.read_events(logs_dir, match=_match_sendable, cutoff=cutoff, limit=limit)
        log.warning(
            "GET /events skipped %d matching row(s) of events.jsonl holding a string "
            "that is not valid Unicode (a lone surrogate): JSON cannot carry them",
            unsendable,
        )
        return rows

    return router
