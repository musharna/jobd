"""events.jsonl emission and `since=` filter parsing."""

from __future__ import annotations

import json
import logging
import re
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from jobd import events as _events
from jobd.broker.constants import _SINCE_RELATIVE_RE
from jobd.metrics import EVENTS_TOTAL
from jobd.models import KNOWN_EVENTS
from jobd.timewindow import relative_window

log = logging.getLogger("jobd")

# Held from the `ts` stamp to the end of the append; see _emit_event.
_stamp_and_append_lock = threading.Lock()


def _parse_since(s: str) -> datetime:
    """Parse '24h'/'7d'/'2w' relative or ISO-8601 absolute → cutoff datetime (UTC).

    Events with ts >= cutoff are included. A relative window is bounded by
    jobd.timewindow.relative_window, as in the CLI and the MCP tools.
    """
    s = s.strip()
    m = _SINCE_RELATIVE_RE.match(s)
    if m:
        now = datetime.now(UTC)
        try:
            return now - relative_window(m.group(1), m.group(2), now)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"invalid since={s!r}: {e}") from e
    # Python ≥3.11 fromisoformat accepts trailing Z, but be defensive on older
    # variants by normalising it explicitly.
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"invalid since={s!r}: {e}") from e
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


# One UTF-16 code unit of a surrogate pair, standing alone once pairs are joined.
_LONE_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _joined(s: str) -> str:
    """`s` with each high/low surrogate pair joined into the character it spells."""
    return s.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "surrogatepass")


def _as_text(s: str) -> str:
    return _LONE_SURROGATE.sub("\N{REPLACEMENT CHARACTER}", _joined(s))


def _as_key(s: str) -> str:
    # Not U+FFFD: "a\ud800" and "a\udc00" would become one key and one entry
    # would be lost. The escape text keeps distinct keys distinct.
    return _LONE_SURROGATE.sub(lambda m: f"\\u{ord(m.group()):04x}", _joined(s))


def _as_valid_text(envelope: dict) -> dict:
    """`envelope` (a row before its `ts`), with only text a UTF-8 reader can return.

    A lone surrogate in text the broker writes itself (a file name that is not
    UTF-8, which Python decodes to U+DC80..U+DCFF; POST /events refuses one at
    ingest) was written to events.jsonl as a ``\\udcff`` escape and read back
    as the surrogate, which no UTF-8 response can carry: ``GET /events`` failed
    on the row, and now skips it. Only the bad characters change: in a value each becomes U+FFFD, as
    `jobd.events` already shows bytes that are not UTF-8; in a dict key it
    becomes its escape text (``\\ud800``, six characters), so two keys that
    differ only there stay two entries. A high/low pair joins into the one
    character it spells. A repaired key equal to one already in its dict (a
    key that was itself the escape text) keeps the first entry, with a warning.
    The envelope is returned as is when it is clean.
    """
    try:
        json.dumps(envelope, default=str, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        return _repaired(envelope, envelope.get("event"))
    return envelope


def _repaired(v: Any, event: object) -> Any:
    """`v` as `json.dumps(v, default=str)` would write it, with text repaired."""
    if isinstance(v, str):
        return _as_text(v)
    if isinstance(v, dict):
        out: dict = {}
        for k, x in v.items():
            key = _as_key(k) if isinstance(k, str) else k
            if key in out:
                log.warning(
                    "event %r: payload key %r is written as %r, which an earlier key "
                    "already holds; dropped",
                    event,
                    k,
                    key,
                )
                continue
            out[key] = _repaired(x, event)
        return out
    if isinstance(v, list | tuple):
        return [_repaired(x, event) for x in v]
    if v is None or isinstance(v, bool | int | float):
        return v
    return _as_text(str(v))  # what default=str would have written


def _emit_event(
    logs_dir: Path,
    event: str,
    /,
    *,
    source: str,
    job_id: int | None = None,
    project: str | None = None,
    **payload,
) -> None:
    """Append a single schema-v2 JSON line to logs_dir/events.jsonl.

    Schema: {ts, source, event, job_id, project, payload}.
    Best-effort: errors are logged at WARNING and swallowed so observability
    never breaks broker liveness.

    For the broker's own events, whose payload keys are written in the code.
    `logs_dir` and `event` are positional-only so that `**payload` can carry a
    key of either name. A payload whose keys come from a request goes to
    `_emit_payload` as one dict instead, never through `**`.
    """
    _emit_payload(logs_dir, event, source=source, job_id=job_id, project=project, payload=payload)


def _emit_payload(
    logs_dir: Path,
    event: str,
    *,
    source: str,
    job_id: int | None,
    project: str | None,
    payload: dict[str, Any],
) -> None:
    """`_emit_event` with the payload passed as one dict.

    POST /events forwards a caller's payload here. Its keys are the caller's,
    so they are never spread into this call's keyword arguments: a key cannot
    name a parameter (a `logs_dir` key used to collide with the parameter, an
    uncaught 500), and nothing from the request reaches the path the row is
    written to.
    """
    # M-3: mirror every event to a Prometheus Counter for rate-based alerting.
    # Guarded like the jsonl append below — observability never breaks liveness.
    # The label is allowlisted (audit 2026-07-15 Sec-A): `event` arrives
    # free-form from POST /events (hooks name their own events), and every
    # distinct label value is a PERMANENT time series in the in-process
    # registry — unbounded names would let any token holder (or a buggy hook
    # loop) grow the broker's memory and the /metrics scrape body without
    # limit. Unknown names all share one bucket; events.jsonl keeps the real
    # name at full fidelity.
    try:
        label = event if event in KNOWN_EVENTS else "other"
        EVENTS_TOTAL.labels(event=label, source=source).inc()
    except Exception as e:  # pragma: no cover - defensive
        log.warning("event metric inc failed (%s): %s", event, e)

    try:
        envelope = _as_valid_text(
            {
                "source": source,
                "event": event,
                "job_id": job_id,
                "project": project,
                "payload": payload,
            }
        )
        # Stamp and append under one lock: `read_events` stops at the first row
        # older than its `since` cutoff, which is sound only if file order is ts
        # order. Stamped before the append's own lock, a concurrent emit could
        # stamp later and land first, hiding this row behind it.
        with _stamp_and_append_lock:
            row = {"ts": datetime.now(UTC).isoformat(), **envelope}
            _events.append_event(logs_dir, row)
    except Exception as e:
        # The row is lost, so the log line is the only record of whose history
        # is missing it: name the job, not just the event.
        log.warning("event emit failed (%s): job_id=%s: %s", event, job_id, e)
