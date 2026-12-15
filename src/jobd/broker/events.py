"""events.jsonl emission and `since=` filter parsing."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from fastapi import HTTPException

from jobd import events as _events
from jobd.broker.constants import _SINCE_RELATIVE_RE
from jobd.metrics import EVENTS_TOTAL
from jobd.models import KNOWN_EVENTS
from jobd.timewindow import relative_window

log = logging.getLogger("jobd")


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


def _as_valid_text(row: dict) -> dict:
    """`row`, with each lone surrogate in its strings replaced by U+FFFD.

    A lone surrogate (from a POST /events body's ``"\\ud800"``, or a file name
    that is not UTF-8, which Python decodes to U+DC80..U+DCFF) is written to
    events.jsonl as a ``\\ud800`` escape and read back as the surrogate, which
    no UTF-8 response can carry: every ``GET /events`` reaching the row was a
    500. Only the bad characters are replaced, as `jobd.events` already does
    for bytes that are not UTF-8; a high/low pair still joins into the one
    character it reads back as. The row is returned as is when it is clean.
    """
    text = json.dumps(row, default=str, ensure_ascii=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        # A surrogate can only sit inside a JSON string, so replacing it
        # leaves the document well-formed.
        text = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
        return json.loads(text)
    return row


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

    `logs_dir` and `event` are positional-only so that `**payload` can carry a
    key of either name: POST /events forwards a caller's payload here, and a
    `logs_dir` key used to collide with the parameter (an uncaught 500).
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

    row = {
        "ts": datetime.now(UTC).isoformat(),
        "source": source,
        "event": event,
        "job_id": job_id,
        "project": project,
        "payload": payload,
    }
    try:
        _events.append_event(logs_dir, _as_valid_text(row))
    except Exception as e:
        log.warning("event emit failed (%s): %s", event, e)
