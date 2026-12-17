"""events.jsonl rotation + bounded reverse-read.

The broker appends one JSON line per event to ``logs_dir/events.jsonl`` (the
single write choke-point is ``app._emit_event``). Two robustness concerns at
scale, both handled here:

1. **Unbounded growth.** When the live file crosses ``max_bytes`` it is rotated
   to ``events.jsonl.1`` (one backup, overwriting any prior one), so a fresh
   file starts. Retention is therefore ~2x ``max_bytes``: the backup (at least
   ``max_bytes`` when it was rotated) plus the current file (under
   ``max_bytes`` plus one row). Override the threshold with
   ``JOBD_EVENTS_MAX_BYTES``.

2. **Full-file scan per query.** ``read_events`` reads newest→oldest (live file
   then the rotated backup) and, when a ``since`` cutoff is given, stops at the
   first row older than the cutoff. This is sound because the broker is a single
   process that stamps ``ts`` server-side at append time, so file order is ts
   order — once a backward scan crosses the cutoff, every earlier row is older.

Writes are serialized by a module lock so a concurrent rotate+append (FastAPI
runs sync endpoints in a threadpool) can't drop the file mid-rotation. A read
opens the live file under the same lock and notes which file is the backup
beside it; it reads the backup only if that same file is still the backup, so a
rotation during a read never hands the live rows over a second time.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

from jobd import strict_json

EVENTS_FILENAME = "events.jsonl"
ROTATED_FILENAME = "events.jsonl.1"
DEFAULT_MAX_BYTES = 50 * 1024 * 1024  # 50 MB

_write_lock = threading.Lock()


def max_bytes() -> int:
    """Rotation threshold in bytes. ``JOBD_EVENTS_MAX_BYTES`` overrides the
    50 MB default; a non-positive or unparseable value falls back to the
    default (fail-soft — observability config must not wedge the broker)."""
    raw = os.environ.get("JOBD_EVENTS_MAX_BYTES", "").strip()
    if raw:
        try:
            v = int(raw)
            if v > 0:
                return v
        except ValueError:
            pass
    return DEFAULT_MAX_BYTES


def _maybe_rotate(logs_dir: Path) -> None:
    """Move the live events file to the ``.1`` backup if it exceeds max_bytes.

    Caller must hold ``_write_lock``. ``os.replace`` is atomic and overwrites
    any existing backup. No-op if the live file is absent or under threshold.
    """
    live = logs_dir / EVENTS_FILENAME
    try:
        size = live.stat().st_size
    except FileNotFoundError:
        return
    if size < max_bytes():
        return
    os.replace(live, logs_dir / ROTATED_FILENAME)


def append_event(logs_dir: Path, row: dict) -> None:
    """Append one event row as a JSON line, rotating first if oversized.

    Serialized by ``_write_lock`` so a concurrent rotate+append can't race
    (check-size + os.replace + open-append must be atomic w.r.t. other writers).

    A file whose last line is torn (the process died, or the disk filled,
    mid-write) is ended with a newline first, so the torn line stays one
    unparseable line instead of swallowing this row into it.
    """
    data = (json.dumps(row, default=str) + "\n").encode("utf-8")
    with _write_lock:
        _maybe_rotate(logs_dir)
        with (logs_dir / EVENTS_FILENAME).open("a+b") as f:
            if f.seek(0, os.SEEK_END) > 0:
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    data = b"\n" + data
            f.write(data)


def _parse_ts(ts_raw: object) -> datetime | None:
    """Parse an event's ``ts`` to an aware UTC datetime, or None if absent/bad."""
    if not isinstance(ts_raw, str):
        return None
    try:
        ts = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return ts


def _iter_lines_reverse(path: Path, chunk_size: int = 65536) -> Iterator[str]:
    """Yield text lines from ``path`` newest(last)→oldest(first) without loading
    the whole file. See ``_iter_file_lines_reverse``.
    """
    with path.open("rb") as f:
        yield from _iter_file_lines_reverse(f, chunk_size)


def _iter_file_lines_reverse(f: BinaryIO, chunk_size: int = 65536) -> Iterator[str]:
    """Yield the non-empty lines of the open binary file ``f``, last first.

    Reads fixed-size chunks from the end and stitches lines that span chunk
    boundaries; handles files with or without a trailing newline. A line longer
    than a chunk is collected as a list of pieces and joined once, when its
    start is found, so the work is linear in the file size, not quadratic in the
    line's length.
    """
    f.seek(0, os.SEEK_END)
    pos = f.tell()
    # Pieces of the line not yet ended by an earlier newline, rightmost first.
    pending: list[bytes] = []
    while pos > 0:
        read = min(chunk_size, pos)
        pos -= read
        f.seek(pos)
        parts = f.read(read).split(b"\n")
        if len(parts) == 1:
            pending.append(parts[0])
            continue
        # The last part completes the pending line; parts[0] may continue in an
        # earlier chunk, so it starts the next pending line. The rest are
        # complete lines, newest-last.
        pending.append(parts[-1])
        for ln in (b"".join(reversed(pending)), *reversed(parts[1:-1])):
            if ln:
                yield ln.decode("utf-8", "replace")
        pending = [parts[0]]
    ln = b"".join(reversed(pending))
    if ln:
        yield ln.decode("utf-8", "replace")


_OPEN_MISSING = (FileNotFoundError, NotADirectoryError)


def _identity(st: os.stat_result) -> tuple[int, int, int, int]:
    # A rotated backup is never written again, so its inode, size and mtime
    # name it; the file a later rotation moves into its place differs in all.
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _open_live_and_note_backup(
    logs_dir: Path, stack: contextlib.ExitStack
) -> tuple[BinaryIO | None, tuple[int, int, int, int] | None]:
    """Open the live file and note the backup's identity, under ``_write_lock``.

    Under the writers' lock the pair is one rotation state: the live file
    cannot be caught between a rotation's ``os.replace`` and its re-creation,
    and the backup noted is the one that was beside this live file.
    """
    with _write_lock:
        try:
            live: BinaryIO | None = stack.enter_context((logs_dir / EVENTS_FILENAME).open("rb"))
        except _OPEN_MISSING:
            live = None
        try:
            backup_id = _identity((logs_dir / ROTATED_FILENAME).stat())
        except _OPEN_MISSING:
            backup_id = None
    return live, backup_id


def _open_backup_if_unrotated(
    logs_dir: Path,
    backup_id: tuple[int, int, int, int],
    stack: contextlib.ExitStack,
) -> BinaryIO | None:
    """Open the backup noted by ``_open_live_and_note_backup``, or None.

    None when it is gone, or when a rotation since has put another file there:
    that file is the live file the read has just gone through, and the backup
    it noted is gone. Reading on would return those rows twice.
    """
    try:
        f = stack.enter_context((logs_dir / ROTATED_FILENAME).open("rb"))
    except _OPEN_MISSING:
        return None
    return f if _identity(os.fstat(f.fileno())) == backup_id else None


def read_events(
    logs_dir: Path,
    *,
    match: Callable[[dict], bool],
    cutoff: datetime | None,
    limit: int,
) -> list[dict]:
    """Return up to ``limit`` matching event rows, newest-LAST.

    Reads the live file then the rotated backup, newest→oldest, applying
    ``match`` (project/event/job_id/source/legacy filters live in the caller's
    predicate). When ``cutoff`` is set, stops at the first row strictly older
    than it — safe because events are append-ordered by the broker's
    server-side ts. Rows with unparseable/missing ts under a cutoff are skipped
    and never used as the stop signal. Malformed JSON lines, NaN and Infinity
    included (jobd.strict_json), are skipped, as are lines that are JSON but
    not an object and lines the decoder cannot finish (an integer past
    Python's digit limit, nesting past the recursion limit): one bad line never
    fails the read. ``match`` only ever sees a dict. A ``limit`` below 1
    returns no rows. A rotation during the read never returns a row twice: the
    backup is read only if it is still the file that was the backup when the
    read began (if not, its rows are gone from disk and are not returned).

    Equivalent to the prior full-scan ``out[-limit:]`` for a single file, plus
    it merges the rotated backup so history that crossed a rotation isn't lost.
    """
    if limit < 1:
        return []
    collected: list[dict] = []

    def scan(f: BinaryIO) -> bool:
        """Collect from ``f``, newest first; True once the read is done."""
        for raw in _iter_file_lines_reverse(f):
            raw = raw.strip()
            if not raw:
                continue
            try:
                # Strict: a line holding NaN or Infinity (written before the
                # broker refused them at ingest) parses in Python but cannot be
                # sent back as JSON, so it is skipped like any malformed line.
                # JSONDecodeError is a ValueError.
                row = strict_json.decode_str(raw)
            except (ValueError, RecursionError):
                continue
            if not isinstance(row, dict):
                continue
            if cutoff is not None:
                ts = _parse_ts(row.get("ts"))
                if ts is None:
                    continue
                if ts < cutoff:
                    return True
            if match(row):
                collected.append(row)
                if len(collected) >= limit:
                    return True
        return False

    with contextlib.ExitStack() as stack:
        live, backup_id = _open_live_and_note_backup(logs_dir, stack)
        if (live is None or not scan(live)) and backup_id is not None:
            backup = _open_backup_if_unrotated(logs_dir, backup_id, stack)
            if backup is not None:
                scan(backup)
    collected.reverse()  # newest-last, matching the legacy endpoint's order
    return collected
