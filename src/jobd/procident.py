"""Identify a process jobd did not start (docs/adoption.md).

A PID alone does not name a process: the kernel recycles it. The pair
(pid, start time) does. The start time is `/proc/<pid>/stat` field 22 — clock
ticks since boot, fixed for the life of the process. Shared by the CLI (which
reads it when the user says `job adopt --pid N`) and the worker (which compares
it before watching or signalling that PID).

Linux only: there is no `/proc/<pid>/stat` elsewhere, and saying so beats
guessing at an equivalent.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

_PROC = Path("/proc")

# Heartbeat tag a worker carries when it can watch an adopted process. The
# broker refuses `/adopt` onto a worker without it: a worker that predates
# adoption would never report the job in flight, and the user would be told
# "running" about something nobody is watching.
ADOPT_WORKER_TAG = "jobd-adopt"


class AdoptUnsupported(RuntimeError):
    """This platform cannot identify a foreign process the way adoption needs."""


@dataclass(frozen=True)
class ProcStat:
    start_ticks: int
    state: str  # one letter; "Z" = exited but not yet reaped by its parent


def _require_linux() -> None:
    if not sys.platform.startswith("linux"):
        raise AdoptUnsupported(
            f"process adoption needs Linux /proc; this platform is {sys.platform!r}"
        )


def parse_stat(text: str) -> ProcStat:
    """Parse the contents of `/proc/<pid>/stat`.

    Field 2 (comm) is parenthesised and may itself contain spaces and `)`, so
    split on the LAST `)`; what follows is field 3 onward, space-separated.
    """
    head, sep, tail = text.rpartition(")")
    fields = tail.split()
    if not sep or len(fields) < 20:
        raise ValueError(f"unparseable /proc stat line: {text[:120]!r}")
    return ProcStat(start_ticks=int(fields[19]), state=fields[0])


def read_stat(pid: int) -> ProcStat | None:
    """The process's stat, or None when no such PID exists."""
    _require_linux()
    try:
        raw = (_PROC / str(pid) / "stat").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return None
    # comm (field 2) is whatever 15 bytes the process named itself, UTF-8 or
    # not. Only the ASCII fields after its closing `)` are used, and no
    # replacement character is a `)`, so replacing undecodable bytes is exact.
    return parse_stat(raw.decode("utf-8", "replace"))


def is_same_live_process(pid: int, start_ticks: int) -> bool:
    """True iff `pid` exists, started at `start_ticks`, and has not exited."""
    st = read_stat(pid)
    return st is not None and st.start_ticks == start_ticks and st.state != "Z"


def read_owner_uid(pid: int) -> int:
    return os.stat(_PROC / str(pid)).st_uid


@dataclass(frozen=True)
class ProcIdentity:
    pid: int
    start_ticks: int
    cmd: list[str]
    cwd: str


def _exited_mid_read(pid: int) -> ProcessLookupError:
    return ProcessLookupError(f"pid {pid} exited while it was being read")


def _read_tgid(pid: int) -> int:
    """The thread-group (process) id `/proc/<pid>` belongs to. `/proc/<tid>`
    of a thread answers like a process does, so this is how the two differ."""
    text = (_PROC / str(pid) / "status").read_bytes().decode("utf-8", "replace")
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key == "Tgid":
            return int(value)
    raise ValueError(f"unparseable /proc/{pid}/status: no Tgid line")


def _confirm_unchanged(pid: int, st: ProcStat) -> None:
    """Raise unless `pid` still names the live process `st` was read from, so
    nothing read in between came from a process that replaced it."""
    now = read_stat(pid)
    if now is None or now.state == "Z" or now.start_ticks != st.start_ticks:
        raise _exited_mid_read(pid)


def read_identity(pid: int) -> ProcIdentity:
    """Everything `job adopt` records about a PID. Raises with the reason when
    the process cannot be adopted; never returns a partial identity.

    ProcessLookupError: no such process, a zombie, or one that exited (or whose
    PID was reused) while its files were being read. ValueError: a thread id,
    or no command line (a kernel thread). PermissionError: another user's
    process. `cmd` and `cwd` are labels for display and project lookup; bytes
    that are not UTF-8 read as U+FFFD, so both can always be sent as JSON.
    """
    st = read_stat(pid)
    if st is None:
        raise ProcessLookupError(f"no such process: pid {pid}")
    if st.state == "Z":
        raise ProcessLookupError(f"pid {pid} has already exited (zombie)")
    proc = _PROC / str(pid)
    try:
        tgid = _read_tgid(pid)
        raw = (proc / "cmdline").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        raise _exited_mid_read(pid) from None
    if tgid != pid:
        raise ValueError(
            f"pid {pid} is a thread of process {tgid}, not a process; adopt pid {tgid}"
        )
    cmd = [a.decode("utf-8", "replace") for a in raw.split(b"\0") if a]
    if not cmd:
        # A process that exited after the first look also reads as empty.
        _confirm_unchanged(pid, st)
        raise ValueError(f"pid {pid} has no command line (a kernel thread?); refusing to adopt")
    # PermissionError here means the process belongs to another user — which the
    # worker would refuse anyway (adopt_uid_mismatch). Let it propagate.
    try:
        cwd = os.readlink(os.fsencode(proc / "cwd")).decode("utf-8", "replace")
    except (FileNotFoundError, ProcessLookupError):
        raise _exited_mid_read(pid) from None
    _confirm_unchanged(pid, st)
    return ProcIdentity(pid=pid, start_ticks=st.start_ticks, cmd=cmd, cwd=cwd)
