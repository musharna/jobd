"""Cgroup-walk: enumerate and reap PIDs in a per-job systemd scope.

Complements jobd.subreaper. Subreaper alone is insufficient because
PR_SET_CHILD_SUBREAPER does NOT propagate across `systemd-run --scope`
(verified 2026-05-18 OSS survey). Any PID still living in the per-job
scope cgroup after job completion is a zombie candidate; cgroup_walk
SIGKILLs it.

Concrete failure this defends against: the desktop orphan
inference_server (PPID=1, 21h51m old, GPU context still held) — the
launcher died, the inference_server detached past the worker's
subreaper window, and stayed parked under systemd-pid-1 forever.
"""

from __future__ import annotations

import errno
import logging
import os
import signal
from pathlib import Path

log = logging.getLogger("jobd.cgroup_walk")


# pid_t is a C int. A larger number is no PID, and os.kill() raises
# OverflowError (not OSError) on it.
_PID_T_MAX = 2**31 - 1


def _scan_scope(scope_path: Path | str) -> tuple[list[int], int]:
    """Read `cgroup.procs` in scope_path and in every cgroup below it.

    Returns (pids, hidden): the PIDs top-down (the scope first, then its
    children in name order), each once, and how many entries were `0`,
    which is how cgroup v2 lists a process outside the reader's PID
    namespace. A directory that is gone or is no directory is skipped
    silently (systemd removes an empty scope while it is being reaped); any
    other read failure is logged and skipped.
    """
    pids: list[int] = []
    seen: set[int] = set()
    hidden = 0

    def walk_error(e: OSError) -> None:
        # One cgroup that cannot be listed costs only its own subtree.
        if not isinstance(e, (FileNotFoundError, NotADirectoryError)):
            log.warning("cgroup_walk: read %s failed: %s", e.filename, e)

    for dirpath, dirnames, _files in os.walk(scope_path, onerror=walk_error):
        dirnames.sort()
        procs_file = Path(dirpath) / "cgroup.procs"
        try:
            raw = procs_file.read_text()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as e:
            # One unreadable cgroup does not hide the others.
            log.warning("cgroup_walk: read %s failed: %s", procs_file, e)
            continue
        for line in raw.splitlines():
            line = line.strip()
            # The kernel writes plain ASCII decimal. int() would also take
            # "-1", "+5", "1_0" and non-ASCII digits, and os.kill() reads a
            # PID of 0 or below as a process group: 0 is the caller's own.
            if not (line.isascii() and line.isdigit()):
                continue
            pid = int(line)
            if pid == 0:
                hidden += 1
            elif pid <= _PID_T_MAX and pid not in seen:
                seen.add(pid)
                pids.append(pid)
    return pids, hidden


def list_scope_pids(scope_path: Path | str) -> list[int]:
    """Return the PIDs currently living in the given scope cgroup.

    scope_path is the cgroup directory (containing `cgroup.procs`). The
    cgroups below it are read too, since a job's processes can sit in a
    child cgroup of its scope. PIDs come top-down (the scope's own first),
    each once. Returns [] if the path doesn't exist or has no procs file
    (job already cleaned up by systemd, or never had a scope wrap to begin
    with).

    Best-effort: malformed lines are skipped, as are `0` entries (processes
    outside this PID namespace, which cannot be named here); the file may
    race with systemd's own teardown; a read that fails for any other
    reason is logged and skipped.
    """
    return _scan_scope(scope_path)[0]


def kill_scope(scope_path: Path | str, sig: int = signal.SIGKILL) -> list[int]:
    """SIGKILL every PID still alive in the scope cgroup and the cgroups below it.

    Returns the list of PIDs we attempted to signal (whether the signal
    landed or ESRCH'd). Idempotent: re-running against an empty/already
    -reaped scope returns []. Defensive against races where the PID
    exited between read and kill (ESRCH is swallowed; EPERM is logged
    and counted). Processes the scope lists as `0` (outside this PID
    namespace) cannot be signalled from here: they are logged, not counted.
    """
    pids, hidden = _scan_scope(scope_path)
    if hidden:
        log.warning(
            "cgroup_walk: %d process(es) in %s or a cgroup below it are outside "
            "this PID namespace (listed as pid 0) and were not signalled",
            hidden,
            scope_path,
        )
    if not pids:
        return []
    attempted: list[int] = []
    for pid in pids:
        try:
            os.kill(pid, sig)
        except OSError as e:
            if e.errno == errno.ESRCH:
                # Already dead — fine, count it as reaped.
                pass
            elif e.errno == errno.EPERM:
                log.warning(
                    "cgroup_walk: EPERM signaling pid=%d in %s (not owned by this uid?)",
                    pid,
                    scope_path,
                )
            else:
                log.warning("cgroup_walk: kill(%d, %d) failed: %s", pid, sig, e)
        attempted.append(pid)
    return attempted


def scope_ram_bytes(scope_path: Path | str) -> int | None:
    """Memory held by the scope and the cgroups below it that the kernel cannot
    simply drop: anonymous and shared pages, plus what it has swapped out.

    File cache is left out: `memory.current` and `memory.peak` count it, so a
    job that only reads a large file would read as holding it. None when the
    scope is gone or its memory is not accounted (no memory controller). Any
    other read failure raises OSError, and a memory.stat without those counters
    KeyError: a figure missing a part would read as a small job.
    """
    scope = Path(scope_path)
    try:
        stat = (scope / "memory.stat").read_text()
    except OSError as e:
        # ENODEV: the cgroup was removed between the open and the read.
        if e.errno in (errno.ENOENT, errno.ENOTDIR, errno.ENODEV):
            return None
        raise
    held = {k: int(v) for k, v in (line.split() for line in stat.splitlines())}
    try:
        swapped = int((scope / "memory.swap.current").read_text())
    except OSError as e:
        # No such file on a kernel without swap accounting.
        if e.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ENODEV):
            raise
        swapped = 0
    return held["anon"] + held["shmem"] + swapped


# The longest file name Linux takes, in bytes; systemd's unit names stop
# there too (UNIT_NAME_MAX counts the terminating NUL).
_NAME_MAX = 255


def _is_one_entry(name: str) -> bool:
    if name in ("", ".", "..") or "/" in name or "\0" in name:
        return False
    try:
        return len(name.encode("utf-8", "surrogateescape")) <= _NAME_MAX
    except UnicodeEncodeError:
        return False


def resolve_user_scope_path(scope_unit: str) -> Path | None:
    """Best-effort: return the cgroup path for a user-mode transient
    scope unit (e.g. 'jobd-42.scope'). Returns None if we can't locate
    a candidate path (no cgroup v2 fs, no user-NNN.slice, etc).

    Raises ValueError if scope_unit is not a single directory entry (empty,
    `.`, `..`, holding `/` or NUL, or longer than 255 bytes): joined to a
    cgroup path, such a name would name that path's parent, a sibling, or a
    path outside /sys/fs/cgroup altogether, and kill_scope would signal what
    is there; one too long for a file name made the lookup raise OSError.

    cgroup v2 systemd-run --user scopes typically land at:
      /sys/fs/cgroup/user.slice/user-<UID>.slice/user@<UID>.service/
        app.slice/<scope_unit>
    """
    if not _is_one_entry(scope_unit):
        raise ValueError(f"{scope_unit!r} is not a scope unit name")
    base = Path("/sys/fs/cgroup")
    if not base.exists():
        return None
    uid = os.getuid()
    candidates = [
        base
        / "user.slice"
        / f"user-{uid}.slice"
        / f"user@{uid}.service"
        / "app.slice"
        / scope_unit,
        base / "user.slice" / f"user-{uid}.slice" / f"user@{uid}.service" / scope_unit,
        base / scope_unit,
    ]
    for c in candidates:
        if c.exists():
            return c
    return None
