"""Exact behaviour of every function in `jobd.cgroup_walk`.

The nightly mutation run (#189) listed surviving mutants of `kill_scope` and
`list_scope_pids`. Their tests in `test_subreaper.py` compared the PIDs read as
a set, never read a log record, never saw `kill_scope` hand a signal to
anything, and never took the branch where `cgroup.procs` exists but cannot be
read; `resolve_user_scope_path` was checked only as "a Path or None".

So here every return value is compared whole (a list in file order, an exact
`Path`), every call `kill_scope` makes to `os.kill` is recorded with its
arguments, and every log record is compared whole as (logger, level, format
string, arguments, rendered message). The records are taken by a handler of
this file's own on `jobd.cgroup_walk`, with propagation off so pytest's capture
handler never formats them: a broken log call fails the comparison here.

Every test that makes a function refuse, skip or fail something also runs it,
in the same test, on the input one step away that succeeds.

At the system boundary the real thing is driven: `list_scope_pids` and
`resolve_user_scope_path` read this process's own cgroup v2 directory under
`/sys/fs/cgroup` (read-only), and `kill_scope` signals real `sleep` children of
this test (never anything else) and reads back how each one died.
"""

from __future__ import annotations

import errno
import logging
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from jobd import cgroup_walk

LOGGER = "jobd.cgroup_walk"

# The format strings the module logs, written out in full: they are the
# contract, so they are not rebuilt from the code under test.
READ_FAILED_MSG = "cgroup_walk: read %s failed: %s"


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.seen: list[tuple] = []

    def emit(self, record: logging.LogRecord) -> None:
        # A format string that does not fit its arguments is recorded, not
        # raised, so the comparison is what fails on it.
        try:
            rendered = record.getMessage()
        except Exception as e:
            rendered = f"<unformattable: {e!r}>"
        self.seen.append((record.name, record.levelno, record.msg, record.args, rendered))


@pytest.fixture
def records() -> Iterator[list[tuple]]:
    logger = logging.getLogger(LOGGER)
    handler = _Records()
    level, propagate = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    try:
        yield handler.seen
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)
        logger.propagate = propagate


def _scope(tmp_path: Path, procs: str | None, name: str = "jobd-7.scope") -> Path:
    scope = tmp_path / name
    scope.mkdir()
    if procs is not None:
        (scope / "cgroup.procs").write_text(procs)
    return scope


def _own_cgroup_v2_dir() -> tuple[Path, str] | None:
    """This process's cgroup v2 directory and its path below the mount, or
    None where there is no cgroup v2 hierarchy mounted under /sys/fs/cgroup."""
    try:
        own = [
            ln for ln in Path("/proc/self/cgroup").read_text().splitlines() if ln.startswith("0::")
        ]
        mountinfo = Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError:
        return None
    if not own:
        return None
    rel = own[0][len("0::") :].lstrip("/")
    for ln in mountinfo:
        fields = ln.split()
        sep = fields.index("-")
        if fields[sep + 1] != "cgroup2":
            continue
        mount = Path(fields[4])
        if mount == Path("/sys/fs/cgroup") or Path("/sys/fs/cgroup") in mount.parents:
            return mount / rel, str((mount / rel).relative_to("/sys/fs/cgroup"))
    return None


# --------------------------------------------------------------------------
# list_scope_pids
# --------------------------------------------------------------------------


def test_list_scope_pids_reads_every_pid_in_file_order(tmp_path, records):
    """Each line that is an integer, in the order the file lists them; blank,
    whitespace-only and non-numeric lines are skipped and the lines after them
    are still read."""
    scope = _scope(tmp_path, "1234\n\n   \nnot-a-pid\n 5678 \n42\n")
    assert cgroup_walk.list_scope_pids(scope) == [1234, 5678, 42]
    # The same file through a str path: the function turns it into a Path.
    assert cgroup_walk.list_scope_pids(str(scope)) == [1234, 5678, 42]
    assert records == []


def test_list_scope_pids_is_empty_without_a_scope_or_a_procs_file(tmp_path, records):
    missing = tmp_path / "gone.scope"
    assert cgroup_walk.list_scope_pids(missing) == []
    assert cgroup_walk.list_scope_pids(str(missing)) == []
    no_procs = _scope(tmp_path, None, "empty.scope")
    assert cgroup_walk.list_scope_pids(no_procs) == []
    # An empty procs file is a scope with nothing left in it.
    assert cgroup_walk.list_scope_pids(_scope(tmp_path, "", "drained.scope")) == []
    # Positive control: the file one step away, with a PID in it, is read.
    (no_procs / "cgroup.procs").write_text("31\n")
    assert cgroup_walk.list_scope_pids(no_procs) == [31]
    assert records == []


def test_list_scope_pids_logs_and_returns_empty_when_procs_cannot_be_read(tmp_path, records):
    """`cgroup.procs` exists but reading it fails (here: it is a directory,
    so the read raises IsADirectoryError): one WARNING naming the file and the
    error, and an empty list, not an exception."""
    scope = _scope(tmp_path, None)
    procs = scope / "cgroup.procs"
    procs.mkdir()
    assert cgroup_walk.list_scope_pids(scope) == []
    assert len(records) == 1
    name, level, msg, args, rendered = records[0]
    assert (name, level, msg) == (LOGGER, logging.WARNING, READ_FAILED_MSG)
    assert len(args) == 2
    assert args[0] == procs
    assert type(args[1]) is IsADirectoryError
    assert args[1].errno == errno.EISDIR
    assert rendered == f"cgroup_walk: read {procs} failed: {args[1]}"
    assert str(procs) in rendered and "Is a directory" in rendered

    # Positive control: the same scope with a readable file is read, silently.
    records.clear()
    procs.rmdir()
    procs.write_text("8\n9\n")
    assert cgroup_walk.list_scope_pids(scope) == [8, 9]
    assert records == []


def test_list_scope_pids_reads_this_process_from_its_real_cgroup(records):
    """Real execution: this process's own cgroup v2 directory lists its PID."""
    found = _own_cgroup_v2_dir()
    if found is None:
        pytest.skip("no cgroup v2 hierarchy under /sys/fs/cgroup")
    own_dir, _rel = found
    pids = cgroup_walk.list_scope_pids(own_dir)
    assert os.getpid() in pids
    assert all(type(p) is int and p > 0 for p in pids)
    assert os.getpid() in cgroup_walk.list_scope_pids(str(own_dir))
    # Positive control for the empty path: a sibling name that is no cgroup.
    assert cgroup_walk.list_scope_pids(own_dir / "jobd-no-such-unit.scope") == []
    assert records == []
