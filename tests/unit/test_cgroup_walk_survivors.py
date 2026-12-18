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

At the system boundary the real thing is driven: `list_scope_pids` reads this
process's own cgroup v2 directory and `resolve_user_scope_path` finds a real
directory directly under `/sys/fs/cgroup` (both read-only), and `kill_scope` signals real `sleep` children of
this test (never anything else) and reads back how each one died.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import signal
import subprocess
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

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


# --------------------------------------------------------------------------
# kill_scope
# --------------------------------------------------------------------------

EPERM_MSG = "cgroup_walk: EPERM signaling pid=%d in %s (not owned by this uid?)"
KILL_FAILED_MSG = "cgroup_walk: kill(%d, %d) failed: %s"


class _FakeOs:
    """Stands in for the module's `os` (only that module's name is replaced, so
    no other code in the process sees a fake `os.kill`). Records each call and
    raises the OSError scripted for its PID, if any. Every other attribute is
    the real `os`'s."""

    def __init__(self, errors: dict[int, OSError] | None = None) -> None:
        self.calls: list[tuple] = []
        self.errors = errors or {}

    def __getattr__(self, name):
        # Every other name (`walk`, ...) is the real one.
        return getattr(os, name)

    def kill(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        err = self.errors.get(args[0]) if args else None
        if err is not None:
            raise err


@pytest.fixture
def fake_os(monkeypatch) -> _FakeOs:
    fake = _FakeOs()
    monkeypatch.setattr(cgroup_walk, "os", fake)
    return fake


def test_kill_scope_signals_every_pid_once_with_sigkill_by_default(tmp_path, fake_os, records):
    scope = _scope(tmp_path, "11\n22\n33\n")
    assert cgroup_walk.kill_scope(scope) == [11, 22, 33]
    assert fake_os.calls == [
        ((11, signal.SIGKILL), {}),
        ((22, signal.SIGKILL), {}),
        ((33, signal.SIGKILL), {}),
    ]
    assert all(args[1] == 9 for args, _kw in fake_os.calls)
    assert records == []


def test_kill_scope_sends_the_signal_it_is_given(tmp_path, fake_os, records):
    scope = _scope(tmp_path, "11\n22\n")
    assert cgroup_walk.kill_scope(scope, signal.SIGTERM) == [11, 22]
    assert cgroup_walk.kill_scope(str(scope), sig=signal.SIGUSR1) == [11, 22]
    assert fake_os.calls == [
        ((11, signal.SIGTERM), {}),
        ((22, signal.SIGTERM), {}),
        ((11, signal.SIGUSR1), {}),
        ((22, signal.SIGUSR1), {}),
    ]
    assert records == []


def test_kill_scope_does_nothing_for_an_empty_or_missing_scope(tmp_path, fake_os, records):
    assert cgroup_walk.kill_scope(tmp_path / "gone.scope") == []
    empty = _scope(tmp_path, "", "drained.scope")
    assert cgroup_walk.kill_scope(empty) == []
    assert fake_os.calls == []
    # Positive control: the same scope once it names a PID is signalled.
    (empty / "cgroup.procs").write_text("5\n")
    assert cgroup_walk.kill_scope(empty) == [5]
    assert fake_os.calls == [((5, signal.SIGKILL), {})]
    assert records == []


def test_kill_scope_counts_each_failed_signal_and_logs_all_but_esrch(tmp_path, fake_os, records):
    """ESRCH (already gone) is silent; EPERM gets its own WARNING naming the PID
    and the scope; any other errno gets the generic WARNING naming the PID, the
    signal and the error. Every PID is returned either way, in file order, and
    a failure does not stop the PIDs after it from being signalled."""
    esrch = OSError(errno.ESRCH, "No such process")
    eperm = OSError(errno.EPERM, "Operation not permitted")
    einval = OSError(errno.EINVAL, "Invalid argument")
    fake_os.errors = {22: esrch, 33: eperm, 44: einval}
    scope = _scope(tmp_path, "11\n22\n33\n44\n55\n")

    assert cgroup_walk.kill_scope(scope, signal.SIGTERM) == [11, 22, 33, 44, 55]

    assert fake_os.calls == [((pid, signal.SIGTERM), {}) for pid in (11, 22, 33, 44, 55)]
    assert records == [
        (
            LOGGER,
            logging.WARNING,
            EPERM_MSG,
            (33, scope),
            f"cgroup_walk: EPERM signaling pid=33 in {scope} (not owned by this uid?)",
        ),
        (
            LOGGER,
            logging.WARNING,
            KILL_FAILED_MSG,
            (44, signal.SIGTERM, einval),
            "cgroup_walk: kill(44, 15) failed: [Errno 22] Invalid argument",
        ),
    ]


def test_kill_scope_reaps_real_children_with_the_signal_given(tmp_path, records):
    """Real execution: real `sleep` children of this test, named in a
    `cgroup.procs` file, are signalled by the real `os.kill`; a PID above the
    kernel's pid_max (which no process can hold) comes back ESRCH, silently."""
    pid_max = int(Path("/proc/sys/kernel/pid_max").read_text())
    procs: list[subprocess.Popen] = []
    try:
        term = subprocess.Popen(["sleep", "300"])
        procs.append(term)
        scope = _scope(tmp_path, f"{term.pid}\n{pid_max + 1}\n", "term.scope")
        assert cgroup_walk.kill_scope(scope, signal.SIGTERM) == [term.pid, pid_max + 1]
        assert term.wait(timeout=30) == -signal.SIGTERM

        default = subprocess.Popen(["sleep", "300"])
        procs.append(default)
        scope = _scope(tmp_path, f"{default.pid}\n", "default.scope")
        assert cgroup_walk.kill_scope(scope) == [default.pid]
        assert default.wait(timeout=30) == -signal.SIGKILL
        assert records == []
    finally:
        for p in procs:
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    p.kill()
                p.wait(timeout=30)


# --------------------------------------------------------------------------
# resolve_user_scope_path
# --------------------------------------------------------------------------

UID = 4242
UNIT = "jobd-9.scope"


@pytest.fixture
def cgroup_root(monkeypatch, tmp_path) -> tuple[Path, list[str]]:
    """Points the module's `/sys/fs/cgroup` at a directory of this test's own
    and its uid at UID. Every string the module turns into a Path is recorded,
    so the base it asks for is compared too."""
    root = tmp_path / "sys-fs-cgroup"
    seen: list[str] = []

    def fake_path(arg):
        seen.append(arg)
        return root

    monkeypatch.setattr(cgroup_walk, "Path", fake_path)
    monkeypatch.setattr(cgroup_walk, "os", SimpleNamespace(getuid=lambda: UID))
    return root, seen


def test_resolve_user_scope_path_is_none_without_a_cgroup_fs(cgroup_root):
    root, seen = cgroup_root
    assert cgroup_walk.resolve_user_scope_path(UNIT) is None
    assert seen == ["/sys/fs/cgroup"]
    # Positive control: the same call once the fs and the scope exist.
    (root / UNIT).mkdir(parents=True)
    assert cgroup_walk.resolve_user_scope_path(UNIT) == root / UNIT
    assert seen == ["/sys/fs/cgroup", "/sys/fs/cgroup"]


def test_resolve_user_scope_path_prefers_app_slice_then_the_user_service_then_the_root(cgroup_root):
    root, seen = cgroup_root
    service = root / "user.slice" / f"user-{UID}.slice" / f"user@{UID}.service"
    app_slice = service / "app.slice" / UNIT
    in_service = service / UNIT
    at_root = root / UNIT

    root.mkdir()
    # The fs exists but holds no such scope: None.
    assert cgroup_walk.resolve_user_scope_path(UNIT) is None
    # Another uid's scope of the same name is not ours.
    other = (
        root
        / "user.slice"
        / f"user-{UID + 1}.slice"
        / f"user@{UID + 1}.service"
        / "app.slice"
        / UNIT
    )
    other.mkdir(parents=True)
    assert cgroup_walk.resolve_user_scope_path(UNIT) is None

    at_root.mkdir()
    assert cgroup_walk.resolve_user_scope_path(UNIT) == at_root
    in_service.mkdir(parents=True)
    assert cgroup_walk.resolve_user_scope_path(UNIT) == in_service
    app_slice.mkdir(parents=True)
    assert cgroup_walk.resolve_user_scope_path(UNIT) == app_slice
    # Another unit's name does not resolve to this one's.
    assert cgroup_walk.resolve_user_scope_path("jobd-10.scope") is None
    assert seen == ["/sys/fs/cgroup"] * 6


def test_resolve_user_scope_path_finds_a_real_cgroup_under_sys_fs_cgroup():
    """Real execution, read-only: the real base, the real uid. A real
    directory directly below /sys/fs/cgroup whose name no `user-<uid>.slice`
    candidate also holds is found there; a unit that does not exist is not.
    (A unit name is one directory entry, so this process's own cgroup, which
    is usually several levels down, cannot be named.)"""
    base = Path("/sys/fs/cgroup")
    if not base.is_dir():
        pytest.skip("no /sys/fs/cgroup")
    uid = os.getuid()
    service = base / "user.slice" / f"user-{uid}.slice" / f"user@{uid}.service"
    names = sorted(
        p.name
        for p in base.iterdir()
        if p.is_dir()
        and not (service / "app.slice" / p.name).exists()
        and not (service / p.name).exists()
    )
    if not names:
        pytest.skip("no directory directly below /sys/fs/cgroup")
    assert cgroup_walk.resolve_user_scope_path(names[0]) == base / names[0]
    assert cgroup_walk.resolve_user_scope_path(f"jobd-absent-{os.getpid()}.scope") is None
