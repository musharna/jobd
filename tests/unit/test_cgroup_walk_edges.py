"""Edge inputs to `jobd.cgroup_walk` that the module got wrong.

Each test here was run against the module before its fix and failed for the
reason its docstring gives. Each also runs, in the same test, the input one
step away that the module must still accept (the positive control).

What the kernel writes into `cgroup.procs` was read off a real cgroup v2
hierarchy before any of this was written:

- a process outside the reader's PID namespace is listed as `0` (cgroup v2
  prints `task_pid_vnr()`, which is 0 for a task the reader cannot see), once
  per such process, so `0` can repeat;
- `cgroup.procs` lists only the processes in that cgroup itself, not those in
  the cgroups below it, and a job's processes can sit below its scope (a scope
  under `user@<uid>.service` is owned by that uid, so the job can `mkdir` a
  child cgroup in it and move itself there);
- systemd removes a scope's directory as soon as it is empty, which is the
  moment the worker reaps it.

The real-kernel tests below create a throwaway cgroup inside this test
process's own cgroup v2 directory, put `sleep` children of this test in it,
and remove it afterwards. They need root, a writable cgroup v2 mount and (for
the PID-namespace one) `unshare`, and skip where any is missing. Nothing here
starts a systemd unit.
"""

from __future__ import annotations

import ast
import contextlib
import errno
import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from jobd import cgroup_walk

LOGGER = "jobd.cgroup_walk"
READ_FAILED_MSG = "cgroup_walk: read %s failed: %s"
HIDDEN_MSG = (
    "cgroup_walk: %d process(es) in %s or a cgroup below it are outside "
    "this PID namespace (listed as pid 0) and were not signalled"
)


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.seen: list[tuple] = []

    def emit(self, record: logging.LogRecord) -> None:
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


class _ModuleOs:
    """The module's `os` with some names replaced: only `cgroup_walk`'s own
    name is swapped, so no other code in the process sees the stand-ins."""

    def __init__(self, **overrides) -> None:
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(os, name)


class _KillRecorder:
    """Stands in for `os.kill` in the module only (every other `os` name is
    the real one), recording each call and never sending anything."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def __call__(self, pid: int, sig: int) -> None:
        self.calls.append((pid, sig))


@pytest.fixture
def kills(monkeypatch) -> _KillRecorder:
    rec = _KillRecorder()
    monkeypatch.setattr(cgroup_walk, "os", _ModuleOs(kill=rec))
    return rec


def _scope(tmp_path: Path, procs: str | None, name: str = "jobd-7.scope") -> Path:
    scope = tmp_path / name
    scope.mkdir(parents=True)
    if procs is not None:
        (scope / "cgroup.procs").write_text(procs)
    return scope


# --------------------------------------------------------------------------
# 1. A line in cgroup.procs is a PID only if os.kill() will treat it as one
# --------------------------------------------------------------------------


def test_list_scope_pids_skips_lines_that_are_no_pid_of_this_namespace(tmp_path, records):
    """`int()` took `0` (a process outside this PID namespace), negatives,
    `+5`, `1_0`, non-ASCII digits and numbers past pid_t as PIDs. Each is
    skipped now; the real PIDs around them are still read, in order."""
    scope = _scope(
        tmp_path,
        "0\n-1\n+5\n1_0\n\u0661\u0662\n2147483648\n99999999999999999999\n0\n7\n2147483647\n",
    )
    assert cgroup_walk.list_scope_pids(scope) == [7, 2147483647]
    assert records == []


def test_list_scope_pids_lists_each_pid_once(tmp_path, records):
    """The kernel may list a PID twice (it moved out and back while being
    read). It is one process: listed once, where it first appeared."""
    scope = _scope(tmp_path, "5\n6\n5\n7\n6\n")
    assert cgroup_walk.list_scope_pids(scope) == [5, 6, 7]
    # Positive control: distinct PIDs keep their file order.
    assert cgroup_walk.list_scope_pids(_scope(tmp_path, "9\n3\n1\n", "b.scope")) == [9, 3, 1]
    assert records == []


def test_kill_scope_never_hands_os_kill_a_process_group_or_an_overflow(tmp_path, kills, records):
    """`os.kill(0, sig)` signals the caller's own process group (the worker),
    `os.kill(-1, sig)` every process the caller may signal, and a number past
    pid_t makes `os.kill` raise OverflowError, which `kill_scope` did not catch,
    so the PIDs after it went unsignalled. Only real PIDs reach `os.kill` now,
    and the `0` entries are reported, since they are processes left alive."""
    scope = _scope(tmp_path, "0\n-1\n2147483648\n11\n0\n11\n12\n")
    assert cgroup_walk.kill_scope(scope) == [11, 12]
    assert kills.calls == [(11, signal.SIGKILL), (12, signal.SIGKILL)]
    assert records == [
        (
            LOGGER,
            logging.WARNING,
            HIDDEN_MSG,
            (2, scope),
            f"cgroup_walk: 2 process(es) in {scope} or a cgroup below it are outside "
            "this PID namespace (listed as pid 0) and were not signalled",
        )
    ]
    # Positive control: a scope with only real PIDs is signalled, silently.
    records.clear()
    kills.calls.clear()
    clean = _scope(tmp_path, "21\n22\n", "clean.scope")
    assert cgroup_walk.kill_scope(clean, signal.SIGTERM) == [21, 22]
    assert kills.calls == [(21, signal.SIGTERM), (22, signal.SIGTERM)]
    assert records == []


# --------------------------------------------------------------------------
# 2. A scope that vanishes or cannot be read is [], never an exception
# --------------------------------------------------------------------------


def test_list_scope_pids_is_silent_when_the_scope_goes_between_check_and_read(
    tmp_path, monkeypatch, records
):
    """systemd removes an empty scope while the worker reaps it. The module
    checked that `cgroup.procs` existed and then read it, so a removal in
    between was logged as a failed read. Here the file is removed just before
    the read, as systemd would."""
    scope = _scope(tmp_path, "5\n")
    real_read_text = Path.read_text

    def read_after_systemd_removed_it(self, *args, **kwargs):
        if self.name == "cgroup.procs" and self.exists():
            self.unlink()
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_after_systemd_removed_it)
    assert cgroup_walk.list_scope_pids(scope) == []
    assert records == []
    # Positive control: without the removal the file is read.
    monkeypatch.setattr(Path, "read_text", real_read_text)
    (scope / "cgroup.procs").write_text("5\n")
    assert cgroup_walk.list_scope_pids(scope) == [5]
    assert records == []


def test_list_scope_pids_logs_instead_of_raising_on_a_path_it_cannot_stat(tmp_path, records):
    """`Path.exists()` raises for errors other than "not there" (here
    ENAMETOOLONG), and the module let that escape its best-effort contract.
    The failure is now the documented WARNING and []."""
    scope = tmp_path / ("x" * 300)
    assert cgroup_walk.list_scope_pids(scope) == []
    assert len(records) == 1
    name, level, msg, args, _rendered = records[0]
    assert (name, level, msg) == (LOGGER, logging.WARNING, READ_FAILED_MSG)
    assert args[0] == str(scope)
    assert isinstance(args[1], OSError) and args[1].errno == errno.ENAMETOOLONG
    # Positive control: a name the filesystem takes is read.
    ok = _scope(tmp_path, "4\n", "x" * 200)
    records.clear()
    assert cgroup_walk.list_scope_pids(ok) == [4]
    assert records == []


def _run_unprivileged(fn) -> object:
    """Run `fn()` where permission bits apply: directly when this process is
    not root, else in a forked child that drops to uid/gid 65534 first. The
    return value (or exception) comes back through a pipe as its repr."""
    if os.geteuid() != 0:
        try:
            return repr(fn())
        except BaseException as e:
            return f"raised {type(e).__name__}"
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:  # pragma: no cover - runs in the child
        try:
            os.close(r)
            os.setgid(65534)
            os.setuid(65534)
            try:
                out = repr(fn())
            except BaseException as e:
                out = f"raised {type(e).__name__}"
            os.write(w, out.encode())
        finally:
            os._exit(0)
    os.close(w)
    chunks = []
    while chunk := os.read(r, 65536):
        chunks.append(chunk)
    os.close(r)
    os.waitpid(pid, 0)
    return b"".join(chunks).decode()


@pytest.fixture
def world_searchable_dir() -> Iterator[Path]:
    """A new directory that uid 65534 can reach: every directory above it
    must be searchable by others, which pytest's own tmp_path is not."""
    d = Path(tempfile.mkdtemp(prefix="jobd-cgroup-walk-"))
    try:
        d.chmod(0o755)
        if any(not p.stat().st_mode & 0o001 for p in d.parents):
            pytest.skip(f"a directory above {d} is not searchable by others")
        yield d
    finally:
        for p in [d, *d.rglob("*")]:
            if p.is_dir():
                p.chmod(0o755)
        shutil.rmtree(d)


def test_list_scope_pids_does_not_raise_when_the_scope_cannot_be_searched(world_searchable_dir):
    """Real execution: a scope directory its reader may not search made
    `Path.exists()` raise PermissionError out of `list_scope_pids` (and so out
    of `kill_scope`) on Python 3.11 to 3.13. It is [] now."""
    scope = _scope(world_searchable_dir, "4\n")
    scope.chmod(0o000)
    assert _run_unprivileged(lambda: cgroup_walk.list_scope_pids(scope)) == "[]"
    assert _run_unprivileged(lambda: cgroup_walk.kill_scope(scope)) == "[]"
    # Positive control: the same scope, searchable and readable, is read.
    scope.chmod(0o755)
    (scope / "cgroup.procs").chmod(0o644)
    assert _run_unprivileged(lambda: cgroup_walk.list_scope_pids(scope)) == "[4]"


def _pids_and_warnings(scope: Path):
    """list_scope_pids(scope) and the WARNING lines it logged, rendered, for
    use inside _run_unprivileged (whose child's records cannot be read)."""
    handler = _Records()
    logger = logging.getLogger(LOGGER)
    logger.addHandler(handler)
    try:
        pids = cgroup_walk.list_scope_pids(scope)
    finally:
        logger.removeHandler(handler)
    return pids, [r[4] for r in handler.seen if r[1] == logging.WARNING]


def test_a_child_cgroup_that_cannot_be_searched_hides_only_itself(world_searchable_dir):
    """Real execution: a cgroup below the scope that the reader may not
    search is logged, naming that cgroup, and its siblings are still read."""
    scope = _scope(world_searchable_dir, "1\n")
    for name, procs in (("a", "2\n"), ("b", "3\n")):
        (scope / name).mkdir()
        (scope / name / "cgroup.procs").write_text(procs)
    (scope / "a").chmod(0o000)
    pids, warnings = ast.literal_eval(_run_unprivileged(lambda: _pids_and_warnings(scope)))
    assert pids == [1, 3]
    assert warnings == [
        f"cgroup_walk: read {scope / 'a'} failed: [Errno 13] Permission denied: '{scope / 'a'}'"
    ]
    # Positive control: searchable again, its PID is read, silently.
    (scope / "a").chmod(0o755)
    assert ast.literal_eval(_run_unprivileged(lambda: _pids_and_warnings(scope))) == ([1, 2, 3], [])


# --------------------------------------------------------------------------
# 3. A scope unit name is one directory entry
# --------------------------------------------------------------------------

UID = 4242


@pytest.fixture
def cgroup_root(monkeypatch, tmp_path) -> Path:
    root = tmp_path / "sys-fs-cgroup"
    monkeypatch.setattr(cgroup_walk, "Path", lambda _arg: root)
    monkeypatch.setattr(cgroup_walk, "os", _ModuleOs(getuid=lambda: UID))
    return root


@pytest.mark.parametrize(
    "unit", ["", ".", "..", "../jobd-9.scope", "a/jobd-9.scope", "x\0y", "jobd-\ud800.scope"]
)
def test_resolve_user_scope_path_refuses_a_name_that_is_not_one_entry(cgroup_root, unit):
    """An empty name or `.` resolved to `app.slice` itself (or to the root
    cgroup), whose `cgroup.procs` `kill_scope` would then SIGKILL; `..` and a
    name with `/` resolved outside the candidates. Each is a ValueError now,
    as is a lone surrogate, which no file name can encode (it was looked up
    and answered None)."""
    service = cgroup_root / "user.slice" / f"user-{UID}.slice" / f"user@{UID}.service"
    (service / "app.slice" / "a" / "jobd-9.scope").mkdir(parents=True)
    (service / "app.slice" / "jobd-9.scope").mkdir()
    with pytest.raises(ValueError, match="not a scope unit name"):
        cgroup_walk.resolve_user_scope_path(unit)
    # Positive control: the unit's own name resolves to its directory.
    assert (
        cgroup_walk.resolve_user_scope_path("jobd-9.scope")
        == service / "app.slice" / "jobd-9.scope"
    )


def test_resolve_user_scope_path_refuses_an_absolute_name(cgroup_root, tmp_path):
    """`base / "/somewhere"` is `/somewhere`: an absolute name escaped
    `/sys/fs/cgroup` entirely and was returned when it existed."""
    outside = tmp_path / "outside.scope"
    outside.mkdir()
    (cgroup_root / "outside.scope").mkdir(parents=True)
    with pytest.raises(ValueError, match="not a scope unit name"):
        cgroup_walk.resolve_user_scope_path(str(outside))
    # Positive control: the bare name resolves under the cgroup root.
    assert cgroup_walk.resolve_user_scope_path("outside.scope") == cgroup_root / "outside.scope"


def test_resolve_user_scope_path_refuses_a_name_longer_than_a_unit_name(cgroup_root):
    """A name past the 255 bytes a file name (and a systemd unit name) may
    have made `Path.exists()` raise OSError(ENAMETOOLONG) out of the lookup,
    which is documented to answer None or a path. It is a ValueError now,
    counted in bytes: 128 two-byte characters are 256 bytes."""
    cgroup_root.mkdir()
    for unit in ("x" * 256, "\u00e9" * 128):
        with pytest.raises(ValueError, match="not a scope unit name"):
            cgroup_walk.resolve_user_scope_path(unit)
    # Positive control: 255 bytes is a name; it resolves once it exists.
    longest = "\u00e9" * 127 + "x"
    assert cgroup_walk.resolve_user_scope_path(longest) is None
    (cgroup_root / longest).mkdir()
    assert cgroup_walk.resolve_user_scope_path(longest) == cgroup_root / longest


# --------------------------------------------------------------------------
# 4. A scope's processes include those in the cgroups below it
# --------------------------------------------------------------------------


def test_list_scope_pids_reads_the_cgroups_below_the_scope(tmp_path, records):
    """The scope first, then each child cgroup top-down in name order; a PID
    seen in two cgroups (it moved during the walk) once."""
    scope = _scope(tmp_path, "1\n2\n")
    (scope / "b").mkdir()
    (scope / "b" / "cgroup.procs").write_text("5\n2\n")
    (scope / "a" / "deep").mkdir(parents=True)
    (scope / "a" / "cgroup.procs").write_text("3\n")
    (scope / "a" / "deep" / "cgroup.procs").write_text("4\n")
    assert cgroup_walk.list_scope_pids(scope) == [1, 2, 3, 4, 5]
    assert records == []


def test_an_unreadable_cgroup_below_the_scope_does_not_hide_its_siblings(tmp_path, records):
    """A cgroup whose `cgroup.procs` cannot be read (here: it is a directory)
    is logged once and skipped; the cgroups after it are still read."""
    scope = _scope(tmp_path, "1\n")
    (scope / "a" / "cgroup.procs").mkdir(parents=True)
    (scope / "b").mkdir()
    (scope / "b" / "cgroup.procs").write_text("2\n")
    assert cgroup_walk.list_scope_pids(scope) == [1, 2]
    assert [(r[1], r[2], r[3][0]) for r in records] == [
        (logging.WARNING, READ_FAILED_MSG, scope / "a" / "cgroup.procs")
    ]
    # Positive control: once readable, its PID is listed in walk order.
    records.clear()
    (scope / "a" / "cgroup.procs").rmdir()
    (scope / "a" / "cgroup.procs").write_text("3\n")
    assert cgroup_walk.list_scope_pids(scope) == [1, 3, 2]
    assert records == []


def test_kill_scope_reports_a_hidden_process_in_a_child_cgroup(tmp_path, kills, records):
    """A `0` entry can sit in a cgroup below the scope, not only in the
    scope's own `cgroup.procs`; the WARNING says so rather than pinning it on
    the scope (review nit on #334)."""
    scope = _scope(tmp_path, "9\n")
    (scope / "child").mkdir()
    (scope / "child" / "cgroup.procs").write_text("0\n")
    assert cgroup_walk.kill_scope(scope) == [9]
    assert kills.calls == [(9, signal.SIGKILL)]
    assert [r[4] for r in records] == [
        f"cgroup_walk: 1 process(es) in {scope} or a cgroup below it are outside "
        "this PID namespace (listed as pid 0) and were not signalled"
    ]


def test_kill_scope_signals_the_cgroups_below_the_scope(tmp_path, kills, records):
    scope = _scope(tmp_path, "")
    (scope / "child").mkdir()
    (scope / "child" / "cgroup.procs").write_text("8\n")
    assert cgroup_walk.kill_scope(scope) == [8]
    assert kills.calls == [(8, signal.SIGKILL)]
    assert records == []


# --------------------------------------------------------------------------
# Real kernel: a throwaway cgroup inside this process's own cgroup v2 dir
# --------------------------------------------------------------------------


def _own_cgroup_v2_dir() -> Path | None:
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
        if fields[sep + 1] == "cgroup2":
            d = Path(fields[4]) / rel
            if (d / "cgroup.procs").exists():
                return d
    return None


def _wait_until(cond, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


@pytest.fixture
def real_cgroup() -> Iterator[Path]:
    """A new, empty cgroup v2 directory below this process's own one, and a
    way to put `sleep` children of this test in it. Removed afterwards."""
    if os.geteuid() != 0:
        pytest.skip("creating a cgroup needs root")
    own = _own_cgroup_v2_dir()
    if own is None:
        pytest.skip("no cgroup v2 hierarchy")
    top = own / f"jobd-test-{os.getpid()}.scope"
    try:
        top.mkdir()
    except OSError as e:
        pytest.skip(f"cannot create a cgroup under {own}: {e}")
    try:
        yield top
    finally:
        # Children first; a cgroup can be removed once it holds no process.
        for d in sorted((p for p in top.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
            _wait_until(lambda d=d: not (d / "cgroup.procs").read_text().strip(), 10)
            with contextlib.suppress(OSError):
                d.rmdir()
        _wait_until(lambda: not (top / "cgroup.procs").read_text().strip(), 10)
        with contextlib.suppress(OSError):
            top.rmdir()


@contextlib.contextmanager
def _sleeps(*cgroups: Path) -> Iterator[list[subprocess.Popen]]:
    procs: list[subprocess.Popen] = []
    try:
        for cg in cgroups:
            p = subprocess.Popen(["sleep", "300"])
            procs.append(p)
            try:
                (cg / "cgroup.procs").write_text(f"{p.pid}\n")
            except OSError as e:
                pytest.skip(f"cannot move a process into {cg}: {e}")
        yield procs
    finally:
        for p in procs:
            if p.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    p.kill()
            p.wait(timeout=30)


def test_kill_scope_reaps_a_real_process_in_a_child_cgroup(real_cgroup, records):
    """Real execution: a process the job moved into a cgroup below its scope
    is not in the scope's own `cgroup.procs`, so `kill_scope` left it alive
    (while `systemctl kill` on the scope, the worker's fallback, would not)."""
    child = real_cgroup / "nested"
    child.mkdir()
    with _sleeps(real_cgroup, child) as (in_scope, in_child):
        assert cgroup_walk.list_scope_pids(real_cgroup) == [in_scope.pid, in_child.pid]
        assert cgroup_walk.kill_scope(real_cgroup) == [in_scope.pid, in_child.pid]
        assert in_scope.wait(timeout=30) == -signal.SIGKILL
        assert in_child.wait(timeout=30) == -signal.SIGKILL
    assert records == []


_IN_NAMESPACE = """
import signal, sys
from pathlib import Path
from jobd import cgroup_walk
scope = Path(sys.argv[1])
print(cgroup_walk.list_scope_pids(scope), flush=True)
print(cgroup_walk.kill_scope(scope, signal.SIGTERM), flush=True)
print("survived", flush=True)
"""


def test_kill_scope_in_a_pid_namespace_does_not_signal_its_own_process_group(real_cgroup):
    """Real execution: read from inside a new PID namespace, a process outside
    it is listed as `0`, and `kill_scope` handed that to `os.kill`, which sent
    SIGTERM to its own process group: the caller died. It must now list
    nothing, signal nothing and carry on. Run in a session of its own, so the
    unfixed code could only ever signal itself."""
    unshare = shutil.which("unshare")
    if unshare is None:
        pytest.skip("no unshare")
    with _sleeps(real_cgroup) as (outside,):
        # `sh` is the namespace's init and ignores SIGTERM; the `; exit` keeps
        # it from exec-ing Python, so Python is an ordinary member of its group.
        run = subprocess.run(
            [
                unshare,
                "--pid",
                "--fork",
                "sh",
                "-c",
                '"$0" -c "$1" "$2"; exit $?',
                sys.executable,
                _IN_NAMESPACE,
                str(real_cgroup),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            start_new_session=True,
        )
        if run.returncode != 0 and "Operation not permitted" in run.stderr:
            pytest.skip(f"cannot create a PID namespace: {run.stderr.strip()}")
        assert (run.returncode, run.stdout) == (0, "[]\n[]\nsurvived\n"), run.stderr
        assert "outside this PID namespace" in run.stderr
        # The process outside the namespace was not touched by any of that.
        assert outside.poll() is None
        # Positive control: from this namespace the same scope lists it and
        # kill_scope reaps it.
        assert cgroup_walk.list_scope_pids(real_cgroup) == [outside.pid]
        assert cgroup_walk.kill_scope(real_cgroup) == [outside.pid]
        assert outside.wait(timeout=30) == -signal.SIGKILL
