"""Exact behaviour of `jobd.procident.read_identity`.

A whole-module mutation sweep of `jobd.procident` (#189) left 8 of its 42
mutants alive:

* `st.state == "Z"` turned into `== "XXZXX"` and `== "z"`, and the zombie
  refusal's message into `None`. No test met a zombie. A real zombie's
  cmdline is empty, so without the check it is still refused, but as "a
  kernel thread?", which sends the user looking for the wrong cause.
* the `"replace"` error handler dropped (strict decoding), or renamed to one
  that does not exist. Every command line the tests read was ASCII, so the
  handler was never asked for. Under those mutants a process started with a
  non-UTF-8 argument (a Latin-1 file name) makes `job adopt` crash with
  UnicodeDecodeError or LookupError, which the CLI does not catch.
* the kernel-thread refusal's message turned into `None`.

The eighth, `"utf-8"` -> `"UTF-8"`, is equivalent: codec names are looked up
case-insensitively.

Two kinds of test, because each sees what the other cannot:

* A `/proc` of files in `tmp_path` (`procident._PROC` pointed at it), so every
  field is chosen and every answer compared whole. `cwd` is a real symlink.
* The real kernel: a child started with non-UTF-8 arguments, read while it
  lives, then read again once it has exited and before it is reaped
  (`waitid(..., WNOWAIT)` waits for exactly that state), and kthreadd.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from jobd import procident

PID = 4242
TICKS = 987654


def _stat_line(state: str, ticks: int = TICKS) -> str:
    return f"{PID} (cmd) {state} " + " ".join(["0"] * 18 + [str(ticks)]) + " 0 0\n"


class _Proc:
    """A `/proc` with one process in it, every file under the test's control."""

    def __init__(self, root: Path) -> None:
        self.dir = root / str(PID)
        self.dir.mkdir()
        self.state("S")
        # read for its Tgid line: a real /proc/<pid> always has one
        (self.dir / "status").write_text(f"Name:\tcmd\nTgid:\t{PID}\nPid:\t{PID}\n")
        self.cmdline(b"python3\0train.py\0--epochs\x0010\0")
        (self.dir / "cwd").symlink_to("/srv/work")

    def state(self, s: str) -> None:
        (self.dir / "stat").write_text(_stat_line(s))

    def cmdline(self, raw: bytes) -> None:
        (self.dir / "cmdline").write_bytes(raw)


@pytest.fixture
def proc(monkeypatch, tmp_path) -> _Proc:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(procident, "_PROC", tmp_path)
    return _Proc(tmp_path)


def _ident(cmd: list[str], cwd: str = "/srv/work") -> procident.ProcIdentity:
    return procident.ProcIdentity(pid=PID, start_ticks=TICKS, cmd=cmd, cwd=cwd)


LIVE = _ident(["python3", "train.py", "--epochs", "10"])


# ------------------------------------------------------------- synthetic /proc


@pytest.mark.parametrize("state", ["S", "R", "D", "T", "t", "I"])
def test_every_live_state_reads_whole(proc, state):
    proc.state(state)
    assert procident.read_identity(PID) == LIVE


@pytest.mark.parametrize(
    ("raw", "cmd"),
    [
        # one U+FFFD per byte UTF-8 cannot start or continue
        (b"caf\xe9\0", ["caf�"]),
        (b"python3\0data/\xff\xfe.csv\0", ["python3", "data/��.csv"]),
        # a truncated multi-byte sequence, then valid UTF-8 beside it
        (b"\xe2\x82\0\xe2\x82\xac\0", ["�", "€"]),
        # empty arguments are dropped, and no trailing NUL is needed
        (b"a\0\0b", ["a", "b"]),
    ],
)
def test_command_line_bytes_decode_with_replacement(proc, raw, cmd):
    proc.cmdline(raw)
    assert procident.read_identity(PID) == _ident(cmd)


def test_a_zombie_is_refused_by_name(proc):
    # positive control on the same pid: alive, it reads whole
    assert procident.read_identity(PID) == LIVE

    proc.state("Z")
    with pytest.raises(ProcessLookupError) as exc:
        procident.read_identity(PID)
    assert type(exc.value) is ProcessLookupError
    assert exc.value.args == (f"pid {PID} has already exited (zombie)",)

    # and back again: the refusal is about the state, nothing else
    proc.state("S")
    assert procident.read_identity(PID) == LIVE


@pytest.mark.parametrize("raw", [b"", b"\0", b"\0\0\0"])
def test_an_empty_command_line_is_refused_by_name(proc, raw):
    assert procident.read_identity(PID) == LIVE

    proc.cmdline(raw)
    with pytest.raises(ValueError) as exc:
        procident.read_identity(PID)
    assert type(exc.value) is ValueError
    assert exc.value.args == (
        f"pid {PID} has no command line (a kernel thread?); refusing to adopt",
    )


def test_a_missing_pid_is_refused_by_name(proc):
    assert procident.read_identity(PID) == LIVE
    with pytest.raises(ProcessLookupError) as exc:
        procident.read_identity(PID + 1)
    assert exc.value.args == (f"no such process: pid {PID + 1}",)


# ----------------------------------------------------------------- real kernel


_linux_only = pytest.mark.skipif(
    not (sys.platform.startswith("linux") and os.path.isdir("/proc/self")),
    reason="needs Linux /proc",
)


@_linux_only
def test_a_real_child_reads_whole_alive_and_is_refused_once_exited(tmp_path):
    """Non-UTF-8 argv read from the kernel, then the same pid as a zombie."""
    code = "import sys; sys.stdin.read()"
    argv = [sys.executable.encode(), b"-c", code.encode(), b"caf\xe9", b"\xff\xfe.csv"]
    child = subprocess.Popen(argv, cwd=tmp_path, stdin=subprocess.PIPE)
    try:
        ident = procident.read_identity(child.pid)
        st = procident.read_stat(child.pid)
        assert st is not None
        assert ident == procident.ProcIdentity(
            pid=child.pid,
            start_ticks=st.start_ticks,
            cmd=[sys.executable, "-c", code, "caf�", "��.csv"],
            cwd=str(tmp_path.resolve()),
        )

        child.stdin.close()
        # Blocks until the child has exited, and leaves it unreaped: a zombie.
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
        zombie = procident.read_stat(child.pid)
        assert zombie == procident.ProcStat(start_ticks=st.start_ticks, state="Z")
        with pytest.raises(ProcessLookupError) as exc:
            procident.read_identity(child.pid)
        assert exc.value.args == (f"pid {child.pid} has already exited (zombie)",)
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)
    assert procident.read_stat(child.pid) is None


@_linux_only
def test_kthreadd_is_refused_as_a_kernel_thread():
    try:
        comm = Path("/proc/2/comm").read_text().strip()
    except OSError:
        comm = ""
    if comm != "kthreadd":
        pytest.skip("pid 2 is not kthreadd here (a pid namespace?)")
    # positive control: this process reads
    me = procident.read_identity(os.getpid())
    assert me.pid == os.getpid() and me.cwd == os.getcwd() and me.cmd[0]

    with pytest.raises(ValueError) as exc:
        procident.read_identity(2)
    assert exc.value.args == ("pid 2 has no command line (a kernel thread?); refusing to adopt",)
