"""Correctness of `jobd.procident` on the inputs a real `/proc` can hand it.

Each test drives the real kernel where the defect lives there (a child process
started by the test, read while it lives), with a `/proc` of files in
`tmp_path` only where the kernel cannot be made to produce the state on demand
(a PID recycled between two reads). Every refusal sits beside the valid input
one step away, read whole.

* A process may name itself any 15 bytes (`/proc/self/comm`, `prctl`); a name
  that is not UTF-8 made `read_stat` raise UnicodeDecodeError, so `job adopt`
  refused it and the worker's watcher crashed on it.
* `/proc/<tid>` answers for a thread as if it were a process. `job adopt --pid
  <tid>` recorded the thread, and the worker's `pidfd_open` then failed on it
  (`worker_exec_error`), with the process left unwatched.
* `cwd` was read as a str holding surrogate escapes for non-UTF-8 bytes, which
  no JSON encoder can send: `job adopt` crashed in httpx with a traceback.
* A process that exited between the reads raised FileNotFoundError, which the
  CLI does not catch; one whose PID was reused between them was stitched into
  one identity from two processes.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from jobd import procident
from jobd.client import JobdClient

linux_only = pytest.mark.skipif(
    not (sys.platform.startswith("linux") and os.path.isdir("/proc/self")),
    reason="needs Linux /proc",
)

# A child that waits on stdin, optionally renaming itself first. It prints one
# line once it is ready, so no test sleeps on a guess. The line comes just
# before the child blocks on stdin, so `_Child` then waits for the kernel to
# report it asleep, which it stays until its stdin is written or closed.
_WAITER = """
import sys, threading
name = {name!r}
if name is not None:
    with open("/proc/self/comm", "wb") as f:
        f.write(name)
ev = threading.Event()
t = None
if {thread!r}:
    t = threading.Thread(target=ev.wait)
    t.start()
print(t.native_id if t is not None else 0, flush=True)
sys.stdin.read()
ev.set()
"""


class _Child:
    def __init__(self, *, name: bytes | None = None, thread: bool = False, cwd=None) -> None:
        code = _WAITER.format(name=name, thread=thread)
        self.proc = subprocess.Popen(
            [sys.executable, "-c", code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            cwd=cwd,
        )
        self.pid = self.proc.pid
        self.tid = int(self.proc.stdout.readline())
        # On a loaded host the child can still be running ('R') between its
        # print and its blocking read (CI on #396: state 'R' != 'S'). Wait for
        # that state, read independently of procident; the deadline only
        # bounds a child that never blocks, it is not the measurement.
        deadline = time.monotonic() + 30
        while _state_from_kernel_bytes(self.pid) != "S":
            assert time.monotonic() < deadline, f"child {self.pid} never blocked on stdin"
            time.sleep(0.001)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
        self.proc.stdout.close()


@pytest.fixture
def child():
    made: list[_Child] = []

    def make(**kw) -> _Child:
        c = _Child(**kw)
        made.append(c)
        return c

    yield make
    for c in made:
        c.close()


def _state_from_kernel_bytes(pid: int) -> str:
    """Field 3 read independently: bytes, split after the last `)`."""
    raw = Path(f"/proc/{pid}/stat").read_bytes()
    return raw[raw.rindex(b")") + 1 :].split()[0].decode()


def _ticks_from_kernel_bytes(pid: int) -> int:
    """Field 22 read independently: bytes, split after the last `)`."""
    raw = Path(f"/proc/{pid}/stat").read_bytes()
    return int(raw[raw.rindex(b")") + 1 :].split()[19])


# ---------------------------------------------------------- process name bytes


@linux_only
@pytest.mark.parametrize(
    "name",
    [
        b"\xff\xfe",  # not UTF-8 at all
        b"caf\xe9)x Z 1",  # Latin-1, a `)` and a fake state inside the name
        b"\xe2\x82",  # a truncated multi-byte sequence
    ],
)
def test_a_process_named_in_bytes_that_are_not_utf8_reads_like_any_other(child, name):
    # positive control: an ASCII name reads, and agrees with the kernel
    plain = child(name=b"plain")
    st = procident.read_stat(plain.pid)
    assert st == procident.ProcStat(start_ticks=_ticks_from_kernel_bytes(plain.pid), state="S")

    odd = child(name=name)
    assert Path(f"/proc/{odd.pid}/comm").read_bytes() == name + b"\n"
    st = procident.read_stat(odd.pid)
    assert st == procident.ProcStat(start_ticks=_ticks_from_kernel_bytes(odd.pid), state="S")
    assert procident.is_same_live_process(odd.pid, st.start_ticks) is True
    assert procident.is_same_live_process(odd.pid, st.start_ticks + 1) is False
    ident = procident.read_identity(odd.pid)
    assert (ident.pid, ident.start_ticks) == (odd.pid, st.start_ticks)


# ------------------------------------------------------------------- thread id


@linux_only
def test_a_thread_id_is_refused_naming_the_process_it_belongs_to(child):
    c = child(thread=True)
    assert c.tid not in (0, c.pid)
    # the kernel answers for the thread under /proc/<tid> as if it were a process
    assert procident.read_stat(c.tid) is not None

    # positive control: the process itself reads whole
    ident = procident.read_identity(c.pid)
    assert ident.pid == c.pid and ident.cmd[0] == sys.executable

    with pytest.raises(ValueError) as exc:
        procident.read_identity(c.tid)
    assert type(exc.value) is ValueError
    assert exc.value.args == (
        f"pid {c.tid} is a thread of process {c.pid}, not a process; adopt pid {c.pid}",
    )


# ------------------------------------------------------------- cwd bytes / JSON


def _cli_adopt(monkeypatch, pid: int) -> tuple[object, list[dict]]:
    """`job adopt --pid` through the real JobdClient and httpx's JSON encoder;
    only the socket is replaced, by a transport that records what was sent."""
    import job_cli.cli as cli_mod

    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent.append(body)
        return httpx.Response(200, json={"id": 1, "cwd": body["cwd"]})

    def make_client() -> JobdClient:
        c = JobdClient(base_url="http://broker.invalid")
        c._client = httpx.Client(transport=httpx.MockTransport(handler))
        return c

    monkeypatch.setattr(cli_mod, "_client", make_client)
    monkeypatch.setenv("JOBD_WORKER_HOST", "w1")
    r = CliRunner().invoke(cli_mod.app, ["adopt", "--pid", str(pid), "--project", "p"])
    return r, sent


@linux_only
def test_a_cwd_that_is_not_utf8_is_sent_to_the_broker(child, tmp_path, monkeypatch):
    plain = tmp_path / "plain"
    plain.mkdir()
    odd = os.path.join(os.fsencode(tmp_path), b"caf\xe9-\xff")
    os.mkdir(odd)

    # positive control: an ASCII cwd goes through unchanged
    c = child(cwd=plain)
    assert procident.read_identity(c.pid).cwd == str(plain)
    r, sent = _cli_adopt(monkeypatch, c.pid)
    assert r.exit_code == 0, r.output
    assert sent[-1]["cwd"] == str(plain)

    d = child(cwd=odd)
    cwd = procident.read_identity(d.pid).cwd
    assert cwd == f"{tmp_path}/caf�-�"
    cwd.encode("utf-8")  # sendable: no surrogate escapes
    r, sent = _cli_adopt(monkeypatch, d.pid)
    assert r.exit_code == 0, r.output
    assert sent[-1]["cwd"] == cwd and sent[-1]["pid"] == d.pid


# -------------------------------------------------------- exit / reuse mid-read


@linux_only
def test_a_process_that_exits_while_being_read_is_reported_gone(child, monkeypatch):
    real = procident.read_stat

    # positive control: the same reads, nothing exits
    c = child()
    assert procident.read_identity(c.pid).pid == c.pid

    victim = child()
    calls: list[int] = []

    def read_then_reap(pid: int):
        st = real(pid)
        if not calls:
            victim.proc.kill()
            victim.proc.wait(timeout=30)
        calls.append(pid)
        return st

    monkeypatch.setattr(procident, "read_stat", read_then_reap)
    with pytest.raises(ProcessLookupError) as exc:
        procident.read_identity(victim.pid)
    assert type(exc.value) is ProcessLookupError
    assert exc.value.args == (f"pid {victim.pid} exited while it was being read",)

    # and through the CLI: one line, exit 1, no traceback
    calls.clear()
    victim2 = child()
    victim = victim2
    r, sent = _cli_adopt(monkeypatch, victim2.pid)
    assert r.exit_code == 1 and sent == []
    assert r.exception is None or isinstance(r.exception, SystemExit), r.exception
    assert f"cannot adopt pid {victim2.pid}: pid {victim2.pid} exited while" in r.output


PID = 4242


def _stat_line(ticks: int, state: str = "S") -> str:
    return f"{PID} (cmd) {state} " + " ".join(["0"] * 18 + [str(ticks)]) + " 0 0\n"


@pytest.fixture
def fake_proc(monkeypatch, tmp_path) -> Path:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(procident, "_PROC", tmp_path)
    d = tmp_path / str(PID)
    d.mkdir()
    (d / "stat").write_text(_stat_line(100))
    (d / "status").write_text(f"Name:\tcmd\nTgid:\t{PID}\nPid:\t{PID}\n")
    (d / "cmdline").write_bytes(b"python3\0train.py\0")
    (d / "cwd").symlink_to("/srv/work")
    return d


def test_a_pid_reused_between_reads_is_not_stitched_into_one_identity(fake_proc, monkeypatch):
    # positive control: one process throughout
    assert procident.read_identity(PID) == procident.ProcIdentity(
        pid=PID, start_ticks=100, cmd=["python3", "train.py"], cwd="/srv/work"
    )

    real = procident.read_stat
    calls: list[int] = []

    def read_then_recycle(pid: int):
        st = real(pid)
        if not calls:
            # the first process exits; the PID is handed to another one
            (fake_proc / "stat").write_text(_stat_line(200))
            (fake_proc / "cmdline").write_bytes(b"rm\0-rf\0/scratch\0")
        calls.append(pid)
        return st

    monkeypatch.setattr(procident, "read_stat", read_then_recycle)
    with pytest.raises(ProcessLookupError) as exc:
        procident.read_identity(PID)
    assert exc.value.args == (f"pid {PID} exited while it was being read",)


@pytest.mark.parametrize("missing", ["status", "cmdline", "cwd"])
def test_each_file_vanishing_mid_read_is_reported_gone(fake_proc, missing):
    assert procident.read_identity(PID).pid == PID
    (fake_proc / missing).unlink()
    with pytest.raises(ProcessLookupError) as exc:
        procident.read_identity(PID)
    assert exc.value.args == (f"pid {PID} exited while it was being read",)


def test_a_process_that_turns_zombie_after_an_empty_cmdline_is_reported_gone(
    fake_proc, monkeypatch
):
    # a zombie's cmdline is empty; read after it exited, that is not a kernel thread
    real = procident.read_stat
    calls: list[int] = []

    def read_then_exit(pid: int):
        st = real(pid)
        if not calls:
            (fake_proc / "stat").write_text(_stat_line(100, "Z"))
            (fake_proc / "cmdline").write_bytes(b"")
        calls.append(pid)
        return st

    monkeypatch.setattr(procident, "read_stat", read_then_exit)
    with pytest.raises(ProcessLookupError) as exc:
        procident.read_identity(PID)
    assert exc.value.args == (f"pid {PID} exited while it was being read",)


def test_a_status_without_tgid_is_unparseable_not_a_crash(fake_proc):
    (fake_proc / "status").write_text("Name:\tcmd\nPid:\t4242\n")
    with pytest.raises(ValueError, match=r"^unparseable /proc/4242/status: no Tgid line$"):
        procident.read_identity(PID)


# --------------------------------------------------------------- owner uid


@linux_only
def test_read_owner_uid_names_the_user_the_process_runs_as(child):
    c = child()
    assert procident.read_owner_uid(c.pid) == os.getuid()
    if os.getuid() != 0:
        return
    # as root, a child that drops to nobody reads as nobody, not as its parent
    nobody = subprocess.Popen(
        [sys.executable, "-c", "import sys; print(1, flush=True); sys.stdin.read()"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        user=65534,
        group=65534,
        cwd="/",
    )
    try:
        nobody.stdout.readline()
        assert procident.read_owner_uid(nobody.pid) == 65534
    finally:
        nobody.stdin.close()
        nobody.wait(timeout=30)
        nobody.stdout.close()
