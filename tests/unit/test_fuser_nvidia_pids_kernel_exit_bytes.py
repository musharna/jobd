"""Three ways `_fuser_nvidia_pids` lost or invented holders, each reproduced with
the real `fuser` and the real /proc.

1. A node that is a mount point. `fuser -v` writes the word `kernel` on stdout, in
   the same stream and on the same line as the PIDs, for every named file that is
   a mount point: `kernel   634`, or `   771kernelkernel   772` for three nodes of
   which two are bind mounts. Device nodes are bind mounts wherever a runtime
   binds them into a container rather than creating them. The parser took a stdout
   line for PIDs only when it held nothing but digits, so the one line that
   carries every PID was dropped whole and the probe reported no fuser holders at
   all while processes held the GPU.

2. A holder that exits between fuser's scan and the /proc check. The check kept a
   PID only while `/proc/<pid>/comm` opened, but fell back to the unchecked set
   whenever no PID passed, a fallback meant for hosts with no /proc. On Linux it
   fired whenever every holder had exited, and dead PIDs came back as holders.

3. Output that is not UTF-8. fuser escapes a command name but prints a user name
   and a file name as they are. `subprocess.run(text=True)` decoded strictly, so
   one such byte raised `UnicodeDecodeError` out of `probe_gpu_holders`: the
   NVML rows were lost with the fuser ones and GET /gpu-holders answered 500.

The real-tool checks of (1) and (3) need a bind mount, so they run in a private
user and mount namespace (`unshare -Urm`) and skip where the host refuses one.
Each also has a check that always runs: the recorded output through the shared
`_probe` stand-in for (1), and a `fuser` script on PATH writing raw bytes,
decoded by the real `subprocess.run`, for (3). No GPU, broker, worker or systemd
scope is started; every child process is closed and reaped.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from jobd import gpu_holder_probe
from tests.unit.test_fuser_nvidia_pids_real_execution import _HOLDER, _child
from tests.unit.test_fuser_nvidia_pids_survivors import _probe

needs_fuser = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("fuser") is None,
    reason="needs Linux and psmisc's fuser",
)

# --- 1. `kernel` on fuser's stdout ----------------------------------------------

# Recorded from psmisc 23.7 (`fuser -v plain0 bind1 bind2`, the two streams
# captured apart): root's holder 771 of the plain node, nobody on bind1, and
# holder 772 of bind2. `kernel` is printed with no space around it.
KERNEL_STDOUT = "   771kernelkernel   772"
KERNEL_STDERR = (
    "                     USER        PID ACCESS COMMAND\n"
    "/dev/nvidia0:\n"
    "                     root      f.... python3\n"
    "/dev/nvidia1:\n"
    "                     root      mount /dev/nvidia1\n"
    "/dev/nvidia2:\n"
    "                     root      mount /dev/nvidia2\n"
    "                     root      f.... python3\n"
)
# The same three nodes with the streams merged: `kernel` sits in the PID cell of
# the mount row, and the holders' PIDs are in theirs.
KERNEL_MERGED = (
    "                     USER        PID ACCESS COMMAND\n"
    "/dev/nvidia0:\n"
    "                     root        771 f.... python3\n"
    "/dev/nvidia1:\n"
    "                     root     kernel mount /dev/nvidia1\n"
    "/dev/nvidia2:\n"
    "                     root     kernel mount /dev/nvidia2\n"
    "                     root        772 f.... python3\n"
)


def test_pids_on_a_stdout_line_that_also_says_kernel_are_read(monkeypatch):
    """Every layout psmisc gives the word: run into a PID, run into itself, ahead of
    the PIDs and alone. The control: the same holders with no mount point."""
    live = {771, 772}
    assert _probe(monkeypatch, stdout=KERNEL_STDOUT, stderr=KERNEL_STDERR, live=live).pids == live
    assert _probe(monkeypatch, stdout="kernelkernel   772   771", live=live).pids == live
    assert _probe(monkeypatch, stdout="kernel   771", live=live).pids == {771}
    assert _probe(monkeypatch, stdout="kernel", live=live).pids == set()
    assert _probe(monkeypatch, stdout="   771   772", live=live).pids == live


def test_the_merged_layout_with_a_mount_row_reads_only_the_holders(monkeypatch):
    seen = _probe(monkeypatch, stderr=KERNEL_MERGED, live={771, 772})
    assert seen.pids == {771, 772}


def test_kernel_is_read_only_as_a_word_of_its_own(monkeypatch):
    """A line holding the word inside other text is still not a list of PIDs:
    the 7 in `kernel7x` and the 18 in `kernels 18` stay out (both alive)."""
    seen = _probe(monkeypatch, stdout="kernel7x\nkernels 18\n4242", live={7, 18, 4242})
    assert seen.pids == {4242}


# --- 2. a holder that exits after fuser's scan ------------------------------------


@needs_fuser
@pytest.mark.parametrize("exits", [True, False], ids=["holder-exits", "holder-stays"])
def test_a_holder_that_exits_after_fusers_scan_is_not_returned(monkeypatch, exits):
    """The real fuser names the real holder; the holder then exits and is reaped
    before the /proc check. Nothing holds the node, so nothing comes back. The
    control: the same scan with the holder still alive returns it."""
    real_run = subprocess.run
    printed: list[str] = []
    # No digits in the directory's name: fuser prints the path (see the
    # real-execution test for why that matters).
    with tempfile.TemporaryDirectory(prefix="fuser_exit_") as tmp:
        node = Path(tmp) / "nvidia0"
        node.touch()
        monkeypatch.setattr(gpu_holder_probe, "_nvidia_dev_nodes", lambda: [str(node)])
        with _child(_HOLDER, "python3", str(node)) as holder:

            def run_then_exit(*args, **kwargs):
                r = real_run(*args, **kwargs)
                printed.append(r.stdout)
                if exits:
                    holder.stdin.close()
                    holder.wait(timeout=10)
                return r

            monkeypatch.setattr(
                gpu_holder_probe,
                "subprocess",
                SimpleNamespace(run=run_then_exit, TimeoutExpired=subprocess.TimeoutExpired),
            )
            got = gpu_holder_probe._fuser_nvidia_pids()

    assert printed and str(holder.pid) in printed[0].split(), printed
    assert got == (set() if exits else {holder.pid})


def test_with_proc_mounted_a_candidate_that_has_no_entry_is_dropped_even_alone(monkeypatch):
    """Recorded-output form of the same: /proc is there, no candidate is in it."""
    assert _probe(monkeypatch, stdout="111 222", live=set()).pids == set()
    assert _probe(monkeypatch, stdout="111 222", live={222}).pids == {222}


# --- 3. bytes that are not UTF-8 --------------------------------------------------


def _fake_fuser(directory: Path, user: bytes) -> None:
    """A `fuser` on PATH that prints this process's PID on stdout, psmisc-style,
    and a table naming `user` on stderr. Nothing else in the run is faked."""
    script = directory / "fuser"
    row = b"                     " + user + b"      f.... python3\n"
    script.write_bytes(
        b"#!/bin/sh\n"
        b"printf '  %s' " + str(os.getpid()).encode() + b"\n"
        b"printf '%s' '"
        b"                     USER        PID ACCESS COMMAND\n/dev/nvidia0:\n" + row + b"' >&2\n"
    )
    script.chmod(0o755)


@pytest.mark.skipif(sys.platform != "linux", reason="needs a POSIX sh and /proc")
@pytest.mark.parametrize(
    "user", [b"r\xe9oot", b"root", "réoot".encode()], ids=["latin-1", "ascii", "utf-8"]
)
def test_a_user_name_that_is_not_utf8_does_not_lose_the_listing(tmp_path, monkeypatch, user):
    """Through the real `subprocess.run` and its decoding: every holder still comes
    back, and `probe_gpu_holders` keeps the NVML rows beside it. The ASCII and
    UTF-8 names are the controls."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    _fake_fuser(bindir, user)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setattr(gpu_holder_probe, "_nvidia_dev_nodes", lambda: ["/dev/nvidia0"])
    assert shutil.which("fuser") == str(bindir / "fuser")

    me = os.getpid()
    assert gpu_holder_probe._fuser_nvidia_pids() == {me}

    monkeypatch.setattr(gpu_holder_probe, "_nvml_processes", lambda: [(1, 0, 512)])
    assert gpu_holder_probe.probe_gpu_holders() == [
        gpu_holder_probe.GpuHolder(pid=1, gpu_id=0, mem_mb=512, source="nvml"),
        gpu_holder_probe.GpuHolder(pid=me, gpu_id=None, mem_mb=None, source="fuser"),
    ]


# --- 1 and 3 with the real fuser, in a private namespace -------------------------

# Runs inside `unshare -Urm` (mapped root, private mounts; the host is untouched).
# argv: a directory, the holder program, and a mode. "bind": three nodes, the last
# two bind mounts, a holder on the first and one on the last. "passwd": a copy of
# /etc/passwd naming the mapped root `r\xe9oot` is bound over /etc/passwd, and one
# holder holds a plain node. Prints the holders' PIDs and what the probe returned.
_IN_NAMESPACE = r"""
import ctypes, json, os, subprocess, sys
from jobd import gpu_holder_probe

tmp, holder_code, mode = sys.argv[1], sys.argv[2], sys.argv[3]
libc = ctypes.CDLL(None, use_errno=True)
MS_BIND = 4096

def bind(src, dst):
    if libc.mount(src.encode(), dst.encode(), None, MS_BIND, None) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), dst)

def touch(name):
    path = os.path.join(tmp, name)
    open(path, "w").close()
    return path

plain = touch("nvidia0")
nodes, held = [plain], [plain]
if mode == "bind":
    for name in ("nvidia1", "nvidia2"):
        bind(touch("src_" + name), touch(name))
        nodes.append(os.path.join(tmp, name))
    held.append(nodes[-1])
else:
    with open("/etc/passwd", "rb") as fh:
        lines = fh.read().splitlines(keepends=True)
    lines = [b"r\xe9oot:" + l.split(b":", 1)[1] if l.startswith(b"root:") else l for l in lines]
    fake = touch("passwd")
    with open(fake, "wb") as fh:
        fh.write(b"".join(lines))
    bind(fake, "/etc/passwd")

holders = []
try:
    for path in held:
        p = subprocess.Popen([sys.executable, "-c", holder_code, "python3", path],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        holders.append(p)
        assert p.stdout.readline().strip() == "held"
    gpu_holder_probe._nvidia_dev_nodes = lambda: list(nodes)
    try:
        got = sorted(gpu_holder_probe._fuser_nvidia_pids())
        error = None
    except Exception as e:
        got, error = None, f"{type(e).__name__}: {e}"
    print(json.dumps({"holders": sorted(p.pid for p in holders), "got": got, "error": error}))
finally:
    for p in holders:
        p.stdin.close()
        p.wait(timeout=10)
        p.stdout.close()
"""


@pytest.fixture(scope="module")
def unshare():
    """`unshare -Urm`, or a skip where the host has none or refuses a user namespace."""
    if sys.platform != "linux" or shutil.which("fuser") is None:
        pytest.skip("needs Linux and psmisc's fuser")
    exe = shutil.which("unshare")
    if exe is None:
        pytest.skip("needs util-linux's unshare")
    r = subprocess.run([exe, "-Urm", "true"], capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        pytest.skip(f"this host refuses an unprivileged user+mount namespace: {r.stderr.strip()}")
    return exe


def _in_namespace(unshare: str, mode: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="fuser_ns_") as tmp:
        r = subprocess.run(
            [unshare, "-Urm", sys.executable, "-c", _IN_NAMESPACE, tmp, _HOLDER, mode],
            capture_output=True,
            text=True,
            timeout=60,
        )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def test_the_real_fuser_on_bind_mounted_nodes_names_both_holders(unshare):
    """Before the fix: `got == []` with two holders (fuser printed
    `   <a>kernelkernel   <b>`)."""
    seen = _in_namespace(unshare, "bind")
    assert len(seen["holders"]) == 2
    assert seen == {"holders": seen["holders"], "got": seen["holders"], "error": None}


def test_the_real_fuser_naming_a_user_that_is_not_utf8_still_names_the_holder(unshare):
    """Before the fix: `UnicodeDecodeError` out of the probe."""
    seen = _in_namespace(unshare, "passwd")
    assert len(seen["holders"]) == 1
    assert seen == {"holders": seen["holders"], "got": seen["holders"], "error": None}
