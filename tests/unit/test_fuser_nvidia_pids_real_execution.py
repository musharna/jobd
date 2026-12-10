"""Real-execution check: `_fuser_nvidia_pids` against the real `fuser` and the real /proc.

test_fuser_nvidia_pids_survivors.py fakes `subprocess.run`, so it can only hold
the function to the output layouts someone wrote down. This file runs the tool.
A plain temp file stands in for `/dev/nvidia0` (`fuser` treats any file alike),
and a child Python process holds it open: no GPU, no broker, no worker and no
systemd scope is started, only short-lived child processes that the test closes
and reaps.

Skips where there is no Linux /proc or no psmisc `fuser`.
"""

from __future__ import annotations

import contextlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from jobd import gpu_holder_probe

pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("fuser") is None,
    reason="needs Linux and psmisc's fuser",
)

# Takes the command name `fuser` will print (PR_SET_NAME is what `ps` shows as the
# command, with no exec and so no race with the parent), opens the file, says so,
# and blocks until the parent closes its stdin or dies: it cannot outlive the test.
_HOLDER = r"""
import ctypes, sys
name, path = sys.argv[1], sys.argv[2]
PR_SET_NAME = 15
zero = ctypes.c_ulong(0)
ctypes.CDLL(None).prctl(PR_SET_NAME, name.encode(), zero, zero, zero)
held = open(path)
print("held", flush=True)
sys.stdin.read()
"""

_BYSTANDER = "import sys; print('up', flush=True); sys.stdin.read()"


@contextlib.contextmanager
def _child(code: str, *argv: str):
    """A child Python process that has printed its first line; closed and reaped on exit."""
    proc = subprocess.Popen(
        [sys.executable, "-c", code, *argv],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        first = proc.stdout.readline().strip()
        assert first in {"held", "up"}, f"child did not start: {first!r} {proc.stdout.read()!r}"
        yield proc
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()


def test_the_real_fuser_names_the_process_holding_the_file_and_no_other(monkeypatch):
    """Nobody holds the node: no PIDs. One child holds it, another process is
    alive and holds nothing: exactly the holder, not the bystander and not this
    process. The holder lets go: no PIDs again."""
    # Not `tmp_path`: its path carries pytest's run counter (`.../pytest-1/...`),
    # and a number in the path is a number in fuser's table. A parser that reads
    # every number there takes the counter for a PID whenever a process by that
    # number is alive (1 always is). The name of this directory has none.
    with tempfile.TemporaryDirectory(prefix="fuser_probe_") as tmp:
        node = Path(tmp) / "nvidia0"
        node.touch()
        monkeypatch.setattr(gpu_holder_probe, "_nvidia_dev_nodes", lambda: [str(node)])

        assert gpu_holder_probe._fuser_nvidia_pids() == set()

        with _child(_BYSTANDER) as bystander:
            with _child(_HOLDER, "python3", str(node)) as holder:
                got = gpu_holder_probe._fuser_nvidia_pids()
                assert got == {holder.pid}, (got, holder.pid, bystander.pid)

        assert gpu_holder_probe._fuser_nvidia_pids() == set()
