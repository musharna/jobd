"""A number that is not in fuser's PID column is not a PID.

`_fuser_nvidia_pids` used to read every run of digits in fuser's output as a
candidate PID and leave the artifacts to a check that the PID exists in /proc.
That check cannot tell an artifact from a process: the command column of a
holder running as `python3.11` carries an 11, and a low PID such as 11 is
normally a kernel thread, which exists, so it passed and `/gpu-holders` listed it
as an unknown holder of the GPU. With the real fuser on this host a holder named
`python3.11` returned PID 11 (`kworker/0:1-events`) and one named `node-18`
returned 18 (`migration/0`). Any other number the parser met was read the same
way: a user cell that is a number, a path with digits in it and a message naming
`/proc/<pid>/fd/<n>`.

Found by the real-execution test that kills the nightly's survivors in the
stdout and `/proc` paths (#189): with psmisc 23.7 the PIDs are on stdout and
the table on stderr has no PID cells, so every number in it is an artifact.

Each test holds the PIDs that fuser really reports to the exact set, with every
artifact made a live process so that /proc cannot hide it.
"""

from __future__ import annotations

import os
import shutil
import sys

import pytest

from jobd import gpu_holder_probe
from tests.unit.test_fuser_nvidia_pids_real_execution import _HOLDER, _child
from tests.unit.test_fuser_nvidia_pids_survivors import _probe

# Three holders, each under a command name that carries a number; the last runs
# as a user with no name, which psmisc 23.7 prints as `(unknown)`. The PIDs are
# 8059, 8060 and 9001.
APART_STDOUT = "  8059  8060  9001  8059  8060  9001"
APART_STDERR = (
    "                     USER        PID ACCESS COMMAND\n"
    "/dev/nvidia0:\n"
    "                     root      f.... python3.11\n"
    "                     alice     f.... node-18\n"
    "                     (unknown)  f.... worker.7\n"
    "/dev/nvidiactl:\n"
    "                     root      f.... python3.11\n"
    "                     alice     f.... node-18\n"
    "                     (unknown)  f.... worker.7\n"
)
# The same holders with the streams merged: the PIDs are inline.
MERGED = (
    "                     USER        PID ACCESS COMMAND\n"
    "/dev/nvidia0:\n"
    "                     root      8059 f.... python3.11\n"
    "                     alice     8060 f.... node-18\n"
    "                     (unknown) 9001 f.... worker.7\n"
)
HOLDERS = {8059, 8060, 9001}
# Every number in the command column above, alive as a process.
ARTIFACTS = {11, 18, 7}


def test_numbers_in_the_command_column_are_not_pids_with_the_streams_apart(monkeypatch):
    """psmisc 23.7 on two pipes: the PIDs on stdout, the table (no PID cells) on
    stderr. 11, 18 and 7 are alive and sit in that table; only the three holders
    are returned."""
    seen = _probe(monkeypatch, stderr=APART_STDERR, stdout=APART_STDOUT, live=HOLDERS | ARTIFACTS)
    assert seen.pids == HOLDERS


def test_numbers_in_the_command_column_are_not_pids_with_the_streams_merged(monkeypatch):
    """The same holders with their PIDs inline: the PID cell is read, the number
    after it in the command column is not."""
    seen = _probe(monkeypatch, stderr=MERGED, stdout="", live=HOLDERS | ARTIFACTS)
    assert seen.pids == HOLDERS


def test_lines_that_carry_numbers_but_name_no_pid_are_not_read(monkeypatch):
    """A diagnostic naming `/proc/<pid>/fd/<n>`, a node path with digits in it, a
    header with a stray number and a row whose PID cell is empty and whose user
    cell is a number yield nothing; the row after them still does. (psmisc 23.7
    prints `(unknown)` for a user with no name, not its uid: the numeric user
    cell is here for any fuser that does print one, so that the parser is held to
    the PID column and not to one version's habits.)"""
    stderr = (
        "Cannot stat file /proc/1234/fd/3: Permission denied\n"
        "/tmp/pytest-of-root/pytest-12/test_x0/nvidia0:\n"
        "                     USER        PID ACCESS COMMAND 7777\n"
        "/dev/nvidia1:        1000      f.... python3\n"
        "                     root      4242 F.... python3\n"
    )
    seen = _probe(monkeypatch, stderr=stderr, live={4242, 1234, 3, 12, 7777, 1000})
    assert seen.pids == {4242}


@pytest.mark.skipif(
    sys.platform != "linux" or shutil.which("fuser") is None,
    reason="needs Linux and psmisc's fuser",
)
def test_the_real_fuser_does_not_turn_a_number_in_a_command_name_into_a_pid(tmp_path, monkeypatch):
    """The holder's command name is `holder.<pid of this process>`, so the one
    number in fuser's table is a live process that holds nothing. Reproduces the
    report with the real fuser and the real /proc on any host, without relying on
    which low PIDs it has: with `python3.11` the stray number would be 11."""
    node = tmp_path / "nvidia0"
    node.touch()
    monkeypatch.setattr(gpu_holder_probe, "_nvidia_dev_nodes", lambda: [str(node)])

    with _child(_HOLDER, f"holder.{os.getpid()}", str(node)) as holder:
        got = gpu_holder_probe._fuser_nvidia_pids()

    assert got == {holder.pid}, (got, holder.pid, os.getpid())
