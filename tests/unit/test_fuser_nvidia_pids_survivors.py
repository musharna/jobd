"""What `_fuser_nvidia_pids` runs, logs and returns, input by input.

The nightly mutation run (#189) left 46 of the function's 66 mutants alive (the
same 46 in a local run on main). The one of its three tests that reads output
made `subprocess.run` return a single layout (the PIDs inline in stderr, nothing
on stdout) and forced every `/proc` read to miss; none looked at what the
function passes to `fuser`, what it logs, or which numbers in the output it
keeps. So `fuser`'s arguments and its timeout, both log lines, the whole stdout
half of the output, how the table's header is told from a row, every edge of the
PID range and the `/proc` check could all change unseen.

Everything the function reaches for outside itself is replaced on the module and
every call is recorded (`_probe`), so each test says exactly what was asked of
`fuser`, `shutil.which` and `/proc`, not only what came back. The real `fuser`
and the real `/proc` are driven in test_fuser_nvidia_pids_real_execution.py.
"""

from __future__ import annotations

import io
import logging
import subprocess
import sys
from types import SimpleNamespace

from jobd import gpu_holder_probe

LOGGER = "jobd.gpu_holder_probe"
FUSER = "/usr/bin/fuser"

# What psmisc 23.7's `fuser -v` printed on Linux for two temp files, both held
# open by two processes (root's `python3` and nobody's `torchrun`). Edited only in
# its paths (the temp paths became `/dev/nvidia*` names) and its PIDs.
#
# The two streams captured apart, as the function captures them: the PID column
# goes to stdout (each PID once per file it holds, a bare list with no trailing
# newline) and the table, with that column empty, to stderr.
APART_STDOUT = " 14358 14745 14358 14745"
APART_STDERR = (
    "                     USER        PID ACCESS COMMAND\n"
    "/dev/nvidia0:\n"
    "                     root      f.... python3\n"
    "                     nobody    f.... torchrun\n"
    "/dev/nvidiactl:\n"
    "                     root      f.... python3\n"
    "                     nobody    f.... torchrun\n"
)
# The same run with the streams merged (a pipe or a terminal gave the same
# text): each PID sits in its column.
MERGED = (
    "                     USER        PID ACCESS COMMAND\n"
    "/dev/nvidia0:\n"
    "                     root      14358 f.... python3\n"
    "                     nobody    14745 f.... torchrun\n"
    "/dev/nvidiactl:\n"
    "                     root      14358 f.... python3\n"
    "                     nobody    14745 f.... torchrun\n"
)


def _probe(
    monkeypatch,
    *,
    stdout="",
    stderr="",
    returncode=0,
    nodes=("/dev/nvidia0", "/dev/nvidiactl"),
    fuser_path=FUSER,
    live=None,
    error=None,
):
    """Call `_fuser_nvidia_pids` once against a faked outside world.

    `fuser_path` is what `shutil.which` answers, `error` what `subprocess.run`
    raises, and `live` the PIDs that have a `/proc/<pid>/comm` (None: no /proc at
    all, as on a host without one). Returns what was asked and what came back.
    """
    seen = SimpleNamespace(which=[], run=[], opened=[], pids=None)

    def fake_which(cmd):
        seen.which.append(cmd)
        return fuser_path

    def fake_run(*args, **kwargs):
        seen.run.append((args, kwargs))
        if error is not None:
            raise error
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    def fake_open(path, *args, **kwargs):
        seen.opened.append((path, args, kwargs))
        for pid in live or ():
            if path == f"/proc/{pid}/comm":
                return io.StringIO("python3\n")
        raise FileNotFoundError(path)

    monkeypatch.setattr(gpu_holder_probe, "_nvidia_dev_nodes", lambda: list(nodes))
    monkeypatch.setattr(gpu_holder_probe, "shutil", SimpleNamespace(which=fake_which))
    monkeypatch.setattr(
        gpu_holder_probe,
        "subprocess",
        SimpleNamespace(run=fake_run, TimeoutExpired=subprocess.TimeoutExpired),
    )
    # The module has no global `open`; this one shadows the builtin for it alone.
    monkeypatch.setattr(gpu_holder_probe, "open", fake_open, raising=False)
    # `live=None` is a host with no /proc at all; any set, even an empty one, is a
    # host whose /proc has exactly those PIDs.
    monkeypatch.setattr(gpu_holder_probe, "_proc_mounted", lambda: live is not None)
    seen.pids = gpu_holder_probe._fuser_nvidia_pids()
    return seen


def _logs(caplog) -> list[tuple[int, str]]:
    return [(r.levelno, r.getMessage()) for r in caplog.records if r.name == LOGGER]


def test_no_device_nodes_means_fuser_is_neither_looked_up_nor_run(monkeypatch):
    """The CPU-only and WSL path. The same call with one node, the control, looks
    fuser up, runs it and returns what it printed."""
    none = _probe(monkeypatch, nodes=(), stdout="4242")
    assert none.pids == set()
    assert none.which == []
    assert none.run == []

    one = _probe(monkeypatch, nodes=("/dev/nvidia0",), stdout="4242")
    assert one.pids == {4242}
    assert one.which == ["fuser"]
    assert len(one.run) == 1


def test_a_missing_fuser_is_looked_up_by_name_and_skips_the_run(monkeypatch, caplog):
    """`shutil.which` is asked for exactly "fuser"; a miss logs one DEBUG line and
    runs nothing. Found, the control, it runs and logs nothing."""
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        missing = _probe(monkeypatch, fuser_path=None, stdout="4242")
    assert missing.pids == set()
    assert missing.which == ["fuser"]
    assert missing.run == []
    assert _logs(caplog) == [(logging.DEBUG, "fuser binary not on PATH; skipping device probe")]

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        found = _probe(monkeypatch, stdout="4242")
    assert found.pids == {4242}
    assert found.which == ["fuser"]
    assert len(found.run) == 1
    assert _logs(caplog) == []


def test_fuser_is_run_verbosely_on_every_node_with_both_streams_as_text_within_5_s(monkeypatch):
    """The whole call: argv (a list, in this order, every node), the two capture
    flags, the decoding that cannot raise, and the timeout. Nothing else is passed."""
    seen = _probe(monkeypatch, nodes=("/dev/nvidia0", "/dev/nvidiactl"), stdout="4242")
    assert seen.run == [
        (
            (["fuser", "-v", "/dev/nvidia0", "/dev/nvidiactl"],),
            {"capture_output": True, "text": True, "errors": "replace", "timeout": 5},
        )
    ]
    assert seen.pids == {4242}


def test_a_fuser_that_cannot_run_is_logged_with_its_error_and_yields_nothing(monkeypatch, caplog):
    """A missing binary, a refused exec and a timeout each log one WARNING that
    carries the error itself. The run that raises nothing, the control, returns
    its PIDs and logs nothing."""
    errors = [
        FileNotFoundError(2, "No such file or directory"),
        PermissionError(13, "Permission denied"),
        subprocess.TimeoutExpired(["fuser", "-v", "/dev/nvidia0"], 5),
    ]
    for error in errors:
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            failed = _probe(monkeypatch, error=error, stdout="4242")
        assert failed.pids == set()
        assert _logs(caplog) == [(logging.WARNING, f"fuser invocation failed: {error}")]

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        ok = _probe(monkeypatch, stdout="4242")
    assert ok.pids == {4242}
    assert _logs(caplog) == []


def test_pids_come_back_from_whichever_stream_fuser_writes_them_to(monkeypatch):
    """psmisc 23.7 writes the PID column to stdout and the table to stderr; with
    the streams merged the PIDs are inline in the table. Each stream alone is
    read, and the exit status is not consulted (the function's own comment says
    it does not gate on it). A stream that is None, or both empty, is no PIDs
    and no crash."""
    row = "root      1234 F.... python"
    assert _probe(monkeypatch, stderr=row, stdout="").pids == {1234}
    assert _probe(monkeypatch, stderr="", stdout="5678").pids == {5678}
    assert _probe(monkeypatch, stderr=row, stdout="5678", returncode=1).pids == {1234, 5678}
    assert _probe(monkeypatch, stderr=None, stdout="5678").pids == {5678}
    assert _probe(monkeypatch, stderr=row, stdout=None).pids == {1234}
    assert _probe(monkeypatch, stderr=None, stdout=None).pids == set()
    assert _probe(monkeypatch, stderr="", stdout="").pids == set()


def test_the_two_streams_are_split_onto_separate_lines_before_they_are_read(monkeypatch):
    """stderr's last line has no newline and stdout's first is a PID: joined with
    anything but a newline, that PID would run into the command name."""
    seen = _probe(monkeypatch, stderr="root      1234 F.... python", stdout="5678")
    assert seen.pids == {1234, 5678}


def test_the_layout_psmisc_writes_to_two_pipes_gives_both_pids(monkeypatch):
    """Recorded from the real tool: stdout is the PIDs, stderr a table with no PID
    cells. Both processes hold both nodes, so each PID is printed twice and
    comes back once."""
    seen = _probe(monkeypatch, stderr=APART_STDERR, stdout=APART_STDOUT, live={14358, 14745})
    assert seen.pids == {14358, 14745}


def test_the_layout_psmisc_writes_to_a_terminal_gives_both_pids(monkeypatch):
    """Recorded from the real tool with the streams merged: the PIDs inline."""
    seen = _probe(monkeypatch, stderr=MERGED, stdout="", live={14358, 14745})
    assert seen.pids == {14358, 14745}


def test_header_rows_are_never_read_but_rows_that_only_mention_pid_or_access_are(monkeypatch):
    """The table's header yields nothing, whatever stray number it carries and
    wherever it stands (a second header does not end the read). A row whose
    command column merely says PID or ACCESS is a process and is kept: that
    column may say anything."""
    stderr = (
        "                     USER        PID ACCESS COMMAND 7777\n"
        "/dev/nvidia0:        root       1111 F.... PIDfile\n"
        "                     alice      2222 F.... ACCESSd\n"
        "                     USER        PID ACCESS COMMAND 8888\n"
        "                     bob        3333 F.... python\n"
    )
    seen = _probe(monkeypatch, stderr=stderr)
    assert seen.pids == {1111, 2222, 3333}


def test_a_pid_is_kept_from_1_up_to_but_not_including_two_to_the_22nd(monkeypatch):
    """0 is no process; 1 is (init, or a container's); 4194303 is the largest PID
    Linux hands out; 4194304 and above are formatting or masks, not PIDs."""
    seen = _probe(monkeypatch, stdout="0 1 4194303 4194304 8388607 8388608")
    assert seen.pids == {1, 4194303}


def test_a_number_int_cannot_read_is_skipped_and_the_rest_of_its_line_is_kept(monkeypatch):
    """`int()` refuses a string of more than 4300 digits (set explicitly here, and
    put back). The token is dropped alone: a PID after it on the same line still
    counts, and so does the same PID on its own."""
    before = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        after = _probe(monkeypatch, stdout="9" * 4301 + " 4242")
        alone = _probe(monkeypatch, stdout="4242")
    finally:
        sys.set_int_max_str_digits(before)
    assert after.pids == {4242}
    assert alone.pids == {4242}


def test_pids_without_a_proc_entry_are_dropped_and_every_candidate_is_checked(monkeypatch):
    """The second pass opens exactly `/proc/<pid>/comm`, with no mode, for every
    candidate, and keeps those that exist. The two cases swap which PID is alive
    so that, whichever of the two a set walks first, a dead one stands ahead of a
    live one in one of them: a check that stops at the first miss loses a PID."""
    paths = ["/proc/111/comm", "/proc/222/comm"]
    for live in ({111}, {222}):
        seen = _probe(monkeypatch, stdout="111 222", live=live)
        assert seen.pids == live
        assert sorted(path for path, _, _ in seen.opened) == paths
        assert all((args, kwargs) == ((), {}) for _, args, kwargs in seen.opened)

    both = _probe(monkeypatch, stdout="111 222", live={111, 222})
    assert both.pids == {111, 222}


def test_with_no_proc_at_all_the_candidates_come_back_unchecked(monkeypatch):
    """A host without /proc (the non-Linux test environments the fallback is for):
    nothing is opened, and the raw set is returned rather than nothing. With /proc
    there and one candidate alive the same call returns that one alone, and with
    none alive it returns nothing (it used to fall back to the raw set then too)."""
    seen = _probe(monkeypatch, stdout="111 222", live=None)
    assert seen.pids == {111, 222}
    assert seen.opened == []

    one = _probe(monkeypatch, stdout="111 222", live={222})
    assert one.pids == {222}
    assert sorted(path for path, _, _ in one.opened) == ["/proc/111/comm", "/proc/222/comm"]

    none = _probe(monkeypatch, stdout="111 222", live=set())
    assert none.pids == set()
