"""Exact behaviour of `jobd.subreaper._read_ppid`.

The nightly mutation run (#189) left 5 of its mutants alive. Its only callers
in the tests were a synthetic sweep, whose every stat line had a plain
`<pid> (<comm>) <state> <ppid> ...` shape with at least six fields, and a real
fork whose `comm` had no parenthesis in it. Never observed: a `comm` holding a
`)` (the reason the parse slices from the LAST one), a `)` at offset 0, a line
with exactly the two fields it needs, no `)` at all, a ppid that is not a
number, and what it opens.

Two kinds of test, because each sees what the other cannot:

* A stand-in `open` in the module, which records the path asked for and
  serves a scripted stat line (or raises). Every case is in one table and
  every answer is compared exactly; each test that makes the parse give up
  runs a line that parses on the same rig first.
* The real kernel: a child that renames its own `comm` to one that looks like
  the fields that follow it, so only a parse that skips to the last `)` reads
  this process as its parent.
"""

from __future__ import annotations

import errno
import io
import os
import subprocess
import sys

import pytest

from jobd import subreaper

PID = 4242


class _Stat:
    """Stands in for `open`: one scripted stat line, or an error, per call.

    The line is served as bytes, as the kernel serves it: `_read_ppid` opens
    the file in binary mode (see `test_read_ppid_non_utf8_comm.py`).
    """

    def __init__(self) -> None:
        self.text: str | bytes = ""
        self.error: OSError | None = None
        self.opened: list[tuple] = []

    def __call__(self, *args, **kwargs):
        self.opened.append((args, kwargs))
        if self.error is not None:
            raise self.error
        raw = self.text if isinstance(self.text, bytes) else self.text.encode()
        return io.BytesIO(raw)


@pytest.fixture
def stat(monkeypatch) -> _Stat:
    s = _Stat()
    # A module global shadows the builtin for the function, and nothing else.
    monkeypatch.setattr(subreaper, "open", s, raising=False)
    return s


def _read(stat: _Stat, text: str | bytes) -> int | None:
    stat.text = text
    return subreaper._read_ppid(PID)


# (stat line, ppid it holds or None). Each line is read on its own.
PARSES = [
    # the kernel's shape
    ("4242 (python3) S 77 4242 4242 0 -1 4194560 0", 77),
    # comm holds ") <state> <num>": only the LAST ")" ends it
    ("4242 (a) S 7 (b) R 9 1 1", 9),
    ("4242 (x) Z 3) S 55 0", 55),
    # exactly the two fields it needs after the comm
    ("4242 (x) S 9", 9),
    # the ")" is the first character
    (") R 31 0", 31),
    # no space after the ")": the fields are split on whitespace, not offset
    ("4242 (x)R 42 0", 42),
    # a trailing newline, as /proc gives it
    ("4242 (x) S 1\n", 1),
    # a comm that is not UTF-8: half a character at the 15-byte cut, and bytes
    # that encode nothing with a ")" among them; only what follows the last
    # ")" is parsed, and it is the kernel's ASCII
    (b"4242 (aaaaaaaaaaaaaa\xc3) S 66 0\n", 66),
    (b"4242 (\xff\xfe) 9) S 67 0\n", 67),
]
REFUSES = [
    # only the state after the comm
    "4242 (x) S",
    "4242 (x) S\n",
    # nothing after the comm
    "4242 (x)",
    # no ")" at all: nothing marks where the comm ends, though a number sits
    # where the ppid would be if the line were split from the start
    "4242 9 9",
    "7 9",
    # a ppid that is not a number
    "4242 (x) S abc 0",
    "4242 (x) S 1.5 0",
    # empty file
    "",
]


@pytest.mark.parametrize(("text", "ppid"), PARSES)
def test_a_stat_line_gives_the_ppid_after_the_last_paren(stat, text, ppid):
    got = _read(stat, text)
    assert got == ppid
    assert type(got) is int
    assert stat.opened == [((f"/proc/{PID}/stat", "rb"), {})]


@pytest.mark.parametrize("text", REFUSES)
def test_a_stat_line_with_no_ppid_gives_none(stat, text):
    # Control: on the same rig a well-formed line parses.
    assert _read(stat, "4242 (x) S 77 0") == 77

    assert _read(stat, text) is None
    assert stat.opened == [((f"/proc/{PID}/stat", "rb"), {})] * 2


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError(errno.ENOENT, "No such file or directory"),
        ProcessLookupError(errno.ESRCH, "No such process"),
        PermissionError(errno.EACCES, "Permission denied"),
        OSError(errno.EIO, "Input/output error"),
    ],
    ids=["ENOENT", "ESRCH", "EACCES", "EIO"],
)
def test_a_stat_that_cannot_be_opened_gives_none(stat, error):
    assert _read(stat, "4242 (x) S 77 0") == 77  # control

    stat.error = error
    assert subreaper._read_ppid(PID) is None
    assert stat.opened == [((f"/proc/{PID}/stat", "rb"), {})] * 2

    stat.error = None  # nothing is kept from the failure
    assert _read(stat, "4242 (x) S 78 0") == 78


def test_each_pid_opens_its_own_stat(stat):
    stat.text = "1 (x) S 5 0"
    assert subreaper._read_ppid(1) == 5
    assert subreaper._read_ppid(31337) == 5
    assert stat.opened == [(("/proc/1/stat", "rb"), {}), (("/proc/31337/stat", "rb"), {})]


# --- the real kernel ------------------------------------------------------------

needs_proc = pytest.mark.skipif(
    sys.platform != "linux" or not os.path.isdir("/proc"), reason="needs Linux /proc"
)

# 15 bytes at most (TASK_COMM_LEN - 1). Read from the first ")", the line would
# give "1" as the ppid, which is not this process's PID.
_FAKE_COMM = "x) S 1 2 3 4 5"


@needs_proc
def test_the_real_kernel_line_for_a_child_whose_comm_has_a_paren():
    assert len(_FAKE_COMM.encode()) <= 15
    child = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys\n"
            f"open('/proc/self/comm', 'w').write({_FAKE_COMM!r})\n"
            "print('ready', flush=True)\n"
            "sys.stdin.read()\n",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline() == "ready\n"  # the comm is renamed by now
        with open(f"/proc/{child.pid}/comm") as fh:
            assert fh.read() == _FAKE_COMM + "\n"  # the kernel kept it as written

        assert subreaper._read_ppid(child.pid) == os.getpid()
        # Control: this process's own line, with a plain comm, reads the same way.
        assert subreaper._read_ppid(os.getpid()) == os.getppid()
    finally:
        child.communicate(input="", timeout=30)

    assert child.returncode == 0
    # Reaped: there is no stat to read any more.
    assert subreaper._read_ppid(child.pid) is None
