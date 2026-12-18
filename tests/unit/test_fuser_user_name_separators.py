"""A user name holding a character Python counts as a line break or a space
costs no PID.

fuser prints a user name as it is, and /etc/passwd allows any byte in one but
`:` and a newline. psmisc ends its lines with `\\n` and pads its cells with ASCII
spaces, but the probe split its output with `str.splitlines()`, which also
breaks at U+001C-U+001E, U+0085 and U+2028/9, and matched cells with Unicode
`\\s` and `\\d`. So a name such as `1\\x1c` left a line holding only `1`, which
read as PID 1 (init: always a process, so the /proc check kept it), and a name
such as `a\\x1c٣` filled the PID cell of an empty row with 3.

Found by `tests/property/test_gpu_holder_probe_properties.py`
(`test_a_user_name_of_any_bytes_costs_no_pid`, falsified by `b"1\\x1c"`).
"""

from __future__ import annotations

import pytest

from tests.unit.test_fuser_nvidia_pids_survivors import _probe

INDENT = " " * 21
HEADER = f"{INDENT}USER        PID ACCESS COMMAND\n/dev/nvidia0:\n"

NAMES = {
    "file_separator": b"1\x1c",
    "group_separator": b"1\x1d",
    "record_separator": b"1\x1e",
    "next_line": "1\u0085".encode(),
    "line_separator": "1\u2028".encode(),
    "paragraph_separator": "1\u2029".encode(),
    "separator_then_an_arabic_digit": "a\x1c\u0663".encode(),
    "nbsp_then_digits": "a\u00a07".encode(),
}


def _row(name: bytes) -> str:
    """A table row as psmisc writes it with the streams apart: the PID cell empty."""
    return (INDENT.encode() + name + b"      f.... python3\n").decode("utf-8", errors="replace")


@pytest.mark.parametrize("name", list(NAMES.values()), ids=list(NAMES))
def test_a_user_name_with_a_unicode_separator_costs_no_pid(monkeypatch, name):
    # The holder of the GPU, 4242, is on stdout; the bystander row with the odd
    # name holds no PID of its own. /proc has both 4242 and every PID the name
    # could be misread as, so only the parse decides.
    live = {4242, 1, 3, 7}
    got = _probe(monkeypatch, stdout="  4242", stderr=HEADER + _row(name), live=live).pids
    assert got == {4242}


def test_a_plain_name_and_a_merged_row_still_read(monkeypatch):
    """Control: the ASCII layouts psmisc writes still give their PIDs."""
    live = {4242, 77}
    apart = _probe(monkeypatch, stdout="  4242", stderr=HEADER + _row(b"alice"), live=live)
    assert apart.pids == {4242}
    merged = HEADER + f"{INDENT}alice        77 f.... python3\n"
    assert _probe(monkeypatch, stderr=merged, live=live).pids == {77}
