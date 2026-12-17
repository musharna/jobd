"""Property tests for `jobd.procident`: the invariants every input must keep.

1. `parse_stat` returns field 3 and field 22 of any well-formed stat line,
   whatever the comm field holds (`)`, spaces, newlines, any code point), and
   any start time, however large.
2. `parse_stat` refuses with ValueError, and only ValueError, a line with no
   `)` or fewer than 20 fields after the last one.
3. `read_stat` agrees with `parse_stat` on the text, for any comm BYTES: a
   process name that is not UTF-8 never makes it raise.
4. `read_identity` returns a whole identity whose `cmd` and `cwd` always encode
   as UTF-8 JSON (what `job adopt` must send), whatever bytes `/proc` held; and
   refuses with ValueError exactly when the PID is not its own thread group.

Each runs against a `/proc` of files in a fresh temporary directory per
example (`procident._PROC` pointed at it); the real kernel is driven by
`tests/unit/test_procident_correctness.py`.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from jobd import procident

PID = 4242

# "X" (dead) is left out: whether it counts as exited is an open question (PR body).
states = st.sampled_from(list("RSDZTtWKPI"))
ticks = st.integers(min_value=0, max_value=2**64 - 1)
other_fields = st.lists(
    st.integers(min_value=-(2**63), max_value=2**64 - 1), min_size=18, max_size=18
)
trailer = st.lists(st.integers(min_value=0, max_value=2**63), min_size=0, max_size=32)


def _line(comm: str, state: str, fields: list[int], start: int, rest: list[int]) -> str:
    return f"{PID} ({comm}) {state} " + " ".join(map(str, [*fields, start, *rest])) + "\n"


@given(comm=st.text(max_size=64), state=states, fields=other_fields, start=ticks, rest=trailer)
def test_parse_stat_reads_state_and_start_whatever_the_comm(comm, state, fields, start, rest):
    got = procident.parse_stat(_line(comm, state, fields, start, rest))
    assert got == procident.ProcStat(start_ticks=start, state=state)


@given(head=st.text(max_size=40), n=st.integers(min_value=0, max_value=19))
def test_parse_stat_refuses_a_short_or_unparenthesised_line_with_valueerror(head, n):
    short = f"{PID} ({head}) " + " ".join(["1"] * n)
    with pytest.raises(ValueError) as exc:
        procident.parse_stat(short)
    assert type(exc.value) is ValueError
    assert str(exc.value).startswith("unparseable /proc stat line: ")
    # positive control: one more field and the same head parses
    full = short + " 1" * (20 - n)
    assert procident.parse_stat(full).start_ticks == 1


@given(text=st.text(alphabet=st.characters(blacklist_characters=")"), max_size=200))
def test_parse_stat_refuses_any_text_without_a_close_paren(text):
    with pytest.raises(ValueError) as exc:
        procident.parse_stat(text)
    assert type(exc.value) is ValueError


class _FakeProc:
    """A one-process `/proc` in a fresh directory, `procident._PROC` aimed at it."""

    def __init__(self, root: Path) -> None:
        self.dir = root / str(PID)
        self.dir.mkdir()

    def write(
        self,
        *,
        stat: bytes,
        tgid: int = PID,
        cmdline: bytes = b"python3\0train.py\0",
        cwd: bytes = b"/srv/work",
    ) -> None:
        (self.dir / "stat").write_bytes(stat)
        (self.dir / "status").write_text(f"Name:\tx\nTgid:\t{tgid}\nPid:\t{PID}\n")
        (self.dir / "cmdline").write_bytes(cmdline)
        os.symlink(cwd, os.fsencode(self.dir / "cwd"))


@pytest.fixture
def fake_proc_factory():
    """Each call: a fresh `/proc` and `_PROC` / `sys.platform` set for it.
    Function-scoped fixtures are not reset between hypothesis examples, so the
    directory is made per example here rather than from `tmp_path`."""
    mp = pytest.MonkeyPatch()
    dirs: list[tempfile.TemporaryDirectory] = []

    def make() -> _FakeProc:
        d = tempfile.TemporaryDirectory()
        dirs.append(d)
        mp.setattr(sys, "platform", "linux")
        mp.setattr(procident, "_PROC", Path(d.name))
        return _FakeProc(Path(d.name))

    yield make
    mp.undo()
    for d in dirs:
        d.cleanup()


@settings(max_examples=150, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(comm=st.binary(max_size=32), state=states, fields=other_fields, start=ticks)
def test_read_stat_reads_any_comm_bytes(fake_proc_factory, comm, state, fields, start):
    proc = fake_proc_factory()
    line = (
        f"{PID} (".encode() + comm + _line("", state, fields, start, [])[len(f"{PID} (") :].encode()
    )
    proc.write(stat=line)
    assert procident.read_stat(PID) == procident.ProcStat(start_ticks=start, state=state)
    assert procident.is_same_live_process(PID, start) is (state != "Z")
    assert procident.is_same_live_process(PID, start + 1) is False


def _no_nul(b: bytes) -> bytes:
    return b.replace(b"\0", b"_")


@settings(max_examples=150, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    # an argv element cannot hold a NUL: it is the separator
    args=st.lists(st.binary(max_size=24).map(_no_nul), min_size=1, max_size=8),
    cwd_tail=st.binary(min_size=1, max_size=24).map(_no_nul),
    start=ticks,
    state=states.filter(lambda s: s != "Z"),
)
def test_read_identity_is_whole_and_always_sendable_as_json(
    fake_proc_factory, args, cwd_tail, start, state
):
    proc = fake_proc_factory()
    raw = b"\0".join(args) + b"\0"
    cwd = b"/srv/" + cwd_tail
    proc.write(stat=_line("c", state, [0] * 18, start, []).encode(), cmdline=raw, cwd=cwd)
    expected_cmd = [a.decode("utf-8", "replace") for a in args if a]
    if not expected_cmd:
        with pytest.raises(ValueError, match="no command line"):
            procident.read_identity(PID)
        return
    ident = procident.read_identity(PID)
    assert ident == procident.ProcIdentity(
        pid=PID, start_ticks=start, cmd=expected_cmd, cwd=cwd.decode("utf-8", "replace")
    )
    # what `job adopt` sends; httpx encodes with ensure_ascii=False then UTF-8
    body = {"pid": ident.pid, "start_ticks": ident.start_ticks, "cmd": ident.cmd, "cwd": ident.cwd}
    sent = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
    assert json.loads(sent) == body


@settings(suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(tgid=st.integers(min_value=1, max_value=2**22))
def test_read_identity_refuses_exactly_the_pids_that_are_not_their_own_process(
    fake_proc_factory, tgid
):
    proc = fake_proc_factory()
    proc.write(stat=_line("c", "S", [0] * 18, 7, []).encode(), tgid=tgid)
    if tgid == PID:
        assert procident.read_identity(PID).start_ticks == 7
        return
    with pytest.raises(ValueError) as exc:
        procident.read_identity(PID)
    assert exc.value.args == (
        f"pid {PID} is a thread of process {tgid}, not a process; adopt pid {tgid}",
    )
