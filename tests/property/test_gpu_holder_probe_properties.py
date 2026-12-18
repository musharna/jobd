"""Property-based checks of `jobd.gpu_holder_probe`'s main invariants.

1. `probe_gpu_holders` returns one row per PID in the union of the two signals,
   sorted, each row's source saying which signals saw it, NVML's first reading
   for a PID on its row, and `known` exactly membership in `known_pids`.
2. `_fuser_nvidia_pids` reads back exactly the holders from any `fuser -v` output
   psmisc can write for them, in either layout (the streams apart, as the probe
   captures them, or merged), whatever numbers the command names, user names and
   paths carry, and whichever nodes are mount points (`kernel`).
3. A user name of any bytes, decoded as the probe decodes it, costs no PID.
4. On any text at all the parser raises nothing and returns only numbers that
   appear in the text, inside the PID range.

The layouts are the ones recorded from psmisc 23.7 (see
tests/unit/test_fuser_nvidia_pids_survivors.py and
tests/unit/test_fuser_nvidia_pids_kernel_exit_bytes.py); the real tool is driven
in tests/unit/test_fuser_nvidia_pids_real_execution.py.
"""

from __future__ import annotations

import re
import string

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from jobd import gpu_holder_probe
from jobd.gpu_holder_probe import GpuHolder
from tests.unit.test_fuser_nvidia_pids_survivors import _probe

PID_LIMIT = 1 << 22
pids = st.integers(min_value=1, max_value=PID_LIMIT - 1)

# --- 1. the union ---------------------------------------------------------------

nvml_rows = st.lists(st.tuples(pids, st.integers(0, 7), st.integers(0, 1 << 20)), max_size=12)


@settings(max_examples=300, deadline=None)
@given(
    nvml=nvml_rows,
    fuser=st.sets(pids, max_size=12),
    known=st.none() | st.sets(pids, max_size=12),
    # Draw known PIDs from the rows too, so that `known=True` is actually hit.
    data=st.data(),
)
def test_probe_is_the_sorted_union_with_each_rows_source_and_reading(nvml, fuser, known, data):
    if known is not None:
        seen = sorted({p for p, _, _ in nvml} | fuser)
        if seen:
            known = known | set(data.draw(st.lists(st.sampled_from(seen), max_size=4)))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gpu_holder_probe, "_nvml_processes", lambda: list(nvml))
        mp.setattr(gpu_holder_probe, "_fuser_nvidia_pids", lambda: set(fuser))
        got = gpu_holder_probe.probe_gpu_holders(known_pids=known)

    first: dict[int, tuple[int, int]] = {}
    for pid, gpu, mem in nvml:
        first.setdefault(pid, (gpu, mem))
    expected = []
    for pid in sorted(set(first) | fuser):
        gpu, mem = first.get(pid, (None, None))
        source = "both" if pid in first and pid in fuser else "nvml" if pid in first else "fuser"
        expected.append(
            GpuHolder(
                pid=pid,
                gpu_id=gpu,
                mem_mb=mem,
                source=source,
                known=known is not None and pid in known,
            )
        )
    assert got == expected


# --- 2. psmisc's layouts ----------------------------------------------------------

# A command name as psmisc prints it: escaped to printable, no spaces. Digits and
# dots are weighted in, since a number there is what the parser must not read.
commands = st.text(
    alphabet=string.ascii_letters + string.digits + "._-/\\", min_size=1, max_size=15
)
users = st.sampled_from(["root", "alice", "nobody", "(unknown)", "1000", "u2"])
accesses = st.sampled_from(["f....", "F....", "f...m", "F...m", "..c.."])
node_paths = st.sampled_from(
    ["/dev/nvidia0", "/dev/nvidia1", "/dev/nvidiactl", "/dev/nvidia-uvm", "/tmp/pytest-12/nvidia0"]
)
holder = st.tuples(pids, users, accesses, commands)
node = st.tuples(node_paths, st.booleans(), st.lists(holder, max_size=4, unique_by=lambda h: h[0]))
nodes = st.lists(node, min_size=1, max_size=4)

INDENT = " " * 21


def _apart(layout):
    """stdout: per node, `kernel` for a mount point and ` %5d` per holder, one
    line; stderr: the table with an empty PID cell."""
    out, err = [], [f"{INDENT}USER        PID ACCESS COMMAND"]
    for path, is_mount, holders in layout:
        err.append(f"{path}:")
        if is_mount:
            out.append("kernel")
            err.append(f"{INDENT}{'root':<8}  mount {path}")
        for pid, user, access, command in holders:
            out.append(f" {pid:5d}")
            err.append(f"{INDENT}{user:<8}  {access} {command}")
    return "".join(out), "\n".join(err) + "\n"


def _merged(layout, *, inline_first):
    """The PID cell filled in (`%-8s %6d`), `kernel` in it on a mount row; a
    path may carry its first row on its own line (`/dev/nvidia0:        root ...`)."""
    lines = [f"{INDENT}USER        PID ACCESS COMMAND"]
    for path, is_mount, holders in layout:
        rows = []
        if is_mount:
            rows.append(f"{'root':<8} kernel mount {path}")
        rows += [f"{user:<8} {pid:>6} {access} {command}" for pid, user, access, command in holders]
        if inline_first and rows:
            lines.append(f"{path + ':':<20} {rows[0]}")
            rows = rows[1:]
        else:
            lines.append(f"{path}:")
        lines += [INDENT + r for r in rows]
    return "\n".join(lines) + "\n"


def _holders(layout) -> set[int]:
    return {pid for _, _, hs in layout for pid, *_ in hs}


@settings(max_examples=300, deadline=None)
@given(layout=nodes, inline_first=st.booleans(), proc=st.booleans())
def test_every_layout_reads_back_exactly_the_holders(layout, inline_first, proc):
    """With no /proc the parse is returned as it is, so an artifact read as a PID
    shows; with /proc holding just the holders, the filter changes nothing."""
    want = _holders(layout)
    live = want if proc else None
    with pytest.MonkeyPatch.context() as mp:
        stdout, stderr = _apart(layout)
        assert _probe(mp, stdout=stdout, stderr=stderr, live=live).pids == want
        merged = _merged(layout, inline_first=inline_first)
        assert _probe(mp, stderr=merged, live=live).pids == want


@settings(max_examples=200, deadline=None)
@given(layout=nodes, data=st.data())
def test_with_proc_only_live_holders_come_back(layout, data):
    """The /proc pass keeps exactly the holders that are alive, none alive
    included (no fallback to the raw set)."""
    holders = sorted(_holders(layout))
    alive = set(data.draw(st.lists(st.sampled_from(holders)))) if holders else set()
    stdout, stderr = _apart(layout)
    with pytest.MonkeyPatch.context() as mp:
        assert _probe(mp, stdout=stdout, stderr=stderr, live=alive).pids == alive


# --- 3. user names of any bytes ---------------------------------------------------

# Anything /etc/passwd can hold in a name: no ':' and no line break; ASCII
# whitespace is left out too, since psmisc prints the name as one cell.
name_bytes = st.binary(min_size=1, max_size=12).filter(
    lambda b: not any(c in b for c in b":\n\r\t\x0b\x0c ")
)


@settings(max_examples=300, deadline=None)
@given(layout=nodes, names=st.lists(name_bytes, min_size=1, max_size=4))
# Found on CI: `str.splitlines()` broke the row at U+001C and read the `1` as a PID.
@example(layout=[("/dev/nvidia0", False, [])], names=[b"1\x1c"])
def test_a_user_name_of_any_bytes_costs_no_pid(layout, names):
    """The table, with a row per name, is encoded as fuser writes it and decoded
    as the probe reads it (`errors="replace"`); the PIDs on stdout all come back.
    (The streams apart, as the probe captures them: the table carries no PID.)"""
    stdout, stderr = _apart(layout)
    rows = b"".join(INDENT.encode() + name + b"      f.... python3\n" for name in names)
    decoded = (stderr.encode() + rows).decode("utf-8", errors="replace")
    with pytest.MonkeyPatch.context() as mp:
        assert _probe(mp, stdout=stdout, stderr=decoded).pids == _holders(layout)


# --- 4. any text ------------------------------------------------------------------


@settings(max_examples=500, deadline=None)
@given(
    stdout=st.text(alphabet=string.printable + "�", max_size=200)
    | st.text(alphabet=string.digits + " \nkernl", max_size=200),
    stderr=st.text(max_size=200),
)
def test_any_text_parses_without_raising_to_numbers_it_contains(stdout, stderr):
    with pytest.MonkeyPatch.context() as mp:
        got = _probe(mp, stdout=stdout, stderr=stderr).pids
    numbers = {int(n) for n in re.findall(r"\d+", stdout + "\n" + stderr)}
    assert got <= numbers
    assert all(1 <= p < PID_LIMIT for p in got)
