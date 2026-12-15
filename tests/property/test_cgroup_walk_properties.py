"""Properties of `jobd.cgroup_walk` over generated cgroup trees and names.

- `list_scope_pids` returns exactly the real PIDs written into the scope's
  `cgroup.procs` and the cgroups below it, each once, in the order they are
  first met top-down; nothing else (junk lines, `0`, negatives, numbers past
  pid_t) gets through, and reading twice gives the same answer.
- `kill_scope` hands `os.kill` each of those PIDs once, with the signal it
  was given, in that order, and returns them; it never hands it a PID of 0 or
  below (a process group) and never raises on what the file holds.
- `resolve_user_scope_path` refuses exactly the names that are not one
  directory entry, and otherwise answers None or a candidate directory named
  after the unit.

The trees live in throwaway directories; `os.kill` is replaced in the module
only and sends nothing. Deterministic (`derandomize=True`, no example
database) and bounded, so this runs in about a second on every CI pass.
"""

from __future__ import annotations

import os
import signal
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from jobd import cgroup_walk

PROPS = settings(derandomize=True, database=None, deadline=None, max_examples=150)

PID_T_MAX = 2**31 - 1

real_pids = st.integers(min_value=1, max_value=PID_T_MAX)

# Lines that must never be read as a PID: they are not plain ASCII decimal,
# or they are 0 / out of pid_t's range. Spaces around a line are allowed by
# the reader (the kernel writes none), so padding is generated separately.
junk_lines = st.one_of(
    st.integers(max_value=0).map(str),
    st.integers(min_value=PID_T_MAX + 1).map(str),
    st.integers(min_value=1, max_value=10**6).map(lambda n: f"+{n}"),
    st.integers(min_value=10, max_value=10**6).map(lambda n: f"{str(n)[0]}_{str(n)[1:]}"),
    st.sampled_from(["", "abc", "1.5", "0x10", "\u0661\u0662", "\uff11", "1e3", "-"]),
    st.text(
        # No line boundaries: the kernel separates entries with "\n", and
        # str.splitlines() also splits on these.
        alphabet=st.characters(
            blacklist_categories=("Cs",),
            blacklist_characters="\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029",
        ),
        max_size=12,
    ).filter(lambda t: not (t.strip().isascii() and t.strip().isdigit())),
)

padding = st.sampled_from(["", " ", "\t", "  "])


@st.composite
def procs_file(draw) -> tuple[str, list[int]]:
    """A `cgroup.procs` text and the PIDs it really names, in line order
    (with any repeats the text has)."""
    entries = draw(
        st.lists(
            st.one_of(real_pids.map(lambda p: ("pid", p)), junk_lines.map(lambda j: ("junk", j))),
            max_size=20,
        )
    )
    # Repeat some real PIDs: the kernel can list one twice.
    named = [v for kind, v in entries if kind == "pid"]
    if named:
        for pid in draw(st.lists(st.sampled_from(named), max_size=3)):
            entries.insert(draw(st.integers(0, len(entries))), ("pid", pid))
    lines = []
    for kind, v in entries:
        text = str(v) if kind == "pid" else v
        lines.append(draw(padding) + text + draw(padding))
    return "\n".join(lines) + draw(st.sampled_from(["", "\n"])), [
        v for kind, v in entries if kind == "pid"
    ]


@st.composite
def cgroup_tree(draw, depth: int = 0) -> dict:
    """{"procs": (text, pids) or None, "children": {name: tree}}."""
    procs = draw(st.one_of(st.none(), procs_file()))
    children: dict = {}
    if depth < 2:
        names = draw(st.lists(st.sampled_from(["a", "b", "c", "x.scope"]), max_size=3, unique=True))
        for name in names:
            children[name] = draw(cgroup_tree(depth=depth + 1))
    return {"procs": procs, "children": children}


def _write_tree(where: Path, tree: dict) -> None:
    where.mkdir()
    if tree["procs"] is not None:
        (where / "cgroup.procs").write_text(tree["procs"][0])
    for name, child in tree["children"].items():
        _write_tree(where / name, child)


def _expected(tree: dict) -> list[int]:
    """Top-down: this cgroup's own PIDs, then each child (in name order)."""
    out = list(tree["procs"][1]) if tree["procs"] is not None else []
    for name in sorted(tree["children"]):
        out.extend(_expected(tree["children"][name]))
    return out


def _once(pids: list[int]) -> list[int]:
    return list(dict.fromkeys(pids))


@PROPS
@given(tree=cgroup_tree())
def test_list_scope_pids_is_every_real_pid_in_the_tree_once(tree):
    with tempfile.TemporaryDirectory() as d:
        scope = Path(d) / "jobd-1.scope"
        _write_tree(scope, tree)
        got = cgroup_walk.list_scope_pids(scope)
        assert got == _once(_expected(tree))
        assert all(type(p) is int and 0 < p <= PID_T_MAX for p in got)
        assert len(set(got)) == len(got)
        # Reading is pure: the same tree, read again or through a str path.
        assert cgroup_walk.list_scope_pids(str(scope)) == got


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def __call__(self, pid, sig) -> None:
        self.calls.append((pid, sig))


class _ModuleOs:
    def __init__(self, **overrides) -> None:
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(os, name)


@PROPS
@given(
    tree=cgroup_tree(),
    sig=st.sampled_from([signal.SIGKILL, signal.SIGTERM, signal.SIGINT, signal.SIGUSR1]),
)
def test_kill_scope_signals_exactly_the_listed_pids(tree, sig):
    rec = _Recorder()
    with tempfile.TemporaryDirectory() as d, pytest.MonkeyPatch.context() as mp:
        mp.setattr(cgroup_walk, "os", _ModuleOs(kill=rec))
        scope = Path(d) / "jobd-1.scope"
        _write_tree(scope, tree)
        listed = cgroup_walk.list_scope_pids(scope)
        got = cgroup_walk.kill_scope(scope, sig)
    assert got == listed
    assert rec.calls == [(pid, sig) for pid in listed]
    assert all(pid > 0 for pid, _sig in rec.calls)


# --------------------------------------------------------------------------
# resolve_user_scope_path
# --------------------------------------------------------------------------

UID = 4242

unit_names = st.one_of(
    st.text(
        alphabet=st.characters(blacklist_categories=("Cs",)),
        max_size=140,
    ),
    st.sampled_from(["", ".", "..", "a/b", "/abs", "x\0y", "jobd-1.scope", "\u00e9" * 128]),
    st.from_regex(r"jobd-[0-9a-f]{8}-[0-9]{1,9}\.scope", fullmatch=True),
)


def _is_one_entry(name: str) -> bool:
    return (
        name not in ("", ".", "..")
        and "/" not in name
        and "\0" not in name
        and len(name.encode("utf-8", "surrogateescape")) <= 255
    )


@PROPS
@given(unit=unit_names, where=st.sampled_from([None, 0, 1, 2]))
def test_resolve_user_scope_path_answers_a_candidate_named_after_the_unit(unit, where):
    with tempfile.TemporaryDirectory() as d, pytest.MonkeyPatch.context() as mp:
        root = Path(d) / "sys-fs-cgroup"
        service = root / "user.slice" / f"user-{UID}.slice" / f"user@{UID}.service"
        parents = [service / "app.slice", service, root]
        for p in parents:
            p.mkdir(parents=True, exist_ok=True)
        mp.setattr(cgroup_walk, "Path", lambda _arg: root)
        mp.setattr(cgroup_walk, "os", _ModuleOs(getuid=lambda: UID))
        if not _is_one_entry(unit):
            with pytest.raises(ValueError, match="not a scope unit name"):
                cgroup_walk.resolve_user_scope_path(unit)
            return
        if where is not None:
            (parents[where] / unit).mkdir(exist_ok=True)
        got = cgroup_walk.resolve_user_scope_path(unit)
        # The first candidate that exists (a unit named like a slice on the
        # way, e.g. "user.slice", finds that directory).
        expected = next((p / unit for p in parents if (p / unit).exists()), None)
        assert got == expected
        if where is not None:
            assert got is not None
            assert got.name == unit
            assert got.parent in parents[: where + 1]
            assert got.is_dir()
