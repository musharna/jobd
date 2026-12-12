"""`_adopted_descendant_pids`: every live descendant of every adopted root.

A whole-module mutation sweep of `job_worker` (#189) left 3 of its 8 mutants
alive: no test gave an adopted root a grandchild, so `children(recursive=True)`
could become direct children only; none had two roots, the first already
gone, so `continue` could become `break`; and none checked which process was
asked, so `Process(None)` (this process) passed.

Here `psutil` is a stand-in that records each call; one more test walks a real
process tree.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from types import SimpleNamespace

import psutil
import pytest

import jobd.worker.job_worker as jw

_DEADLINE_S = 30.0


class _Tree:
    """`psutil.Process` over a scripted tree: pid -> children, or an exception."""

    def __init__(self, tree: dict) -> None:
        self.tree = tree
        self.asked: list[tuple] = []

    def _below(self, pid: int) -> list[int]:
        out: list[int] = []
        for child in self.tree.get(pid) or []:
            out.append(child)
            out.extend(self._below(child))
        return out

    def Process(self, pid):  # noqa: N802 - psutil's name
        def children(recursive=False):
            self.asked.append((pid, recursive))
            answer = self.tree[pid]
            if isinstance(answer, Exception):
                raise answer
            pids = self._below(pid) if recursive else answer
            return [SimpleNamespace(pid=p) for p in pids]

        return SimpleNamespace(children=children)


@pytest.fixture
def roots(monkeypatch):
    registry: dict[int, int] = {}
    monkeypatch.setattr(jw, "_adopted_roots", registry)

    def install(adopted: dict[int, int], tree: dict) -> _Tree:
        registry.clear()
        registry.update(adopted)
        fake = _Tree(tree)
        monkeypatch.setattr(
            jw,
            "psutil",
            SimpleNamespace(
                Process=fake.Process,
                NoSuchProcess=psutil.NoSuchProcess,
                AccessDenied=psutil.AccessDenied,
            ),
        )
        return fake

    return install


def test_grandchildren_count_and_a_vanished_root_does_not_stop_the_walk(roots):
    fake = roots(
        {1: 100, 2: 200, 3: 300},
        {
            100: psutil.NoSuchProcess(100),
            200: [201, 202],
            201: [211],
            300: psutil.AccessDenied(300),
        },
    )
    assert jw._adopted_descendant_pids() == {201, 202, 211}
    assert fake.asked == [(100, True), (200, True), (300, True)]


def test_no_adopted_root_is_no_pid(roots):
    fake = roots({}, {})
    assert jw._adopted_descendant_pids() == set()
    assert fake.asked == []


def test_a_real_tree_reports_the_grandchild(monkeypatch):
    """A real shell whose subshell runs `sleep`: the sleep is a grandchild."""
    registry: dict[int, int] = {}
    monkeypatch.setattr(jw, "_adopted_roots", registry)
    root = subprocess.Popen(["sh", "-c", "(sleep 60; true) & wait"], start_new_session=True)
    try:
        deadline = time.monotonic() + _DEADLINE_S
        while True:
            tree = psutil.Process(root.pid).children(recursive=True)
            if len(tree) >= 2:
                break
            assert time.monotonic() < deadline, "the grandchild never started"
            time.sleep(0.01)
        registry[9] = root.pid
        assert jw._adopted_descendant_pids() == {p.pid for p in tree}
        direct = {p.pid for p in psutil.Process(root.pid).children()}
        assert len(direct) == 1
        assert jw._adopted_descendant_pids() > direct
    finally:
        os.killpg(root.pid, signal.SIGKILL)
        root.wait()
