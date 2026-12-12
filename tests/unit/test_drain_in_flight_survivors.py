"""`drain_in_flight`: every hook is called, then every thread is joined
against one deadline of grace plus margin.

A whole-module mutation sweep of `job_worker` (#189) left 6 of its 33 mutants
alive and 2 timing out: `test_worker_drain.py` joins real threads that have
already finished, so the deadline arithmetic (`+ margin`, `+ grace`), how
much of it each join is given (`deadline - now`, never below 0, and not
`None`) and the error line for a hook that raises went unobserved.

Here the module's `time` is a scripted clock (the module's own name for it,
not `time.monotonic` process-wide) and the threads record the timeout of each
join, so each one is compared exactly.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

import jobd.worker.job_worker as jw

ERR = "drain hook for job %s failed: %s"


class _Clock:
    def __init__(self, start: float) -> None:
        self.now = start

    def monotonic(self) -> float:
        return self.now


class _Thread:
    """Joining takes `cost` seconds of the scripted clock; alive per `alive`."""

    def __init__(self, clock: _Clock, cost: float, alive: bool) -> None:
        self.clock, self.cost, self.alive = clock, cost, alive
        self.joins: list = []

    def join(self, timeout=None):
        self.joins.append(timeout)
        self.clock.now += self.cost

    def is_alive(self) -> bool:
        return self.alive


@pytest.fixture
def drain(monkeypatch):
    clock = _Clock(1000.0)
    monkeypatch.setattr(jw, "time", SimpleNamespace(monotonic=clock.monotonic))
    hooks: dict = {}
    monkeypatch.setattr(jw, "_drain_hooks", hooks)
    event = jw.threading.Event()
    monkeypatch.setattr(jw, "_drain_event", event)
    return clock, hooks, event


def test_each_join_gets_what_is_left_of_grace_plus_margin(drain):
    clock, _, event = drain
    first = _Thread(clock, 30.0, alive=False)
    second = _Thread(clock, 50.0, alive=True)
    third = _Thread(clock, 0.0, alive=True)

    summary = jw.drain_in_flight([first, second, third], grace_s=60.0, join_margin_s=15.0)

    # Deadline 1075. The second join starts at 1030, the third at 1080: past it.
    assert first.joins == [75.0]
    assert second.joins == [45.0]
    assert third.joins == [0.0]
    assert summary == {"signaled": 0, "aborted": 2}
    assert event.is_set()


def test_the_default_margin_is_15_seconds(drain):
    clock, _, _ = drain
    t = _Thread(clock, 0.0, alive=False)
    assert jw.drain_in_flight([t], grace_s=10.0) == {"signaled": 0, "aborted": 0}
    assert t.joins == [25.0]


def test_a_hook_that_raises_is_logged_and_the_others_still_run(drain, worker_records):
    _, hooks, _ = drain
    err = RuntimeError("already gone")
    called: list[tuple] = []

    def bad(reason, grace):
        called.append((5, reason, grace))
        raise err

    hooks[5] = bad
    hooks[6] = lambda reason, grace: called.append((6, reason, grace))

    assert jw.drain_in_flight([], grace_s=20.0) == {"signaled": 2, "aborted": 0}
    assert called == [(5, "worker_shutdown", 20.0), (6, "worker_shutdown", 20.0)]
    assert worker_records == [
        (logging.ERROR, ERR, (5, err), "drain hook for job 5 failed: already gone")
    ]
