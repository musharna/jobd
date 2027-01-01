"""`_WorkloadRun.__init__`: the state a run starts in, attribute by attribute.

A whole-module mutation sweep of `job_worker` (#189) left 4 of its 31
mutants alive: four flags (`checkpoint_complete`, `first_output_landed`,
`stdout_closed`, `kill_timers_closed`) starting as `None` instead of `False`.
Every reader tests them for truth, so the run behaves the same either way;
they are killed here by comparing the whole starting state, which also pins
the timers, events, locks and clocks a new run holds.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import jobd.worker.job_worker as jw
from jobd.worker.output import OutputSender


def test_a_new_run_starts_unsignalled_open_and_on_its_own_clock(monkeypatch):
    ticks = iter([100.0, 101.0])
    monkeypatch.setattr(jw, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setenv("JOBD_WORKER_FIRST_OUTPUT_TIMEOUT_S", "45")
    client, proc, job = object(), object(), {"id": 7, "project": "p"}

    run = jw._WorkloadRun(
        client,  # type: ignore[arg-type]
        job,
        proc,  # type: ignore[arg-type]
        "jobd-x-7.scope",
        checkpoint_grace_s=30,
        max_wall_s=3600,
        idle_timeout_s=600,
    )

    state = dict(vars(run))
    for name in ("stop_signal", "termination_initiated"):
        assert type(state.pop(name)) is threading.Event
        assert getattr(run, name).is_set() is False
    for name in ("last_log_lock", "kill_timers_lock"):
        assert type(state.pop(name)) is type(threading.Lock())
    sender = state.pop("output")
    assert type(sender) is OutputSender
    assert (sender._client, sender._job_id) == (client, 7)
    assert state == {
        "client": client,
        "job": job,
        "job_id": 7,
        "proc": proc,
        # Not a child of this process: signalled by its pid, never as a group.
        "own_group": False,
        "scope_unit": "jobd-x-7.scope",
        "checkpoint_grace_s": 30,
        "max_wall_s": 3600,
        "idle_timeout_s": 600,
        "got_signal": None,
        "termination_reason": None,
        "checkpoint_complete": False,
        "job_started": 100.0,
        "last_log_monotonic": 101.0,
        "first_output_timeout_s": 45,
        "first_output_landed": False,
        "stdout_closed": False,
        "kill_timers": [],
        "kill_timers_closed": False,
    }
