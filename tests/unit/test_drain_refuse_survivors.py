"""`_drain_refuse`: a job claimed while the worker drains is completed as
preempted, for that job, and the refusal is logged.

A whole-module mutation sweep of `job_worker` (#189) left 5 of its 25 mutants
alive: the drain tests read the posted payload, not which job it was posted
for, and not the warning. Here the call and the record are compared whole,
beside a worker that is not draining.
"""

from __future__ import annotations

import logging

import pytest

import jobd.worker.job_worker as jw


@pytest.fixture
def drain(monkeypatch):
    event = jw.threading.Event()
    monkeypatch.setattr(jw, "_drain_event", event)
    posted: list[tuple] = []
    monkeypatch.setattr(jw, "_post_complete_with_retry", lambda *a, **k: posted.append((a, k)))
    return event, posted


def test_a_draining_worker_completes_the_job_preempted_and_an_idle_one_does_not(
    drain, worker_records
):
    event, posted = drain
    client = object()
    assert jw._drain_refuse(client, 12) is False
    assert posted == []
    assert worker_records == []

    event.set()
    assert jw._drain_refuse(client, 12) is True
    assert posted == [
        (
            (
                client,
                12,
                {
                    "exit_code": None,
                    "final_state": "preempted",
                    "termination_reason": "worker_shutdown",
                },
            ),
            {},
        )
    ]
    assert worker_records == [
        (
            logging.WARNING,
            "job %s: refusing to start, worker is draining",
            (12,),
            "job 12: refusing to start, worker is draining",
        )
    ]
