"""`_unregister_in_flight_pid` is safe for a job with no pid entry.

A whole-module mutation sweep of `job_worker` (#189) left `pop(job_id)`
without its `None` default alive: no test released a pid twice, which happens
on every job (`run_job` releases it, then `main`'s dispatch thread does again
in its `finally`), and on every job refused before its process started.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw


def test_a_pid_is_dropped_and_a_second_release_is_harmless(monkeypatch):
    pids: dict = {}
    monkeypatch.setattr(jw, "_in_flight_pids", pids)
    jw._register_in_flight_pid(5, 500)
    jw._register_in_flight_pid(6, 600)
    jw._unregister_in_flight_pid(5)
    assert pids == {6: 600}
    jw._unregister_in_flight_pid(5)
    jw._unregister_in_flight_pid(99)
    assert pids == {6: 600}
