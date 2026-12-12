"""`_unregister_in_flight` is safe for a job that holds no reservation.

A whole-module mutation sweep of `job_worker` (#189) left `pop(job_id)`
without its `None` default alive: no test released a reservation twice or
released one that was never taken, so a `KeyError` escaping `main`'s dispatch
thread's `finally` went unobserved.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw


def test_a_reservation_is_dropped_and_a_second_release_is_harmless(monkeypatch):
    in_flight: dict = {}
    monkeypatch.setattr(jw, "_in_flight", in_flight)
    jw._register_in_flight({"id": 5, "ram_gb": 2})
    jw._register_in_flight({"id": 6})
    jw._unregister_in_flight(5)
    assert list(in_flight) == [6]
    jw._unregister_in_flight(5)
    jw._unregister_in_flight(99)
    assert list(in_flight) == [6]
