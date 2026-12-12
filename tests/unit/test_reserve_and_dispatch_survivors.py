"""`_reserve_and_dispatch`: a job runs on a daemon thread.

A whole-module mutation sweep of `job_worker` (#189) left 3 of its 10 mutants
alive, all on `daemon=True`: no test read the thread's flag. A non-daemon job
thread keeps the worker process alive past its drain deadline, until systemd's
stop timeout SIGKILLs it.
"""

from __future__ import annotations

import threading

import jobd.worker.job_worker as jw


def test_the_job_is_reserved_then_run_on_a_daemon_thread(monkeypatch):
    in_flight: dict = {}
    monkeypatch.setattr(jw, "_in_flight", in_flight)
    release = threading.Event()
    ran: list[dict] = []
    reserved_when_run: list[bool] = []

    def run_in_thread(job):
        reserved_when_run.append(job["id"] in in_flight)
        ran.append(job)
        release.wait()

    threads: list[threading.Thread] = []
    job = {"id": 31, "cpus": 2}
    jw._reserve_and_dispatch(job, job_threads=threads, run_in_thread=run_in_thread)
    try:
        assert list(in_flight) == [31]
        assert len(threads) == 1
        assert threads[0].daemon is True
    finally:
        release.set()
        threads[0].join()
    assert ran == [job]
    assert reserved_when_run == [True]
