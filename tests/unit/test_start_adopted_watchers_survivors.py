"""`_start_adopted_watchers`: one named daemon thread per job not yet watched.

A whole-module mutation sweep of `job_worker` (#189) left 4 of its 21 mutants
alive: no heartbeat listed a job already watched AHEAD of a new one (so
`continue` could become `break` and the new job went unwatched), and no test
read the thread's daemon flag (a non-daemon watcher keeps a stopping worker
alive).
"""

from __future__ import annotations

import threading

import jobd.worker.job_worker as jw


def test_jobs_already_watched_or_done_are_skipped_and_the_rest_each_get_a_daemon_thread(
    monkeypatch,
):
    monkeypatch.setattr(jw, "_in_flight", {1: {}})
    monkeypatch.setattr(jw, "_adopt_done", {2})
    release = threading.Event()
    calls: list[tuple] = []

    def watch(client, job, tracked, stop):
        calls.append((client, job["id"], tracked, stop, threading.current_thread()))
        release.wait()

    monkeypatch.setattr(jw, "_watch_adopted_job", watch)
    client, tracked, stop = object(), {5}, threading.Event()
    jobs = [{"id": 1}, {"id": 2}, {"id": 3, "cpus": 1}, {"id": 4}]

    try:
        assert jw._start_adopted_watchers(client, jobs, tracked, stop) == [3, 4]
        assert jw._in_flight == {
            1: {},
            3: {"vram_gb": 0.0, "ram_gb": 0.0, "cpus": 1},
            4: {"vram_gb": 0.0, "ram_gb": 0.0, "cpus": 0},
        }
        threads = {t.name: t for t in threading.enumerate() if t.name.startswith("adopt-")}
        assert sorted(threads) == ["adopt-3", "adopt-4"]
        assert all(t.daemon is True for t in threads.values())
    finally:
        release.set()
        for t in threading.enumerate():
            if t.name in ("adopt-3", "adopt-4"):
                t.join()
    assert sorted((c[1], c[4].name) for c in calls) == [(3, "adopt-3"), (4, "adopt-4")]
    assert all(c[0] is client and c[2] is tracked and c[3] is stop for c in calls)
