"""`_graceful_shutdown`: the `worker_shutdown` event names this host.

A whole-module mutation sweep of `job_worker` (#189) left 2 of its 14 mutants
alive: the drain tests read the summary and the event's counts, not its
`host`, so sending `None` or no host at all passed, and the broker's audit log
could not say which worker went down.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw


def test_the_event_carries_the_host_and_the_drain_summary(monkeypatch):
    drains: list[tuple] = []
    events: list[tuple] = []

    def drain(threads, *, grace_s):
        drains.append((threads, grace_s))
        return {"signaled": 2, "aborted": 1}

    monkeypatch.setattr(jw, "drain_in_flight", drain)
    monkeypatch.setattr(jw, "_drain_grace_s", lambda: 42.0)
    monkeypatch.setattr(jw, "hostname", lambda: "gpu-box")
    monkeypatch.setattr(jw, "_post_event", lambda *a, **k: events.append((a, k)))

    client = object()
    threads: list = []
    assert jw._graceful_shutdown(client, threads) == {"signaled": 2, "aborted": 1}
    assert drains == [(threads, 42.0)]
    assert events == [
        ((client, "worker_shutdown"), {"host": "gpu-box", "signaled": 2, "aborted": 1})
    ]
