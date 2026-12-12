"""`_unregister_drain_hook` is safe for a job that has no hook.

A whole-module mutation sweep of `job_worker` (#189) left `pop(job_id)`
without its `None` default alive: no test released a job twice, which happens
on every job, since `run_job` releases it and `main`'s dispatch thread
releases it again in its `finally`.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw


def test_a_registered_hook_is_removed_and_a_second_release_is_harmless(monkeypatch):
    hooks: dict = {}
    monkeypatch.setattr(jw, "_drain_hooks", hooks)

    def hook(reason, grace):
        return None

    jw._register_drain_hook(5, hook)
    jw._register_drain_hook(6, hook)
    jw._unregister_drain_hook(5)
    assert hooks == {6: hook}
    jw._unregister_drain_hook(5)
    jw._unregister_drain_hook(99)
    assert hooks == {6: hook}
