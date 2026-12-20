"""`_post_event`: a failed audit POST is logged with the event and the error.

A whole-module mutation sweep of `job_worker` (#189) left 2 of its 35 mutants
alive: `tests/test_worker_post_event.py` looks for the words "/events POST
failed" and the event name in the captured text, so the error itself (the
only clue to why) and the exact line went unobserved. Here the record is
compared whole, beside a POST that succeeds and logs nothing.
"""

from __future__ import annotations

import logging

import httpx

import jobd.worker.job_worker as jw


class _Client:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.posts: list[tuple] = []

    def post(self, path, **kwargs):
        self.posts.append((path, kwargs))
        if self.error is not None:
            raise self.error


def test_a_failed_post_logs_the_event_and_the_error_and_a_good_one_logs_nothing(worker_records):
    ok = _Client()
    jw._post_event(ok, "worker_shutdown", host="h")
    assert ok.posts == [
        (
            "/events",
            {
                "json": {"source": "worker", "event": "worker_shutdown", "payload": {"host": "h"}},
                "timeout": 2.0,
            },
        )
    ]
    assert worker_records == []

    err = httpx.ConnectError("broker unreachable")
    jw._post_event(_Client(err), "watchdog_fired", job_id=4, host="h")
    jw._post_event(_Client(err), "stale_scope_sweep", host="h")
    assert worker_records == [
        (
            logging.ERROR,
            "/events POST failed (%s): %s",
            ("watchdog_fired, job 4", err),
            "/events POST failed (watchdog_fired, job 4): broker unreachable",
        ),
        # An event with no job is named by itself.
        (
            logging.ERROR,
            "/events POST failed (%s): %s",
            ("stale_scope_sweep", err),
            "/events POST failed (stale_scope_sweep): broker unreachable",
        ),
    ]
