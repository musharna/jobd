"""`_post_complete_with_retry`: what each attempt logs, and which answers end it.

A whole-module mutation sweep of `job_worker` (#189) left 14 of its 50
mutants alive: `test_worker_reliability_fixes.py` counts attempts and sleeps
and looks for words in the captured text, so the error named on each retry (a
transport error, or `HTTP 5xx`), the attempt number and job id in that line,
the refusal line for a 4xx (its status, and the body cut at 200 characters),
and a 400 being a refusal at all, were observed by nothing.

Here a scripted client answers in turn, the sleeps are recorded, and every
record is compared whole.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import httpx

import jobd.worker.job_worker as jw

RETRY = "complete POST error for job %s (attempt %s): %s"
REFUSED = "complete POST for job %s refused (%s): %s"
PAYLOAD = {"exit_code": 0, "final_state": "completed"}


class _Client:
    def __init__(self, answers: list) -> None:
        self.answers = list(answers)
        self.posts: list[tuple] = []

    def post(self, path, **kwargs):
        self.posts.append((path, kwargs))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _r(status: int, text: str = "") -> SimpleNamespace:
    return SimpleNamespace(status_code=status, text=text)


def test_each_retry_names_its_attempt_and_error_and_a_400_is_a_refusal(worker_records):
    err = httpx.ConnectError("refused")
    body = "x" * 199 + "yz"  # 201 characters: the line keeps 200
    client = _Client([err, _r(503, "busy"), _r(400, body)])
    sleeps: list[float] = []

    jw._post_complete_with_retry(client, 9, PAYLOAD, sleep=sleeps.append)

    assert client.posts == [("/jobs/9/complete", {"json": PAYLOAD, "timeout": 10.0})] * 3
    assert sleeps == [1, 2]
    assert worker_records == [
        (logging.WARNING, RETRY, (9, 1, err), "complete POST error for job 9 (attempt 1): refused"),
        (
            logging.WARNING,
            RETRY,
            (9, 2, "HTTP 503"),
            "complete POST error for job 9 (attempt 2): HTTP 503",
        ),
        (
            logging.WARNING,
            REFUSED,
            (9, 400, "x" * 199 + "y"),
            "complete POST for job 9 refused (400): " + "x" * 199 + "y",
        ),
    ]


def test_a_2xx_or_a_399_ends_it_silently(worker_records):
    for status in (200, 204, 399):
        client = _Client([_r(status, "fine")])
        sleeps: list[float] = []
        jw._post_complete_with_retry(client, 9, PAYLOAD, sleep=sleeps.append)
        assert len(client.posts) == 1
        assert sleeps == []
    assert worker_records == []
    # ...beside a 401, the first status past 400, which is a refusal.
    jw._post_complete_with_retry(_Client([_r(401, "no")]), 9, PAYLOAD, sleep=lambda s: None)
    assert worker_records == [
        (logging.WARNING, REFUSED, (9, 401, "no"), "complete POST for job 9 refused (401): no")
    ]
