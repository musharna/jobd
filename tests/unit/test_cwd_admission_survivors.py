"""`_cwd_admission`: a job whose cwd is missing here is refused back to the broker.

A whole-module mutation sweep of `job_worker` (#189) left 14 of its 32
mutants alive: the test that reaches it reads the POST's path and body, so
its timeout, the warning's arguments and the whole error branch (a broker that
cannot be reached) went unobserved. Here every POST and record is compared
whole, beside a cwd that exists.
"""

from __future__ import annotations

import logging

import httpx

import jobd.worker.job_worker as jw

WARN = "job %s: cwd missing here (%s); refusing admission"
ERR = "cwd-missing refuse post failed for job %s: %s"


class _Client:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.posts: list[tuple] = []

    def post(self, path, **kwargs):
        self.posts.append((path, kwargs))
        if self.error is not None:
            raise self.error


def test_a_missing_cwd_is_refused_with_its_path_and_a_present_one_is_admitted(
    tmp_path, worker_records
):
    present = _Client()
    assert jw._cwd_admission(present, 3, str(tmp_path)) is True
    assert present.posts == []
    assert worker_records == []

    gone = str(tmp_path / "worktree")
    client = _Client()
    assert jw._cwd_admission(client, 3, gone) is False
    assert client.posts == [
        (
            "/jobs/3/refuse-admission",
            {"json": {"reason": "cwd_missing", "cwd": gone}, "timeout": 10.0},
        )
    ]
    assert worker_records == [
        (logging.WARNING, WARN, (3, gone), f"job 3: cwd missing here ({gone}); refusing admission")
    ]


def test_an_unreachable_broker_is_logged_and_the_job_is_still_refused(tmp_path, worker_records):
    gone = str(tmp_path / "worktree")
    err = httpx.ConnectError("refused")
    assert jw._cwd_admission(_Client(err), 8, gone) is False
    assert worker_records == [
        (logging.WARNING, WARN, (8, gone), f"job 8: cwd missing here ({gone}); refusing admission"),
        (logging.ERROR, ERR, (8, err), "cwd-missing refuse post failed for job 8: refused"),
    ]
    # ...and the same broker trouble does not touch a job whose cwd is here.
    assert jw._cwd_admission(_Client(err), 8, str(tmp_path)) is True
