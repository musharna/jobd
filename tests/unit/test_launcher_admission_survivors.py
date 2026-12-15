"""`_launcher_admission`: a launcher that is not there fails the job at dispatch.

A whole-module mutation sweep of `job_worker` (#189) left 20 of its 50 mutants
alive: the one test that reaches it runs an absolute path, so the cwd a
relative launcher is resolved against could be dropped; its posts' timeouts,
its warning's arguments, and the whole error branch (a broker that cannot be
reached) went unobserved. Here every POST and record is compared whole, and
each refusal sits beside a launcher that is there.
"""

from __future__ import annotations

import logging

import httpx

import jobd.worker.job_worker as jw

WARN = "job %s: launcher missing or non-executable: %s"
ERR = "job %s: setup-error log POST failed: %s"


class _Client:
    """Records each POST; `error` is raised by the /log POST (the /complete is
    retried until answered, so a broker that never answers would never return)."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.posts: list[tuple] = []

    def post(self, path, **kwargs):
        self.posts.append((path, kwargs))
        if self.error is not None and path.endswith("/log"):
            raise self.error
        return httpx.Response(200, json={}, request=httpx.Request("POST", "http://b" + path))


def _posts(job_id: int, missing: str) -> list[tuple]:
    return [
        (
            f"/jobs/{job_id}/log",
            {
                "content": (
                    f"[worker pre-dispatch] launcher missing or non-executable: {missing}\n"
                ).encode(),
                "timeout": 10.0,
            },
        ),
        (
            f"/jobs/{job_id}/complete",
            {
                "json": {
                    "exit_code": 127,
                    "final_state": "failed",
                    "termination_reason": "launcher_missing",
                },
                "timeout": 10.0,
            },
        ),
    ]


def test_a_relative_launcher_is_looked_for_in_the_jobs_cwd(tmp_path, worker_records):
    (tmp_path / "run.sh").write_text("#!/bin/sh\n")
    (tmp_path / "run.sh").chmod(0o755)

    present = _Client()
    assert jw._launcher_admission(present, 4, ["./run.sh"], str(tmp_path)) is True
    assert present.posts == []
    assert worker_records == []

    absent = _Client()
    assert jw._launcher_admission(absent, 4, ["./gone.sh"], str(tmp_path)) is False
    missing = str(tmp_path / "gone.sh")
    assert absent.posts == _posts(4, missing)
    assert worker_records == [
        (
            logging.WARNING,
            WARN,
            (4, missing),
            f"job 4: launcher missing or non-executable: {missing}",
        )
    ]


def test_a_failed_log_post_is_logged_and_the_job_is_still_reported(tmp_path, worker_records):
    err = httpx.ConnectError("refused")
    client = _Client(err)
    assert jw._launcher_admission(client, 5, ["/nope/launch"], str(tmp_path)) is False
    # The log POST raised; the terminal report is still sent. It used to share
    # one try with the log POST and was skipped.
    assert client.posts == _posts(5, "/nope/launch")
    assert worker_records == [
        (
            logging.WARNING,
            WARN,
            (5, "/nope/launch"),
            "job 5: launcher missing or non-executable: /nope/launch",
        ),
        (logging.ERROR, ERR, (5, err), "job 5: setup-error log POST failed: refused"),
    ]
    # ...beside a PATH-resolved launcher, which is not checked here at all.
    assert jw._launcher_admission(_Client(err), 5, ["python"], str(tmp_path)) is True
