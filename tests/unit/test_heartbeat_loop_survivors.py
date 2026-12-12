"""`heartbeat_loop`: what each beat sends, what it does with the answer, and
how long it waits between beats.

A whole-module mutation sweep of `job_worker` (#189) found no test that ran
it: all 34 of its mutants had no covering test. Here the stop event is
scripted to allow a set number of beats and records each wait, the snapshot
and the adopted-job hand-off are recorders, and the client answers each
`/heartbeat` POST as scripted, so the request, its timeout, the 200 gate on
the answer, the `adopted` list (or `[]` for none), the error line and the 5 s
interval are each compared.
"""

from __future__ import annotations

import logging

import httpx
import pytest

import jobd.worker.job_worker as jw


class _Runaway(BaseException):
    """Not an Exception, so the loop's `except Exception` cannot swallow it."""


class _Stop:
    """Lets `beats` iterations run, recording every wait. Asked once more
    than that, it stops the test: a loop that does not end on a set event
    fails at once instead of timing out."""

    def __init__(self, beats: int) -> None:
        self.left = beats
        self.asked_after_set = 0
        self.waits: list = []

    def is_set(self) -> bool:
        if self.left == 0:
            self.asked_after_set += 1
            if self.asked_after_set > 1:
                raise _Runaway("the loop went on after the stop event was set")
            return True
        self.left -= 1
        return False

    def wait(self, timeout=None):
        self.waits.append(timeout)
        return False


class _Resp:
    def __init__(self, status: int, body) -> None:
        self.status_code = status
        self.body = body

    def json(self):
        return self.body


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


@pytest.fixture
def rig(monkeypatch):
    calls: list[tuple] = []
    snaps = iter(range(100))

    def snapshot(tracked):
        calls.append(("snapshot", tracked))
        return {"host": "h", "n": next(snaps)}

    def watchers(client, adopted, tracked, stop):
        calls.append(("watchers", client, adopted, tracked, stop))
        return []

    monkeypatch.setattr(jw, "resource_snapshot", snapshot)
    monkeypatch.setattr(jw, "_start_adopted_watchers", watchers)
    return calls


def test_each_beat_posts_a_snapshot_and_hands_on_only_a_200s_adopted_jobs(rig, worker_records):
    err = httpx.ConnectError("refused")
    client = _Client(
        [
            _Resp(200, {"adopted": [{"id": 4}]}),
            _Resp(503, {"adopted": [{"id": 5}]}),
            _Resp(200, {"adopted": None}),
            err,
            _Resp(200, {}),
        ]
    )
    tracked = {1}
    stop = _Stop(5)

    jw.heartbeat_loop(client, tracked, stop)  # type: ignore[arg-type]

    assert client.posts == [
        ("/heartbeat", {"json": {"host": "h", "n": n}, "timeout": 10.0}) for n in range(5)
    ]
    assert rig == [
        ("snapshot", tracked),
        ("watchers", client, [{"id": 4}], tracked, stop),
        ("snapshot", tracked),
        ("snapshot", tracked),
        ("watchers", client, [], tracked, stop),
        ("snapshot", tracked),
        ("snapshot", tracked),
        ("watchers", client, [], tracked, stop),
    ]
    assert stop.waits == [5.0] * 5
    assert worker_records == [
        (logging.ERROR, "heartbeat error: %s", (err,), "heartbeat error: refused")
    ]


def test_a_snapshot_that_raises_is_logged_and_the_next_beat_still_runs(monkeypatch, worker_records):
    err = OSError("no /proc")
    answers: list = [err, {"host": "h"}]

    def snapshot(tracked):
        a = answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a

    monkeypatch.setattr(jw, "resource_snapshot", snapshot)
    monkeypatch.setattr(jw, "_start_adopted_watchers", lambda *a: [])
    client = _Client([_Resp(200, {})])
    stop = _Stop(2)

    jw.heartbeat_loop(client, set(), stop)  # type: ignore[arg-type]

    assert client.posts == [("/heartbeat", {"json": {"host": "h"}, "timeout": 10.0})]
    assert stop.waits == [5.0, 5.0]
    assert worker_records == [
        (logging.ERROR, "heartbeat error: %s", (err,), "heartbeat error: no /proc")
    ]


def test_a_stopped_worker_sends_nothing(rig):
    client = _Client([])
    stop = _Stop(0)
    jw.heartbeat_loop(client, set(), stop)  # type: ignore[arg-type]
    assert client.posts == []
    assert stop.waits == []
