"""`_WorkloadRun.stream_output`: every chunk is posted, the idle clock is
stamped, and the checkpoint token is found across a chunk boundary, only
after a preempt.

A whole-module mutation sweep of `job_worker` (#189) left 19 of its 47
mutants alive: the tests that reach it run a real workload whose output
arrives in one read, so the tail kept between chunks (its length, and that it
is the tail), the rule that the token counts only after a preempt, the read
size, the idle-clock stamp, the log POST's timeout and the line for a POST
that fails were observed by nothing.

Here the workload's stdout hands over scripted chunks and records each read,
the client records each POST, and the module's clock is scripted (its own
name for `time`, not the stdlib's).

Two mutants are equivalent: keeping 25 bytes of tail instead of 23 (a token
wholly inside the kept tail was already found in the scan that kept it), and
starting the tail as `b"XXXX"` (no byte of it is in the token).
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import httpx

import jobd.worker.job_worker as jw

TOKEN = b"jobd-checkpoint-complete"


class _Stdout:
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = list(chunks)
        self.reads: list[int] = []
        self.closed = False

    def read(self, n):
        self.reads.append(n)
        return self.chunks.pop(0) if self.chunks else b""

    def close(self):
        self.closed = True


class _Client:
    def __init__(self, fail_first: Exception | None = None) -> None:
        self.fail_first = fail_first
        self.posts: list[tuple] = []

    def post(self, path, **kwargs):
        self.posts.append((path, kwargs))
        if self.fail_first is not None:
            err, self.fail_first = self.fail_first, None
            raise err
        return httpx.Response(200, json={})


def _run(chunks: list[bytes], client: _Client, signal: str | None, monkeypatch):
    ticks = iter([1.0, 2.0] + [100.0 + i for i in range(50)])
    monkeypatch.setattr(jw, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    stdout = _Stdout(chunks)
    run = jw._WorkloadRun(
        client,  # type: ignore[arg-type]
        {"id": 3},
        SimpleNamespace(stdout=stdout),  # type: ignore[arg-type]
        None,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )
    run.got_signal = signal
    return run, stdout


def test_a_token_split_after_its_23rd_byte_is_found_after_a_preempt(monkeypatch):
    first = b"0123456789" + TOKEN[:-1]
    client = _Client()
    run, stdout = _run([first, TOKEN[-1:], b"bye\n"], client, "preempt", monkeypatch)
    run.stream_output()

    assert run.checkpoint_complete is True
    assert client.posts == [
        ("/jobs/3/log", {"content": first, "timeout": 10.0}),
        ("/jobs/3/log", {"content": b"e", "timeout": 10.0}),
        ("/jobs/3/log", {"content": b"bye\n", "timeout": 10.0}),
    ]
    assert stdout.reads == [4096] * 4
    assert stdout.closed is True
    assert run.stdout_closed is True
    assert run.first_output_landed is True
    # Stamped at each chunk: the last chunk's reading stands.
    assert run.last_log_monotonic == 102.0


def test_a_short_first_part_is_kept_whole(monkeypatch):
    run, _ = _run([TOKEN[:16], TOKEN[16:]], _Client(), "preempt", monkeypatch)
    run.stream_output()
    assert run.checkpoint_complete is True


def test_the_token_without_a_preempt_is_just_output(monkeypatch):
    run, _ = _run([b"echo " + TOKEN + b"\n"], _Client(), None, monkeypatch)
    run.stream_output()
    assert run.checkpoint_complete is False
    run, _ = _run([b"echo " + TOKEN + b"\n"], _Client(), "cancel", monkeypatch)
    run.stream_output()
    assert run.checkpoint_complete is False


def test_a_chunk_whose_post_failed_is_sent_before_the_next_one(monkeypatch, worker_records):
    err = httpx.ConnectError("refused")
    client = _Client(fail_first=err)
    run, stdout = _run([b"a", b"b"], client, None, monkeypatch)
    run.stream_output()

    assert run.output.wait(10) is True
    # "a" again first; "b" joined it or followed it.
    sent = [p[1]["content"] for p in client.posts]
    assert sent[0] == b"a" and b"".join(sent[1:]) == b"ab"
    assert worker_records[0][0] == logging.WARNING
    assert worker_records[0][3] == (
        "job 3: log POST error: refused; holding its output until the broker takes it"
    )
    assert stdout.closed is True
