"""A wait survives a broker restart.

A release deploy (or a host reboot) restarts the broker while jobs run on their
workers. Every open `/wait` stream ended with no terminal event, and
`job submit --wait`, `job wait` and `job logs -f` exited 1 for jobs that went
on to succeed, so a release had to wait for an idle queue (2026-12-04: it never
went idle in 30 hours). The CLI now reconnects from the byte offset the broker
puts in each log event's SSE id; these tests drive both halves.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import update

import job_cli.cli as cli_mod
from jobd.broker.routes import jobs as jobs_routes_mod
from jobd.client import BrokerUnreachable, JobdClient
from jobd.db import Job
from jobd.models import JobState

# --------------------------------------------------------------------------
# Broker: /wait?offset= resumes, and every log event carries its offset as id
# --------------------------------------------------------------------------


def _events(raw: str) -> list[tuple[str | None, str | None, str]]:
    """(event, id, data) for each SSE event in a /wait body."""
    out: list[tuple[str | None, str | None, str]] = []
    event = ev_id = None
    data: list[str] = []
    for line in raw.splitlines():
        if not line:
            if event is not None or data:
                out.append((event, ev_id, "\n".join(data)))
            event = ev_id = None
            data = []
        elif line.startswith("event: "):
            event = line[7:]
        elif line.startswith("id: "):
            ev_id = line[4:]
        elif line.startswith("data: "):
            data.append(line[6:])
    return out


def _finished_job_with_log(client_logs, content: str) -> int:
    client, logs_dir = client_logs
    job_id = client.post(
        "/submit", json={"cmd": ["bash", "-c", "x"], "cwd": "/tmp", "project": "project-a"}
    ).json()["id"]
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / f"{job_id}.log").write_bytes(content.encode("utf-8"))
    with client.app.state.engine.begin() as conn:
        conn.execute(
            update(Job).where(Job.id == job_id).values(state=JobState.COMPLETED.value, exit_code=0)
        )
    return job_id


def test_wait_resumes_from_every_event_id_without_repeating(client_logs, monkeypatch):
    client, _ = client_logs
    # 8-byte slices: the 4-byte emoji at offsets 6..9 is split by the first one.
    monkeypatch.setattr(jobs_routes_mod, "WAIT_STREAM_CHUNK_BYTES", 8)
    content = "ABCDEF" + "\U0001f600" + "GHIJ\nKLMNOP\n"
    job_id = _finished_job_with_log(client_logs, content)

    full = _events(client.get(f"/wait/{job_id}").text)
    logs = [(i, d) for e, i, d in full if e == "log"]
    # Positive control: with no offset the whole log arrives, then the verdict.
    assert "".join(d for _, d in logs) == content
    assert full[-1][0] == "terminal"
    assert len(logs) >= 3
    assert all(i is not None for i, _ in logs), f"log events carry no id: {logs}"
    # The emoji's first two bytes are held by the decoder, so the first id is
    # 6 (where the emoji starts), not 8 (where the slice ended).
    assert logs[0] == ("6", "ABCDEF")

    raw = content.encode("utf-8")
    for ev_id, _ in logs:
        resumed = _events(client.get(f"/wait/{job_id}", params={"offset": ev_id}).text)
        rest = "".join(d for e, _, d in resumed if e == "log")
        assert rest == raw[int(ev_id) :].decode("utf-8"), f"resume at {ev_id} repeated or lost text"
        assert resumed[-1][0] == "terminal"


def test_wait_refuses_a_negative_offset(client_logs):
    client, _ = client_logs
    job_id = _finished_job_with_log(client_logs, "hello\n")
    assert client.get(f"/wait/{job_id}", params={"offset": -1}).status_code == 422
    ok = client.get(f"/wait/{job_id}", params={"offset": 0})  # positive control
    assert ok.status_code == 200
    assert [d for e, _, d in _events(ok.text) if e == "log"] == ["hello\n"]


# --------------------------------------------------------------------------
# CLI: reconnect after a drop, resume at the last id, give up loudly
# --------------------------------------------------------------------------

DOWN = "down"  # the broker is not listening: connection refused


def _sse(*events: tuple[str, str | None, str]) -> bytes:
    lines: list[str] = []
    for event, ev_id, data in events:
        if ev_id is not None:
            lines.append(f"id: {ev_id}")
        lines.append(f"event: {event}")
        lines.extend(f"data: {part}" for part in data.split("\n"))
        lines.append("")
    return ("\r\n".join(lines) + "\r\n").encode()


def _terminal(state: str = "completed", exit_code: int | None = 0) -> tuple[str, None, str]:
    return ("terminal", None, json.dumps({"state": state, "exit_code": exit_code}))


class _Broker:
    """A scripted /wait endpoint: one reply per connection, the last one repeating.

    A reply is SSE bytes (a 200 stream that ends after them), an int status, or
    DOWN. Stops a runaway reconnect loop at `limit` connections.
    """

    def __init__(self, *replies, limit: int = 500):
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []
        self.limit = limit

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if len(self.requests) > self.limit:
            raise AssertionError(f"still reconnecting after {self.limit} connections")
        reply = self.replies[min(len(self.requests), len(self.replies)) - 1]
        if reply == DOWN:
            raise httpx.ConnectError("connection refused", request=request)
        if isinstance(reply, int):
            return httpx.Response(reply, text=f"status {reply}")
        return httpx.Response(200, content=reply, headers={"content-type": "text/event-stream"})

    def offsets(self) -> list[str | None]:
        return [r.url.params.get("offset") for r in self.requests]


@pytest.fixture
def clock(monkeypatch):
    """A fake clock that sleeping advances: hours of reconnecting take no time."""
    now = [0.0]

    def sleep(s: float) -> None:
        now[0] += s

    monkeypatch.setattr(cli_mod, "time", SimpleNamespace(sleep=sleep, monotonic=lambda: now[0]))
    return now


def _wait(monkeypatch, broker: _Broker, job_id: int = 7) -> int:
    def _make() -> JobdClient:
        c = JobdClient(base_url="http://broker.test")
        c._client = httpx.Client(transport=httpx.MockTransport(broker))
        return c

    monkeypatch.setattr(cli_mod, "_client", _make)
    return cli_mod._wait_for_exit(job_id)


@pytest.mark.parametrize(("state", "exit_code", "rc"), [("completed", 0, 0), ("failed", 3, 3)])
def test_a_dropped_stream_resumes_at_the_last_id_and_reports_the_real_outcome(
    monkeypatch, clock, capsys, state, exit_code, rc
):
    broker = _Broker(
        _sse(("log", "5", "hello\n")),  # then the broker restarts: no terminal event
        _sse(("log", "11", "world\n"), _terminal(state, exit_code)),
    )
    assert _wait(monkeypatch, broker) == rc, "a broker restart must not decide the exit status"
    out, err = capsys.readouterr()
    assert out == "hello\nworld\n", "output was repeated or lost across the reconnect"
    assert broker.offsets() == [None, "5"]
    assert "reconnected" in err


def test_a_wait_rides_out_a_broker_that_is_gone_for_minutes(monkeypatch, clock, capsys):
    broker = _Broker(
        _sse(("log", "5", "hello\n")),
        DOWN,
        503,
        b"",  # accepted, then closed before saying anything
        DOWN,
        _sse(("log", "11", "world\n"), _terminal()),
    )
    assert _wait(monkeypatch, broker) == 0
    assert capsys.readouterr().out == "hello\nworld\n"
    assert broker.offsets() == [None, "5", "5", "5", "5", "5"]


@pytest.mark.parametrize("outage", [DOWN, 503, b""], ids=["refused", "503", "empty-200"])
def test_a_wait_gives_up_loudly_once_the_broker_stays_gone(monkeypatch, clock, capsys, outage):
    window = getattr(cli_mod, "WAIT_RECONNECT_S", 600.0)
    gone = _Broker(_sse(("log", "5", "hello\n")), outage)
    assert _wait(monkeypatch, gone) == 1
    err = capsys.readouterr().err
    assert len(gone.requests) > 2, "gave up without trying to reconnect"
    assert "no terminal state" in err
    assert "job status 7" in err
    # It gave up at the window, not before and not long after; a connection that
    # said nothing (empty-200) must not restart the window, or this never ends.
    assert window <= clock[0] < window + 60

    # Positive control, same harness: the broker comes back inside the window.
    clock[0] = 0.0
    back = _Broker(_sse(("log", "5", "hello\n")), outage, outage, _sse(_terminal()))
    assert _wait(monkeypatch, back) == 0
    assert clock[0] < window


def test_an_error_event_or_a_refusal_ends_the_wait_without_reconnecting(monkeypatch, clock, capsys):
    gone_job = _Broker(_sse(("error", None, "no such job")))
    assert _wait(monkeypatch, gone_job) == 1
    assert len(gone_job.requests) == 1

    refused = _Broker(_sse(("log", "5", "hello\n")), 401, _sse(_terminal()))
    assert _wait(monkeypatch, refused) == 1, "a 401 on reconnect is an answer, not an outage"
    assert len(refused.requests) == 2

    # Positive control: a plain drop does reconnect, in the same harness.
    dropped = _Broker(_sse(("log", "5", "hello\n")), _sse(_terminal()))
    assert _wait(monkeypatch, dropped) == 0
    assert len(dropped.requests) == 2


def test_an_old_broker_that_ignores_offset_is_not_printed_twice(monkeypatch, clock, capsys):
    # No ids: a broker from before ?offset= replays the whole log on reconnect.
    old = _Broker(
        _sse(("log", None, "hello\n")),
        _sse(("log", None, "hello\n"), ("log", None, "world\n"), _terminal()),
    )
    assert _wait(monkeypatch, old) == 0
    out, err = capsys.readouterr()
    assert out == "hello\n", "the replayed log was printed a second time"
    assert "cannot resume" in err and "job logs 7" in err

    # Positive control: nothing was shown before the drop, so the replay is new
    # output and is printed.
    quiet = _Broker(b": ping\r\n\r\n", _sse(("log", None, "hello\n"), _terminal()))
    assert _wait(monkeypatch, quiet) == 0
    assert capsys.readouterr().out == "hello\n"


def test_a_transient_answer_to_the_first_request_is_ridden_out(monkeypatch, clock, capsys):
    """A 502/503/504 means something answered: a restarting broker or its proxy.
    That is the outage a reconnect rides out, even before any stream opened
    (PR #200 review: it used to end the wait with exit 1)."""
    broker = _Broker(503, 502, _sse(("log", "5", "hello\n"), _terminal()))
    assert _wait(monkeypatch, broker) == 0
    assert capsys.readouterr().out == "hello\n"
    assert len(broker.requests) == 3

    # Negative control, same harness: any other refusal of the first request
    # is an answer and ends the wait at once.
    refused = _Broker(401, _sse(_terminal()))
    assert _wait(monkeypatch, refused) == 1
    assert len(refused.requests) == 1


def test_a_broker_never_reached_fails_at_once(monkeypatch, clock):
    """No retry before the first answer: a wrong JOBD_URL must not hang for the
    reconnect window."""
    never = _Broker(DOWN)
    # BrokerUnreachable, not a raw httpx error: main() turns it into the same
    # two-line diagnostic and exit 2 as every other command.
    with pytest.raises(BrokerUnreachable) as exc:
        _wait(monkeypatch, never)
    assert exc.value.kind == "refused"
    assert len(never.requests) == 1
    assert clock[0] == 0.0
    ok = _Broker(_sse(("log", "5", "hello\n"), _terminal()))  # positive control
    assert _wait(monkeypatch, ok) == 0


def test_a_stream_keeps_the_connect_timeout_and_drops_only_the_read_timeout():
    """timeout=None used to reach httpx as "no timeout at all", connect included:
    a broker behind a dropping firewall hung `job wait` for the OS's SYN retries
    (about 2 minutes) instead of the client's 5 s."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.extensions["timeout"])
        return httpx.Response(200, content=b"", headers={"content-type": "text/event-stream"})

    c = JobdClient(base_url="http://broker.test", timeout=(5.0, 30.0))
    c._client = httpx.Client(transport=httpx.MockTransport(handler), timeout=c._client.timeout)
    with c.stream("GET", "/wait/7", timeout=None) as r:
        assert r.status_code == 200
    assert seen[0]["connect"] == 5.0, f"no connect timeout on the stream: {seen[0]}"
    # Positive control: the read timeout is still off, or an idle wait would die.
    assert seen[0]["read"] is None


@pytest.mark.parametrize("cmd", [["wait", "1"], ["logs", "-f", "1"]])
def test_waiting_on_an_unreachable_broker_prints_the_diagnostic_not_a_traceback(
    tmp_path, request, cmd
):
    """Real CLI, real refused port: `job wait` and `job logs -f` printed a
    200-line httpx traceback and exited 1, where `job status` prints two lines
    and exits 2."""
    import socket
    import subprocess
    import sys

    # Bound for the whole test but never listening: the port stays reserved, so
    # nothing else can take it between choosing it and connecting (PR #206
    # review), and a connect to it is refused.
    sock = socket.socket()
    request.addfinalizer(sock.close)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "LANG": "C.UTF-8",
        "COLUMNS": "200",
        "JOBD_URL": f"http://127.0.0.1:{port}",
    }

    def run(args: list[str]) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "job_cli.cli", *args],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    waited = run(cmd)
    assert "Traceback" not in waited.stderr, waited.stderr[-600:]
    assert waited.returncode == 2, waited.stderr[-600:]
    assert waited.stderr.startswith(f"broker unreachable at http://127.0.0.1:{port}")
    assert "actively refused" in waited.stderr  # the refused-connection hint
    # Control: the command whose handling this matches says the same thing.
    status = run(["status", "1"])
    assert status.returncode == 2
    assert status.stderr == waited.stderr
