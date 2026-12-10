"""Exact behaviour of `_wait_once`, one /wait connection of `job wait`, `job submit
--wait` and `job logs -f`.

The nightly mutation run (#189) left 32 of its 108 mutants alive because the tests that
reach it drive `_wait_for_exit` and check outcomes: the exit status, "reconnected" as a
substring, how many requests went out. What it prints (the text, colour and stream of the
broker's refusal, of "reconnected" and of an error event's end), how often it says
"reconnected", the state it leaves in `_WaitState` for its caller, the 400 edge of "an
error answer", the separator that joins a verdict split over data lines, and the read
timeout it asks for went unobserved.

Every assertion here compares a whole value: the whole of stdout and stderr
(rendered with colour on, so `fg=` and `err=` show), the whole `_WaitState`, the
request the broker was sent, the arguments `_show_log` is handed. The tests that fake
the broker script its answers as the real one writes them; the last group runs the
real /wait route, the real auth wall and a real socket, so the scripts are checked
against what they stand for.

`_show_log`'s rendering is not pinned here: it is another function's, and it does not
print exactly what the log holds (see the note above the real-route tests).

One mutant of `_wait_once` is equivalent and stays alive: `"get"` for `"GET"` in its
request, which httpx upper-cases before anything is sent.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import NamedTuple

import httpx
import pytest
import typer
from sqlalchemy import update
from starlette.testclient import TestClient
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from jobd.app import build_app
from jobd.broker.routes import jobs as jobs_routes_mod
from jobd.client import BrokerUnreachable, JobdClient
from jobd.db import Job
from jobd.models import JobState

JOB = 7
RED, YELLOW, RESET = "\x1b[31m", "\x1b[33m", "\x1b[0m"
SSE = {"content-type": "text/event-stream"}
DROP = "the stream ended with no terminal state"


def _red(text: str) -> str:
    return f"{RED}{text}{RESET}\n"


def _yellow(text: str) -> str:
    return f"{YELLOW}{text}{RESET}\n"


# --- what a broker sends ---------------------------------------------------------


def _event(name: str, data: str | list[str] | None = None, *, ev_id: str | None = None):
    """The lines of one SSE event as sse-starlette writes them: the id, the event
    name, one `data:` line per piece, then the blank line that ends it."""
    lines = [] if ev_id is None else [f"id: {ev_id}"]
    lines.append(f"event: {name}")
    pieces = [] if data is None else [data] if isinstance(data, str) else data
    return [*lines, *(f"data: {piece}" for piece in pieces), ""]


def _wire(*events: list[str]) -> bytes:
    return "".join(f"{line}\r\n" for event in events for line in event).encode()


def _terminal(state: str = "completed", exit_code: int | None = 0, **extra):
    payload = {"state": state, "exit_code": exit_code, **extra}
    return _event("terminal", json.dumps(payload)), payload


TERMINAL, PAYLOAD = _terminal()
TERMINAL_LINE = f"[terminal] {PAYLOAD}\n"

Reply = Callable[[httpx.Request], httpx.Response]


def _sse(body: bytes) -> Reply:
    return lambda request: httpx.Response(200, content=body, headers=SSE)


def _answer(status: int, body: str) -> Reply:
    """A non-200 answer whose body has not been read yet, as one off a socket is
    (httpx raises ResponseNotRead for `.text` until `.read()`)."""
    return lambda request: httpx.Response(status, stream=httpx.ByteStream(body.encode()))


def _refused(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


class _Drops(httpx.SyncByteStream):
    """A 200 body that delivers `body` and then the connection dies."""

    def __init__(self, body: bytes) -> None:
        self.body = body

    def __iter__(self):
        yield self.body
        raise httpx.ReadError("connection reset by peer")


class _Broker:
    """A scripted /wait endpoint: one reply for every request, and the requests kept."""

    def __init__(self, reply: Reply) -> None:
        self.reply = reply
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.reply(request)


def _client(handler: Reply) -> JobdClient:
    c = JobdClient(base_url="http://broker.test")
    c._client = httpx.Client(transport=httpx.MockTransport(handler), timeout=c._client.timeout)
    return c


def _scripted(reply: Reply | bytes) -> JobdClient:
    return _client(_Broker(_sse(reply) if isinstance(reply, bytes) else reply))


# --- how it is run and what it leaves ----------------------------------------------


@dataclasses.dataclass
class _Ran:
    rc: int | None
    out: str
    err: str
    raised: Exception | None


def _run(c: JobdClient, st: cli_mod._WaitState | None = None, job_id: int = JOB) -> _Ran:
    """`_wait_once` as the CLI runs it, with colour on so `fg=` shows in stderr.
    What it raises is returned, since two of its contracts are raising."""
    st = cli_mod._WaitState() if st is None else st
    box: dict = {}
    wrapper = typer.Typer()

    @wrapper.command()
    def go() -> None:
        try:
            box["rc"] = cli_mod._wait_once(c, job_id, st)
        except Exception as e:
            box["raised"] = e

    result = CliRunner().invoke(wrapper, [], color=True)
    assert result.exception is None, result.exception
    return _Ran(box.get("rc"), result.stdout, result.stderr, box.get("raised"))


def _state(**over) -> dict:
    """A `_WaitState` as a dict: everything at its default, except what is given."""
    fields = {
        "offset": 0,
        "shown": False,
        "connected": False,
        "resumed": False,
        "hide_log": False,
        "heard": False,
        "drop": "",
    }
    return {**fields, **over}


def _a_good_wait_still_succeeds() -> None:
    """The positive control of every refusal test below: same harness, good stream."""
    ran = _run(_scripted(_wire(TERMINAL)))
    assert (ran.rc, ran.out, ran.err, ran.raised) == (0, "", TERMINAL_LINE, None)


class _Shown(NamedTuple):
    job_id: int
    st: cli_mod._WaitState
    ev_id: str | None
    data: list[str]


@pytest.fixture
def shown(monkeypatch) -> list[_Shown]:
    """Stand in for `_show_log` and keep what `_wait_once` hands it."""
    calls: list[_Shown] = []
    monkeypatch.setattr(cli_mod, "_show_log", lambda *args: calls.append(_Shown(*args)))
    return calls


@pytest.fixture
def shown_through(monkeypatch) -> list[_Shown]:
    """Keep what `_show_log` is handed, and run the real one."""
    real = cli_mod._show_log
    calls: list[_Shown] = []

    def spy(job_id, st, ev_id, data):
        calls.append(_Shown(job_id, st, ev_id, list(data)))
        real(job_id, st, ev_id, data)

    monkeypatch.setattr(cli_mod, "_show_log", spy)
    return calls


# --- the request ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("offset", "url"),
    [
        (0, "http://broker.test/wait/42"),
        (5, "http://broker.test/wait/42?offset=5"),
        (123456, "http://broker.test/wait/42?offset=123456"),
    ],
)
def test_the_request_is_a_get_of_the_job_resumed_at_the_offset_shown(offset, url):
    broker = _Broker(_sse(_wire(TERMINAL)))
    ran = _run(_client(broker), cli_mod._WaitState(offset=offset), job_id=42)
    assert (ran.rc, ran.raised) == (0, None)  # the answer is taken
    [request] = broker.requests
    assert (request.method, str(request.url)) == ("GET", url)
    # A wait may idle for hours, so no read timeout; the client's connect timeout stays.
    timeout = request.extensions["timeout"]
    assert (timeout["connect"], timeout["read"]) == (5.0, None)


class _StreamsTimeOutByDefault(JobdClient):
    """A client whose `stream` helper defaults to a 30 s read timeout, as a generic
    helper might. A wait must not inherit it."""

    @contextlib.contextmanager
    def stream(self, method, path, *, timeout=30.0):
        with super().stream(method, path, timeout=timeout) as response:
            yield response


def test_a_wait_asks_for_no_read_timeout_itself_and_does_not_inherit_one():
    broker = _Broker(_sse(_wire(TERMINAL)))
    c = _StreamsTimeOutByDefault(base_url="http://broker.test")
    c._client = httpx.Client(transport=httpx.MockTransport(broker), timeout=c._client.timeout)

    # Positive control: a caller that does not say gets the helper's 30 s.
    with c.stream("GET", "/anything"):
        pass
    assert broker.requests[-1].extensions["timeout"]["read"] == 30.0

    broker.requests.clear()
    ran = _run(c)
    assert (ran.rc, ran.raised) == (0, None)
    [request] = broker.requests
    timeout = request.extensions["timeout"]
    assert (timeout["connect"], timeout["read"]) == (5.0, None)


# --- the state it leaves for its caller ---------------------------------------------


def test_a_connection_that_delivers_nothing_is_a_drop_and_leaves_exactly_this_state():
    st = cli_mod._WaitState(heard=True, drop="left over from an earlier connection")
    ran = _run(_scripted(b""), st)
    assert (ran.rc, ran.out, ran.err, ran.raised) == (None, "", "", None)
    assert dataclasses.asdict(st) == _state(connected=True, drop=DROP)

    # Positive control, same harness: a stream that ends in a verdict returns it,
    # and the connection counts as heard.
    st = cli_mod._WaitState()
    assert _run(_scripted(_wire(TERMINAL)), st).rc == 0
    assert dataclasses.asdict(st) == _state(connected=True, heard=True)


@pytest.mark.parametrize("status", [502, 503, 504])
def test_a_transient_answer_is_a_drop_that_names_its_status(status):
    broker = _Broker(_answer(status, "bad gateway"))
    st = cli_mod._WaitState()
    ran = _run(_client(broker), st)
    assert (ran.rc, ran.out, ran.err, ran.raised) == (None, "", "", None)
    assert dataclasses.asdict(st) == _state(connected=True, drop=f"the broker answered {status}")
    assert len(broker.requests) == 1
    _a_good_wait_still_succeeds()


# --- an answer that is an error ------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (400, '{"detail":"bad request"}'),  # the edge: 399 is a stream, 400 is not
        (401, '{"detail":"bad token"}'),
        (404, "Not Found"),
        (422, '{"detail":[{"msg":"value is not a valid integer"}]}'),
        (500, "Internal Server Error"),  # not 502/503/504: a real answer
        (501, "Not Implemented"),
    ],
)
def test_any_other_error_answer_is_final_and_prints_the_brokers_words_in_red(status, body):
    broker = _Broker(_answer(status, f"  {body}\n"))  # whitespace around it is not printed
    st = cli_mod._WaitState()
    ran = _run(_client(broker), st)
    assert (ran.rc, ran.out, ran.err, ran.raised) == (1, "", _red(f"job 7: {body}"), None)
    assert len(broker.requests) == 1  # no reconnect
    assert dataclasses.asdict(st) == _state(connected=True)  # an answer, not a drop
    _a_good_wait_still_succeeds()


@pytest.mark.parametrize("length", [299, 300, 301, 5000])
def test_the_brokers_words_are_cut_at_300_characters(length):
    body = ("0123456789" * 500)[:length]
    # Stripped first, then cut: the padding does not count against the 300.
    ran = _run(_scripted(_answer(500, f"\n  {body}  \n")))
    assert (ran.rc, ran.out, ran.err) == (1, "", _red("job 7: " + body[:300]))
    _a_good_wait_still_succeeds()


# --- "reconnected" -------------------------------------------------------------------

THREE_EVENTS = _wire(_event("log", "one", ev_id="3"), _event("log", "two", ev_id="6"), TERMINAL)
RECONNECTED = _yellow("job 7: reconnected")


@pytest.mark.parametrize(
    ("resumed", "reply", "rc", "err", "heard"),
    [
        pytest.param(True, _sse(THREE_EVENTS), 0, RECONNECTED + TERMINAL_LINE, True, id="once"),
        pytest.param(False, _sse(THREE_EVENTS), 0, TERMINAL_LINE, True, id="first-connection"),
        pytest.param(
            True,
            _sse(b": ping\r\n\r\n" + _wire(TERMINAL)),
            0,
            RECONNECTED + TERMINAL_LINE,
            True,
            id="a-comment-line-is-a-line",
        ),
        pytest.param(True, _sse(b""), None, "", False, id="nothing-delivered"),
        pytest.param(True, _answer(503, "restarting"), None, "", False, id="answered-503"),
    ],
)
def test_a_resumed_connection_says_reconnected_once_it_first_delivers(
    shown, resumed, reply, rc, err, heard
):
    st = cli_mod._WaitState(resumed=resumed)
    ran = _run(_scripted(reply), st)
    assert (ran.rc, ran.out, ran.err, ran.raised) == (rc, "", err, None)
    assert st.heard is heard

    # Positive control, same harness: a resumed connection that does deliver says so.
    control = cli_mod._WaitState(resumed=True)
    ok = _run(_scripted(THREE_EVENTS), control)
    assert (ok.rc, ok.err) == (0, RECONNECTED + TERMINAL_LINE)
    assert control.heard is True


# --- the verdict -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("state", "exit_code", "rc"),
    [
        ("completed", 0, 0),
        ("completed", None, 0),
        ("failed", 3, 3),  # the job's own exit code, not just 1
        ("failed", None, 1),
        ("failed", -15, 143),  # a signal death reads as the shell's 128+N
        ("cancelled", None, 1),
        ("preempted", None, 1),
    ],
)
def test_a_terminal_event_is_echoed_whole_and_ends_the_wait_with_its_status(
    shown, state, exit_code, rc
):
    terminal, payload = _terminal(state, exit_code, finished_at="2026-12-10T07:00:00")
    ran = _run(_scripted(_wire(terminal)))
    assert (ran.rc, ran.out, ran.err, ran.raised) == (rc, "", f"[terminal] {payload}\n", None)
    assert shown == []


def test_a_terminal_payload_split_over_data_lines_is_joined_with_newlines(shown):
    split = _event("terminal", ['{"state": "failed",', ' "exit_code": 3}'])
    ran = _run(_scripted(_wire(split)))
    assert (ran.rc, ran.out, ran.err) == (3, "", "[terminal] {'state': 'failed', 'exit_code': 3}\n")

    # Positive control: the same payload on one line gives the same verdict.
    one_line, _ = _terminal("failed", 3)
    again = _run(_scripted(_wire(one_line)))
    assert (again.rc, again.err) == (3, ran.err)


def test_an_error_event_prints_its_data_and_ends_the_wait_for_good(shown):
    body = _wire(_event("log", "before", ev_id="6"), _event("error", ["no such job", "gone"]))
    broker = _Broker(_sse(body))
    ran = _run(_client(broker))
    assert (ran.rc, ran.out, ran.err, ran.raised) == (
        1,
        "no such job\ngone\n",
        _red("job 7: wait ended with no terminal state"),
        None,
    )
    assert [(c.ev_id, c.data) for c in shown] == [("6", ["before"])]  # shown before it
    assert len(broker.requests) == 1  # nothing to reconnect to
    _a_good_wait_still_succeeds()


# --- what it hands `_show_log` --------------------------------------------------------


def test_each_log_event_reaches_show_log_with_its_own_id_and_lines(shown):
    st = cli_mod._WaitState()
    body = _wire(
        _event("log", "first, no id"),
        _event("log", "hello", ev_id="6"),
        _event("log", ["a", "b"], ev_id="11"),
        _event("log", "no id after one that had it"),
        ["id: 20", "event: log", ""],  # no data: nothing to show, and its id must not leak
        _event("log", "after an id with no data"),
        [": ping", ""],
        TERMINAL,
    )
    ran = _run(_scripted(body), st)
    assert (ran.rc, ran.out, ran.err) == (0, "", TERMINAL_LINE)
    assert [(c.job_id, c.ev_id, c.data) for c in shown] == [
        (7, None, ["first, no id"]),
        (7, "6", ["hello"]),
        (7, "11", ["a", "b"]),
        (7, None, ["no id after one that had it"]),
        (7, None, ["after an id with no data"]),
    ]
    assert all(c.st is st for c in shown)


def test_only_the_event_and_id_values_are_stripped_data_is_kept_as_sent(shown):
    wire = (
        b"id: 12 \r\n"
        b"event: log \r\n"
        b"data:   two leading spaces\r\n"
        b"data: trailing space \r\n"
        b"\r\n"
        b"event: terminal \r\n"
        b"data: " + json.dumps(PAYLOAD).encode() + b"\r\n"
        b"\r\n"
    )
    ran = _run(_scripted(wire))
    assert (ran.rc, ran.err) == (0, TERMINAL_LINE)
    assert [(c.ev_id, c.data) for c in shown] == [
        ("12", ["  two leading spaces", "trailing space "])
    ]


def test_a_log_that_looks_like_a_verdict_is_shown_and_does_not_end_the_wait(shown):
    # A workload may print anything, a verdict's own shape included: only the
    # `terminal` event speaks for the job.
    fake = json.dumps({"state": "failed", "exit_code": 9})
    body = _wire(_event("log", fake, ev_id="40"), _event("log", ["x", fake], ev_id="80"), TERMINAL)
    ran = _run(_scripted(body))
    assert (ran.rc, ran.out, ran.err, ran.raised) == (0, "", TERMINAL_LINE, None)
    assert [(c.ev_id, c.data) for c in shown] == [("40", [fake]), ("80", ["x", fake])]


def test_an_event_cut_off_by_the_drop_is_never_half_shown(shown):
    st = cli_mod._WaitState()
    body = _wire(_event("log", "whole", ev_id="5")) + b"id: 11\r\nevent: log\r\ndata: hal"
    ran = _run(_scripted(body), st)
    assert (ran.rc, ran.out, ran.err, ran.raised) == (None, "", "", None)
    assert [(c.ev_id, c.data) for c in shown] == [("5", ["whole"])]
    assert dataclasses.asdict(st) == _state(connected=True, heard=True, drop=DROP)


def test_a_real_log_event_moves_the_offset_and_marks_the_log_shown():
    # No stand-in: the real `_show_log`, fed by the real parse.
    st = cli_mod._WaitState()
    ran = _run(_scripted(_wire(_event("log", "hello", ev_id="5"), TERMINAL)), st)
    assert (ran.rc, ran.err) == (0, TERMINAL_LINE)
    assert ran.out.replace("\n", "") == "hello"
    assert dataclasses.asdict(st) == _state(connected=True, heard=True, offset=5, shown=True)


# --- the two ways a connection raises ------------------------------------------------


def test_a_dropped_connection_raises_after_what_arrived_was_shown(shown):
    body = _wire(_event("log", "kept", ev_id="5")) + b"id: 11\r\nevent: lo"
    st = cli_mod._WaitState()
    ran = _run(_scripted(lambda request: httpx.Response(200, stream=_Drops(body), headers=SSE)), st)
    assert type(ran.raised) is httpx.ReadError
    assert (ran.rc, ran.out, ran.err) == (None, "", "")
    assert [(c.ev_id, c.data) for c in shown] == [("5", ["kept"])]
    # Its caller words the drop from the exception, so `drop` is not touched.
    assert dataclasses.asdict(st) == _state(connected=True, heard=True)

    # A broker that cannot be reached raises the client's own error, before any answer.
    st = cli_mod._WaitState()
    ran = _run(_scripted(_refused), st)
    assert type(ran.raised) is BrokerUnreachable
    assert ran.raised.kind == "refused"
    assert (ran.rc, ran.out, ran.err) == (None, "", "")
    assert dataclasses.asdict(st) == _state()
    _a_good_wait_still_succeeds()


# --- the real thing ------------------------------------------------------------------
#
# What the real /wait route sends is not what the scripts above write for a log:
# it splits the log's text on its newlines into one `data:` line per piece, so a
# log that ends in a newline ends in an empty piece ("hello\n" arrives as
# ["hello", ""]). `_show_log` prints every piece followed by a newline, so the
# CLI shows "hello\n\n": an extra blank line per chunk, while `job logs` prints
# the same log exactly. That is a defect in `_show_log`, which this file does not
# touch and does not pin: the real-route tests below compare the characters
# printed with the newlines left out, and everything `_wait_once` itself decides.

SUBMIT = {"cmd": ["bash", "-c", "x"], "cwd": "/tmp", "project": "project-a"}


def _finish(client: TestClient, job_id: int, state: JobState, exit_code: int | None) -> None:
    with client.app.state.engine.begin() as conn:
        conn.execute(
            update(Job).where(Job.id == job_id).values(state=state.value, exit_code=exit_code)
        )


def _job(client_logs, state: JobState, exit_code: int | None, log: bytes = b"") -> int:
    client, logs_dir = client_logs
    job_id = client.post("/submit", json=SUBMIT).json()["id"]
    if log:
        logs_dir.mkdir(parents=True, exist_ok=True)
        (logs_dir / f"{job_id}.log").write_bytes(log)
    _finish(client, job_id, state, exit_code)
    return job_id


def _over(client: TestClient) -> JobdClient:
    c = JobdClient(base_url="http://testserver")
    c._client = client  # a TestClient is an httpx.Client
    return c


def test_the_real_wait_route_ends_in_the_jobs_own_status(client_logs, shown):
    client, _ = client_logs
    c = _over(client)
    for state, exit_code, rc in [
        (JobState.COMPLETED, 0, 0),
        (JobState.FAILED, 3, 3),
    ]:
        job_id = _job(client_logs, state, exit_code)
        payload = {"state": state.value, "exit_code": exit_code}
        ran = _run(c, job_id=job_id)
        assert (ran.rc, ran.out, ran.err, ran.raised) == (rc, "", f"[terminal] {payload}\n", None)

    # A job cancelled while queued, by the real cancel route: no exit code at all.
    queued = client.post("/submit", json=SUBMIT).json()["id"]
    assert client.post(f"/jobs/{queued}/cancel").status_code == 200
    ran = _run(c, job_id=queued)
    assert (ran.rc, ran.out, ran.err) == (
        1,
        "",
        "[terminal] {'state': 'cancelled', 'exit_code': None}\n",
    )

    # What the broker answers for a job it has never heard of: an error event.
    ran = _run(c, job_id=9999)
    assert (ran.rc, ran.out, ran.err) == (
        1,
        "no such job\n",
        _red("job 9999: wait ended with no terminal state"),
    )
    assert shown == []


def test_the_real_wait_route_sends_ids_that_resume_and_text_that_arrives_whole(
    client_logs, shown_through, monkeypatch
):
    client, _ = client_logs
    c = _over(client)
    job_id = _job(client_logs, JobState.COMPLETED, 0, b"hello\nworld\n")
    done = "[terminal] {'state': 'completed', 'exit_code': 0}\n"

    st = cli_mod._WaitState()
    ran = _run(c, st, job_id)
    assert (ran.rc, ran.err) == (0, done)
    # One data line per piece of the log; the id is the byte offset reached.
    assert [(x.job_id, x.ev_id, x.data) for x in shown_through] == [
        (job_id, "12", ["hello", "world", ""])
    ]
    assert ran.out.replace("\n", "") == "helloworld"
    assert (st.offset, st.shown) == (12, True)

    # Resumed at the offset of "hello\n": the broker sends only the rest.
    shown_through.clear()
    st = cli_mod._WaitState(offset=6, shown=True, resumed=True)
    ran = _run(c, st, job_id)
    assert (ran.rc, ran.err) == (0, _yellow(f"job {job_id}: reconnected") + done)
    assert [(x.ev_id, x.data) for x in shown_through] == [("12", ["world", ""])]
    assert ran.out.replace("\n", "") == "world"
    assert st.offset == 12

    # A character split across two of the broker's reads still arrives whole, and
    # the offset at the end is the log's length in bytes (the emoji is 4).
    monkeypatch.setattr(jobs_routes_mod, "WAIT_STREAM_CHUNK_BYTES", 8)
    log = "ABCDEF\U0001f600GHIJ\nKLMNOP\n"
    job_id = _job(client_logs, JobState.COMPLETED, 0, log.encode())
    shown_through.clear()
    st = cli_mod._WaitState()
    ran = _run(c, st, job_id)
    assert ran.rc == 0
    assert [(x.ev_id, x.data) for x in shown_through] == [
        ("6", ["ABCDEF"]),
        ("16", ["\U0001f600GHIJ", "K"]),
        ("22", ["LMNOP", ""]),
    ]
    assert ran.out.replace("\n", "") == log.replace("\n", "")
    assert st.offset == len(log.encode()) == 22


def test_the_real_auth_wall_refusing_a_token_is_final_and_says_why(
    monkeypatch, tmp_path, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
):
    monkeypatch.setenv("JOBD_API_TOKEN", "s3cret")
    monkeypatch.delenv("JOBD_ALLOW_NO_AUTH", raising=False)
    app = build_app(
        db_url=f"sqlite:///{tmp_path}/auth.db",
        projects_path=sample_projects_yaml,
        profiles_path=sample_profiles_yaml,
        classifier_path=sample_classifier_yaml,
        logs_path=tmp_path / "logs",
    )
    good = TestClient(app, headers={"Authorization": "Bearer s3cret"})
    bad = TestClient(app, headers={"Authorization": "Bearer wrong"})
    job_id = good.post("/submit", json=SUBMIT).json()["id"]
    _finish(good, job_id, JobState.COMPLETED, 0)

    refusal = bad.get(f"/wait/{job_id}")
    assert (refusal.status_code, refusal.text) == (401, '{"detail":"bad token"}')
    ran = _run(_over(bad), job_id=job_id)
    assert (ran.rc, ran.out, ran.err) == (1, "", _red(f'job {job_id}: {{"detail":"bad token"}}'))

    # Positive control: the same wait with the right token gets the verdict.
    ok = _run(_over(good), job_id=job_id)
    assert (ok.rc, ok.out, ok.err) == (
        0,
        "",
        "[terminal] {'state': 'completed', 'exit_code': 0}\n",
    )


class _SseServer(ThreadingHTTPServer):
    """A throwaway HTTP/1.1 server on a loopback port that answers every GET with `body` as
    one chunk of a text/event-stream, and then either ends the response properly (`clean`)
    or closes the socket in the middle of it."""

    daemon_threads = True
    body = b""
    clean = True


class _SseHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _SseServer

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        # The socket is closed after every answer; say so, or the client's pool would
        # try to reuse it for the next wait.
        self.send_header("Connection", "close")
        self.end_headers()
        body = self.server.body
        self.wfile.write(f"{len(body):x}\r\n".encode() + body + b"\r\n")
        if self.server.clean:
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self.close_connection = True

    def log_message(self, format, *args) -> None:  # noqa: A002 - the base class's name
        pass


@pytest.fixture
def sse_server(request):
    server = _SseServer(("127.0.0.1", 0), _SseHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def stop() -> None:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)

    request.addfinalizer(stop)
    return server


@pytest.mark.timeout(60)
def test_over_a_real_socket_a_dropped_connection_raises_and_a_clean_end_is_a_drop(
    sse_server, shown
):
    sse_server.body = _wire(_event("log", "kept", ev_id="5"))
    c = JobdClient(base_url=f"http://127.0.0.1:{sse_server.server_port}")
    c._client.close()
    # No environment proxy between the test and its own loopback port.
    c._client = httpx.Client(timeout=c._client.timeout, trust_env=False)
    with c:
        # The server closes the socket mid-body: the real transport's own error.
        sse_server.clean = False
        st = cli_mod._WaitState()
        ran = _run(c, st)
        assert isinstance(ran.raised, httpx.RemoteProtocolError)
        assert (ran.rc, ran.out, ran.err) == (None, "", "")
        assert [(x.ev_id, x.data) for x in shown] == [("5", ["kept"])]
        assert dataclasses.asdict(st) == _state(connected=True, heard=True)

        # Ended properly but with no verdict: a drop the caller reconnects from.
        sse_server.clean = True
        shown.clear()
        st = cli_mod._WaitState()
        ran = _run(c, st)
        assert (ran.rc, ran.out, ran.err, ran.raised) == (None, "", "", None)
        assert [(x.ev_id, x.data) for x in shown] == [("5", ["kept"])]
        assert dataclasses.asdict(st) == _state(connected=True, heard=True, drop=DROP)

        # Positive control, same socket: a verdict.
        sse_server.body = _wire(TERMINAL)
        ran = _run(c)
        assert (ran.rc, ran.out, ran.err, ran.raised) == (0, "", TERMINAL_LINE, None)
