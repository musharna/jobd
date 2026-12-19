"""Everything `job status A<id>` asks the broker, prints, and exits with: `_status_array`.

Its tests were four CLI calls that read an exit status and one substring of the
output, against a stub that ignored the request's path and answered a missing
`array_id` filter with every job. The nightly mutation run (#189) left 38 of its
73 mutants alive: 16 around the request, the exit status and the refusal (the
request could name another path or drop the filter, "no such array" could go to
stdout or lose its colour, a `completed` member that carries a non-zero exit
code read as success) and all 22 in the `--watch` loop, which no test ran (a
watch could redraw the wrong bytes, sleep the wrong time, or exit with the
wrong status).

The broker here is scripted behind a real `JobdClient`, so the request that goes
out is the real one (method, path, query string). `_render_array_status` is
replaced by a stand-in that writes down what it was given: these tests hold
`_status_array`'s own wiring, and the renderer's layout has its own. Each test
compares a whole trace, or a whole table, so one wrong value shows as a diff.

A script ends the loop on its own: a poll past the last reply raises, and sleep
is a recorder, so a mutant that polls too often fails the test instead of
hanging it.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import httpx
import pytest
import typer
from sqlalchemy import update
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from jobd.client import JobdClient
from jobd.db import Job
from jobd.models import TERMINAL_STATES, JobState

BROKER = "http://broker.test"
# The one request a poll of array 7 makes.
POLL = ("GET", f"{BROKER}/jobs?array_id=7")
# ANSI "erase display, cursor home": what each redraw of a watch starts with.
CLEAR = "\x1b[2J\x1b[H"
# Not the CLI default (2.0), and exact in binary, so only this value compares equal.
INTERVAL = 0.375

# Listed here, not read from the broker's set, so the table below is an
# independent statement of which states end a watch; the first test ties the two.
TERMINAL = ("completed", "failed", "cancelled", "preempted", "orphaned", "scheduling_timeout")
LIVE = ("queued", "assigned", "running")


def member(job_id: int, state: str, exit_code: int | None = None) -> dict:
    return {"id": job_id, "state": state, "exit_code": exit_code}


def drawn(*members: dict, array: int = 7) -> str:
    """What the stand-in renderer returns: the array and each member it was given."""
    return f"<A{array}: " + " ".join(f"{m['id']}:{m['state']}" for m in members) + ">"


def _stand_in_renderer(jobs: list[dict], array_id: int) -> str:
    return drawn(*jobs, array=array_id)


class Broker:
    """GET /jobs answered from a script: poll N gets reply N, and a poll past the end fails.

    A reply is the list of jobs to send, or an exception to raise from the
    transport (a Ctrl-C that lands while the broker is being asked).
    """

    def __init__(self, events: list, *replies: list[dict] | BaseException) -> None:
        self.events = events
        self.replies = replies
        self.polls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.events.append((request.method, str(request.url)))
        self.polls += 1
        if self.polls > len(self.replies):
            raise AssertionError(f"poll {self.polls}: the script has {len(self.replies)} replies")
        reply = self.replies[self.polls - 1]
        if isinstance(reply, BaseException):
            raise reply
        return httpx.Response(200, json=reply)


def client_for(broker: Broker) -> JobdClient:
    c = JobdClient(base_url=BROKER)
    c._client.close()
    c._client = httpx.Client(transport=httpx.MockTransport(broker))
    return c


class _Stdout:
    """Stands in for sys.stdout and keeps what a terminal could tell apart.

    Writes between two flushes are one chunk: whether a redraw is one write or
    two changes nothing on screen, but its bytes and where it is flushed do.
    """

    def __init__(self, events: list) -> None:
        self.events = events

    def write(self, text: str) -> int:
        if not isinstance(text, str):  # what a real text stream does
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        if self.events and self.events[-1][0] == "out":
            self.events[-1] = ("out", self.events[-1][1] + text)
        else:
            self.events.append(("out", text))
        return len(text)

    def flush(self) -> None:
        self.events.append(("flush",))


class Rig:
    """`_status_array` against a scripted broker, with one ordered trace of what it did.

    The trace holds each request, each chunk written to stdout, each flush and
    each sleep, in the order they happened.
    """

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *replies: list[dict] | BaseException,
        capture_stdout: bool = True,
        interrupt_in_sleep: bool = False,
    ) -> None:
        self.events: list[tuple] = []
        self.interrupt_in_sleep = interrupt_in_sleep
        self.client = client_for(Broker(self.events, *replies))
        monkeypatch.setattr(cli_mod, "time", SimpleNamespace(sleep=self._sleep))
        monkeypatch.setattr(cli_mod, "_render_array_status", _stand_in_renderer)
        if capture_stdout:
            monkeypatch.setattr(sys, "stdout", _Stdout(self.events))

    def _sleep(self, seconds: float | None) -> None:
        self.events.append(("sleep", seconds))
        if self.interrupt_in_sleep:
            raise KeyboardInterrupt

    def run(self, *, watch: bool, array_id: int = 7, interval: float = INTERVAL) -> tuple:
        """How `_status_array` ended: the status it exited with, or what else it did."""
        try:
            cli_mod._status_array(self.client, array_id, watch, interval)
        except SystemExit as e:
            return ("exit", e.code)
        except typer.Exit as e:
            return ("typer.Exit", e.exit_code)
        except KeyboardInterrupt:  # reported, not left to end the whole pytest session
            return ("KeyboardInterrupt escaped",)
        return ("returned",)


def test_the_states_listed_here_are_every_state_the_broker_has():
    # The tables below hold one row per state; a state added without a row would
    # go untested, so it fails here first.
    assert set(TERMINAL) == {s.value for s in TERMINAL_STATES}
    assert set(TERMINAL) | set(LIVE) == {s.value for s in JobState}


# --- what it asks the broker and prints, without --watch ----------------------


def test_a_plain_status_asks_once_prints_one_frame_and_does_not_poll(monkeypatch, capsys):
    done = [member(11, "completed", 0), member(12, "completed", 0)]
    rig = Rig(monkeypatch, done, capture_stdout=False)
    assert rig.run(watch=False) == ("exit", 0)
    # The whole of stdout is the frame: no clear-screen, as a redraw would add.
    assert capsys.readouterr() == (drawn(*done) + "\n", "")
    # One GET of /jobs filtered to the array, and no second poll or sleep after it.
    assert rig.events == [POLL]

    # An array still running is shown the same way: read once, and not waited on.
    live = [member(11, "completed", 0), member(12, "running")]
    rig = Rig(monkeypatch, live, capture_stdout=False)
    assert rig.run(watch=False) == ("exit", 0)
    assert capsys.readouterr() == (drawn(*live) + "\n", "")
    assert rig.events == [POLL]


def test_an_unknown_array_is_refused_in_red_on_stderr_and_a_known_one_is_shown(monkeypatch):
    events: list = []
    broker = Broker(events, [], [member(11, "completed", 0)])
    monkeypatch.setattr(cli_mod, "_client", lambda: client_for(broker))
    monkeypatch.setattr(cli_mod, "_render_array_status", _stand_in_renderer)
    runner = CliRunner()

    # color=True keeps the ANSI codes, so a message that lost its colour differs.
    unknown = runner.invoke(cli_mod.app, ["status", "A999"], color=True)
    known = runner.invoke(cli_mod.app, ["status", "A7"], color=True)

    assert (unknown.exit_code, unknown.stdout, unknown.stderr) == (
        1,
        "",
        "\x1b[31mno such array: A999\x1b[0m\n",
    )
    # The positive control: the same command shows an array that exists, on stdout.
    assert (known.exit_code, known.stdout, known.stderr) == (
        0,
        drawn(member(11, "completed", 0)) + "\n",
        "",
    )
    assert events == [
        ("GET", f"{BROKER}/jobs?array_id=999"),
        POLL,
    ]


# --- the exit status ----------------------------------------------------------

# (name, members as (state, exit_code), status once they are all terminal)
SETTLED = [
    ("all completed", [("completed", 0), ("completed", 0)], 0),
    ("completed, no exit code recorded", [("completed", None)], 0),
    ("one failed, with its exit code", [("completed", 0), ("failed", 3)], 1),
    ("one killed by a signal", [("completed", 0), ("failed", -9)], 1),
    # exit_for does not call this a success, so neither does the array.
    ("completed, but with a non-zero exit code", [("completed", 3)], 1),
    *[
        (f"only {state}, no exit code", [(state, None)], 0 if state == "completed" else 1)
        for state in TERMINAL
    ],
]
# Members that are all still going, or done without a failure: nothing to report yet.
# (A mix of a failed member and a running one is left out on purpose: docs/cli.md
# says the status is non-zero "if any member ended" unsuccessfully, the code gives
# a verdict only once every member is terminal, and which is meant is not for a
# test of the code to decide.)
UNSETTLED = [
    ("only queued", [("queued", None)]),
    ("completed and running", [("completed", 0), ("running", None)]),
    ("completed, assigned and queued", [("completed", 0), ("assigned", None), ("queued", None)]),
]


def _members(states: list[tuple[str, int | None]]) -> list[dict]:
    return [member(11 + i, state, code) for i, (state, code) in enumerate(states)]


def test_the_exit_status_is_the_arrays_verdict_only_once_every_member_is_terminal(monkeypatch):
    def status_of(states, *, watch):
        # Only a watch writes to sys.stdout itself; a plain status goes through click.
        return Rig(monkeypatch, _members(states), capture_stdout=watch).run(watch=watch)

    verdict = {name: ("exit", code) for name, _, code in SETTLED}
    # A watch of an array that is already settled ends at its first poll (the
    # script holds one reply, so a second poll would fail), with the same status.
    assert {n: status_of(s, watch=False) for n, s, _ in SETTLED} == verdict
    assert {n: status_of(s, watch=True) for n, s, _ in SETTLED} == verdict
    # Until then it is 0 whatever has already failed.
    assert {n: status_of(s, watch=False) for n, s in UNSETTLED} == {
        name: ("exit", 0) for name, _ in UNSETTLED
    }


# --- --watch ------------------------------------------------------------------


def test_a_watch_redraws_each_poll_sleeps_the_interval_and_ends_on_the_last_member(monkeypatch):
    first = [member(11, "running"), member(12, "queued"), member(13, "assigned")]
    second = [member(11, "completed", 0), member(12, "running"), member(13, "running")]
    last = [member(11, "completed", 0), member(12, "completed", 0), member(13, "completed", 0)]
    rig = Rig(monkeypatch, first, second, last)

    assert rig.run(watch=True) == ("exit", 0)
    assert rig.events == [
        POLL,
        ("out", CLEAR + drawn(*first) + "\n"),
        ("flush",),
        ("sleep", INTERVAL),
        POLL,
        ("out", CLEAR + drawn(*second) + "\n"),
        ("flush",),
        ("sleep", INTERVAL),
        POLL,
        ("out", CLEAR + drawn(*last) + "\n"),
        ("flush",),
        # Settled: it exits on the frame it just drew and does not sleep again.
    ]


def test_a_watch_ends_with_the_verdict_not_at_the_first_failed_member(monkeypatch):
    running = [member(11, "failed", 3), member(12, "running")]
    settled = [member(11, "failed", 3), member(12, "completed", 0)]
    rig = Rig(monkeypatch, running, settled)

    # A member that failed does not end the watch while another still runs ...
    assert rig.run(watch=True) == ("exit", 1)
    assert rig.events == [
        POLL,
        ("out", CLEAR + drawn(*running) + "\n"),
        ("flush",),
        ("sleep", INTERVAL),
        POLL,
        ("out", CLEAR + drawn(*settled) + "\n"),
        ("flush",),
    ]
    # ... and the positive control: a watch whose members all complete ends in 0.
    both_running = [member(11, "running"), member(12, "running")]
    both_done = [member(11, "completed", 0), member(12, "completed", 0)]
    rig = Rig(monkeypatch, both_running, both_done)
    assert rig.run(watch=True) == ("exit", 0)


def test_an_answer_with_no_members_is_not_a_finished_array(monkeypatch):
    # `all([])` is true. Read as "every member is terminal" it would end a watch
    # of an array the broker has no members for with a success. An empty answer
    # is an array the broker does not have, so the watch ends at once with the
    # one-shot form's exit 1 ("no such array", tests/test_audit_cli.py) and
    # draws no frame; it used to poll forever.
    mine = [member(11, "completed", 0)]
    rig = Rig(monkeypatch, [], mine)
    assert rig.run(watch=True) == ("typer.Exit", 1)
    assert rig.events == [POLL]
    # Positive control: a watch of an array that has members ends with its verdict.
    rig = Rig(monkeypatch, mine)
    assert rig.run(watch=True) == ("exit", 0)
    assert rig.events == [POLL, ("out", CLEAR + drawn(*mine) + "\n"), ("flush",)]


def test_ctrl_c_ends_a_watch_with_130_wherever_it_lands(monkeypatch):
    live = [member(11, "running")]
    drawn_live = [POLL, ("out", CLEAR + drawn(*live) + "\n"), ("flush",)]

    # While it sleeps between polls.
    rig = Rig(monkeypatch, live, interrupt_in_sleep=True)
    assert rig.run(watch=True) == ("exit", 130)
    assert rig.events == [*drawn_live, ("sleep", INTERVAL)]

    # While the broker is being asked.
    rig = Rig(monkeypatch, live, KeyboardInterrupt())
    assert rig.run(watch=True) == ("exit", 130)
    assert rig.events == [*drawn_live, ("sleep", INTERVAL), POLL]

    # The positive control: the same watch, not interrupted, ends with its own status.
    rig = Rig(monkeypatch, live, [member(11, "completed", 0)])
    assert rig.run(watch=True) == ("exit", 0)


# --- the real broker ----------------------------------------------------------

_SUBMIT = {"cmd": ["bash", "-c", "true"], "cwd": "/tmp", "project": "project-a"}


@pytest.fixture
def cli_on_broker(client, monkeypatch):
    """Point the CLI's JobdClient at the in-process broker (as test_cli_exit_status.py does)."""

    class _SharedClient(JobdClient):
        def __exit__(self, *a) -> None:  # the TestClient outlives each command
            pass

    def _make() -> JobdClient:
        c = _SharedClient(base_url="http://testserver")
        c._client = client  # TestClient is an httpx.Client
        return c

    monkeypatch.setattr(cli_mod, "_client", _make)
    return client


def _array(client, states: list[tuple[str, int | None]]) -> int:
    """Submit an array of len(states) members and put each row in its state; return its id."""
    r = client.post("/submit", json={**_SUBMIT, "count": len(states)}).json()
    with client.app.state.engine.begin() as conn:
        for job_id, (state, code) in zip(r["job_ids"], states, strict=True):
            conn.execute(update(Job).where(Job.id == job_id).values(state=state, exit_code=code))
    return r["array_id"]


def test_status_reads_one_arrays_members_from_a_real_broker(cli_on_broker, monkeypatch):
    def no_wait(seconds: float) -> None:
        raise AssertionError(f"slept {seconds} s: a settled array ends its watch without waiting")

    # Every array below is settled, so nothing here may sleep; a watch that did not
    # end would otherwise poll on, at the real interval, until pytest's timeout.
    monkeypatch.setattr(cli_mod, "time", SimpleNamespace(sleep=no_wait))
    client = cli_on_broker
    ok = _array(client, [("completed", 0), ("completed", 0), ("completed", None)])
    bad = _array(client, [("completed", 0), ("failed", 3), ("cancelled", None)])
    client.post("/submit", json=_SUBMIT)  # a job that belongs to no array
    assert len(client.get("/jobs").json()) == 7  # so a filter that went missing would show
    runner = CliRunner()

    def status(*args: str):
        # catch_exceptions=False: a crash is the failure, not an exit status of 1.
        return runner.invoke(cli_mod.app, ["status", *args], catch_exceptions=False)

    def frame(array_id: int) -> str:
        members = client.get("/jobs", params={"array_id": array_id}).json()
        assert [m["array_id"] for m in members] == [array_id] * 3
        return cli_mod._render_array_status(members, array_id) + "\n"

    r = status(f"A{ok}")  # the positive control for the refusal below
    assert (r.exit_code, r.stdout, r.stderr) == (0, frame(ok), "")
    r = status(f"A{bad}")
    assert (r.exit_code, r.stdout, r.stderr) == (1, frame(bad), "")
    r = status(f"A{bad}", "--watch")  # settled: one frame, drawn over a clear, then out
    assert (r.exit_code, r.stdout, r.stderr) == (1, CLEAR + frame(bad), "")
    r = status("A99999")
    assert (r.exit_code, r.stdout, r.stderr) == (1, "", "no such array: A99999\n")
