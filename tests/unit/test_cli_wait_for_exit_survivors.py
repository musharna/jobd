"""`_wait_for_exit`: the reconnect loop of `job wait`, `job submit --wait` and `job logs -f`.

The nightly mutation run (#189) left 17 of its 56 mutants alive: its tests
reconnected once or twice on the real clock and read the exit status, so the
backoff past its fourth step, the reset of that backoff when a connection
delivers something, the 600 s give-up at its boundary, the elapsed time the
give-up names, and both notices' text, cause and colour were each observed by
nothing.

`_wait_once` (one connection, with its own tests) is a script here, and the
clock moves only when the loop sleeps or a scripted connection takes time, so
every sleep and every notice is compared exactly. The clock starts far from
zero, so `now - lost_at` cannot be mistaken for `now + lost_at`.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

import job_cli.cli as cli_mod
from jobd.client import BrokerUnreachable
from tests.unit.cli_rig import Broker, captured, red, yellow

START = 1000.0


class Script:
    """`_wait_once` played from a list; a call past its end fails the test.

    Each step is ("rc", status), ("drop", why, heard, seconds) or
    ("raise", exception, seconds). Each call records the `resumed` it saw.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *steps: tuple) -> None:
        self.steps = list(steps)
        self.now = START
        self.calls: list[str] = []
        monkeypatch.setattr(cli_mod, "_wait_once", self.wait_once)
        monkeypatch.setattr(
            cli_mod, "time", SimpleNamespace(monotonic=lambda: self.now, sleep=self.sleep)
        )
        monkeypatch.setattr(cli_mod, "_client", Broker().client)

    def sleep(self, seconds: float) -> None:
        self.calls.append(f"sleep {seconds}")
        self.now += seconds

    def wait_once(self, c, job_id: int, st: cli_mod._WaitState) -> int | None:
        assert job_id == 9
        if not self.steps:
            raise AssertionError("a connection past the end of the script")
        step = self.steps.pop(0)
        self.calls.append(f"wait resumed={st.resumed}")
        if step[0] == "rc":
            return step[1]
        if step[0] == "drop":
            _, st.drop, st.heard, took = step
            st.connected = True
            self.now += took
            return None
        _, exc, took = step
        self.now += took
        raise exc


def lost(why: str) -> str:
    return yellow(f"job 9: lost the broker ({why}); reconnecting for up to 600s") + "\n"


def gave_up(seconds: int) -> str:
    return (
        red(
            f"job 9: wait ended with no terminal state (no broker for {seconds}s); "
            "the job may still be running: `job status 9`"
        )
        + "\n"
    )


def test_the_backoff_climbs_to_its_cap_and_restarts_when_a_connection_delivers(
    monkeypatch,
) -> None:
    script = Script(
        monkeypatch,
        ("drop", "the broker answered 503", False, 0),
        ("drop", "the broker answered 503", False, 0),
        ("drop", "the broker answered 503", False, 0),
        ("drop", "the broker answered 503", False, 0),
        ("drop", "the broker answered 503", False, 0),
        ("drop", "the broker answered 503", False, 0),
        ("drop", "the broker answered 503", False, 0),
        # This one delivered lines before it dropped: the outage starts again.
        ("drop", "the stream ended with no terminal state", True, 0),
        ("drop", "the broker answered 502", False, 0),
        ("drop", "the broker answered 502", False, 0),
        ("rc", 3),
    )
    with captured() as written:
        assert cli_mod._wait_for_exit(9) == 3
        assert written() == (
            "",
            lost("the broker answered 503") + lost("the stream ended with no terminal state"),
        )
    assert script.calls == [
        "wait resumed=False",
        "sleep 1.0",
        "wait resumed=True",
        "sleep 2.0",
        "wait resumed=True",
        "sleep 4.0",
        "wait resumed=True",
        "sleep 8.0",
        "wait resumed=True",
        "sleep 10.0",
        "wait resumed=True",
        "sleep 10.0",
        "wait resumed=True",
        "sleep 10.0",
        "wait resumed=True",
        "sleep 1.0",
        "wait resumed=True",
        "sleep 2.0",
        "wait resumed=True",
        "sleep 4.0",
        "wait resumed=True",
    ]


def test_a_dropped_connection_is_named_by_its_exception(monkeypatch) -> None:
    script = Script(
        monkeypatch,
        ("drop", "the broker answered 504", False, 0),
        ("raise", httpx.ReadError("peer closed"), 0),
        ("raise", BrokerUnreachable("connect refused"), 0),
        ("rc", 0),
    )
    with captured() as written:
        assert cli_mod._wait_for_exit(9) == 0
        # Only the first loss is announced; the rest belong to the same outage.
        assert written() == ("", lost("the broker answered 504"))
    assert script.calls == [
        "wait resumed=False",
        "sleep 1.0",
        "wait resumed=True",
        "sleep 2.0",
        "wait resumed=True",
        "sleep 4.0",
        "wait resumed=True",
    ]


@pytest.mark.parametrize(
    ("exc", "why"),
    [
        (httpx.ReadError("peer closed"), "ReadError: peer closed"),
        (
            httpx.RemoteProtocolError("incomplete chunked read"),
            "RemoteProtocolError: incomplete chunked read",
        ),
        (BrokerUnreachable("connect refused"), "BrokerUnreachable: connect refused"),
    ],
)
def test_a_drop_after_connecting_names_its_exception_type(monkeypatch, exc, why) -> None:
    script = Script(
        monkeypatch,
        ("drop", "the broker answered 503", True, 0),
        ("raise", exc, 0),
        ("rc", 1),
    )
    with captured() as written:
        assert cli_mod._wait_for_exit(9) == 1
        assert written() == ("", lost("the broker answered 503") + lost(why))
    assert script.calls == [
        "wait resumed=False",
        "sleep 1.0",
        "wait resumed=True",
        "sleep 1.0",
        "wait resumed=True",
    ]


def test_never_reaching_the_broker_fails_at_once(monkeypatch) -> None:
    refused = BrokerUnreachable("connect refused")
    script = Script(monkeypatch, ("raise", refused, 0))
    with captured() as written:
        with pytest.raises(BrokerUnreachable) as e:
            cli_mod._wait_for_exit(9)
        assert written() == ("", "")
    assert e.value is refused
    assert script.calls == ["wait resumed=False"]

    # The positive control: a broker that answers ends the wait with the job's status.
    script = Script(monkeypatch, ("rc", 0))
    assert cli_mod._wait_for_exit(9) == 0
    assert script.calls == ["wait resumed=False"]


def test_the_wait_gives_up_exactly_600_seconds_after_the_broker_was_lost(monkeypatch) -> None:
    script = Script(
        monkeypatch,
        ("drop", "the broker answered 503", False, 0),
        # 1 s of backoff, then a connection attempt that takes 599 s: 600 in all.
        ("drop", "the broker answered 503", False, 599),
    )
    with captured() as written:
        assert cli_mod._wait_for_exit(9) == 1
        assert written() == ("", lost("the broker answered 503") + gave_up(600))
    assert script.calls == ["wait resumed=False", "sleep 1.0", "wait resumed=True"]


def test_one_second_short_of_600_the_wait_goes_on(monkeypatch) -> None:
    script = Script(
        monkeypatch,
        ("drop", "the broker answered 503", False, 0),
        ("drop", "the broker answered 503", False, 598),  # 599 s lost
        ("drop", "the broker answered 503", False, 5),  # 2 s backoff + 5: 606 s lost
    )
    with captured() as written:
        assert cli_mod._wait_for_exit(9) == 1
        assert written() == ("", lost("the broker answered 503") + gave_up(606))
    assert script.calls == [
        "wait resumed=False",
        "sleep 1.0",
        "wait resumed=True",
        "sleep 2.0",
        "wait resumed=True",
    ]
