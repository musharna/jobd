"""The branches of the 2026-12 cli.py fix wave that the audit's own tests do not reach.

The audit tests (test_audit_serialization.py, test_audit_hostile.py) drive `job
wait` over a body that arrives in one read, and refuse a non-UTF-8 command. A
live stream arrives in pieces: a CRLF can be split between two reads, a
character between two more, and a stream can end on the CR of its last blank
line. And a command is not the only text in a submit: the cwd and the options
are sent too. Each case sits beside a control that sends the same thing in the
shape the audit tests already pass on.
"""

from __future__ import annotations

import json

import httpx
import pytest
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from jobd.client import JobdClient
from tests.unit import cli_rig

SSE = {"content-type": "text/event-stream"}
TERMINAL = json.dumps({"state": "completed", "exit_code": 0})


class _Reads(httpx.SyncByteStream):
    """A 200 body delivered in the given reads."""

    def __init__(self, reads: list[bytes]) -> None:
        self.reads = reads

    def __iter__(self):
        yield from self.reads


def _wait_once(capsys, reads: list[bytes]) -> tuple[int | None, str]:
    """One `_wait_once` over a body arriving in `reads`: (rc, stdout)."""
    c = JobdClient(base_url=cli_rig.BROKER)
    c._client.close()
    c._client = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, stream=_Reads(reads), headers=SSE)
        )
    )
    capsys.readouterr()
    with c:
        rc = cli_mod._wait_once(c, 7, cli_mod._WaitState())
    return rc, capsys.readouterr().out


def _bytewise(wire: bytes) -> list[bytes]:
    return [wire[i : i + 1] for i in range(len(wire))]


def test_a_stream_split_at_every_byte_prints_what_one_read_prints(capsys):
    # A log with a CRLF after every field, a two-byte character, a three-byte
    # one, and a U+2028 (which str.splitlines would break at) inside the line.
    log = "héllo\u2028wörld €\n"
    wire = (
        "id: 22\r\nevent: log\r\n"
        + "".join(f"data: {part}\r\n" for part in log.split("\n"))
        + f"\r\nevent: terminal\r\ndata: {TERMINAL}\r\n\r\n"
    ).encode()
    # Control: the whole body in one read.
    assert _wait_once(capsys, [wire]) == (0, log)
    # Every CRLF and every multi-byte character is split between two reads.
    assert _wait_once(capsys, _bytewise(wire)) == (0, log)


def test_a_stream_whose_lines_end_in_a_bare_cr_ends_on_its_last_one(capsys):
    # CR alone ends a line too, and the last CR of the stream is the blank line
    # that ends the terminal event: nothing follows it to say it is not a CRLF.
    lf = f"event: log\ndata: x\ndata: \n\nevent: terminal\ndata: {TERMINAL}\n\n".encode()
    assert _wait_once(capsys, _bytewise(lf)) == (0, "x\n")  # control: LF endings
    cr = lf.replace(b"\n", b"\r")
    assert _wait_once(capsys, [cr]) == (0, "x\n")
    assert _wait_once(capsys, _bytewise(cr)) == (0, "x\n")


def test_bytes_that_are_not_utf8_are_shown_replaced_not_raised(capsys):
    wire = b"event: log\r\ndata: a\xffb\r\n\r\nevent: terminal\r\ndata: " + TERMINAL.encode()
    assert _wait_once(capsys, [wire + b"\r\n\r\n"]) == (0, "a\ufffdb")


@pytest.mark.parametrize(
    ("args", "bad"),
    [
        (["--cwd", "/tmp/\udcff", "--", "cat", "x"], "/tmp/\udcff"),
        (["--cwd", "/tmp", "--needs", "cuda-\udcff", "--", "cat", "x"], "cuda-\udcff"),
    ],
    ids=["cwd", "nested-option"],
)
def test_submit_refuses_any_text_that_is_not_utf8_before_sending(monkeypatch, args, bad):
    reply = {"id": 1, "state": "queued", "project": "p", "cmd": ["cat", "x"], "warning": None}
    broker = cli_rig.use(
        monkeypatch, cli_rig.Broker(routes={("POST", "/submit"): [cli_rig.ok(reply)]})
    )
    good = [a.replace("\udcff", "ok") for a in args]
    r = CliRunner().invoke(cli_mod.app, ["submit", "-p", "p", "--no-eta", *good])
    assert r.exit_code == 0, r.output  # control: the same submit in UTF-8 is sent
    assert len(broker.requests) == 1

    r = CliRunner().invoke(cli_mod.app, ["submit", "-p", "p", "--no-eta", *args])
    assert r.exception is None or isinstance(r.exception, SystemExit), repr(r.exception)
    assert r.exit_code == 2
    assert f"{bad!r} is not UTF-8 text" in r.stderr, r.stderr
    assert len(broker.requests) == 1, "nothing is sent"
