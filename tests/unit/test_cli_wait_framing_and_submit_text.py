"""The branches of the 2026-12 cli.py fix wave that the audit's own tests do not reach.

The audit tests (test_audit_serialization.py, test_audit_hostile.py) drive `job
wait` over a body that arrives in one read, and refuse a non-UTF-8 command. A
live stream arrives in pieces: a CRLF can be split between two reads, a
character between two more, and a stream can end on the CR of its last blank
line. And a command is not the only text in a submit: the cwd, the options,
the --sweep values and every --stdin line are sent too (review of #384: the
check ran before the sweep and the stdin lines were added). Each case sits
beside a control that sends the same thing in the shape the audit tests
already pass on.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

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
        (["--cwd", "/tmp", "--sweep", "lr=1,\udcff", "--", "cat", "{lr}"], "\udcff"),
    ],
    ids=["cwd", "nested-option", "sweep-value"],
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
    # The whole message: the text need not name a file (a --sweep value, a
    # command line), so it says what is wrong and no more (review of #384).
    assert r.stderr == (
        f"{bad!r} is not UTF-8 text, which the broker's API cannot carry; nothing was submitted\n"
    )
    assert len(broker.requests) == 1, "nothing is sent"


# A real interpreter reading a real pipe: how stdin bytes become text is the
# interpreter's (its locale, or PYTHONIOENCODING), not the test runner's.
_STDIN_DRIVER = textwrap.dedent(
    """
    import atexit, json, sys
    import httpx
    import job_cli.cli as cli
    from jobd.client import JobdClient

    sent = []
    record_to = sys.argv[1]  # read now: sys.argv is replaced below
    atexit.register(lambda: open(record_to, "w").write(json.dumps(sent)))

    def handler(request):
        sent.append(json.loads(request.content)["cmd"][2])
        return httpx.Response(200, json={"id": len(sent)})

    def factory():
        c = JobdClient(base_url="http://broker.test")
        c._client = httpx.Client(transport=httpx.MockTransport(handler))
        return c

    cli._client = factory
    sys.argv = ["job", *sys.argv[2:]]
    cli.main()
    """
)


@pytest.mark.parametrize(
    ("decoding", "refusal"),
    [
        ("utf-8:surrogateescape", "'echo \\udcff' is not UTF-8 text"),
        ("utf-8:strict", "--stdin: the input is not UTF-8 text"),
    ],
    ids=["surrogates-reach-the-body", "the-read-itself-fails"],
)
def test_a_stdin_batch_with_a_line_that_is_not_utf8_sends_nothing(tmp_path, decoding, refusal):
    driver = tmp_path / "driver.py"
    driver.write_text(_STDIN_DRIVER)
    env = {**os.environ, "PYTHONIOENCODING": decoding}
    env.pop("PYTHONUTF8", None)

    def submit(stdin: bytes) -> tuple[subprocess.CompletedProcess, list[str]]:
        record = tmp_path / "sent.json"
        argv = ["submit", "-p", "p", "--cwd", "/tmp", "--stdin"]
        done = subprocess.run(
            [sys.executable, str(driver), str(record), *argv],
            input=stdin,
            capture_output=True,
            env=env,
            timeout=120,
        )
        return done, json.loads(record.read_text())

    # Control: the same interpreter and pipe take a UTF-8 batch whole.
    done, sent = submit("echo a\necho é\n".encode())
    assert (done.returncode, sent) == (0, ["echo a", "echo é"]), done.stderr
    assert done.stdout.decode() == "1\techo a\n2\techo é\n"

    # The second line holds a byte that is not UTF-8: the batch is refused
    # before its first line is sent, so no part of it lands.
    done, sent = submit(b"echo a\necho \xff\n")
    assert b"Traceback" not in done.stderr, done.stderr.decode(errors="replace")
    assert (done.returncode, sent, done.stdout) == (2, [], b"")
    assert done.stderr.decode() == (
        f"{refusal}, which the broker's API cannot carry; nothing was submitted\n"
    )
