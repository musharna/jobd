"""A job's output survives a broker that goes away while the job runs.

`OutputSender` against a scripted broker, then the whole path for real: a broker
process that is stopped and started again under a job run by `run_job`.
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

import jobd.worker.job_worker as jw
from jobd.worker import output
from jobd.worker.output import OutputSender

JOB = 7


class _Broker:
    """Takes output unless `down` holds what to do instead: an exception to raise,
    a status to answer, or a 200's body. `log` is what it wrote, `posts` every body
    it was sent."""

    def __init__(self) -> None:
        self.down: Exception | int | dict | None = None
        self.posts: list[bytes] = []
        self.log = b""
        self.senders: list[threading.Thread] = []

    def post(self, path, *, content, timeout):
        assert (path, timeout) == (f"/jobs/{JOB}/log", 10.0)
        self.senders.append(threading.current_thread())
        self.posts.append(content)
        down = self.down
        if isinstance(down, Exception):
            raise down
        if isinstance(down, dict):
            return httpx.Response(200, json=down)
        if down is not None:
            return httpx.Response(down, text="no")
        self.log += content
        return httpx.Response(200, json={"bytes": len(content)})


@pytest.fixture
def broker():
    return _Broker()


@pytest.fixture
def sender(broker, monkeypatch, caplog):
    monkeypatch.setattr(output, "RESEND_EVERY_S", 0.01)
    caplog.set_level(logging.INFO, logger="jobd.worker")
    s = OutputSender(broker, JOB)  # type: ignore[arg-type]
    yield s
    s._stop.set()


def _logged(caplog, level: int) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == level]


@pytest.mark.parametrize(
    "away",
    [
        httpx.ConnectError("refused"),
        httpx.ConnectTimeout("no route"),
        httpx.ReadTimeout("no answer"),
        httpx.RemoteProtocolError("server disconnected"),
        httpx.WriteError("broken pipe"),
        503,
    ],
    ids=lambda a: type(a).__name__ if isinstance(a, Exception) else str(a),
)
def test_output_made_while_the_broker_is_away_arrives_once_and_in_order(
    broker, sender, caplog, away
):
    sender.send(b"1")
    broker.down = away
    for chunk in (b"2", b"3", b"4"):
        sender.send(chunk)
    assert broker.log == b"1"
    assert sender.wait(0.05) is False

    broker.down = None
    assert sender.wait(10) is True
    assert broker.log == b"1234"
    # Caught up: the reader's own thread posts again.
    sender.send(b"5")
    assert broker.log == b"12345"
    assert broker.senders[-1] is threading.current_thread()

    # One line when it goes and one when it is back, not one per chunk.
    assert len(_logged(caplog, logging.WARNING)) == 1
    assert "job 7: log POST error" in _logged(caplog, logging.WARNING)[0]
    (back,) = _logged(caplog, logging.INFO)
    assert back.startswith("job 7: no output held any more, after")
    assert _logged(caplog, logging.ERROR) == []


def test_the_reader_does_not_wait_for_a_resend(broker, sender):
    """A resend can sit in a 10 s timeout. A reader that sat there with it would
    leave the job's pipe to fill, and the job to stop at its next print."""
    in_resend, let_go = threading.Event(), threading.Event()
    real_post = broker.post

    def post(path, **kw):
        if threading.current_thread() is not reader:
            in_resend.set()
            assert let_go.wait(30)
        return real_post(path, **kw)

    reader = threading.current_thread()
    broker.post = post
    broker.down = httpx.ConnectError("refused")
    sender.send(b"a")
    assert in_resend.wait(10)
    broker.down = None

    done = threading.Event()

    def more():
        sender.send(b"b")
        done.set()

    threading.Thread(target=more, daemon=True).start()
    assert done.wait(5), "send() waited for the resend"
    assert broker.log == b""
    let_go.set()
    assert sender.wait(10) is True
    assert broker.log == b"ab"


def _note(n: int) -> bytes:
    return b"\n[jobd: %d bytes of output are missing here: the broker did not store them]\n" % n


@pytest.mark.parametrize("status", [404, 409, 413])
def test_a_refusal_is_not_sent_again_and_is_logged_once(broker, sender, caplog, status):
    broker.down = status
    sender.send(b"a")
    sender.send(b"b")
    assert broker.posts == [b"a", _note(1) + b"b"]
    assert sender.wait(0) is True
    refused = [f"job 7: the broker does not store its output ({status}): no"]
    assert _logged(caplog, logging.ERROR) == refused
    # Another status is the same refusal.
    broker.down = 400
    sender.send(b"c")
    assert _logged(caplog, logging.ERROR) == refused
    sender.close(0)
    lost = ["job 7: 3 bytes of its output never reached its log"]
    assert _logged(caplog, logging.ERROR) == refused + lost


DISK_FULL = {"bytes": 0, "dropped": 1, "reason": "OSError"}


@pytest.mark.parametrize("lost_to", [401, DISK_FULL], ids=["refused", "disk-full"])
def test_the_log_says_what_the_broker_did_not_store(broker, sender, caplog, lost_to):
    """A broker that came back with another token, or with a full disk."""
    sender.send(b"1")
    broker.down = lost_to
    sender.send(b"22")
    sender.send(b"333")
    broker.down = None
    sender.send(b"4")
    sender.send(b"5")
    assert broker.log == b"1" + _note(5) + b"45"
    # The job's log has told of it, so nothing is left to tell at the end.
    sender.close(0)
    assert len(_logged(caplog, logging.ERROR)) == 1


def test_held_output_refused_on_its_way_out_is_told_of(broker, sender):
    """Away first, then refusing, then fine: the held part is lost and noted."""
    broker.down = httpx.ConnectError("refused")
    sender.send(b"22")
    sender.send(b"333")
    broker.down = 401
    assert sender.wait(10) is True
    assert broker.log == b""
    broker.down = None
    sender.send(b"4")
    assert broker.log == _note(5) + b"4"


def test_what_is_held_is_bounded_and_the_log_says_what_is_missing(broker, sender, monkeypatch):
    monkeypatch.setattr(output, "HOLD_MAX_BYTES", 10)
    monkeypatch.setattr(output, "RESEND_EVERY_S", 0.3)
    broker.down = httpx.ConnectError("refused")
    sender.send(b"first ")
    # The resend thread has "first " in hand once it has tried it.
    deadline = time.monotonic() + 10
    while len(broker.posts) < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    for i in range(25):
        sender.send(b"%d" % (i % 10))
        assert len(sender._held) <= 10
    broker.down = None
    assert sender.wait(10) is True
    assert broker.log == b"first " + _note(15) + b"5678901234"


def test_held_output_goes_out_in_batches_the_broker_accepts(broker, sender, monkeypatch):
    from jobd.broker.constants import MAX_LOG_CHUNK_BYTES

    assert output.RESEND_BATCH_BYTES < MAX_LOG_CHUNK_BYTES
    monkeypatch.setattr(output, "RESEND_BATCH_BYTES", 4)
    broker.down = httpx.ConnectError("refused")
    sender.send(b"0123456789")
    broker.down = None
    assert sender.wait(10) is True
    assert broker.log == b"0123456789"
    assert broker.posts[-3:] == [b"0123", b"4567", b"89"]


def test_close_gives_up_on_a_broker_that_stays_away_and_says_how_much(broker, sender, caplog):
    broker.down = httpx.ConnectError("refused")
    before = set(threading.enumerate())
    sender.send(b"abc")
    sender.send(b"de")
    (resender,) = set(threading.enumerate()) - before
    sender.close(0.1)
    assert _logged(caplog, logging.ERROR) == ["job 7: 5 bytes of its output never reached its log"]
    resender.join(10)
    assert not resender.is_alive()


def test_close_with_nothing_held_returns_at_once_and_says_nothing(broker, sender, caplog):
    sender.send(b"abc")
    sender.close(0)
    assert broker.log == b"abc"
    assert caplog.records == []


def test_a_worker_out_of_threads_sends_what_it_holds_with_the_next_output(
    broker, sender, caplog, monkeypatch
):
    def no_thread(self):
        raise RuntimeError("can't start new thread")

    broker.down = httpx.ConnectError("refused")
    with monkeypatch.context() as m:
        m.setattr(threading.Thread, "start", no_thread)
        sender.send(b"abc")
    assert _logged(caplog, logging.ERROR) == [
        "job 7: can't start new thread; its next output tries the broker again"
    ]
    assert sender.wait(0) is False
    broker.down = None
    sender.send(b"d")
    assert broker.log == b"abcd"
    assert sender.wait(0) is True


# ---- a real broker process, stopped and started under a running job --------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _BrokerProcess:
    def __init__(self, home: Path) -> None:
        self.home = home
        port = _free_port()
        self.url = f"http://127.0.0.1:{port}"
        self.env = {
            **os.environ,
            "JOBD_DB_URL": f"sqlite:///{home}/jobd.db",
            "JOBD_LOGS_DIR": str(home / "logs"),
            "JOBD_HOST": "127.0.0.1",
            "JOBD_PORT": str(port),
            "JOBD_ALLOW_NO_AUTH": "1",
        }
        self.env.pop("JOBD_API_TOKEN", None)
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        with (self.home / "broker.log").open("ab") as out:
            self.proc = subprocess.Popen(
                [sys.executable, "-c", "from jobd.main import run; run()"],
                env=self.env,
                cwd=self.home,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"{self.url}/health", timeout=1).status_code == 200:
                    return
            except httpx.TransportError:
                time.sleep(0.1)
        pytest.fail("no broker: " + (self.home / "broker.log").read_text())

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.send_signal(signal.SIGCONT)  # a test may have failed with it frozen
            self.proc.terminate()
            self.proc.wait(timeout=60)
            self.proc = None


@pytest.fixture
def broker_process(tmp_path):
    b = _BrokerProcess(tmp_path)
    b.start()
    yield b
    b.stop()


def _lines(n: int) -> list[str]:
    return [f"line {i}" for i in range(n)]


def test_a_job_that_prints_while_the_broker_is_away_keeps_every_line(
    broker_process, tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(jw.shutil, "which", lambda _name: None)  # no systemd scope
    # The broker is a child of this process, as the worker's leftovers would be.
    monkeypatch.setattr(jw, "_REAPER_OK", False)
    monkeypatch.setattr(jw, "_drain_event", threading.Event())
    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(tmp_path / "ck"))
    for var in ("IDLE_TIMEOUT_S", "MAX_WALL_S", "FIRST_OUTPUT_TIMEOUT_S"):
        monkeypatch.delenv(f"JOBD_WORKER_{var}", raising=False)
    caplog.set_level(logging.INFO, logger="jobd.worker")

    answered: list[bytes] = []

    def note_answer(r: httpx.Response) -> None:
        if r.request.url.path.endswith("/log"):
            answered.append(r.request.content)

    client = httpx.Client(
        base_url=broker_process.url,
        timeout=30,
        headers={"X-Jobd-Worker": "restart-test"},
        event_hooks={"response": [note_answer]},
    )
    go, printed = tmp_path / "go", tmp_path / "printed"
    # Prints 5 lines, then 5 more once told to, then 5 once told again.
    code = (
        "import pathlib, sys, time\n"
        f"go, printed = pathlib.Path({str(go)!r}), pathlib.Path({str(printed)!r})\n"
        "for part in range(3):\n"
        "    while part and not (go.exists() and int(go.read_text() or 0) >= part):\n"
        "        time.sleep(0.02)\n"
        "    for i in range(5):\n"
        "        print('line', part * 5 + i, flush=True)\n"
        "    printed.write_text(str(part + 1))\n"
    )

    def run_one(outage: str | None = None) -> tuple[dict, str]:
        caplog.clear()
        answered.clear()
        go.unlink(missing_ok=True)
        printed.unlink(missing_ok=True)
        body = {"cmd": [sys.executable, "-c", code], "cwd": str(tmp_path), "project": "p"}
        client.post("/submit", json=body).raise_for_status()
        me = {"host": "restart-test", "free_vram_gb": 0, "unregistered_vram_gb": 0}
        me |= {"free_ram_gb": 8, "idle_cpus": 4, "arch": "x86_64", "os": "linux"}
        client.post("/heartbeat", json=me).raise_for_status()
        job = client.post("/next-job", json=me).json()
        run = threading.Thread(target=jw.run_job, args=(client, job, set()), daemon=True)
        run.start()

        def until_printed(part: int) -> None:
            deadline = time.monotonic() + 60
            while not (printed.exists() and printed.read_text() == str(part)):
                assert time.monotonic() < deadline, f"part {part} never printed"
                time.sleep(0.02)

        until_printed(1)
        # Written and answered for: a chunk caught between the two comes twice.
        deadline = time.monotonic() + 60
        while b"line 4\n" not in b"".join(answered):
            assert time.monotonic() < deadline, "the first part never reached the broker"
            time.sleep(0.02)
        if outage == "stopped":
            broker_process.stop()
        elif outage == "frozen":
            broker_process.proc.send_signal(signal.SIGSTOP)
        go.write_text("1")
        until_printed(2)
        if outage:
            deadline = time.monotonic() + 60
            while "log POST error" not in caplog.text:
                assert time.monotonic() < deadline, "the worker never missed the broker"
                time.sleep(0.02)
        if outage == "stopped":
            broker_process.start()
        elif outage == "frozen":
            broker_process.proc.send_signal(signal.SIGCONT)
        go.write_text("2")
        run.join(90)
        assert not run.is_alive()
        log = (tmp_path / "logs" / f"{job['id']}.log").read_text()
        return client.get(f"/jobs/{job['id']}").json(), log

    # Control: the same job with the broker up throughout.
    job, log = run_one()
    assert (job["state"], job["exit_code"]) == ("completed", 0)
    assert log.splitlines() == _lines(15)
    assert "log POST error" not in caplog.text

    job, log = run_one("stopped")
    assert (job["state"], job["exit_code"]) == ("completed", 0)
    assert log.splitlines() == _lines(15)

    # A broker that thaws may still write a post the worker had given up on, so
    # here a chunk can come twice. None is missing or out of order.
    monkeypatch.setattr(output, "POST_TIMEOUT_S", 1.0)
    job, log = run_one("frozen")
    assert (job["state"], job["exit_code"]) == ("completed", 0)
    assert list(dict.fromkeys(log.splitlines())) == _lines(15)
    client.close()
