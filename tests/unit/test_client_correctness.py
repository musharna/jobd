"""Correctness review of `jobd.client` (2026-12-15): three defects, each pinned
beside the valid path it must not disturb.

1. `delete_worker('..')` / `delete_worker('.')` reached a different route.
   `quote(host, safe='')` leaves `.` alone (it is an unreserved character), so a
   host of `..` or `.` became a dot-segment, and httpx removes dot-segments when
   it normalises a URL: `..` sent `DELETE /` and `.` sent `DELETE /workers`. The
   broker answered 404 and 405 from the router, never the route, so a worker
   registered under such a name could not be deleted, and the caller was told
   "Not Found" for a worker that `jobd_workers` lists.

2. A second SIGTERM re-ran the checkpoint. The handler ran again, nested on top
   of the first `checkpoint_fn`, which was abandoned part-way when the nested
   call reached `os._exit`; and it restamped the SIGTERM clock, so
   `time_remaining()` reported the full grace again although the worker's
   SIGKILL counts from the first SIGTERM. A process gets two SIGTERMs when the
   worker signals a whole scope (`systemctl kill`, every process in the cgroup)
   and a launcher in it (torchrun, accelerate, mpirun) forwards its own SIGTERM
   to the same child.

3. `time_remaining()` returned a negative grace, or NaN. Its docstring says it
   "floors at 0; never returns negative", but only the post-SIGTERM branch was
   floored: `JOBD_CHECKPOINT_GRACE_S=-5` read back as -5.0 before SIGTERM.
   `float()` also accepts `nan`, which every comparison a checkpoint makes
   (`if time_remaining() < 10: ...`) answers False.

Real execution at each boundary: (1) through the real broker app in process
(its router is what turned `..` into a 404) and through the bytes httpx puts on
the wire; (2) in a real child process sent two real SIGTERMs.
"""

from __future__ import annotations

import math
import os
import selectors
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import respx

from jobd import client as client_mod
from jobd.client import BrokerRefusal, JobdClient, install_preemption_handler, time_remaining

TOKEN_LINE = b"jobd-checkpoint-complete\n"

# ---------------------------------------------------------------------------
# 1. delete_worker: a host that is a dot-segment
# ---------------------------------------------------------------------------

_HEARTBEAT = {
    "free_vram_gb": 0,
    "unregistered_vram_gb": 0,
    "free_ram_gb": 8,
    "idle_cpus": 4,
    "arch": "x86_64",
    "os": "linux",
    "gpu": False,
    "tags": [],
    "host_aliases": [],
}


def _on_app(app_client) -> JobdClient:
    """A JobdClient whose requests go to the real broker app in this process."""
    c = JobdClient(base_url="http://testserver")
    c._client.close()
    c._client = app_client
    return c


@pytest.mark.parametrize("host", ["..", ".", "desktop", "a.b", "...", "#frag"])
def test_delete_worker_reaches_the_named_worker_whatever_its_name(client, host):
    """Each host is registered for real, then deleted through the client. The
    broker refuses an online worker with 409 and names it: that answer can only
    come from the `/workers/{host}` route having read back exactly `host`. On the
    old code `..` got the router's 404 and `.` its 405.

    A host holding `/` is left out: the client sends it as `%2F` (pinned below),
    and the broker's router decodes that back to `/` before matching, which is a
    broker-side limit outside this module."""
    assert client.post("/heartbeat", json={**_HEARTBEAT, "host": host}).status_code == 200
    c = _on_app(client)
    with pytest.raises(BrokerRefusal) as refused:
        c.delete_worker(host)
    assert refused.value.status_code == 409, (host, refused.value.detail)
    assert f"worker {host!r} is online" in refused.value.detail


def test_delete_worker_of_an_unknown_dot_host_is_the_routes_own_404(client):
    """A name nobody registered is the route's "no such worker", naming it, not
    the router's bare "Not Found"; and an offline worker really is deleted."""
    c = _on_app(client)
    with pytest.raises(BrokerRefusal) as refused:
        c.delete_worker("..")
    assert (refused.value.status_code, refused.value.detail) == (404, "no such worker: ..")

    # Positive control: the delete succeeds once the worker is offline.
    assert client.post("/heartbeat", json={**_HEARTBEAT, "host": ".."}).status_code == 200
    from jobd.db import Worker

    with client.app.state.SessionLocal() as s:  # type: ignore[attr-defined]
        s.query(Worker).filter(Worker.host == "..").update({"state": "offline"})
        s.commit()
    assert c.delete_worker("..") == {"ok": True, "deleted": ".."}
    assert [w["host"] for w in c.workers()] == []


@pytest.mark.parametrize(
    ("host", "raw_path"),
    [
        ("..", b"/workers/%2E%2E"),
        (".", b"/workers/%2E"),
        ("...", b"/workers/..."),
        ("a.b", b"/workers/a.b"),
        ("x/..", b"/workers/x%2F.."),
        ("#frag", b"/workers/%23frag"),
        ("ü", b"/workers/%C3%BC"),
    ],
)
def test_delete_worker_puts_the_host_on_the_wire_as_one_segment(host, raw_path):
    """What httpx actually sends: the host as exactly one path segment that no
    URL normalisation can remove. Only `.` and `..` are dot-segments; `...` and
    `a.b` are ordinary names and keep their dots."""
    seen: list[tuple[str, bytes]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.raw_path))
        return httpx.Response(200, json={"ok": True})

    with respx.mock(assert_all_called=False) as mock:
        mock.route().mock(side_effect=answer)
        assert JobdClient(base_url="http://broker.test").delete_worker(host) == {"ok": True}
    assert seen == [("DELETE", raw_path)]


# ---------------------------------------------------------------------------
# Shared rig for the preemption handler, run in this process.
# ---------------------------------------------------------------------------


class _Exit(BaseException):
    """What the stand-in `os._exit` raises; a BaseException so no `except
    Exception` in the code under test can swallow it."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


class _Os:
    def __init__(self):
        self.environ = os.environ
        self.getpid = os.getpid
        self.calls: list[tuple] = []

    def write(self, fd, data, /):
        self.calls.append(("write", fd, data))
        return len(data)

    def _exit(self, code, /):
        self.calls.append(("_exit", code))
        raise _Exit(code)


@pytest.fixture
def preempt_state(monkeypatch):
    fresh = {"sigterm_at": None, "grace_s": None, "fn": None}
    monkeypatch.setattr(client_mod, "_preempt_state", fresh)
    before = signal.getsignal(signal.SIGTERM)
    yield fresh
    if before is not None:
        signal.signal(signal.SIGTERM, before)


@pytest.fixture
def fake_os(monkeypatch):
    fake = _Os()
    monkeypatch.setattr(client_mod, "os", fake)
    return fake


@pytest.fixture
def clock(monkeypatch):
    """A monotonic clock the test moves by hand."""
    now = SimpleNamespace(t=1000.0)
    monkeypatch.setattr(client_mod, "_time", SimpleNamespace(monotonic=lambda: now.t))
    return now


# ---------------------------------------------------------------------------
# 2. A second SIGTERM while the checkpoint runs
# ---------------------------------------------------------------------------


def test_a_second_sigterm_during_the_checkpoint_neither_reruns_it_nor_restarts_the_clock(
    preempt_state, fake_os, clock, monkeypatch
):
    monkeypatch.setenv("JOBD_CHECKPOINT_GRACE_S", "60")
    seen: list[tuple[str, float]] = []

    def checkpoint(remaining):
        seen.append(("enter", remaining))
        if len(seen) == 1:
            clock.t += 20.0
            # The second SIGTERM lands here, as the interpreter would run it:
            # the same handler, called on top of this frame.
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            clock.t += 5.0
            seen.append(("leave", time_remaining()))

    install_preemption_handler(checkpoint)
    with pytest.raises(_Exit) as ended:
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)

    # One checkpoint, run to its end, and the grace counted from the FIRST
    # SIGTERM: 60 - 25 = 35. The old code re-entered (a second "enter" with a
    # fresh 60) and its nested exit cut the first one off before "leave".
    assert seen == [("enter", 60.0), ("leave", 35.0)]
    assert ended.value.code == 0
    assert fake_os.calls == [("write", 1, TOKEN_LINE), ("_exit", 0)]
    assert preempt_state["sigterm_at"] == 1000.0


def test_each_install_arms_the_handler_afresh(preempt_state, fake_os, clock, monkeypatch):
    """Ignoring a repeat SIGTERM is per installed handler: a new install (a test
    script that installs twice, a fork that re-installs) answers its first
    SIGTERM, and a failed checkpoint still exits 1."""
    monkeypatch.setenv("JOBD_CHECKPOINT_GRACE_S", "30")
    calls: list[float] = []

    def failing(remaining):
        calls.append(remaining)
        raise RuntimeError("disk full")

    for _ in range(2):
        install_preemption_handler(failing)
        with pytest.raises(_Exit) as ended:
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        assert ended.value.code == 1
    assert calls == [30.0, 30.0]
    assert (
        fake_os.calls
        == [
            ("write", 2, b"[jobd] checkpoint_fn raised: disk full\n"),
            ("_exit", 1),
        ]
        * 2
    )


_TWO_SIGTERMS_CHILD = """\
import os, signal, time
from jobd.client import install_preemption_handler

go = []
signal.signal(signal.SIGWINCH, lambda *_: go.append(1))
entered = []

def checkpoint(remaining):
    entered.append(1)
    os.write(1, f"enter {{len(entered)}}\\n".encode())
    # The first entry waits until the parent's SIGWINCH has been handled. A
    # nested entry does not wait: CPython runs no further pending handler while
    # one is still running, so it would never see SIGWINCH.
    while not go and len(entered) == 1:
        time.sleep(0.01)
    os.write(1, f"leave {{len(entered)}}\\n".encode())

install_preemption_handler(checkpoint)
os.write(1, b"READY\\n")
for _ in range(6000):
    time.sleep(0.01)
os._exit(99)
"""


def _read_line(proc, sel, deadline) -> bytes:
    got = b""
    while not got.endswith(b"\n") and time.monotonic() < deadline:
        if not sel.select(timeout=1.0):
            continue
        chunk = os.read(proc.stdout.fileno(), 1)
        if not chunk:
            break
        got += chunk
    return got


def _run_with_sigterms(tmp_path: Path, n_sigterms: int) -> tuple[int, bytes, bytes]:
    """A real child installs the handler. On READY it gets one SIGTERM; once its
    checkpoint says it is running, `n_sigterms - 1` more SIGTERMs and then a
    SIGWINCH. Python runs pending handlers in signal-number order (SIGTERM 15
    before SIGWINCH 28), so by the time the checkpoint sees SIGWINCH every extra
    SIGTERM has been handled: nested, or ignored."""
    src = Path(__file__).resolve().parents[2] / "src"
    script = tmp_path / "child.py"
    script.write_text(textwrap.dedent(_TWO_SIGTERMS_CHILD.format()))
    env = {k: v for k, v in os.environ.items() if k != "JOBD_CHECKPOINT_GRACE_S"}
    env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
    env["JOBD_CHECKPOINT_GRACE_S"] = "3600"
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    try:
        deadline = time.monotonic() + 60  # a hang guard, not a correctness budget
        with selectors.DefaultSelector() as sel:
            sel.register(proc.stdout, selectors.EVENT_READ)
            assert _read_line(proc, sel, deadline) == b"READY\n"
            proc.send_signal(signal.SIGTERM)
            first = _read_line(proc, sel, deadline)
            assert first == b"enter 1\n", first
            for _ in range(n_sigterms - 1):
                proc.send_signal(signal.SIGTERM)
            proc.send_signal(signal.SIGWINCH)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return proc.returncode, first + out, err


def test_a_real_process_sent_sigterm_twice_checkpoints_once(tmp_path):
    # Old code: b"enter 1\nenter 2\nleave 2\n" + token. The first checkpoint
    # never finished.
    assert _run_with_sigterms(tmp_path, 2) == (0, b"enter 1\nleave 1\n" + TOKEN_LINE, b"")
    # Positive control: one SIGTERM, the same child, the same result.
    assert _run_with_sigterms(tmp_path, 1) == (0, b"enter 1\nleave 1\n" + TOKEN_LINE, b"")


# ---------------------------------------------------------------------------
# 3. time_remaining() is never negative, never NaN
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "before", "after_10s"),
    [
        ("-5", 0.0, 0.0),
        ("-0.5", 0.0, 0.0),
        ("-inf", 0.0, 0.0),
        ("nan", 60.0, 50.0),  # unreadable as seconds, like "not-a-number"
        ("NaN", 60.0, 50.0),
        # Positive controls: readable graces are reported as they were.
        ("not-a-number", 60.0, 50.0),
        ("0", 0.0, 0.0),
        ("0.5", 0.5, 0.0),
        ("120", 120.0, 110.0),
        ("inf", math.inf, math.inf),
    ],
)
def test_time_remaining_floors_at_zero_before_and_after_sigterm(
    preempt_state, fake_os, clock, monkeypatch, raw, before, after_10s
):
    monkeypatch.setenv("JOBD_CHECKPOINT_GRACE_S", raw)
    seen: list[float] = []

    def checkpoint(remaining):
        seen.append(remaining)
        clock.t += 10.0
        seen.append(time_remaining())

    install_preemption_handler(checkpoint)
    assert time_remaining() == before
    with pytest.raises(_Exit):
        signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    assert seen == [before, after_10s]
