"""What `install_preemption_handler` records, registers, and does when SIGTERM lands.

`tests/test_preemption_handler.py` checks the function two ways. Three tests
install it in the test process and read `time_remaining()`, which hides what the
install recorded: an unreadable `JOBD_CHECKPOINT_GRACE_S` reads back as 60 s
whether `_preempt_state["grace_s"]` holds 60.0 or None (`time_remaining` falls
back to 60 itself), nothing reads `_preempt_state["fn"]`, and the reset of
`sigterm_at` shows only if it was set. The handler itself runs only in a child
process, with stderr merged into stdout, the token found as a substring, and the
exit code compared for 0 and 1.

The nightly mutation run (#189) left 26 of the function's 44 mutants alive:
exactly the state install records (mutants 10, 16-20) and every line of the
handler (21-40). mutmut never runs the child-process tests against the function:
the hit counter it reads lives in the child's memory, so only the three
in-process tests are attributed, and none of them fires the handler. Run
directly against each mutant, the child-process tests would kill 9 of the 26
(24, 31-35, 37, 39, 40) and still leave 17 alive: 10, 16-23, 25-30, 36 and 38.
A substring of merged output cannot tell fd 1 from fd 2, or
`jobd-checkpoint-completeXX` from the token; the clock the handler stamps is
never read back; and an `os.write` that raises is not told from one that wrote,
because the exception unwinds the handler into the main thread, which exits 1
with a traceback that names the same error.

Here the handler runs in the test process, through the registration `signal`
reports, with `jobd.client`'s own `os.write` / `os._exit` and clock replaced by
recorders, so each fd, each byte string, each exit code and each clock reading
is compared exactly and in order. Two tests then drive the real thing, which the
unit tests cannot: a real child, a real SIGTERM, stdout and stderr on separate
pipes, the exact bytes on each and the exit status.
"""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from jobd import client
from jobd.client import install_preemption_handler, time_remaining

# The sentinel the worker scans for (job_worker.py: checkpoint_token). Spelled out
# here, not imported, so a change to the constant fails against the protocol.
TOKEN_LINE = b"jobd-checkpoint-complete\n"


class _Exit(BaseException):
    """What the stand-in `os._exit` raises: the real one never returns, so
    nothing after it may run. A BaseException, so no `except Exception` in the
    code under test can swallow it."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


class _Os:
    """`jobd.client`'s `os`: the real environment, and a `write` and `_exit` that
    record, in order, instead of touching fds 1 and 2 or ending the test run."""

    def __init__(self):
        self.environ = os.environ
        self.calls: list[tuple] = []

    def write(self, fd, data, /):
        self.calls.append(("write", fd, data))
        return len(data) if isinstance(data, bytes) else 0

    def _exit(self, code, /):
        self.calls.append(("_exit", code))
        raise _Exit(code)


class _Clock:
    """`time.monotonic` that moves `step` seconds on every read, so the reads the
    handler makes land on known values and the decay is exact."""

    def __init__(self, start, step):
        self.now, self.step = start, step

    def monotonic(self):
        value = self.now
        self.now += self.step
        return value


@pytest.fixture
def preempt_state(monkeypatch):
    """Fresh module state (monkeypatch puts the real dict back), and SIGTERM's
    disposition restored after the test: install is process-global."""
    fresh = {"sigterm_at": None, "grace_s": None, "fn": None}
    monkeypatch.setattr(client, "_preempt_state", fresh)
    before = signal.getsignal(signal.SIGTERM)
    yield fresh
    if before is not None:
        signal.signal(signal.SIGTERM, before)


@pytest.fixture
def fake_os(monkeypatch):
    fake = _Os()
    monkeypatch.setattr(client, "os", fake)
    return fake


@pytest.fixture
def fake_clock(monkeypatch):
    clock = _Clock(start=1000.0, step=2.5)
    monkeypatch.setattr(client, "_time", SimpleNamespace(monotonic=clock.monotonic))
    return clock


def _fire() -> int:
    """Deliver SIGTERM to the handler `signal` reports for it, as the interpreter
    would (the signal number, no frame), and return the code it exited with."""
    handler = signal.getsignal(signal.SIGTERM)
    with pytest.raises(_Exit) as ended:
        handler(signal.SIGTERM, None)
    return ended.value.code


def test_install_records_the_grace_and_resets_the_rest_of_its_state(preempt_state, monkeypatch):
    """Install leaves exactly three entries: the grace as a float (the default,
    recorded as the default, when the variable is unset, empty or unreadable),
    no SIGTERM yet, and the checkpoint function -- whatever an earlier install
    left behind."""

    def checkpoint(_remaining):
        pass

    def earlier(_remaining):
        pass

    cases = [
        (None, 60.0),
        ("", 60.0),
        ("120", 120.0),
        ("0.5", 0.5),
        ("not-a-number", 60.0),
    ]
    for raw, grace in cases:
        if raw is None:
            monkeypatch.delenv("JOBD_CHECKPOINT_GRACE_S", raising=False)
        else:
            monkeypatch.setenv("JOBD_CHECKPOINT_GRACE_S", raw)
        preempt_state.update(sigterm_at=5.0, grace_s=1.0, fn=earlier)
        install_preemption_handler(checkpoint)
        label = f"JOBD_CHECKPOINT_GRACE_S={raw!r}"
        assert preempt_state == {"sigterm_at": None, "grace_s": grace, "fn": checkpoint}, label
        assert type(preempt_state["grace_s"]) is float, label
        assert time_remaining() == grace, label


def test_a_checkpoint_that_returns_gets_the_remaining_grace_then_the_token_on_stdout(
    preempt_state, fake_os, fake_clock, monkeypatch
):
    """The clock reads 1000.0 when the handler stamps SIGTERM, then 1002.5 for the
    argument, and 1005.0 and 1007.5 for the two reads `checkpoint` makes itself."""
    monkeypatch.setenv("JOBD_CHECKPOINT_GRACE_S", "30")
    seen: list[tuple] = []

    def checkpoint(remaining):
        seen.append(("given", remaining))
        seen.append(("stamped", preempt_state["sigterm_at"]))
        seen.append(("after", time_remaining()))
        seen.append(("after", time_remaining()))
        seen.append(("written so far", list(fake_os.calls)))

    install_preemption_handler(checkpoint)
    assert _fire() == 0

    assert seen == [
        ("given", 27.5),
        ("stamped", 1000.0),
        ("after", 25.0),
        ("after", 22.5),
        ("written so far", []),  # the token follows the checkpoint, never precedes it
    ]
    assert type(seen[0][1]) is float
    assert fake_os.calls == [("write", 1, TOKEN_LINE), ("_exit", 0)]


def test_a_checkpoint_that_raises_is_logged_on_stderr_and_exits_one_with_no_token(
    preempt_state, fake_os, fake_clock, monkeypatch
):
    monkeypatch.setenv("JOBD_CHECKPOINT_GRACE_S", "30")

    def disk_full(_remaining):
        raise RuntimeError("disk full")

    install_preemption_handler(disk_full)
    assert _fire() == 1
    assert fake_os.calls == [
        ("write", 2, b"[jobd] checkpoint_fn raised: disk full\n"),
        ("_exit", 1),
    ]

    # Positive control: the same wiring, a checkpoint that works, gets the token and 0.
    fake_os.calls.clear()

    def saved(_remaining):
        pass

    install_preemption_handler(saved)
    assert _fire() == 0
    assert fake_os.calls == [("write", 1, TOKEN_LINE), ("_exit", 0)]


def test_the_error_line_is_the_exception_text_as_utf8(preempt_state, fake_os, fake_clock):
    """The line is the prefix, `str(exc)` and a newline, as UTF-8 bytes: an empty
    message still ends the line, and a non-ASCII one is not mangled or dropped."""
    for exc, text in [
        (ValueError(""), ""),
        (RuntimeError("café ✓"), "café ✓"),
    ]:
        fake_os.calls.clear()

        def checkpoint(_remaining, exc=exc):
            raise exc

        install_preemption_handler(checkpoint)
        assert _fire() == 1
        assert fake_os.calls == [
            ("write", 2, f"[jobd] checkpoint_fn raised: {text}\n".encode()),
            ("_exit", 1),
        ], repr(exc)

    # Positive control: a checkpoint that does not raise writes no error line.
    fake_os.calls.clear()

    def quiet(_remaining):
        pass

    install_preemption_handler(quiet)
    assert _fire() == 0
    assert fake_os.calls == [("write", 1, TOKEN_LINE), ("_exit", 0)]


# --- the real thing: a real child, a real SIGTERM, two pipes ------------------

_CHILD = """\
import os
import time

from jobd.client import install_preemption_handler, time_remaining

{checkpoint}

install_preemption_handler(checkpoint)
os.write(1, b"READY\\n")
time.sleep(120)
"""


def _run_until_sigterm(tmp_path: Path, checkpoint: str, *, grace: str = "3600"):
    """Run a child that installs the handler with `checkpoint` (the source of a
    `def checkpoint(remaining)`), wait until it says READY, send it SIGTERM, and
    return (exit status, stdout after READY, stderr), each exactly as written."""
    src = Path(__file__).resolve().parents[2] / "src"
    script = tmp_path / "child.py"
    script.write_text(_CHILD.format(checkpoint=textwrap.dedent(checkpoint)))
    env = {k: v for k, v in os.environ.items() if k != "JOBD_CHECKPOINT_GRACE_S"}
    env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
    env["JOBD_CHECKPOINT_GRACE_S"] = grace
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    try:
        said = b""
        deadline = time.monotonic() + 60  # a hang guard, not a correctness budget
        with selectors.DefaultSelector() as sel:  # epoll: no FD_SETSIZE limit
            sel.register(proc.stdout, selectors.EVENT_READ)
            while b"\n" not in said and time.monotonic() < deadline:
                if not sel.select(timeout=1.0):
                    continue
                chunk = os.read(proc.stdout.fileno(), 64)
                if not chunk:
                    break
                said += chunk
        if said != b"READY\n":
            proc.kill()
            _, err = proc.communicate()
            pytest.fail(f"child did not say READY (said {said!r}); stderr: {err!r}")
        proc.send_signal(signal.SIGTERM)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return proc.returncode, out, err


def test_a_real_sigterm_checkpoints_then_writes_the_token_to_stdout_or_the_error_to_stderr(
    tmp_path,
):
    # A checkpoint that saves: its own output, then the token, on stdout alone; exit 0.
    saved = _run_until_sigterm(
        tmp_path,
        """
        def checkpoint(remaining):
            os.write(1, b"saved\\n")
        """,
    )
    assert saved == (0, b"saved\n" + TOKEN_LINE, b"")

    # A checkpoint that fails: the error on stderr alone, no token on either; exit 1,
    # and no traceback, because the handler exits itself rather than unwinding.
    failed = _run_until_sigterm(
        tmp_path,
        """
        def checkpoint(remaining):
            raise RuntimeError("disk full")
        """,
    )
    assert failed == (1, b"", b"[jobd] checkpoint_fn raised: disk full\n")


def test_a_real_process_sees_the_grace_decay_from_the_moment_sigterm_lands(tmp_path):
    """Real clock, so only what no host speed can break is asserted: the time the
    checkpoint slept is gone from what `time_remaining()` reports, the grace is
    never exceeded, and it has not run out."""
    status, out, err = _run_until_sigterm(
        tmp_path,
        """
        def checkpoint(remaining):
            time.sleep(0.3)
            os.write(1, f"{remaining!r} {time_remaining()!r}\\n".encode())
        """,
        grace="3600",
    )
    assert (status, err) == (0, b"")
    reported, token = out.split(b"\n", 1)
    assert token == TOKEN_LINE
    given, later = (float(x) for x in reported.split())
    assert given <= 3600.0
    assert 0.0 < later <= given - 0.25
