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
is compared exactly and in order. Real children drive the real thing, which the
unit tests cannot: a real SIGTERM, stdout and stderr on separate pipes, the exact
bytes on each and the exit status.

Mutants 25-28 and 32-35 make the handler's own `os.write` raise (arguments it
rejects) and 29 aims it at fd 3, which a plain child has closed. Running a real
process in that state showed the exit was not safe to rely on. The writes
came before `os._exit`, so a line that could not be written (stderr closed,
stdout's reader gone) or built (an error text holding a lone surrogate, which is
what `os.fsdecode` gives for a file name that is not UTF-8; an exception whose
`__str__` raises) raised out of the signal handler into the main thread. A main
thread that catches Exception, as a retrying loop does, carried on past SIGTERM
until the worker's SIGKILL, and the checkpoint's error was never logged. Five tests
pin the fix, three in the test process and two real children: the exit is in a
`finally`, and the line is encoded with `backslashreplace`, as `sys.stderr` is.
Each has its healthy case beside it.
"""

from __future__ import annotations

import errno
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
    record, in order, instead of touching fds 1 and 2 or ending the test run.
    `write_fails` maps an fd to what writing to it raises (after the attempt is
    recorded), as a closed stream or a broken pipe would."""

    def __init__(self):
        self.environ = os.environ
        self.getpid = os.getpid
        self.calls: list[tuple] = []
        self.write_fails: dict[int, BaseException] = {}

    def write(self, fd, data, /):
        self.calls.append(("write", fd, data))
        if fd in self.write_fails:
            raise self.write_fails[fd]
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


class _Mute(Exception):
    """An exception that cannot be turned into text: its `__str__` raises."""

    def __str__(self):
        raise ValueError("no text for this one")


def test_the_exit_follows_the_checkpoint_even_when_the_line_cannot_be_written(
    preempt_state, fake_os, fake_clock
):
    """A stream that cannot take the line (closed, or its reader gone) must not turn
    the end of the process into an exception that escapes the signal handler: the
    main thread would get it, and a loop that catches Exception carries on past
    SIGTERM. The exit code is the checkpoint's outcome, whatever the write did."""

    def fails(_remaining):
        raise RuntimeError("disk full")

    def saves(_remaining):
        pass

    error_line = b"[jobd] checkpoint_fn raised: disk full\n"
    closed = OSError(errno.EBADF, "Bad file descriptor")
    broken = BrokenPipeError(errno.EPIPE, "Broken pipe")
    for label, write_fails in [
        ("stderr closed", {2: closed}),
        ("stdout's reader gone", {1: broken}),
        ("both unwritable", {1: broken, 2: closed}),
        ("healthy (positive control)", {}),
    ]:
        fake_os.write_fails = write_fails

        fake_os.calls.clear()
        install_preemption_handler(fails)
        assert _fire() == 1, label
        assert fake_os.calls == [("write", 2, error_line), ("_exit", 1)], label

        fake_os.calls.clear()
        install_preemption_handler(saves)
        assert _fire() == 0, label
        assert fake_os.calls == [("write", 1, TOKEN_LINE), ("_exit", 0)], label


def test_an_error_text_that_is_not_valid_utf8_is_logged_with_escapes_and_the_exit_follows(
    preempt_state, fake_os, fake_clock
):
    """`os.fsdecode` turns a file name that is not UTF-8 into a lone surrogate, and
    a message that holds one cannot be encoded as strict UTF-8. The line is logged
    with the character escaped, as Python's own stderr does, not dropped."""
    for text, line in [
        ("cannot read /data/\udcff.bin", b"cannot read /data/\\udcff.bin"),
        ("cannot read /data/ok.bin", b"cannot read /data/ok.bin"),  # positive control
    ]:
        fake_os.calls.clear()

        def checkpoint(_remaining, text=text):
            raise RuntimeError(text)

        install_preemption_handler(checkpoint)
        assert _fire() == 1, text
        assert fake_os.calls == [
            ("write", 2, b"[jobd] checkpoint_fn raised: " + line + b"\n"),
            ("_exit", 1),
        ], text


def test_an_exception_that_cannot_be_turned_into_text_still_ends_in_the_exit(
    preempt_state, fake_os, fake_clock
):
    """Nothing the logging does may stop the exit, building the line included: no
    line is written (there is no text for it), and the process still exits 1."""

    def mute(_remaining):
        raise _Mute()

    def disk_full(_remaining):
        raise RuntimeError("disk full")

    install_preemption_handler(mute)
    assert _fire() == 1
    assert fake_os.calls == [("_exit", 1)]

    # Positive control: an exception that has text is logged on the same wiring.
    fake_os.calls.clear()
    install_preemption_handler(disk_full)
    assert _fire() == 1
    assert fake_os.calls == [
        ("write", 2, b"[jobd] checkpoint_fn raised: disk full\n"),
        ("_exit", 1),
    ]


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

# A main thread that catches every Exception, as a retrying training loop does. A
# handler that lets an exception escape lands it in the `except` here, and the
# child says so at once with 99; a handler that ends the process itself never gets
# there. No clock decides the outcome: the 120 s is the hang guard `_CHILD` has too.
_SWALLOWING_CHILD = _CHILD.replace(
    "time.sleep(120)\n",
    """\
for _ in range(2400):
    try:
        time.sleep(0.05)
    except Exception:
        os._exit(99)
""",
)
assert _SWALLOWING_CHILD != _CHILD


def _run_until_sigterm(
    tmp_path: Path, checkpoint: str, *, grace: str = "3600", program: str = _CHILD
):
    """Run a child that installs the handler with `checkpoint` (the source of a
    `def checkpoint(remaining)`), wait until it says READY, send it SIGTERM, and
    return (exit status, stdout after READY, stderr), each exactly as written."""
    src = Path(__file__).resolve().parents[2] / "src"
    script = tmp_path / "child.py"
    script.write_text(program.format(checkpoint=textwrap.dedent(checkpoint)))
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


def test_a_real_process_that_catches_every_exception_still_exits_when_stderr_is_closed(
    tmp_path,
):
    """The scenario the unit test above stands for, in a real child: the workload
    closed stderr, the checkpoint fails, and the main thread is a retrying loop.
    The handler's write raises (EBADF); the process must still be gone."""
    closed = _run_until_sigterm(
        tmp_path,
        """
        os.close(2)
        def checkpoint(remaining):
            raise RuntimeError("disk full")
        """,
        program=_SWALLOWING_CHILD,
    )
    assert closed == (1, b"", b"")

    # Positive control: the same loop with healthy streams, a failing and a good checkpoint.
    failed = _run_until_sigterm(
        tmp_path,
        """
        def checkpoint(remaining):
            raise RuntimeError("disk full")
        """,
        program=_SWALLOWING_CHILD,
    )
    assert failed == (1, b"", b"[jobd] checkpoint_fn raised: disk full\n")
    saved = _run_until_sigterm(
        tmp_path,
        """
        def checkpoint(remaining):
            pass
        """,
        program=_SWALLOWING_CHILD,
    )
    assert saved == (0, TOKEN_LINE, b"")


def test_a_real_sigterm_logs_an_error_text_that_is_not_valid_utf8_with_escapes(tmp_path):
    escaped = _run_until_sigterm(
        tmp_path,
        """
        def checkpoint(remaining):
            raise RuntimeError("cannot read /data/\\udcff.bin")
        """,
    )
    assert escaped == (1, b"", b"[jobd] checkpoint_fn raised: cannot read /data/\\udcff.bin\n")

    # Positive control: text that is valid UTF-8 is logged as it always was.
    plain = _run_until_sigterm(
        tmp_path,
        """
        def checkpoint(remaining):
            raise RuntimeError("cannot read /data/ok.bin")
        """,
    )
    assert plain == (1, b"", b"[jobd] checkpoint_fn raised: cannot read /data/ok.bin\n")


def test_a_forked_child_ends_on_sigterm_without_checkpointing(
    preempt_state, fake_os, fake_clock, monkeypatch
):
    """A process forked from the installer inherits the handler, and the worker's
    preempt signals every process in the scope. The child used to run its own
    stale checkpoint and write the token; it now puts SIGTERM back to the default
    action and raises it again, as if no handler had been installed."""
    monkeypatch.setenv("JOBD_CHECKPOINT_GRACE_S", "30")
    ran: list[float] = []
    install_preemption_handler(ran.append)
    handler = signal.getsignal(signal.SIGTERM)

    acted: list[tuple] = []
    fake_signal = SimpleNamespace(
        SIGTERM=signal.SIGTERM,
        SIG_DFL=signal.SIG_DFL,
        signal=lambda signum, action: acted.append(("signal", signum, action)),
        raise_signal=lambda signum: acted.append(("raise_signal", signum)),
    )
    monkeypatch.setattr(client, "_signal", fake_signal)
    installer = os.getpid()
    fake_os.getpid = lambda: installer + 1  # the handler now runs in a forked child
    handler(signal.SIGTERM, None)
    assert acted == [
        ("signal", signal.SIGTERM, signal.SIG_DFL),
        ("raise_signal", signal.SIGTERM),
    ]
    assert (ran, fake_os.calls, preempt_state["sigterm_at"]) == ([], [], None)

    # Positive control: the same handler in the installing process checkpoints.
    fake_os.getpid = lambda: installer
    with pytest.raises(_Exit) as ended:
        handler(signal.SIGTERM, None)
    assert (ended.value.code, ran) == (0, [27.5])
    assert fake_os.calls == [("write", 1, TOKEN_LINE), ("_exit", 0)]
    assert len(acted) == 2  # the installer touched no disposition
