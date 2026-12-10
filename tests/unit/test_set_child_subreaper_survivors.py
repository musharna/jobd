"""Exact behaviour of `jobd.subreaper.set_child_subreaper`.

The nightly mutation run (#189) left 40 of its 58 mutants alive. The six tests
that reach the function all run it on a host where `prctl` works and check
`True` or the bit it sets, except one, which fakes `darwin` and checks only
`False`. Never observed: the warning the platform refusal logs, the whole
`prctl`-failure branch (the `rc`/`errno` line and its return value), the whole
`OSError` branch, how the library is opened (its name, and `use_errno=True`,
which is what makes the logged errno the kernel's) and the arguments `prctl` is
called with. The kernel cannot tell `prctl(36, 1, 0, 0, 0)` from
`prctl(36, 2, 1, 1, 1)` (any non-zero arg 2 sets the bit; args 3 to 5 are
ignored), nor `CDLL("libc.so.6")` from `CDLL(None)`, so those need a stand-in
that records what it was asked. And a call that sets nothing can still answer
`True`: `prctl(36, 0, 0, 0)` clears the bit and `prctl(1, 0, 0, 0)` is a
different option, both with rc 0, so only a read-back of the bit sees them.

Two kinds of test here, because each sees what the other cannot:

* A stand-in for `ctypes.CDLL` and its libc. It records how the library was
  opened and every `prctl` call, and answers as scripted (success, a refusal
  with an errno, an `OSError`). Every log record is compared whole: logger,
  level, format string, arguments and the formatted message.
* The real libc and kernel. The bit is read back with `PR_GET_CHILD_SUBREAPER`;
  a call the kernel really refuses (a `prctl` option that does not exist) must
  log the errno the kernel gave, which a lost `use_errno` would report as 0; a
  library that really cannot be `dlopen`ed takes the `OSError` branch.

Every test that makes the function refuse also makes it succeed first, on the
same rig, and again afterwards, so a function that refused everything, or kept
a refusal around, fails it.

Two things about the rig, each found by running this file:

* The stand-in is patched in by a fixture with a `MonkeyPatch` of its own, not
  the test's `monkeypatch`: the suite's autouse `_restore_child_subreaper_bit`
  tears down before `monkeypatch` is undone, so a `ctypes.CDLL` patched through
  it would still be in place when that fixture reads the bit back, and it would
  read the stand-in's answer instead of the kernel's.
* Records are taken by a handler of this file's own (see `logged`), because
  pytest's capture handler would end some mutants with a format error raised
  inside the call, before any comparison here ran.
"""

from __future__ import annotations

import ctypes
import errno
import logging
import sys
from collections.abc import Callable, Iterator

import pytest

from jobd import subreaper
from tests.process_state import child_subreaper_bit, set_child_subreaper_bit

LOGGER = "jobd.subreaper"

# The format strings the function logs, written out in full: the strings are
# the contract, so they are not rebuilt from the code under test.
PLATFORM_MSG = (
    "set_child_subreaper: platform=%s is not linux; skipping prctl "
    "(orphaned descendants will reparent to init)"
)
PRCTL_MSG = (
    "set_child_subreaper: prctl(PR_SET_CHILD_SUBREAPER, 1) "
    "returned rc=%d errno=%d; orphans will reparent to init"
)
OSERROR_MSG = "set_child_subreaper: libc/prctl error: %s"

# <linux/prctl.h>: PR_SET_CHILD_SUBREAPER is 36; the call asks for "on" (1), and
# arguments 3 to 5 are unused by this option, so they are passed as 0.
OPENED_AS = (("libc.so.6",), {"use_errno": True})
ASKED_FOR = (36, 1, 0, 0, 0)

needs_linux = pytest.mark.skipif(sys.platform != "linux", reason="prctl is Linux-only")


class _Libc:
    """What `ctypes.CDLL("libc.so.6")` returns: records each `prctl`, answers as told."""

    def __init__(self) -> None:
        self.rc = 0
        self.errno = 0
        self.raises: BaseException | None = None
        self.calls: list[tuple] = []

    def prctl(self, *args):
        self.calls.append(args)
        if self.raises is not None:
            raise self.raises
        # What `use_errno=True` does for a real call: the errno the call left
        # lands in ctypes' own copy, which `ctypes.get_errno()` reads.
        ctypes.set_errno(self.errno)
        return self.rc


class _Loader:
    """Stands in for `ctypes.CDLL`: records how it was called."""

    def __init__(self, libc: _Libc) -> None:
        self.libc = libc
        self.raises: BaseException | None = None
        self.opened: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs):
        self.opened.append((args, kwargs))
        if self.raises is not None:
            raise self.raises
        return self.libc


class _Host:
    """A Linux host whose libc is a stand-in. `platform()` changes what it says it is."""

    def __init__(self, mp: pytest.MonkeyPatch) -> None:
        self.libc = _Libc()
        self.loader = _Loader(self.libc)
        self._mp = mp
        mp.setattr(subreaper, "_PLATFORM", "linux")
        mp.setattr(ctypes, "CDLL", self.loader)

    def platform(self, name: str) -> None:
        self._mp.setattr(subreaper, "_PLATFORM", name)


def _shape(record: logging.LogRecord) -> tuple:
    return (record.name, record.levelno, record.msg, record.args)


@pytest.fixture(autouse=True)
def _private_errno_left_as_found() -> Iterator[None]:
    """ctypes keeps a per-thread errno copy; start each test at 0, put it back after."""
    before = ctypes.set_errno(0)
    yield
    ctypes.set_errno(before)


@pytest.fixture
def host() -> Iterator[_Host]:
    with pytest.MonkeyPatch.context() as mp:  # undone before the autouse fixtures' teardown
        yield _Host(mp)


class _Recorder(logging.Handler):
    """Keeps each record as it was made, and never formats it."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def logged() -> Iterator[Callable[[], list[logging.LogRecord]]]:
    """Every record `jobd.subreaper` has emitted so far in this test, at any level.

    Taken by a handler of its own, with propagation off, and not through `caplog`:
    pytest's capture handler formats each record as it arrives and re-raises a
    format error (`%d` given `None`, one argument too few) from inside the call
    under test, so a mutant that broke a log call would be killed by that
    error and not by the comparison of the record that this file is here to make.
    """
    logger = logging.getLogger(LOGGER)
    recorder = _Recorder()
    level, propagate = logger.level, logger.propagate
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(recorder)
    try:
        yield lambda: list(recorder.records)
    finally:
        logger.removeHandler(recorder)
        logger.propagate = propagate
        logger.setLevel(level)


# --- the call that works ---------------------------------------------------------


def test_it_opens_libc_with_errno_capture_and_asks_the_kernel_for_the_bit_once(host, logged):
    assert subreaper.set_child_subreaper() is True

    assert host.loader.opened == [OPENED_AS]
    assert host.libc.calls == [ASKED_FOR]
    assert logged() == []  # success is silent

    assert subreaper.set_child_subreaper() is True  # idempotent: the same again
    assert host.loader.opened == [OPENED_AS, OPENED_AS]
    assert host.libc.calls == [ASKED_FOR, ASKED_FOR]
    assert logged() == []


# --- not Linux -------------------------------------------------------------------


@pytest.mark.parametrize("platform", ["darwin", "win32", "freebsd14"])
def test_off_linux_it_logs_the_platform_and_never_touches_libc(host, logged, platform):
    # Control: on Linux the same rig succeeds, so the refusal below is the platform's.
    assert subreaper.set_child_subreaper() is True
    assert (len(host.loader.opened), len(host.libc.calls), logged()) == (1, 1, [])

    host.platform(platform)
    assert subreaper.set_child_subreaper() is False
    assert (len(host.loader.opened), len(host.libc.calls)) == (1, 1)  # nothing opened, no prctl
    [record] = logged()
    assert _shape(record) == (LOGGER, logging.WARNING, PLATFORM_MSG, (platform,))
    assert record.getMessage() == (
        f"set_child_subreaper: platform={platform} is not linux; skipping prctl "
        "(orphaned descendants will reparent to init)"
    )

    host.platform("linux")  # and it is the platform alone
    assert subreaper.set_child_subreaper() is True
    assert (len(host.loader.opened), len(host.libc.calls), len(logged())) == (2, 2, 1)


# --- the kernel refuses ----------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "message"),
    [
        (
            errno.EPERM,
            "set_child_subreaper: prctl(PR_SET_CHILD_SUBREAPER, 1) returned rc=-1 errno=1; "
            "orphans will reparent to init",
        ),
        (
            errno.EINVAL,
            "set_child_subreaper: prctl(PR_SET_CHILD_SUBREAPER, 1) returned rc=-1 errno=22; "
            "orphans will reparent to init",
        ),
    ],
)
def test_a_prctl_the_kernel_refuses_logs_rc_and_errno_and_returns_false(
    host, logged, code, message
):
    # Control: the kernel accepts the call, and the function says so.
    assert subreaper.set_child_subreaper() is True
    assert logged() == []

    host.libc.rc, host.libc.errno = -1, code
    assert subreaper.set_child_subreaper() is False
    [record] = logged()
    assert _shape(record) == (LOGGER, logging.WARNING, PRCTL_MSG, (-1, code))
    assert record.getMessage() == message
    # It asked the same question both times, so the refusal is the kernel's answer.
    assert host.loader.opened == [OPENED_AS, OPENED_AS]
    assert host.libc.calls == [ASKED_FOR, ASKED_FOR]

    host.libc.rc, host.libc.errno = 0, 0  # the refusal leaves nothing behind
    assert subreaper.set_child_subreaper() is True
    assert len(logged()) == 1


# --- the library or the call raises OSError --------------------------------------


@pytest.mark.parametrize(
    ("error", "text"),
    [
        (
            OSError("libc.so.6: cannot open shared object file"),
            "libc.so.6: cannot open shared object file",
        ),
        (
            FileNotFoundError(errno.ENOENT, "No such file or directory"),
            "[Errno 2] No such file or directory",
        ),
        (
            PermissionError(errno.EPERM, "Operation not permitted"),
            "[Errno 1] Operation not permitted",
        ),
    ],
    ids=["OSError", "FileNotFoundError", "PermissionError"],
)
def test_a_library_that_will_not_open_is_logged_not_raised(host, logged, error, text):
    assert subreaper.set_child_subreaper() is True  # control: it opens, prctl is made
    assert (len(host.loader.opened), len(host.libc.calls), logged()) == (1, 1, [])

    host.loader.raises = error
    assert subreaper.set_child_subreaper() is False
    assert len(host.libc.calls) == 1  # it never got as far as prctl
    [record] = logged()
    assert _shape(record) == (LOGGER, logging.WARNING, OSERROR_MSG, (error,))
    assert record.args[0] is error  # the exception itself, not a copy or its text
    assert record.getMessage() == f"set_child_subreaper: libc/prctl error: {text}"

    host.loader.raises = None  # the failure leaves nothing behind
    assert subreaper.set_child_subreaper() is True
    assert (len(host.loader.opened), len(host.libc.calls), len(logged())) == (3, 2, 1)


def test_a_prctl_call_that_raises_oserror_is_logged_not_raised(host, logged):
    assert subreaper.set_child_subreaper() is True  # control

    boom = OSError(errno.EFAULT, "Bad address")
    host.libc.raises = boom
    assert subreaper.set_child_subreaper() is False
    assert host.libc.calls == [ASKED_FOR, ASKED_FOR]  # it did make the call
    [record] = logged()
    assert _shape(record) == (LOGGER, logging.WARNING, OSERROR_MSG, (boom,))
    assert record.getMessage() == "set_child_subreaper: libc/prctl error: [Errno 14] Bad address"

    host.libc.raises = None
    assert subreaper.set_child_subreaper() is True
    assert (len(host.loader.opened), len(host.libc.calls), len(logged())) == (3, 3, 1)


# --- the real libc and the real kernel -------------------------------------------


@needs_linux
def test_the_real_call_sets_the_bit_the_kernel_reports(logged):
    set_child_subreaper_bit(0)
    assert child_subreaper_bit() == 0  # control: the bit starts clear, so only the call can set it

    assert subreaper.set_child_subreaper() is True
    assert child_subreaper_bit() == 1
    assert logged() == []

    assert subreaper.set_child_subreaper() is True  # setting it again is fine
    assert child_subreaper_bit() == 1
    assert logged() == []


@needs_linux
def test_a_call_the_real_kernel_refuses_logs_the_errno_the_kernel_gave(logged):
    set_child_subreaper_bit(0)
    assert subreaper.set_child_subreaper() is True  # control: the real option works
    assert child_subreaper_bit() == 1
    assert logged() == []

    no_such_option = 0x7FFFFFF0  # the kernel answers with an error: there is no such prctl option
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subreaper, "PR_SET_CHILD_SUBREAPER", no_such_option)
        ctypes.set_errno(0)  # what a lost `use_errno=True` would read back
        assert subreaper.set_child_subreaper() is False
    [record] = logged()

    # What the kernel says for the same call, asked straight after and apart from it.
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    assert libc.prctl(no_such_option, 1, 0, 0, 0) == -1
    kernel_errno = ctypes.get_errno()
    assert kernel_errno != 0

    assert _shape(record) == (LOGGER, logging.WARNING, PRCTL_MSG, (-1, kernel_errno))
    assert record.getMessage() == (
        "set_child_subreaper: prctl(PR_SET_CHILD_SUBREAPER, 1) "
        f"returned rc=-1 errno={kernel_errno}; orphans will reparent to init"
    )

    set_child_subreaper_bit(0)  # the real option again: the refusal left nothing behind
    assert subreaper.set_child_subreaper() is True
    assert child_subreaper_bit() == 1
    assert len(logged()) == 1


@needs_linux
def test_a_library_the_real_loader_cannot_open_is_logged_not_raised(logged):
    assert subreaper.set_child_subreaper() is True  # control: the real libc opens
    assert logged() == []

    real_cdll = ctypes.CDLL

    def another_library(name, **kwargs):
        return real_cdll("libjobd-no-such-library.so.0", **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ctypes, "CDLL", another_library)
        assert subreaper.set_child_subreaper() is False
    [record] = logged()
    (error,) = record.args
    assert isinstance(error, OSError)
    assert "libjobd-no-such-library.so.0" in str(error)  # the loader's own words
    assert _shape(record) == (LOGGER, logging.WARNING, OSERROR_MSG, (error,))
    assert record.getMessage() == f"set_child_subreaper: libc/prctl error: {error}"

    assert subreaper.set_child_subreaper() is True  # the real libc again
    assert len(logged()) == 1
