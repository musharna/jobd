"""Exact behaviour of `jobd.worker.adopt._open_pidfd`.

A local mutmut run for #189 left 3 of its 16 mutants alive: no test reached
the kernels where `os.pidfd_open` is missing or answers ENOSYS, so a `getattr`
without its default and the ENOSYS test turned around went unobserved, and the
refusal's message was never read.

It has four outcomes: an fd, None (no `os.pidfd_open` at all, or a kernel
that answers ENOSYS), the refusal `adopt_pid_gone` (no such process), and any
other OSError raised as it is. The unit tests give the module an `os` of its
own (`adopt.os` only, never the real `os` module's attributes), so the kernel
answers each of them on demand and every call it gets is recorded.

The last test drives the real `os.pidfd_open`: a live child, a reaped one and
a PID the kernel refuses outright.
"""

from __future__ import annotations

import errno
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

from jobd.worker import adopt

PID = 4242


class _Os(SimpleNamespace):
    """An `os` whose `pidfd_open` records its calls and answers as told."""

    def __init__(self, answer) -> None:
        super().__init__()
        self.calls: list[tuple] = []
        self.answer = answer
        self.pidfd_open = self._pidfd_open

    def _pidfd_open(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


def test_an_fd_from_pidfd_open_is_returned_as_an_int(monkeypatch):
    fake = _Os(answer=True)  # an int subclass: `int()` must turn it into 1
    monkeypatch.setattr(adopt, "os", fake)
    got = adopt._open_pidfd(PID)
    assert (got, type(got)) == (1, int)
    assert fake.calls == [((PID,), {})]

    fake.answer = 37
    assert adopt._open_pidfd(PID) == 37
    assert fake.calls[1:] == [((PID,), {})]


def test_no_pidfd_open_at_all_means_none_and_one_that_exists_is_used(monkeypatch):
    bare = SimpleNamespace()  # an `os` built without pidfd_open (old Python, macOS)
    monkeypatch.setattr(adopt, "os", bare)
    assert adopt._open_pidfd(PID) is None

    # positive control: the same call with pidfd_open present opens it
    fake = _Os(answer=9)
    monkeypatch.setattr(adopt, "os", fake)
    assert adopt._open_pidfd(PID) == 9
    assert fake.calls == [((PID,), {})]


def test_a_missing_process_is_refused_as_gone_and_a_live_one_is_opened(monkeypatch):
    fake = _Os(answer=ProcessLookupError(errno.ESRCH, "No such process"))
    monkeypatch.setattr(adopt, "os", fake)
    with pytest.raises(adopt.AdoptRefused) as ei:
        adopt._open_pidfd(PID)
    assert ei.value.reason == "adopt_pid_gone"
    assert str(ei.value) == "adopt_pid_gone: no process with pid 4242 on this host"
    # `from None`: the kernel's ESRCH is not chained onto the refusal
    assert ei.value.__cause__ is None and ei.value.__suppress_context__ is True

    fake.answer = 11
    assert adopt._open_pidfd(PID) == 11
    assert fake.calls == [((PID,), {}), ((PID,), {})]


def test_enosys_means_none_and_any_other_oserror_is_raised_unchanged(monkeypatch):
    fake = _Os(answer=OSError(errno.ENOSYS, "Function not implemented"))
    monkeypatch.setattr(adopt, "os", fake)
    assert adopt._open_pidfd(PID) is None

    for code in (errno.EMFILE, errno.EINVAL, errno.EPERM):
        err = OSError(code, os.strerror(code))
        fake.answer = err
        with pytest.raises(OSError) as ei:
            adopt._open_pidfd(PID)
        assert ei.value is err and ei.value.errno == code
        assert not isinstance(ei.value, adopt.AdoptRefused)

    fake.answer = 5  # and the kernel that answers opens as before
    assert adopt._open_pidfd(PID) == 5
    assert len(fake.calls) == 5


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or not hasattr(os, "pidfd_open"),
    reason="pidfd is Linux >= 5.3 only",
)
def test_the_real_pidfd_open_on_a_live_a_reaped_and_an_invalid_pid():
    proc = subprocess.Popen(["sleep", "30"])
    try:
        fd = adopt._open_pidfd(proc.pid)
        assert isinstance(fd, int) and fd >= 0
        try:
            os.fstat(fd)  # a real open fd
        finally:
            os.close(fd)
    finally:
        proc.kill()
        proc.wait(timeout=10)

    # reaped: the kernel answers ESRCH, which is the refusal
    with pytest.raises(adopt.AdoptRefused) as ei:
        adopt._open_pidfd(proc.pid)
    assert ei.value.reason == "adopt_pid_gone"
    assert str(ei.value) == f"adopt_pid_gone: no process with pid {proc.pid} on this host"

    # a PID no process can have: EINVAL, raised as the kernel's own error
    with pytest.raises(OSError) as ei2:
        adopt._open_pidfd(-1)
    assert ei2.value.errno == errno.EINVAL
    assert not isinstance(ei2.value, adopt.AdoptRefused)
