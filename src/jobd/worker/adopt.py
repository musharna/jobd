"""Watch a process this worker did not start (docs/adoption.md).

Nothing here launches anything. `watch` blocks until the adopted process exits
(or the worker is stopping) and says how the job should end. The exit code of a
non-child is not observable, so a natural exit is reported as exactly that —
`orphaned` / `adopted_exit_unobserved` — never as success.

Two ways to follow a foreign PID:

- pidfd (`os.pidfd_open`, Linux >= 5.3): the fd names ONE process for as long as
  it is open. It is opened first and the start time compared after, so the fd is
  known to refer to the process the user named; signals go through the fd and
  cannot reach a recycled PID.
- polling `/proc/<pid>/stat` where pidfd is unavailable: the start time is
  compared on every look and again immediately before each signal. That leaves a
  microseconds-wide check-then-kill window pidfd does not have; it is the best
  available without it.
"""

from __future__ import annotations

import errno
import logging
import os
import select
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from jobd import procident

log = logging.getLogger("jobd.worker")

EXIT_UNOBSERVED = "adopted_exit_unobserved"
REFUSE_GONE = "adopt_pid_gone"
REFUSE_MISMATCH = "adopt_pid_mismatch"
REFUSE_UID = "adopt_uid_mismatch"


class AdoptRefused(Exception):
    """The PID is not the process the user asked to adopt, or cannot be managed."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


@dataclass(frozen=True)
class AdoptOutcome:
    final_state: str
    termination_reason: str | None


def _open_pidfd(pid: int) -> int | None:
    """A pidfd for `pid`, or None when this kernel/Python has no pidfd."""
    opener = getattr(os, "pidfd_open", None)
    if opener is None:
        return None
    try:
        return int(opener(pid))
    except ProcessLookupError:
        raise AdoptRefused(REFUSE_GONE, f"no process with pid {pid} on this host") from None
    except OverflowError:
        # The broker accepts any pid up to INT64_MAX; pid_t is 32 bits.
        raise AdoptRefused(REFUSE_GONE, f"pid {pid} is out of range for this host") from None
    except OSError as e:
        if e.errno == errno.ENOSYS:
            return None
        if e.errno in (errno.EINVAL, errno.ENOENT):
            # No flags are passed, so EINVAL is the pid: 0, negative, or (before
            # Linux 6.9) a thread that is not its group's leader; since 6.9 that
            # thread is ENOENT. /proc/<tid>/stat still reads, so the CLI records
            # one: it names no process, which is what this refusal says.
            raise AdoptRefused(
                REFUSE_GONE, f"no process with pid {pid} on this host (a thread id?)"
            ) from None
        raise


def _verify(pid: int, start_ticks: int) -> None:
    st = procident.read_stat(pid)
    if st is None or st.state == "Z":
        raise AdoptRefused(REFUSE_GONE, f"no live process with pid {pid} on this host")
    if st.start_ticks != start_ticks:
        raise AdoptRefused(
            REFUSE_MISMATCH,
            f"pid {pid} started at tick {st.start_ticks}, not {start_ticks}: "
            "a different process (PID reuse, or a PID from another host)",
        )
    try:
        owner = procident.read_owner_uid(pid)
    except FileNotFoundError:
        # Reaped between the stat read above and this one.
        raise AdoptRefused(REFUSE_GONE, f"no live process with pid {pid} on this host") from None
    if owner != os.getuid():
        raise AdoptRefused(
            REFUSE_UID,
            f"pid {pid} belongs to uid {owner}; this worker runs as uid {os.getuid()} "
            "and could not signal it",
        )


def watch(
    pid: int,
    start_ticks: int,
    *,
    poll_signal: Callable[[], str | None],
    stop: threading.Event,
    grace_s: float,
    interval_s: float = 2.0,
    use_pidfd: bool = True,
) -> AdoptOutcome | None:
    """Follow `pid` until it exits. Returns the terminal outcome, or None when
    `stop` was set first (worker shutting down — the process is left alone and
    nothing is reported). Raises AdoptRefused before watching if `pid` is not the
    process identified by `start_ticks`.

    `poll_signal` returns the broker's pending signal for the job; "cancel"
    sends SIGTERM, then SIGKILL once `grace_s` has passed. A `poll_signal` that
    raises is logged and asked again next interval; it is never read as a cancel.
    """
    fd = _open_pidfd(pid) if use_pidfd else None
    try:
        _verify(pid, start_ticks)
        # poll, not select: select refuses an fd numbered FD_SETSIZE (1024) or
        # higher, and a worker holding that many files open is handed one.
        pidfd_poll = None
        if fd is not None:
            pidfd_poll = select.poll()
            pidfd_poll.register(fd, select.POLLIN)

        def exited(wait_s: float) -> bool:
            if pidfd_poll is not None:
                return bool(pidfd_poll.poll(wait_s * 1000))
            if not procident.is_same_live_process(pid, start_ticks):
                return True
            stop.wait(wait_s)
            return False

        def send(sig: signal.Signals) -> None:
            try:
                if fd is not None:
                    signal.pidfd_send_signal(fd, sig)
                elif procident.is_same_live_process(pid, start_ticks):
                    os.kill(pid, sig)
            except ProcessLookupError:
                pass  # exited between the liveness look and the signal; the loop sees it

        unanswered = 0

        def pending_signal() -> str | None:
            # The job stays running while the process lives, so no failure to
            # read the broker's signal ends this loop: an exception escaping it
            # posted the job failed and left the process unwatched, beyond the
            # reach of a later cancel. The signal stays pending on the broker,
            # and the next poll reads it.
            nonlocal unanswered
            try:
                sig = poll_signal()
            except Exception:  # noqa: BLE001 — see above: the loop must outlive it
                if unanswered == 0:
                    log.warning(
                        "adopted pid %s: poll for a signal failed; watching on, and a "
                        "cancel waits until a poll succeeds",
                        pid,
                        exc_info=True,
                    )
                unanswered += 1
                return None
            if unanswered:
                log.info(
                    "adopted pid %s: signal poll answered again after %d failure(s)",
                    pid,
                    unanswered,
                )
                unanswered = 0
            return sig

        kill_at: float | None = None
        killed = False
        while True:
            if exited(interval_s):
                if kill_at is not None:
                    return AdoptOutcome("cancelled", None)
                return AdoptOutcome("orphaned", EXIT_UNOBSERVED)
            if stop.is_set():
                return None
            if kill_at is None:
                if pending_signal() == "cancel":
                    log.info("adopted pid %s: cancel requested, sending SIGTERM", pid)
                    send(signal.SIGTERM)
                    kill_at = time.monotonic() + grace_s
            elif not killed and time.monotonic() >= kill_at:
                log.warning("adopted pid %s: cancel grace %ss expired, SIGKILL", pid, grace_s)
                send(signal.SIGKILL)
                killed = True
    finally:
        if fd is not None:
            os.close(fd)
