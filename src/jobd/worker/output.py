"""Send a running job's output to the broker, and hold it while the broker is away."""

from __future__ import annotations

import logging
import threading
import time

import httpx

log = logging.getLogger("jobd.worker")

# Per job. Past this the oldest held output is dropped, and the job's log says so.
HOLD_MAX_BYTES = 16 * 1024 * 1024
# Held output goes out in posts of this size. The broker refuses one over 10 MiB.
RESEND_BATCH_BYTES = 256 * 1024
RESEND_EVERY_S = 2.0


class OutputSender:
    """One job's output, posted to its log in order.

    A chunk is posted as it is read. When the broker does not take one (it is
    restarting, the network is down, it answers 5xx), that chunk and everything
    after it are held, and a thread resends them until it has caught up. The
    reader never waits for that thread: a job whose pipe nobody reads stops at
    its next print.

    A chunk that went out and got no answer in time is not sent again: the broker
    most likely has it. One whose connection broke is, so a broker killed between
    writing a chunk and answering for it gets that chunk twice.
    """

    def __init__(self, client: httpx.Client, job_id: int) -> None:
        self._client = client
        self._job_id = job_id
        self._cond = threading.Condition()
        self._held = bytearray()
        # Bytes dropped in front of `_held` since the last batch was taken.
        self._dropped = 0
        # Taken from `_held` and not accepted yet; the resend thread's own.
        self._batch = b""
        self._resending = False
        self._stop = threading.Event()
        # The last 4xx logged: a broker that refuses this job refuses every chunk.
        self._refused: int | None = None

    def send(self, chunk: bytes) -> None:
        """Post `chunk`, or hold it behind what is already held."""
        with self._cond:
            if self._resending:
                self._hold(chunk)
                return
        failure = self._post(chunk)
        if failure is None:
            return
        log.warning(
            "job %s: log POST error: %s; holding its output until the broker takes it",
            self._job_id,
            failure,
        )
        with self._cond:
            self._hold(chunk)
            self._resending = True
        try:
            threading.Thread(target=self._resend, daemon=True).start()
        except RuntimeError as e:
            # No thread to be had. The job matters more than its output.
            with self._cond:
                self._held.clear()
                self._resending = False
            log.error("job %s: %d bytes of output lost: %s", self._job_id, len(chunk), e)

    def wait(self, timeout_s: float) -> bool:
        """Wait for held output to be sent. False if some is left."""
        with self._cond:
            return self._cond.wait_for(lambda: not self._resending, timeout_s)

    def close(self, timeout_s: float) -> None:
        """Wait as `wait` does, then give up on whatever is left."""
        if self.wait(timeout_s):
            return
        self._stop.set()
        with self._cond:
            left = len(self._batch) + len(self._held) + self._dropped
        log.error("job %s: gave up sending the last %d bytes of its output", self._job_id, left)

    def _hold(self, chunk: bytes) -> None:
        self._held += chunk
        over = len(self._held) - HOLD_MAX_BYTES
        if over > 0:
            del self._held[:over]
            self._dropped += over

    def _take_batch(self) -> bytes:
        batch = bytes(self._held[:RESEND_BATCH_BYTES])
        del self._held[:RESEND_BATCH_BYTES]
        if self._dropped:
            note = (
                f"\n[jobd: {self._dropped} bytes of output are missing here: the broker was "
                f"away and the worker holds at most {HOLD_MAX_BYTES} bytes]\n"
            )
            batch = note.encode() + batch
            self._dropped = 0
        return batch

    def _resend(self) -> None:
        began = time.monotonic()
        while not self._stop.is_set():
            with self._cond:
                if not self._batch:
                    self._batch = self._take_batch()
                if not self._batch:
                    log.info(
                        "job %s: the broker takes its output again after %.0f s",
                        self._job_id,
                        time.monotonic() - began,
                    )
                    self._resending = False
                    self._cond.notify_all()
                    return
            if self._post(self._batch) is None:
                self._batch = b""
            else:
                self._stop.wait(RESEND_EVERY_S)

    def _post(self, body: bytes) -> str | None:
        """Post `body`. None when it is settled: taken, refused for good, or
        possibly taken. Otherwise why it has to be sent again. Never raises: a
        job is not to fail over its log."""
        try:
            r = self._client.post(f"/jobs/{self._job_id}/log", content=body, timeout=10.0)
        except httpx.ReadTimeout as e:
            log.error(
                "job %s: log POST error: no answer (%s); %d bytes of output may be missing",
                self._job_id,
                e,
                len(body),
            )
            return None
        except httpx.TransportError as e:
            return str(e) or type(e).__name__
        except Exception as e:
            log.error("job %s: log POST error: %r", self._job_id, e)
            return None
        if r.status_code >= 500:
            return f"HTTP {r.status_code}"
        if r.status_code >= 400 and r.status_code != self._refused:
            self._refused = r.status_code
            log.error(
                "job %s: the broker refuses its output (%s): %s",
                self._job_id,
                r.status_code,
                r.text[:200],
            )
        return None
