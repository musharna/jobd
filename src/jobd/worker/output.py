"""Send a running job's output to the broker, and hold it while the broker is away."""

from __future__ import annotations

import logging
import threading
import time

import httpx

log = logging.getLogger("jobd.worker")

# Per job. Past this the oldest held output is dropped.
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

    Output known to be lost (no room to hold it, refused by the broker, or not
    written by it) is counted, and the next output that goes out says how much
    is missing in front of it.

    A chunk that went out and got no answer in time is not sent again: the broker
    most likely has it. One whose connection broke is, so a broker killed between
    writing a chunk and answering for it gets that chunk twice.
    """

    def __init__(self, client: httpx.Client, job_id: int) -> None:
        self._client = client
        self._job_id = job_id
        self._cond = threading.Condition()
        self._held = bytearray()
        # Bytes lost in front of `_held` that no note has told of yet.
        self._missing = 0
        # The post in hand, and the bytes missing from the log if it is lost.
        # Only the reader touches these, or the resend thread while there is one.
        self._batch = b""
        self._batch_stands_for = 0
        self._resending = False
        self._away_since = 0.0
        self._stop = threading.Event()
        self._refusing = False

    def send(self, chunk: bytes) -> None:
        """Post `chunk`, or hold it behind what is already held."""
        with self._cond:
            self._hold(chunk)
            if self._resending:
                return
        failure = self._flush()
        if failure is None:
            return
        log.warning(
            "job %s: log POST error: %s; holding its output until the broker takes it",
            self._job_id,
            failure,
        )
        with self._cond:
            self._resending = True
            self._away_since = time.monotonic()
        try:
            threading.Thread(target=self._resend, daemon=True).start()
        except RuntimeError as e:
            with self._cond:
                self._resending = False
            log.error("job %s: %s; its next output tries the broker again", self._job_id, e)

    def wait(self, timeout_s: float) -> bool:
        """Wait for held output to be sent. False if some is left."""
        with self._cond:
            self._cond.wait_for(lambda: not self._resending, timeout_s)
            return not (self._batch or self._held)

    def close(self, timeout_s: float) -> None:
        """Wait as `wait` does, then give up on whatever is left."""
        self.wait(timeout_s)
        self._stop.set()
        with self._cond:
            lost = self._missing + len(self._held)
            if self._batch:
                lost += self._batch_stands_for
        if lost:
            log.error("job %s: %d bytes of its output never reached its log", self._job_id, lost)

    def _hold(self, chunk: bytes) -> None:
        self._held += chunk
        over = len(self._held) - HOLD_MAX_BYTES
        if over > 0:
            del self._held[:over]
            self._missing += over

    def _take_batch(self) -> None:
        output = bytes(self._held[:RESEND_BATCH_BYTES])
        if not output:
            return
        del self._held[:RESEND_BATCH_BYTES]
        note = b""
        if self._missing:
            note = (
                f"\n[jobd: {self._missing} bytes of output are missing here: "
                "the broker did not store them]\n"
            ).encode()
        self._batch = note + output
        self._batch_stands_for = self._missing + len(output)
        self._missing = 0

    def _flush(self) -> str | None:
        """Post what is held, oldest first. None once nothing is left, otherwise
        why the broker did not take it."""
        while not self._stop.is_set():
            with self._cond:
                if not self._batch:
                    self._take_batch()
                if not self._batch:
                    if self._resending:
                        log.info(
                            "job %s: the broker takes its output again after %.0f s",
                            self._job_id,
                            time.monotonic() - self._away_since,
                        )
                    self._resending = False
                    self._cond.notify_all()
                    return None
            failure = self._post_batch()
            if failure is not None:
                return failure
            self._batch = b""
        return "closed"

    def _resend(self) -> None:
        while self._flush() is not None:
            if self._stop.wait(RESEND_EVERY_S):
                return

    def _post_batch(self) -> str | None:
        """Post the batch in hand. None when it is settled: taken, lost for good
        (and counted), or possibly taken. Otherwise why it has to be sent again.
        Never raises: a job is not to fail over its log."""
        try:
            r = self._client.post(f"/jobs/{self._job_id}/log", content=self._batch, timeout=10.0)
            if r.status_code >= 500:
                return f"HTTP {r.status_code}"
            # A broker that could not write (its disk is full) answers 200 and says so.
            stored = r.status_code < 400 and not r.json().get("dropped")
        except httpx.ReadTimeout as e:
            log.error(
                "job %s: log POST error: no answer (%s); %d bytes of output may be missing",
                self._job_id,
                e,
                self._batch_stands_for,
            )
            return None
        except httpx.TransportError as e:
            return str(e) or type(e).__name__
        except Exception as e:
            log.error("job %s: log POST error: %r", self._job_id, e)
            stored = False
        else:
            # Once, not per chunk: what refuses one mostly refuses the next.
            if not stored and not self._refusing:
                log.error(
                    "job %s: the broker does not store its output (%s): %s",
                    self._job_id,
                    r.status_code,
                    r.text[:200],
                )
            self._refusing = not stored
        if not stored:
            with self._cond:
                self._missing += self._batch_stands_for
        return None
