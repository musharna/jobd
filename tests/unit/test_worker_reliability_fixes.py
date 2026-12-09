"""Worker reliability fixes: /complete retry, post-kill wait bound,
tracked_pids locking, SIGKILL-Timer cancellation."""

from __future__ import annotations

import threading
from unittest.mock import MagicMock

import httpx

import jobd.worker.job_worker as job_worker

# --- Fix 1: /complete POST retry --------------------------------------------


def _ok(status: int = 200) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", "http://broker/x"))


def test_post_complete_retries_then_succeeds(caplog):
    """post() raises twice, then succeeds → payload delivered exactly once
    (on the successful call) and the function returns."""
    client = MagicMock()
    client.post.side_effect = [
        httpx.ConnectError("boom"),
        httpx.ConnectError("boom"),
        _ok(),
    ]
    sleeps: list[float] = []
    payload = {"exit_code": 0, "final_state": "completed"}

    job_worker._post_complete_with_retry(client, 42, payload, sleep=sleeps.append)

    # Three calls total (2 failures + 1 success); the success call carried the
    # payload.
    assert client.post.call_count == 3
    for call in client.post.call_args_list:
        assert call.args[0] == "/jobs/42/complete"
        assert call.kwargs["json"] == payload
    # Backoff slept twice (between the three attempts).
    assert sleeps == [1, 2]
    # One log record per failed attempt (the worker retries, so these are WARNINGs).
    assert len([r for r in caplog.records if "complete POST error" in r.getMessage()]) == 2


def test_post_complete_outlasts_a_partition(caplog):
    """2026-12-02: the worker gave up after 5 tries (~15 s) and dropped the job,
    so a job that finished during a longer partition was never reported and
    stayed ORPHANED for good. It now keeps trying, at a capped interval, for as
    long as the broker is unreachable — and the job stays in flight meanwhile,
    so a heartbeat can resurrect it when the network returns."""
    client = MagicMock()
    client.post.side_effect = [httpx.ConnectError("down")] * 12 + [_ok()]
    sleeps: list[float] = []

    job_worker._post_complete_with_retry(
        client, 7, {"exit_code": 0, "final_state": "completed"}, sleep=sleeps.append
    )

    assert client.post.call_count == 13
    assert sleeps == [1, 2, 4, 8] + [job_worker._COMPLETE_RETRY_CAP_S] * 8
    assert len([r for r in caplog.records if "complete POST error" in r.getMessage()]) == 12


def test_post_complete_treats_5xx_as_undelivered_and_4xx_as_final():
    """A 5xx is the broker failing to record the result: retry. A 4xx is an
    answer (409 = another claim owns the job, 404 = gone): retrying cannot
    change it, so stop. Positive control: the 2xx that follows the 503 ends it."""
    client = MagicMock()
    client.post.side_effect = [_ok(503), _ok(500), _ok(200)]
    sleeps: list[float] = []
    job_worker._post_complete_with_retry(
        client, 8, {"exit_code": 0, "final_state": "completed"}, sleep=sleeps.append
    )
    assert client.post.call_count == 3
    assert sleeps == [1, 2]

    for status in (409, 404):
        client = MagicMock()
        client.post.side_effect = [_ok(status), _ok(200)]
        job_worker._post_complete_with_retry(
            client, 8, {"exit_code": 0, "final_state": "completed"}, sleep=sleeps.append
        )
        assert client.post.call_count == 1, f"{status} must not be retried"


def test_post_complete_first_try_no_sleep():
    client = MagicMock()
    client.post.return_value = _ok()
    sleeps: list[float] = []
    job_worker._post_complete_with_retry(
        client, 9, {"exit_code": 0, "final_state": "completed"}, sleep=sleeps.append
    )
    assert client.post.call_count == 1
    assert sleeps == []


# --- Fix 3: bounded wait after SIGKILL --------------------------------------


def test_wait_after_kill_returns_rc():
    proc = MagicMock()
    proc.wait.return_value = 0
    rc = job_worker._wait_after_kill(proc, 12)
    assert rc == 0
    proc.wait.assert_called_once_with(timeout=30)


def test_wait_after_kill_timeout_sets_minus_nine(caplog):
    import subprocess

    proc = MagicMock()
    proc.wait.side_effect = subprocess.TimeoutExpired(cmd="x", timeout=30)
    rc = job_worker._wait_after_kill(proc, 13)
    assert rc == -9
    assert caplog.records, "abandoning the wait must be logged"
    assert "13" in caplog.text


# --- Fix 4: tracked_pids locked add/discard/snapshot ------------------------


def test_tracked_pids_snapshot_under_lock_consistent():
    """Threads add/discard while another snapshots in a loop → no exception,
    final state consistent."""
    tracked: set[int] = set()
    errors: list[Exception] = []
    stop = threading.Event()

    def churn(base: int):
        try:
            for i in range(2000):
                job_worker._tracked_pids_add(tracked, base + i)
                job_worker._tracked_pids_discard(tracked, base + i)
        except Exception as e:  # pragma: no cover - failure path
            errors.append(e)

    def snapshot():
        try:
            while not stop.is_set():
                job_worker._tracked_pids_snapshot(tracked)
        except Exception as e:  # pragma: no cover - failure path
            errors.append(e)

    workers = [threading.Thread(target=churn, args=(b,)) for b in (10_000, 50_000)]
    snap_t = threading.Thread(target=snapshot)
    snap_t.start()
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    stop.set()
    snap_t.join()

    assert errors == []
    assert tracked == set()


def test_tracked_pids_snapshot_returns_copy():
    tracked = {1, 2, 3}
    snap = job_worker._tracked_pids_snapshot(tracked)
    assert snap == {1, 2, 3}
    snap.add(99)
    assert tracked == {1, 2, 3}


# --- Fix 2: SIGKILL-escalation timers are cancelled after process exit -------


def test_cancel_pending_kill_timers_cancels_all():
    fired: list[str] = []
    timers = [
        threading.Timer(60, lambda: fired.append("a")),
        threading.Timer(60, lambda: fired.append("b")),
    ]
    for t in timers:
        t.start()
    lock = threading.Lock()

    started = list(timers)

    job_worker._cancel_kill_timers(timers, lock)

    # Check the copy: the helper drains `timers`, so looping over it checked nothing.
    assert len(started) == 2
    for t in started:
        # cancel() sets `finished` at once; the timer thread sees it and exits a
        # moment later, so is_alive() straight after cancel() races that exit.
        assert t.finished.is_set()
        t.join(timeout=5)
        assert not t.is_alive()
    # list is drained
    assert timers == []


def test_run_job_cancels_kill_timer_on_exit(monkeypatch, tmp_path, caplog):
    """Integration-ish: a cancel signal schedules a kill Timer; once the
    process exits, run_job cancels it so the timer thread does not linger."""
    captured_timers: list[threading.Timer] = []
    timer_started = threading.Event()

    real_timer = threading.Timer

    class _RecordingTimer(real_timer):  # type: ignore[misc]
        def __init__(self, interval, function, *a, **k):
            super().__init__(interval, function, *a, **k)
            captured_timers.append(self)

        def start(self):
            super().start()
            timer_started.set()

    monkeypatch.setattr(job_worker.threading, "Timer", _RecordingTimer)

    # Fake proc: stdout yields one chunk then EOF; wait returns immediately.
    # EOF waits until poll_signals has started the kill timer: without that, the
    # run could end before the cancel landed (1 of 300 runs) and the loop below
    # had no timer to check.
    class _FakeStdout:
        def __init__(self):
            self._chunks = [b"hello\n", b""]

        def read(self, _n):
            if len(self._chunks) == 1:
                timer_started.wait(timeout=10)
            return self._chunks.pop(0)

        def close(self):
            pass

    class _FakeProc:
        def __init__(self):
            self.pid = 999999
            self.stdout = _FakeStdout()
            self._polls = 0

        def poll(self):
            # Stay alive long enough for poll_signals to schedule the timer.
            return None

        def wait(self, timeout=None):
            return 0

        def send_signal(self, _s):
            pass

    fake_proc = _FakeProc()
    monkeypatch.setattr(job_worker.subprocess, "Popen", lambda *a, **k: fake_proc)
    monkeypatch.setattr(job_worker.shutil, "which", lambda _n: None)

    # Client: /signal returns a cancel so poll_signals schedules a kill timer.
    client = MagicMock()

    def _get(path, **k):
        resp = MagicMock()
        if path.endswith("/signal"):
            resp.status_code = 200
            resp.json.return_value = {"signal": "cancel"}
        else:
            resp.status_code = 404
        return resp

    client.get.side_effect = _get
    client.post.return_value = MagicMock(status_code=200)

    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(tmp_path))

    job = {
        "id": 555,
        "cmd": ["true"],
        "cwd": str(tmp_path),
        "fast_path": True,
    }
    tracked: set[int] = set()

    job_worker.run_job(client, job, tracked)

    # The cancel armed exactly one kill timer, and run_job cancelled it.
    assert len(captured_timers) == 1
    # `finished` is the cancel itself; the thread exits a moment after it, so
    # checking is_alive() without the join flaked under load (31 of 300 runs).
    for t in captured_timers:
        assert t.finished.is_set()
        t.join(timeout=5)
        assert not t.is_alive()
    # The run reached its terminal post cleanly. A fake response without a real
    # status_code made /complete raise, and run_job swallowed it (PR #194 review).
    assert not [r for r in caplog.records if "run_job raised" in r.getMessage()]


def test_initiate_termination_after_timer_drain_starts_no_timer():
    """The exit/cancel photo-finish, forced deterministically: the workload
    exits (wait_with_grace drains + closes the timer list) at the same instant
    a cancel lands, so initiate_termination runs against an already-closed
    list. It must not start a fresh escalation timer — the timer thread would
    outlive run_job for up to grace_s. This is the ordering
    test_run_job_cancels_kill_timer_on_exit only hits by scheduler luck
    (CI flake on the v0.5.31 main push)."""
    proc = MagicMock()
    proc.poll.return_value = 0  # already exited
    run = job_worker._WorkloadRun(
        MagicMock(),
        {"id": 777},
        proc,
        None,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )

    run.cancel_kill_timers()  # process gone: drain + close
    run.initiate_termination("cancel", None, 60)

    with run.kill_timers_lock:
        assert run.kill_timers == []


def test_late_signal_does_not_rewrite_the_final_state():
    """Audit 2026-07-24 C1 — the OTHER half of the same photo-finish. #81 kept
    the late cancel from leaking a timer but still let it set `got_signal`,
    and run_job reads final_state() several steps after wait_with_grace
    returns (reap_stragglers, then a 10s /checkpoint-complete POST). A
    poll_signals thread parked in its 5s GET /signal for that whole window
    therefore relabelled a clean exit as `cancelled` with exit_code 0.

    Once the timer list is closed the run is decided: the signal is a no-op.
    """
    proc = MagicMock()
    proc.poll.return_value = 0  # already exited, cleanly
    run = job_worker._WorkloadRun(
        MagicMock(),
        {"id": 778},
        proc,
        None,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )

    run.cancel_kill_timers()  # == the moment wait_with_grace has rc
    run.initiate_termination("cancel", "user_cancel", 60)

    assert run.got_signal is None
    assert run.termination_reason is None
    assert run.final_state(0) == "completed"
    # ...and no pointless SIGTERM aimed at an already-dead process.
    proc.send_signal.assert_not_called()


def test_signal_landing_before_the_close_still_wins():
    """The complementary ordering: a cancel that arrives while the workload is
    genuinely still running must be recorded and reported, closed-flag or not.
    Without this the C1 fix would be indistinguishable from ignoring cancels."""
    proc = MagicMock()
    proc.poll.return_value = None  # still running
    run = job_worker._WorkloadRun(
        MagicMock(),
        {"id": 779},
        proc,
        None,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )

    run.initiate_termination("cancel", "user_cancel", 0.01)
    run.cancel_kill_timers()

    assert run.got_signal == "cancel"
    assert run.termination_reason == "user_cancel"
    assert run.final_state(143) == "cancelled"
