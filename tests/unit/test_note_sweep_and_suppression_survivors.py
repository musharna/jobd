"""Exact-value tests for `jobd.broker.sweeper._note_sweep_and_suppression` (#189).

The nightly mutation run left 5 of its 16 mutants alive. The guard's tests in
`test_observation_gap_guard.py` age the process by a day and space sweeps by
hours or by nothing, so neither threshold was ever met exactly (`<` vs `<=` on
the uptime, `>` vs `>=` on the gap); every test set `_last_sweep_wall` by hand
before the one call it made, so not recording the sweep went unseen; and the
uptime reason was matched by a substring, so its second sentence could be
anything.

Here the module's monotonic clock is a counter the test sets (the module's own
`time` name is replaced, never the stdlib's `time.monotonic`), and wall time is
the `now` the caller passes in, so every boundary is hit to the second.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from jobd.broker import sweeper
from jobd.broker.constants import DEAD_WORKER_SECONDS, SWEEP_INTERVAL_SECONDS

T = datetime(2026, 6, 1, 12, 0, 0)
GAP_LIMIT_S = 3 * SWEEP_INTERVAL_SECONDS  # 90: _RECLAIM_GAP_FACTOR x the interval


class _Monotonic:
    def __init__(self, value: float) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value


@pytest.fixture
def mono(monkeypatch):
    clock = _Monotonic(10_000.0)
    monkeypatch.setattr(sweeper, "time", SimpleNamespace(monotonic=clock))
    sweeper.reset_observation_state()
    yield clock
    sweeper.reset_observation_state()


def _uptime_reason(seconds: int) -> str:
    return (
        f"broker uptime {seconds}s is under the {DEAD_WORKER_SECONDS}s reclaim "
        "window — workers have not had a full window to re-register since start"
    )


def _gap_reason(seconds: int) -> str:
    return (
        f"{seconds}s since the previous sweep (expected ~{SWEEP_INTERVAL_SECONDS}s) "
        "— the broker was not observing, so elapsed time proves nothing about workers"
    )


def test_the_first_sweep_starts_the_uptime_clock_and_is_suppressed(mono):
    assert sweeper._note_sweep_and_suppression(T) == _uptime_reason(0)
    assert sweeper._process_start_monotonic == 10_000.0
    assert sweeper._last_sweep_wall == T

    # The start is kept, not re-read: uptime grows with the clock.
    mono.value += 299
    assert sweeper._note_sweep_and_suppression(T + timedelta(seconds=30)) == _uptime_reason(299)
    assert sweeper._process_start_monotonic == 10_000.0


def test_uptime_of_exactly_the_reclaim_window_is_enough(mono):
    sweeper._process_start_monotonic = mono.value - (DEAD_WORKER_SECONDS - 1)
    assert sweeper._note_sweep_and_suppression(T) == _uptime_reason(DEAD_WORKER_SECONDS - 1)

    # Positive control, one second on: the full window has been observed.
    mono.value += 1
    assert sweeper._note_sweep_and_suppression(T + timedelta(seconds=1)) is None


def test_each_sweep_is_recorded_so_the_next_one_measures_its_gap(mono):
    """No test sets `_last_sweep_wall` here: every gap is measured from the time
    the previous call itself recorded."""
    sweeper._process_start_monotonic = mono.value - DEAD_WORKER_SECONDS
    t1 = T
    t2 = t1 + timedelta(seconds=GAP_LIMIT_S)  # exactly the limit: still observed
    t3 = t2 + timedelta(seconds=GAP_LIMIT_S + 1)  # one second past it: a gap
    t4 = t3 + timedelta(seconds=SWEEP_INTERVAL_SECONDS)

    assert sweeper._note_sweep_and_suppression(t1) is None  # no previous sweep
    assert sweeper._last_sweep_wall == t1
    assert sweeper._note_sweep_and_suppression(t2) is None
    assert sweeper._last_sweep_wall == t2
    assert sweeper._note_sweep_and_suppression(t3) == _gap_reason(GAP_LIMIT_S + 1)
    # A suppressed sweep is recorded too, so suppression lasts one pass.
    assert sweeper._last_sweep_wall == t3
    assert sweeper._note_sweep_and_suppression(t4) is None
    assert sweeper._last_sweep_wall == t4


def test_reset_forgets_the_last_sweep_and_the_start(mono):
    sweeper._process_start_monotonic = mono.value - DEAD_WORKER_SECONDS
    assert sweeper._note_sweep_and_suppression(T) is None
    assert sweeper._last_sweep_wall == T

    sweeper.reset_observation_state()

    assert sweeper._last_sweep_wall is None
    assert sweeper._process_start_monotonic is None
    # After the reset the process counts as just started again.
    mono.value += 5
    assert sweeper._note_sweep_and_suppression(T + timedelta(hours=8)) == _uptime_reason(0)
    assert sweeper._process_start_monotonic == mono.value
