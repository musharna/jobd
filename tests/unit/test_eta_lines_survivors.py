"""Exact output of `_eta_lines`, the ETA block under `job status` and `job list`.

Nothing called it before these tests, so the nightly mutation run left 105 of
its mutants alive (#189). Every assertion compares the whole list of lines:
a substring check cannot see a dropped suffix, a swapped p50/p90 or a sum
turned into a difference.

The values are chosen so that every quantity renders differently:
p50 10m, p90 20m, remaining 5m / 15m, start 2m, start + p50 12m.
"""

from __future__ import annotations

import datetime as datetime_module
from datetime import UTC, timedelta

import pytest

from job_cli import cli
from job_cli.cli import _eta_lines

T = datetime_module.datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)
# What a naive now() would return: far from T, so a lost tz argument shows.
NAIVE_NOW = datetime_module.datetime(2030, 6, 1, 0, 0, 0)

HISTORY = "history-N=8"
COLD = "insufficient-history-N=2"
CLIP = "  ⚠ history max-wall-clipped"


class _FrozenDatetime(datetime_module.datetime):
    @classmethod
    def now(cls, tz=None):
        if tz is None:
            return NAIVE_NOW
        return T.astimezone(tz)


@pytest.fixture(autouse=True)
def _frozen_clock(monkeypatch):
    # `_eta_lines` imports datetime inside the function, so the module
    # attribute is what it reads.
    monkeypatch.setattr(datetime_module, "datetime", _FrozenDatetime)


def _running(elapsed_s: float, **over) -> dict:
    j = {
        "state": "running",
        "started_at": (T - timedelta(seconds=elapsed_s)).isoformat(),
        "eta_p50_s": 600,
        "eta_p90_s": 1200,
        "eta_remaining_p50_s": 300,
        "eta_remaining_p90_s": 900,
        "eta_basis": HISTORY,
        "eta_clipped": False,
    }
    j.update(over)
    return j


def _queued(**over) -> dict:
    j = {
        "state": "queued",
        "eta_p50_s": 600,
        "eta_p90_s": 1200,
        "eta_start_p50_s": 120,
        "eta_basis": HISTORY,
        "eta_clipped": False,
    }
    j.update(over)
    return j


RUNNING_LINES = ["  eta: ~5m left (p90 ~15m)", f"  eta_basis: {HISTORY}"]


# --- running ---------------------------------------------------------------


def test_running_past_the_gate_shows_remaining_and_basis():
    assert _eta_lines(_running(3600)) == RUNNING_LINES


def test_running_clipped_history_is_flagged_on_the_eta_line():
    assert _eta_lines(_running(3600, eta_clipped=True)) == [
        RUNNING_LINES[0] + CLIP,
        RUNNING_LINES[1],
    ]


@pytest.mark.parametrize(
    ("p50", "gate_s"),
    [
        (100, 60.0),  # 10% of p50 is 10s: the 60s floor decides
        (1000, 100.0),  # 10% of p50 is 100s: above the floor, it decides
    ],
)
def test_running_gate_opens_exactly_at_the_larger_of_60s_and_a_tenth_of_p50(p50, gate_s):
    at_gate = _eta_lines(_running(gate_s, eta_p50_s=p50))
    just_before = _eta_lines(_running(gate_s - 0.5, eta_p50_s=p50))
    assert at_gate == RUNNING_LINES
    assert just_before == []


def test_running_start_in_another_zone_is_the_same_instant():
    # now() is asked in the start's own zone, so a +05:00 stamp measures the
    # same elapsed time as a UTC one; now() with no zone cannot be subtracted.
    plus5 = datetime_module.timezone(timedelta(hours=5))

    def at(elapsed_s):
        return (T - timedelta(seconds=elapsed_s)).astimezone(plus5).isoformat()

    assert _eta_lines(_running(0, started_at=at(3600))) == RUNNING_LINES
    assert _eta_lines(_running(0, started_at=at(30))) == []


@pytest.mark.parametrize("started_at", [None, "not a time"])
def test_running_without_a_readable_start_shows_nothing(started_at):
    j = _running(3600)
    if started_at is None:
        del j["started_at"]
    else:
        j["started_at"] = started_at
    assert _eta_lines(j) == []
    assert _eta_lines(_running(3600)) == RUNNING_LINES


@pytest.mark.parametrize(
    "missing", ["eta_remaining_p50_s", "eta_p50_s"], ids=["no-remaining", "no-p50"]
)
def test_running_without_an_estimate_falls_back_to_the_cold_start_note(missing):
    assert _eta_lines(_running(3600, **{missing: None}, eta_basis=COLD)) == [
        f"  eta: insufficient history ({COLD})"
    ]
    assert _eta_lines(_running(3600, **{missing: None})) == []
    assert _eta_lines(_running(3600, **{missing: None}, eta_basis=None)) == []


# --- queued / assigned ---------------------------------------------------


@pytest.mark.parametrize("state", ["queued", "assigned"])
def test_waiting_job_shows_start_projected_wall_and_finish(state):
    assert _eta_lines(_queued(state=state)) == [
        "  eta: start in ~2m · projected wall ~10m (p90 ~20m) · finish in ~12m",
        f"  eta_basis: {HISTORY}",
    ]


def test_waiting_job_with_no_start_estimate_shows_the_wall_only():
    assert _eta_lines(_queued(eta_start_p50_s=None)) == [
        "  eta: projected wall ~10m (p90 ~20m)",
        f"  eta_basis: {HISTORY}",
    ]


@pytest.mark.parametrize(
    ("start", "finish"),
    [(0, None), (1, "~10m"), (59, "~10m")],
)
def test_waiting_job_finish_appears_only_when_start_is_after_now(start, finish):
    # start + p50 for start=1 is 601s, which still renders "10m"; a
    # difference would render "9m" or "0s".
    seg = [f"start in ~{start}s", "projected wall ~10m (p90 ~20m)"]
    if finish is not None:
        seg.append(f"finish in {finish}")
    assert _eta_lines(_queued(eta_start_p50_s=start)) == [
        "  eta: " + " · ".join(seg),
        f"  eta_basis: {HISTORY}",
    ]


def test_waiting_job_clipped_history_is_flagged():
    assert _eta_lines(_queued(eta_clipped=True)) == [
        "  eta: start in ~2m · projected wall ~10m (p90 ~20m) · finish in ~12m" + CLIP,
        f"  eta_basis: {HISTORY}",
    ]


def test_waiting_job_without_p50_falls_back_to_the_cold_start_note():
    assert _eta_lines(_queued(eta_p50_s=None, eta_basis=COLD)) == [
        f"  eta: insufficient history ({COLD})"
    ]
    assert _eta_lines(_queued(eta_p50_s=None)) == []
    assert _eta_lines(_queued(eta_p50_s=None, eta_basis=None)) == []


# --- other states and the callers ----------------------------------------


@pytest.mark.parametrize("state", ["completed", "failed", "cancelled", None])
def test_finished_or_unknown_job_shows_no_eta(state):
    assert _eta_lines(_queued(state=state)) == []
    assert _eta_lines(_running(3600, state=state, eta_basis=COLD)) == []
    assert _eta_lines(_queued()) != []


def test_status_render_ends_with_the_eta_lines():
    j = _running(3600) | {
        "id": 7,
        "project": "p",
        "priority": 0,
        "host_pin": None,
        "cmd": ["sleep", "1"],
    }
    assert cli._render_status(j).splitlines()[-2:] == RUNNING_LINES
