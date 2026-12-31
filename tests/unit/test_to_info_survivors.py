"""`_to_info`: a Job row as every read surface returns it, read whole.

The nightly mutation run (#189) left mutants of `jobd.broker.jobinfo.x__to_info`
alive. Its many callers' tests read a few fields each, mostly on rows whose
columns held their defaults, so a field passed as its default, `or 0` read as
`or 1`, a `requires_json` of `{}` parsed into an empty requirement, an
unparseable one, a NULL `env_json`/`depends_on_json`, an unknown
`submitted_via`, and which states get an ETA could all change unseen.

Here a row with every column set away from its default is converted and
compared whole, and each fallback is checked beside the value it stands in for.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from jobd.broker.constants import _AUTO_PREEMPT_WARNING_PREFIX
from jobd.broker.jobinfo import _to_info
from jobd.db import Job
from jobd.estimator import WallPrediction
from jobd.models import JobState

T0 = datetime(2026, 6, 1, 12, 0, 0)  # naive, as SQLite hands DateTime back
ISO = "2026-06-01T12:{:02d}:00+00:00"
PREEMPT = f"{_AUTO_PREEMPT_WARNING_PREFIX}9"
REQUIRES = {"arch": "x86_64", "os": "linux", "gpu": True, "needs": ["cuda"], "idempotent": True}


@pytest.fixture(autouse=True)
def _no_ctest(monkeypatch):
    monkeypatch.delenv("JOBD_CTEST_PARSE", raising=False)


def _row(**over) -> Job:
    """A row with every column `_to_info` reads set away from its default."""
    cols = {
        "id": 17,
        "project": "proj",
        "project_label": "Proj",
        "profile": "gpu-big",
        "host_pin": "w1",
        "priority": 61,
        "state": JobState.RUNNING.value,
        "cmd_json": json.dumps(["python", "train.py", "--lr", "3"]),
        "cwd": "/work",
        "preemptible": True,
        "worker": "w1",
        "submitted_at": T0,
        "started_at": T0 + timedelta(minutes=1),
        "finished_at": T0 + timedelta(minutes=2),
        "exit_code": 3,
        "vram_gb": 1.5,
        "ram_gb": 2.5,
        "cpus": 4,
        "env_json": json.dumps({"TOKEN": "s3cret", "HOME": "/h"}),
        "requires_json": json.dumps(REQUIRES),
        "warning": PREEMPT,
        "depends_on_json": "[3, 5]",
        "depends_on_any_exit": True,
        "session_id": "sess",
        "fast_path": True,
        "max_wall_s": 3600,
        "idle_timeout_s": 600,
        "checkpoint_grace_s": 30,
        "scheduling_timeout_s": 120,
        "attempt": 2,
        "dispatch_seq": 5,
        "max_retries": 3,
        "retry_delay_s": 15,
        "not_before": T0 + timedelta(minutes=3),
        "termination_reason": "max_wall",
        "peak_vram_gb": 1.25,
        "peak_vram_method": "process",
        "peak_ram_gb": 0.75,
        "signal": "SIGTERM",
        "adopt_pid": 4242,
        "adopt_start_ticks": 1000,
        "array_id": 9,
        "array_index": 1,
        "array_size": 4,
        "submitted_via": "mcp",
    }
    cols.update(over)
    return Job(**cols)


# `_to_info(_row())` as JSON, every field.
FULL = {
    "id": 17,
    "project": "proj",
    "project_label": "Proj",
    "profile": "gpu-big",
    "host_pin": "w1",
    "priority": 61,
    "state": "running",
    "cmd": ["python", "train.py", "--lr", "3"],
    "cwd": "/work",
    "preemptible": True,
    "worker": "w1",
    "submitted_at": ISO.format(0),
    "started_at": ISO.format(1),
    "finished_at": ISO.format(2),
    "exit_code": 3,
    "vram_gb": 1.5,
    "ram_gb": 2.5,
    "cpus": 4,
    "env": {"TOKEN": "***", "HOME": "***"},
    "requires": REQUIRES,
    "warning": PREEMPT,
    "depends_on": [3, 5],
    "depends_on_any_exit": True,
    "session_id": "sess",
    "fast_path": True,
    "max_wall_s": 3600,
    "idle_timeout_s": 600,
    "checkpoint_grace_s": 30,
    "scheduling_timeout_s": 120,
    "attempt": 2,
    "max_retries": 3,
    "retry_delay_s": 15,
    "dispatch_seq": 5,
    "not_before": None,  # RUNNING: a retry hold means nothing once claimed
    "termination_reason": "max_wall",
    "peak_vram_gb": 1.25,
    "peak_vram_method": "process",
    "peak_ram_gb": 0.75,
    "vram_history": None,
    "ram_history": None,
    "signal": "SIGTERM",
    "adopt_pid": 4242,
    "adopt_start_ticks": 1000,
    "array_id": 9,
    "array_index": 1,
    "array_size": 4,
    "eta_p50_s": None,
    "eta_p90_s": None,
    "eta_remaining_p50_s": None,
    "eta_remaining_p90_s": None,
    "eta_start_p50_s": None,
    "eta_basis": None,
    "eta_clipped": False,
    "submitted_via": "mcp",
}


def _json(job: Job, *args, **kwargs) -> dict:
    return _to_info(job, *args, **kwargs).model_dump(mode="json")


def test_every_column_reaches_its_field_with_env_values_masked_by_default():
    assert _json(_row()) == FULL


def test_only_the_worker_claim_path_sees_the_env_values():
    assert _json(_row(), redact_env=False) == {**FULL, "env": {"TOKEN": "s3cret", "HOME": "/h"}}
    assert _json(_row(), redact_env=True) == FULL


def test_a_retry_hold_is_shown_only_while_the_job_is_queued():
    queued = _json(_row(state=JobState.QUEUED.value))
    # A queue advisory and a hold both show on the queued row.
    assert (queued["state"], queued["not_before"], queued["warning"]) == (
        "queued",
        ISO.format(3),
        PREEMPT,
    )
    assert _json(_row())["not_before"] is None


@pytest.mark.parametrize(
    ("requires_json", "requires"),
    [
        ("{}", None),
        ("", None),
        (None, None),
        ("{not json", None),
        ('{"gpu": true, "bogus": 1}', None),  # extra="forbid": unreadable, not a 500
        (
            '{"gpu": false}',
            {"arch": "any", "os": "any", "gpu": False, "needs": [], "idempotent": False},
        ),
        (json.dumps(REQUIRES), REQUIRES),
    ],
    ids=["empty-object", "empty", "null", "unparseable", "invalid", "gpu-false", "full"],
)
def test_requires_is_none_unless_the_column_holds_a_valid_requirement(requires_json, requires):
    assert _json(_row(requires_json=requires_json))["requires"] == requires


@pytest.mark.parametrize("empty", [None, ""], ids=["null", "empty"])
def test_a_null_or_empty_json_column_reads_as_empty(empty):
    got = _json(_row(env_json=empty, depends_on_json=empty))
    assert (got["env"], got["depends_on"]) == ({}, [])
    # Positive control: the same columns with content are read.
    got = _json(_row(env_json='{"A": "1"}', depends_on_json="[4]"), redact_env=False)
    assert (got["env"], got["depends_on"]) == ({"A": "1"}, [4])


def test_null_counters_read_as_zero_and_a_null_fast_path_as_false():
    nulls = {"attempt": None, "dispatch_seq": None, "max_retries": None, "retry_delay_s": None}
    got = _json(_row(**nulls, fast_path=None))
    assert {k: got[k] for k in [*nulls, "fast_path"]} == {
        "attempt": 0,
        "dispatch_seq": 0,
        "max_retries": 0,
        "retry_delay_s": 0,
        "fast_path": False,
    }


@pytest.mark.parametrize(
    ("stored", "shown"),
    [("cli", "cli"), ("mcp", "mcp"), ("api", None), ("CLI", None), (None, None)],
)
def test_submitted_via_is_shown_only_for_the_two_known_callers(stored, shown):
    assert _json(_row(submitted_via=stored))["submitted_via"] == shown


class _Cache:
    """The per-request prediction cache, answering one prediction for all."""

    def __init__(self):
        self.asked: list[tuple[str, str]] = []

    def get(self, project, head):
        self.asked.append((project, head))
        return WallPrediction(p50_s=100.0, p90_s=200.0, n_samples=7, clipped=True)


ETA = {"eta_p50_s": 100.0, "eta_p90_s": 200.0, "eta_basis": "history-N=7", "eta_clipped": True}


def _ctx(cache) -> dict:
    return {
        "cache": cache,
        "queued": [],
        "running": [],
        "now": datetime(2026, 6, 1, 13, tzinfo=UTC),
    }


@pytest.mark.parametrize(
    ("state", "extra"),
    [
        (JobState.QUEUED.value, {"eta_start_p50_s": 0.0}),
        (JobState.ASSIGNED.value, {}),
        # started 12:58, now 13:00: 120 s in, past p50 and 80 s short of p90.
        (JobState.RUNNING.value, {"eta_remaining_p50_s": 0.0, "eta_remaining_p90_s": 80.0}),
    ],
)
def test_a_job_still_in_play_gets_an_eta_from_the_context(state, extra):
    cache = _Cache()
    got = _json(_row(state=state, started_at=T0 + timedelta(minutes=58)), _ctx(cache))

    eta = {k: v for k, v in got.items() if k.startswith("eta_") and v is not None}
    assert eta == {**ETA, **extra}
    assert cache.asked == [("proj", "python train.py")]
    # Positive control: the same row with no context has no ETA at all.
    plain = _json(_row(state=state, started_at=T0 + timedelta(minutes=58)))
    assert {k: v for k, v in plain.items() if k.startswith("eta_")} == {
        k: FULL[k] for k in FULL if k.startswith("eta_")
    }


@pytest.mark.parametrize(
    "state",
    [s.value for s in JobState if s not in (JobState.QUEUED, JobState.ASSIGNED, JobState.RUNNING)],
)
def test_a_job_out_of_play_gets_no_eta_even_with_a_context(state):
    cache = _Cache()
    got = _json(_row(state=state), _ctx(cache))
    assert {k: v for k, v in got.items() if k.startswith("eta_")} == {
        k: FULL[k] for k in FULL if k.startswith("eta_")
    }
    assert cache.asked == []
    # Positive control: the same row, queued, is predicted from the same context.
    assert _json(_row(state=JobState.QUEUED.value), _ctx(cache))["eta_p50_s"] == 100.0
