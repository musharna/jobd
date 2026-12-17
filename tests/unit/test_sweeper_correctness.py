"""Correctness review of `jobd.broker.sweeper`: defects found by reading the module
against its callers, each pinned by a test that failed on the code before the fix.

1. The phase-2 starvation probe auto-preempted (or flagged as "blocked") a queued
   job the matcher cannot dispatch yet: one whose dependency is still running,
   which could be the very job it preempted, or a retry still waiting out its
   `retry_delay_s`. Preempting for a job that cannot take the freed slot kills
   work for nothing, and re-fires every AUTO_PREEMPT_MIN_RUNTIME_SECONDS.
2. A sweep window too large for `datetime` (`JOBD_LOG_RETENTION_DAYS=1000000`,
   `JOBD_STALE_WORKER_THRESHOLD_S=1e15`, `inf`) passed `check_env` and then raised
   OverflowError on every sweep; `nan` raised ValueError. The stale threshold one
   rolled back the whole reclaim phase every pass.
3. With more terminal rows past the cutoff than SQLite binds in one statement
   (32766), the retention passes raised "too many SQL variables" on every sweep,
   which also starved the env scrub and drift passes queued after them.

Real SQLite, real files, real `events.jsonl`; no broker service or worker runs.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import func, insert, select

from jobd.broker import sweeper
from jobd.broker.constants import (
    _AUTO_PREEMPT_WARNING_PREFIX,
    _BLOCKED_WARNING_PREFIX,
    SWEEP_INTERVAL_SECONDS,
)
from jobd.broker.joblog import job_log_path
from jobd.db import Job
from jobd.models import JobState
from tests.unit.test_sweep_once_survivors import (
    Rig,
    T,
    _ago,
    _event,
    _in_flight,
    _signaled,
    _TickingClock,
)


@pytest.fixture
def rig(app, tmp_path, monkeypatch):
    """The `sweep_once` survivors' rig: the sweep's clock frozen at T (one
    second per later read), every sweep knob at its default, and a steadily
    observing broker, so nothing is suppressed unless a test says so."""
    for var in (
        "JOBD_STALE_WORKER_THRESHOLD_S",
        "JOBD_JOB_RETENTION_DAYS",
        "JOBD_LOG_RETENTION_DAYS",
        "JOBD_ENV_SCRUB_HOURS",
        "JOBD_VERSION_DRIFT_WARN_HOURS",
    ):
        monkeypatch.delenv(var, raising=False)
    _TickingClock.reads = 0
    monkeypatch.setattr(sweeper, "datetime", _TickingClock)
    sweeper._last_sweep_wall = _ago(SWEEP_INTERVAL_SECONDS)
    return Rig(app, tmp_path / "logs")


# --- 1. the starvation probe only acts for a job that could dispatch now ------


def test_a_child_does_not_auto_preempt_the_parent_it_is_waiting_for(rig):
    rig.worker("w1", 1)
    parent = rig.job(**_in_flight("w1", 10, 1000))
    child = rig.job(priority=90, submitted_at=_ago(400), depends_on_json=f"[{parent}]")

    rig.sweep()

    assert _signaled(rig, parent) == []
    assert rig.events("auto_preempt") == []
    assert rig.get_job(child).warning is None

    # Positive control: a job with no dependency, starved as long, still takes it.
    free = rig.job(priority=90, submitted_at=_ago(400))
    rig.sweep()
    assert _signaled(rig, parent) == [parent]
    assert rig.get_job(parent).warning == f"{_AUTO_PREEMPT_WARNING_PREFIX}{free}"


def test_a_job_waiting_on_a_dependency_is_not_reported_blocked(rig):
    """Its parent holds the only worker, but by dependency, not by preemptibility:
    `job preempt <parent>` (the advice in the warning) would fail its own child."""
    rig.worker("w1", 1)
    parent = rig.job(**_in_flight("w1", 10, 1000, preemptible=False))
    child = rig.job(submitted_at=_ago(400), depends_on_json=f"[{parent}]")
    other = rig.job(submitted_at=_ago(400))

    rig.sweep()

    assert rig.get_job(child).warning is None
    # Positive control: the independent job behind the same blocker is warned.
    assert rig.get_job(other).warning.startswith(f"{_BLOCKED_WARNING_PREFIX}non-preemptible job")


def test_a_satisfied_dependency_does_not_hold_the_probe_back(rig):
    rig.worker("w1", 1)
    victim = rig.job(**_in_flight("w1", 10, 1000))
    done = rig.job(state=JobState.COMPLETED.value, finished_at=_ago(500))
    child = rig.job(priority=90, submitted_at=_ago(400), depends_on_json=f"[{done}]")

    rig.sweep()

    assert _signaled(rig, victim) == [victim]
    assert rig.get_job(victim).warning == f"{_AUTO_PREEMPT_WARNING_PREFIX}{child}"


def test_a_retry_waiting_out_its_delay_does_not_auto_preempt(rig):
    rig.worker("w1", 1)
    victim = rig.job(**_in_flight("w1", 10, 1000))
    rig.job(priority=90, submitted_at=_ago(400), not_before=T + timedelta(seconds=600))

    rig.sweep()

    assert _signaled(rig, victim) == []

    # Positive control: once the delay has passed, the same kind of job takes it.
    due = rig.job(priority=90, submitted_at=_ago(400), not_before=_ago(1))
    rig.sweep()
    assert rig.get_job(victim).warning == f"{_AUTO_PREEMPT_WARNING_PREFIX}{due}"


def test_a_dependency_blocked_job_still_gets_the_unmatcheable_warning(rig):
    """No worker has the capability: that is true whatever the parent does, and
    the warning must keep saying so."""
    rig.worker("w1", 1)
    parent = rig.job(**_in_flight("w1", 10, 1000))
    child = rig.job(
        submitted_at=_ago(400),
        depends_on_json=f"[{parent}]",
        requires_json='{"needs": ["nowhere"]}',
    )

    rig.sweep()

    assert rig.get_job(child).warning.startswith("no matching worker")


# --- 2. a window too large for datetime ---------------------------------------


@pytest.mark.parametrize(
    "var, value",
    [
        ("JOBD_JOB_RETENTION_DAYS", "1000000"),
        ("JOBD_JOB_RETENTION_DAYS", str(10**12)),
        ("JOBD_LOG_RETENTION_DAYS", "1000000"),
        ("JOBD_ENV_SCRUB_HOURS", "1e20"),
        ("JOBD_ENV_SCRUB_HOURS", "inf"),
        ("JOBD_VERSION_DRIFT_WARN_HOURS", "1e20"),
        ("JOBD_VERSION_DRIFT_WARN_HOURS", "inf"),
    ],
)
def test_a_window_longer_than_the_calendar_prunes_and_warns_about_nothing(
    rig, monkeypatch, var, value
):
    monkeypatch.setenv(var, value)
    sweeper.check_env()  # accepted at start-up, as before
    old = _ago(400 * 86400)
    jid = rig.job(state=JobState.COMPLETED.value, finished_at=old, env_json='{"K": "secret"}')
    job_log_path(rig.logs_dir, jid).write_text("out\n")
    rig.worker("drifted", 1, version="0.0.1", version_mismatch_since=old)

    rig.sweep()  # raised OverflowError on every pass before

    # The knob under test acts on nothing; every other pass still ran (the
    # row survives either way: job retention is off by default).
    j = rig.get_job(jid)
    w = rig.get_worker("drifted")
    assert job_log_path(rig.logs_dir, jid).exists() is (var == "JOBD_LOG_RETENTION_DAYS")
    assert (j.env_json == '{"K": "***"}') is (var != "JOBD_ENV_SCRUB_HOURS")
    assert (w.version_drift_warned_at is not None) is (var != "JOBD_VERSION_DRIFT_WARN_HOURS")


def test_a_stale_threshold_longer_than_the_calendar_marks_nobody_and_reclaims_as_usual(
    rig, monkeypatch
):
    monkeypatch.setenv("JOBD_STALE_WORKER_THRESHOLD_S", str(10**15))
    sweeper.check_env()
    rig.worker("quiet", 90)  # past the default 60 s stale threshold
    rig.worker("dead", 10_000)
    orphan = rig.job(state=JobState.RUNNING.value, worker="dead", started_at=_ago(20_000))

    rig.sweep()  # raised before the phase-1 commit, so nothing was reclaimed

    assert rig.get_worker("quiet").state == "online"
    assert rig.get_worker("dead").state == "offline"
    assert rig.get_job(orphan).state == JobState.ORPHANED.value


@pytest.mark.parametrize("var", ["JOBD_ENV_SCRUB_HOURS", "JOBD_VERSION_DRIFT_WARN_HOURS"])
@pytest.mark.parametrize("nan", ["nan", "NaN", "-nan"])
def test_nan_is_refused_at_start_up_naming_the_variable(monkeypatch, var, nan):
    """`float()` reads these (the int knobs already refuse them); every sweep
    then raised ValueError at the window arithmetic."""
    monkeypatch.setenv(var, "1.5")
    sweeper.check_env()  # positive control
    monkeypatch.setenv(var, f" {nan} ")
    with pytest.raises(ValueError, match=f"^{var}='{nan}' is not a number: "):
        sweeper.check_env()


# --- 3. more rows past the cutoff than SQLite binds in one statement ----------

MANY = 33_000  # > SQLite's 32766 host-parameter limit


def _bulk_old_terminal(rig, n: int) -> list[int]:
    old = _ago(400 * 86400)
    with rig.engine.begin() as conn:
        conn.execute(
            insert(Job),
            [
                dict(
                    project="p",
                    priority=0,
                    state=JobState.COMPLETED.value,
                    cmd_json="[]",
                    cwd="/",
                    submitted_at=old,
                    finished_at=old,
                )
                for _ in range(n)
            ],
        )
        return list(conn.execute(select(Job.id).order_by(Job.id)).scalars())


def _count(rig, *where) -> int:
    with rig.engine.begin() as conn:
        return conn.execute(select(func.count()).select_from(Job).where(*where)).scalar_one()


def test_job_retention_prunes_a_backlog_larger_than_one_statement_binds(rig, monkeypatch):
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "30")
    ids = _bulk_old_terminal(rig, MANY)
    keep = rig.job(state=JobState.COMPLETED.value, finished_at=_ago(86400))
    for jid in (ids[0], ids[-1], keep):
        job_log_path(rig.logs_dir, jid).write_text("x\n")

    assert sweeper.prune_old_jobs(rig.session_local, rig.logs_dir, T) == MANY

    assert _count(rig) == 1 and rig.get_job(keep) is not None
    assert not job_log_path(rig.logs_dir, ids[0]).exists()
    assert not job_log_path(rig.logs_dir, ids[-1]).exists()
    assert job_log_path(rig.logs_dir, keep).exists()
    assert rig.events("jobs_pruned") == [_event("jobs_pruned", count=MANY, retention_days=30)]


def test_log_retention_settles_a_backlog_larger_than_one_statement_binds(rig, monkeypatch):
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", "30")
    ids = _bulk_old_terminal(rig, MANY)
    keep = rig.job(state=JobState.COMPLETED.value, finished_at=_ago(86400))
    for jid in (ids[0], ids[-1], keep):
        job_log_path(rig.logs_dir, jid).write_text("x\n")

    assert sweeper.prune_old_logs(rig.session_local, rig.logs_dir, T) == 2

    assert _count(rig, Job.log_pruned_at == T) == MANY
    assert rig.get_job(keep).log_pruned_at is None
    assert job_log_path(rig.logs_dir, keep).exists()
    # Settled, so the next pass has nothing left to look at.
    assert sweeper.prune_old_logs(rig.session_local, rig.logs_dir, T) == 0


def test_a_large_retention_backlog_does_not_starve_the_passes_after_it(rig, monkeypatch):
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "30")
    _bulk_old_terminal(rig, MANY)
    rig.worker("drifted", 1, version="0.0.1", version_mismatch_since=_ago(400 * 86400))

    rig.sweep()

    assert _count(rig) == 0
    assert rig.get_worker("drifted").version_drift_warned_at is not None


# --- branches no test reached -------------------------------------------------

IDEMPOTENT = '{"idempotent": true}'
COMPLETE = f"UPDATE jobs SET state = '{JobState.COMPLETED.value}' WHERE id = ?"


def test_log_retention_with_every_unlink_failing_stamps_and_announces_nothing(rig, monkeypatch):
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", "30")
    stuck = rig.job(state=JobState.COMPLETED.value, finished_at=_ago(400 * 86400))
    job_log_path(rig.logs_dir, stuck).mkdir()  # unlink() on a directory: OSError

    assert sweeper.prune_old_logs(rig.session_local, rig.logs_dir, T) == 0

    assert rig.get_job(stuck).log_pruned_at is None  # retried next pass
    assert rig.events("logs_pruned") == []
    # Positive control: once the obstacle is gone the same row settles.
    job_log_path(rig.logs_dir, stuck).rmdir()
    job_log_path(rig.logs_dir, stuck).write_text("x\n")
    assert sweeper.prune_old_logs(rig.session_local, rig.logs_dir, T) == 1
    assert rig.get_job(stuck).log_pruned_at == T


def test_log_retention_settles_logless_rows_without_an_event(rig, monkeypatch):
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", "30")
    never_logged = rig.job(state=JobState.FAILED.value, finished_at=_ago(400 * 86400))

    assert sweeper.prune_old_logs(rig.session_local, rig.logs_dir, T) == 0

    assert rig.get_job(never_logged).log_pruned_at == T
    assert rig.events("logs_pruned") == []


def test_wall_clock_backstop_orphans_a_job_with_no_worker_recorded(rig):
    lost = rig.job(
        state=JobState.RUNNING.value, worker=None, started_at=_ago(10_000), max_wall_s=60
    )

    rig.sweep()

    j = rig.get_job(lost)
    assert (j.state, j.termination_reason) == (
        JobState.ORPHANED.value,
        "wall_clock_exceeded",
    )
    assert rig.events("job_orphaned") == [
        _event(
            "job_orphaned",
            job_id=lost,
            project="p",
            worker=None,
            last_heartbeat=None,
            termination_reason="wall_clock_exceeded",
        )
    ]


def test_a_running_cancel_honored_with_no_children_cascades_nothing(rig):
    rig.worker("dead", 400)
    job = rig.job(
        state=JobState.RUNNING.value,
        worker="dead",
        requires_json=IDEMPOTENT,
        started_at=_ago(500),
        signal="cancel",
    )

    rig.sweep()

    assert rig.get_job(job).state == JobState.CANCELLED.value
    assert rig.events("job_cancelled") == [
        _event(
            "job_cancelled",
            job_id=job,
            project="p",
            prior_state=JobState.RUNNING.value,
            by="user",
            via="sweeper_reclaim",
        )
    ]
    assert rig.wakes == 1


def test_an_idempotent_running_job_completed_mid_sweep_is_left_alone(rig):
    rig.worker("dead", 400)
    first = rig.job(
        state=JobState.RUNNING.value, worker="dead", requires_json=IDEMPOTENT, started_at=_ago(500)
    )
    second = rig.job(
        state=JobState.RUNNING.value, worker="dead", requires_json=IDEMPOTENT, started_at=_ago(500)
    )
    hit = rig.race("jobs", {first, second}, COMPLETE)

    rig.sweep()

    assert hit == [first]
    assert rig.get_job(first).state == JobState.COMPLETED.value
    assert rig.get_job(second).state == JobState.QUEUED.value  # the loop went on
    assert rig.events("job_cancelled", "job_orphaned") == []
