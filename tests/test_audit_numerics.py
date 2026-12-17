"""Numerics audit: float precision, rounding, overflow, unit conversion and
accumulation order in jobd's numeric code paths.

Each test asserts exact values and carries its own positive control. A test
marked ``xfail(strict=True)`` reproduces a defect that is still in the source
(this audit is test-only: other open PRs touch every module). Every such
marker names in ``raises=`` the one exception the defect produces, either the
crash itself or ``NumericBug``, which a test raises when it observes the wrong
value. A positive control that fails raises AssertionError, which no marker
lists, so it reports as a failure rather than as the expected bug. When a
defect is fixed its test XPASSes, strict turns that into a failure, and the
marker comes off.
"""

from __future__ import annotations

import logging
import math
import sys
import threading
import types
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, insert, select

from job_cli.cli import _fmt_duration_short, _fmt_seconds
from jobd.broker import sweeper
from jobd.config import load_project_overrides, load_projects
from jobd.ctest_eta import predict_ctest
from jobd.db import Job, Worker
from jobd.estimator import (
    ColdStart,
    WallPrediction,
    _PredictCache,
    _quantile,
    queue_start_eta,
    remaining_for_running,
)
from jobd.matcher import (
    WorkerSnapshot,
    _vram_request_gb,
    explain_skip,
    fits_on_worker,
)
from jobd.models import JobRequires, JobState
from jobd.worker import capabilities
from jobd.worker import job_worker as jw


class NumericBug(Exception):
    """A test saw the wrong number (or a crash turned into one) it reproduces."""


# --------------------------------------------------------------------------
# estimator: quantiles, remaining time, queue-start sum
# --------------------------------------------------------------------------


def test_quantile_interpolates_linearly_with_exact_values():
    # Positions that land on an element return it; between two they mix.
    tens = [float(i * 10) for i in range(11)]  # 0..100
    assert _quantile(tens, 0.5) == 50.0
    assert _quantile(tens, 0.9) == 90.0
    assert _quantile([10.0, 20.0], 0.5) == 15.0
    assert _quantile([10.0, 20.0], 0.75) == 17.5
    assert _quantile([1.0, 2.0, 4.0], 0.5) == 2.0
    # The two edges the function handles on its own.
    assert _quantile([], 0.9) == 0.0
    assert _quantile([42.5], 0.9) == 42.5
    # A constant history has that constant as every quantile, not a value one
    # ulp off it (the lerp a*(1-f) + b*f can drift when a == b).
    for n in range(2, 51):
        for x in (0.1, 7.77, 3600.0):
            assert _quantile([x] * n, 0.9) == x
            assert _quantile([x] * n, 0.5) == x


def _pred(p50: float, p90: float) -> WallPrediction:
    return WallPrediction(p50_s=p50, p90_s=p90, n_samples=5, clipped=False)


def test_remaining_for_running_reads_a_naive_start_as_utc_and_floors_at_zero():
    pred = _pred(600.0, 900.0)
    now = datetime(2026, 1, 1, 10, 5, tzinfo=UTC)
    # SQLite hands back naive UTC; the same instant written with an offset
    # must give the same answer, which only holds if naive is read as UTC.
    naive = Job(started_at=datetime(2026, 1, 1, 10, 0))
    offset = Job(started_at=datetime(2026, 1, 1, 15, 0, tzinfo=timezone(timedelta(hours=5))))
    assert remaining_for_running(naive, pred, now) == (300.0, 600.0)
    assert remaining_for_running(offset, pred, now) == (300.0, 600.0)
    # Past p50 but not p90: p50 floors at exactly 0.0, p90 keeps counting.
    assert remaining_for_running(naive, pred, now + timedelta(seconds=400)) == (0.0, 200.0)
    # Past both.
    assert remaining_for_running(naive, pred, now + timedelta(hours=1)) == (0.0, 0.0)
    # Not started: the whole prediction.
    assert remaining_for_running(Job(started_at=None), pred, now) == (600.0, 900.0)


def _job(id_: int, *, state: str, priority: int = 50, host_pin: str = "any", **kw) -> Job:
    return Job(
        id=id_,
        state=state,
        priority=priority,
        host_pin=host_pin,
        project=kw.pop("project", "p"),
        cmd_json=kw.pop("cmd_json", '["python", "train.py"]'),
        **kw,
    )


def test_queue_start_eta_sums_exactly_the_work_ahead_in_the_same_pool():
    now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    cache = _PredictCache(
        session=None,  # every key is pre-filled, so the session is never read
        cache={
            ("p", "python train.py"): _pred(600.0, 900.0),
            ("cold", "python train.py"): ColdStart(n_samples=1),
        },
    )
    target = _job(10, state=JobState.QUEUED.value, priority=50, host_pin="box")
    # Positive control: nothing ahead starts now.
    assert queue_start_eta(target, [target], [], cache, now) == 0.0

    running = [
        # 100 s into a 600 s p50: 500 s left.
        _job(1, state="running", started_at=datetime(2026, 1, 1, 11, 58, 20)),
        # Pinned elsewhere: another pool.
        _job(2, state="running", host_pin="other", started_at=datetime(2026, 1, 1, 11, 59)),
        # No prediction: not counted.
        _job(3, state="running", project="cold", started_at=datetime(2026, 1, 1, 11, 59)),
    ]
    queued = [
        target,
        _job(12, state="queued", priority=60),  # higher priority, later id: ahead
        _job(5, state="queued", priority=50),  # same priority, earlier id: ahead
        _job(11, state="queued", priority=50),  # same priority, later id: behind
        _job(4, state="queued", priority=40),  # lower priority: behind
        _job(6, state="queued", priority=90, host_pin="other"),  # other pool
    ]
    assert queue_start_eta(target, queued, running, cache, now) == 500.0 + 600.0 + 600.0
    # Not queued: no start ETA at all.
    running_target = _job(10, state="running", host_pin="box")
    assert queue_start_eta(running_target, queued, running, cache, now) is None


# --------------------------------------------------------------------------
# ctest cost-data ETA
# --------------------------------------------------------------------------


def _cost_dir(root: Path, body: str) -> Path:
    d = root / "build" / "Testing" / "Temporary"
    d.mkdir(parents=True)
    (d / "CTestCostData.txt").write_text(body)
    return root


_FINITE_COSTS = (
    "alpha_one 3 12.5\nalpha_two 2 7.25\nalpha_zero 0 100\nbeta 1 1.125\n---\nalpha_one\n"
)


def test_ctest_cost_sum_is_exact_over_matching_rows_with_runs(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")
    cwd = _cost_dir(tmp_path / "w", _FINITE_COSTS)
    pred = predict_ctest(["ctest", "-R", "alpha"], str(cwd))
    assert pred is not None
    assert (pred.sum_cost_s, pred.n_tests, pred.basis) == (19.75, 2, "ctest-cost-K=2")
    # Control: a regex that matches only the never-run row yields no estimate.
    assert predict_ctest(["ctest", "-R", "alpha_zero"], str(cwd)) is None


@pytest.mark.xfail(
    strict=True,
    raises=NumericBug,
    reason="ctest_eta._parse_cost_file reads nan/inf costs with float(), so the ETA sum is not finite",
)
@pytest.mark.parametrize("token", ["nan", "inf", "1e999"])
def test_ctest_cost_file_with_a_non_finite_cost_gives_a_finite_eta_or_none(
    monkeypatch, tmp_path, token
):
    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")
    good = predict_ctest(["ctest", "-R", "alpha"], str(_cost_dir(tmp_path / "ok", _FINITE_COSTS)))
    assert good is not None and good.sum_cost_s == 19.75

    cwd = _cost_dir(tmp_path / "bad", f"alpha_one 3 12.5\nalpha_bad 4 {token}\n")
    pred = predict_ctest(["ctest", "-R", "alpha"], str(cwd))
    if pred is not None and not math.isfinite(pred.sum_cost_s):
        raise NumericBug(f"cost {token!r} gave sum_cost_s={pred.sum_cost_s!r}")


@pytest.mark.xfail(
    strict=True,
    raises=NumericBug,
    reason="a nan cost in CTestCostData.txt: /submit stores the job, then answers 500 serializing the ETA",
)
def test_a_nan_ctest_cost_does_not_turn_a_stored_submit_into_a_500(app, monkeypatch, tmp_path):
    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")
    client = TestClient(app, raise_server_exceptions=False)
    ok_cwd = _cost_dir(tmp_path / "ok", _FINITE_COSTS)
    r = client.post(
        "/submit",
        json={"cmd": ["ctest", "-R", "alpha"], "cwd": str(ok_cwd), "project": "project-a"},
    )
    assert r.status_code == 200, r.text
    assert (r.json()["eta_p50_s"], r.json()["eta_basis"]) == (19.75, "ctest-cost-K=2")
    assert client.get("/jobs").status_code == 200

    bad_cwd = _cost_dir(tmp_path / "bad", "alpha_bad 4 nan\n")
    r = client.post(
        "/submit",
        json={"cmd": ["ctest", "-R", "alpha"], "cwd": str(bad_cwd), "project": "project-a"},
    )
    with app.state.engine.begin() as conn:
        stored = conn.execute(select(func.count()).select_from(Job)).scalar_one()
    # The read routes declare response_model, whose serializer writes the NaN
    # as null, so they answer; /submit has response_model=None and does not.
    assert client.get("/jobs").status_code == 200
    if r.status_code != 200:
        raise NumericBug(f"/submit answered {r.status_code} after storing the job ({stored} rows)")


# --------------------------------------------------------------------------
# matcher: the resource floor's boundary
# --------------------------------------------------------------------------


def _worker(free_vram: float, free_ram: float) -> WorkerSnapshot:
    return WorkerSnapshot(
        host="h",
        host_aliases=[],
        free_vram_gb=free_vram,
        unregistered_vram_gb=0.0,
        free_ram_gb=free_ram,
        idle_cpus=4,
        gpu=True,
    )


def _queued(*, vram: float = 0.0, ram: float = 0.0) -> Job:
    return Job(
        id=1,
        priority=50,
        submitted_at=datetime(2026, 1, 1),
        host_pin="any",
        vram_gb=vram,
        ram_gb=ram,
        cpus=1,
        requires_json="{}",
    )


def test_matcher_floor_admits_a_request_equal_to_free_minus_margin_in_binary_exact_values():
    # 4.5 - 1.0 is exact in binary, so this is the boundary the `>` compares.
    w = _worker(4.5, 4.5)
    assert fits_on_worker(_queued(vram=3.5), w)
    assert fits_on_worker(_queued(ram=3.5), w)
    assert explain_skip([_queued(vram=3.5), _queued(ram=3.5)], w) == []
    assert not fits_on_worker(_queued(vram=3.51), w)
    assert not fits_on_worker(_queued(ram=3.51), w)
    assert explain_skip([_queued(vram=3.51)], w) == [(1, "vram")]
    assert explain_skip([_queued(ram=3.51)], w) == [(1, "ram")]


@pytest.mark.xfail(
    strict=True,
    raises=NumericBug,
    reason="matcher compares request > free - 1.0 in binary floats; 4.35 - 1.0 < 3.35 refuses the boundary",
)
@pytest.mark.parametrize("resource", ["vram", "ram"])
def test_matcher_floor_admits_the_same_boundary_for_two_decimal_readings(resource):
    # Control: the exact-binary boundary fits.
    assert fits_on_worker(_queued(**{resource: 3.5}), _worker(4.5, 4.5))
    # Workers report free memory rounded to 2 dp, so 4.35 GB free and a
    # 3.35 GB request is the same boundary, one ulp off in binary.
    if not fits_on_worker(_queued(**{resource: 3.35}), _worker(4.35, 4.35)):
        reason = explain_skip([_queued(**{resource: 3.35})], _worker(4.35, 4.35))
        raise NumericBug(f"3.35 GB refused on 4.35 GB free: {reason}")


def test_vram_request_resolution_is_the_same_on_the_matcher_and_the_worker():
    cases = [
        (0.0, [], None, 0.0),
        (0.0, [], True, 2.0),
        (5.5, ["cuda-24gb"], True, 5.5),
        (0.0, ["cuda-8gb", "cuda-24gb", "cuda-12gb"], None, 24.0),
        (0.0, ["cuda-gb", "cuda-xgb", "cuda"], True, 2.0),  # unparsable tiers skipped
        (0.0, ["cuda-08gb"], None, 8.0),
        (0.0, ["cuda-١٢gb"], None, 12.0),  # Arabic-Indic 12: int() reads it
    ]
    for vram, needs, gpu, expected in cases:
        req = JobRequires(needs=needs, gpu=gpu)
        job = {"vram_gb": vram, "requires": {"needs": needs, "gpu": gpu}}
        assert _vram_request_gb(vram, req) == expected, (vram, needs, gpu)
        assert jw.effective_vram_request_gb_from_job(job) == expected, (vram, needs, gpu)


# --------------------------------------------------------------------------
# worker: MiB -> GB conversions and the VRAM tier
# --------------------------------------------------------------------------


def test_mib_to_gb_conversions_are_exact_to_two_places():
    procs = [(1, 1536), (2, 523), (3, 100)]
    assert jw.compute_unregistered_vram(procs, {3}) == 2.01  # 2059/1024 = 2.0107
    assert jw.compute_owned_vram(procs, {3}) == 0.1  # 100/1024 = 0.0977 -> 0.1
    assert jw.compute_owned_vram(procs, {1}) == 1.5
    assert jw.compute_owned_vram(procs, set()) == 0.0
    assert jw.compute_unregistered_vram(procs, {1, 2, 3}) == 0.0

    with jw._vram_peaks_lock:
        jw._vram_peaks[9101] = jw._VramPeak(peak_mib=1536)
        jw._vram_peaks[9102] = jw._VramPeak(peak_mib=2048, card=True)
        jw._vram_peaks[9103] = jw._VramPeak(peak_mib=2048, void="shared card")
    assert jw._vram_peak_end(9101) == {"peak_vram_gb": 1.5, "peak_vram_method": "process"}
    assert jw._vram_peak_end(9102) == {"peak_vram_gb": 2.0, "peak_vram_method": "card"}
    assert jw._vram_peak_end(9103) == {}
    assert jw._vram_peak_end(9101) == {}  # already ended


def _fake_pynvml(totals_bytes: list[int]) -> types.ModuleType:
    mod = types.ModuleType("pynvml")
    mod.nvmlInit = lambda: None  # type: ignore[attr-defined]
    mod.nvmlShutdown = lambda: None  # type: ignore[attr-defined]
    mod.nvmlDeviceGetCount = lambda: len(totals_bytes)  # type: ignore[attr-defined]
    mod.nvmlDeviceGetHandleByIndex = lambda i: i  # type: ignore[attr-defined]
    mod.nvmlDeviceGetMemoryInfo = lambda h: types.SimpleNamespace(total=totals_bytes[h])  # type: ignore[attr-defined]
    return mod


def test_vram_tier_rounds_total_gib_to_nearest_and_advertises_each_tier_met(monkeypatch):
    gib = 1024**3
    # A 12 GB card the driver reports as 11.6 GiB rounds up into its class.
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml([int(7.5 * gib), int(11.6 * gib)]))
    assert capabilities._max_cuda_vram_gb() == 12
    assert capabilities._cuda_tier_tags(12) == ["cuda-8gb", "cuda-12gb"]
    # Control: 11.4 GiB rounds down and stays below cuda-12gb.
    monkeypatch.setitem(sys.modules, "pynvml", _fake_pynvml([int(11.4 * gib)]))
    assert capabilities._max_cuda_vram_gb() == 11
    assert capabilities._cuda_tier_tags(11) == ["cuda-8gb"]
    assert capabilities._cuda_tier_tags(7) == []
    assert capabilities._cuda_tier_tags(32) == [f"cuda-{t}gb" for t in (8, 12, 16, 24, 32)]


# --------------------------------------------------------------------------
# CLI duration rendering
# --------------------------------------------------------------------------


def test_duration_rendering_boundaries_are_exact():
    expected = {
        -3: "0s",
        0.5: "0s",  # round-half-even
        1.5: "2s",
        59.4: "59s",
        59.5: "1m",
        3599.4: "59m",
        3599.5: "1h00m",
        3600: "1h00m",
        86399: "23h59m",
        86399.5: "1d0h",
        90061: "1d1h",
    }
    for s, text in expected.items():
        assert _fmt_duration_short(s) == text, s
    assert _fmt_duration_short(None) is None
    assert _fmt_seconds(3725) == "3725 (1h2m5s)"
    assert _fmt_seconds(None) == "null"


# --------------------------------------------------------------------------
# numeric knobs that pass the start-up check and then fail at use
# --------------------------------------------------------------------------


def _start_check_refuses(check, name: str) -> bool:
    """True when the start-up check refuses the value by naming the variable:
    the fix that makes the later use unreachable."""
    try:
        check()
    except ValueError as e:
        assert name in str(e), str(e)
        return True
    return False


@pytest.mark.parametrize("value", ["nan", "inf"])
def test_env_scrub_hours_that_boot_accepts_does_not_fail_the_scrub(client, monkeypatch, value):
    monkeypatch.setenv("JOBD_ENV_SCRUB_HOURS", "1.5")
    assert client.app.state.scrub_terminal_env() == 0
    monkeypatch.setenv("JOBD_ENV_SCRUB_HOURS", value)
    if _start_check_refuses(sweeper.check_env, "JOBD_ENV_SCRUB_HOURS"):
        return
    client.app.state.scrub_terminal_env()


def test_version_drift_hours_that_boot_accepts_does_not_fail_the_drift_check(client, monkeypatch):
    with client.app.state.engine.begin() as conn:
        conn.execute(
            insert(Worker).values(
                host="old-box",
                last_heartbeat=datetime.now(UTC).replace(tzinfo=None),
                state="online",
                version="0.0.1",
            )
        )
    t0 = datetime(2026, 1, 1)
    monkeypatch.setenv("JOBD_VERSION_DRIFT_WARN_HOURS", "2")
    assert client.app.state.warn_version_drift(t0) == 0  # stamps the episode
    assert client.app.state.warn_version_drift(t0 + timedelta(hours=1)) == 0
    monkeypatch.setenv("JOBD_VERSION_DRIFT_WARN_HOURS", "nan")
    if _start_check_refuses(sweeper.check_env, "JOBD_VERSION_DRIFT_WARN_HOURS"):
        return
    client.app.state.warn_version_drift(t0 + timedelta(hours=3))


@pytest.mark.parametrize(
    ("name", "value", "control"),
    [
        ("JOBD_JOB_RETENTION_DAYS", "1000000", "36500"),
        ("JOBD_LOG_RETENTION_DAYS", "1000000", "36500"),
        ("JOBD_ENV_SCRUB_HOURS", "1e9", "876000"),
        ("JOBD_STALE_WORKER_THRESHOLD_S", "1000000000000", "3153600000"),
    ],
)
def test_a_sweep_knob_that_boot_accepts_does_not_fail_the_sweep(
    client, monkeypatch, name, value, control
):
    # Control: a century, in the knob's unit, sweeps cleanly.
    monkeypatch.setenv(name, control)
    client.app.state.sweep_once()
    monkeypatch.setenv(name, value)
    if _start_check_refuses(sweeper.check_env, name):
        return
    client.app.state.sweep_once()


@pytest.mark.xfail(
    strict=True,
    raises=OverflowError,
    reason="JOBD_WORKER_DRAIN_GRACE_S=inf (or > threading.TIMEOUT_MAX, ~9.2e9) passes the start-up check, then Thread.join on a live job thread overflows at shutdown",
)
@pytest.mark.parametrize("value", ["inf", "1e10"])
def test_drain_grace_that_start_up_accepts_does_not_fail_the_drain(monkeypatch, value):
    # A drain joins job threads that are still running: that is its job. Before
    # 3.13 a join on a thread that has already ended returns before reading the
    # timeout at all, so the thread here is held alive until after the join
    # starts. The timer only bounds a join that accepts the value: nothing
    # releases the thread sooner, so it is alive whenever the join begins.
    release = threading.Event()
    job = threading.Thread(target=release.wait, daemon=True)
    job.start()
    try:
        # Control: a finite grace honours its deadline and abandons the
        # still-running thread.
        monkeypatch.setenv("JOBD_WORKER_DRAIN_GRACE_S", "0.25")
        assert jw._drain_grace_s() == 0.25
        summary = jw.drain_in_flight([job], grace_s=jw._drain_grace_s(), join_margin_s=0.0)
        assert summary["aborted"] == 1
        assert job.is_alive()

        monkeypatch.setenv("JOBD_WORKER_DRAIN_GRACE_S", value)
        if _start_check_refuses(jw._drain_grace_s, "JOBD_WORKER_DRAIN_GRACE_S"):
            return
        timer = threading.Timer(1.0, release.set)
        timer.start()
        try:
            summary = jw.drain_in_flight([job], grace_s=jw._drain_grace_s(), join_margin_s=0.0)
        finally:
            timer.cancel()
        assert summary["aborted"] == 0
    finally:
        release.set()
        job.join(5)
        jw._drain_event.clear()


# --------------------------------------------------------------------------
# config: priorities
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=OverflowError,
    reason="load_project_overrides catches TypeError/ValueError but int(.inf) raises OverflowError: broker boot fails",
)
def test_priority_overlay_ignores_an_infinite_priority_like_any_other_non_int(tmp_path):
    path = tmp_path / "project-priorities.yaml"
    path.write_text("priorities:\n  hi: 150\n  lo: -5\n  word: abc\n  nan: .nan\n  ok: 42\n")
    assert load_project_overrides(path) == {"hi": 100, "lo": 0, "ok": 42}
    path.write_text("priorities:\n  ok: 42\n  inf: .inf\n")
    assert load_project_overrides(path) == {"ok": 42}


@pytest.mark.xfail(
    strict=True,
    raises=NumericBug,
    reason="projects.yaml top-level priority 7.9 is truncated to 7 by int() with no warning",
)
def test_a_fractional_project_priority_is_not_truncated_silently(tmp_path, caplog):
    path = tmp_path / "projects.yaml"
    # Control: the same value under defaults: is refused with a warning, and a
    # whole number loads as itself.
    path.write_text("projects:\n  a: {priority: 55, defaults: {priority: 7.9}}\n")
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        projects = load_projects(path)
    assert projects["a"].priority == 55
    assert projects["a"].defaults.priority is None
    assert "defaults.priority=7.9" in caplog.text

    caplog.clear()
    path.write_text("projects:\n  a: {priority: 7.9}\n")
    try:
        with caplog.at_level(logging.WARNING, logger="jobd.config"):
            projects = load_projects(path)
    except ValueError:
        return  # refused, naming the value: acceptable
    if projects["a"].priority == 7 and "7.9" not in caplog.text:
        raise NumericBug("priority 7.9 loaded as 7 with no warning")
