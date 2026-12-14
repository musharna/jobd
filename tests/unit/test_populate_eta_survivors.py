"""`_populate_eta`: the eta_* fields of one job, from a per-request context.

The nightly mutation run (#189) left `jobd.broker.jobinfo.x__populate_eta`
mutants alive. Its tests went through `GET /jobs` with a cold history or a
single bucket, so the bucket key the cache is asked for, a ctest prediction
that must win over history and stop there, a clipped prediction, the exact
remaining time of a running job and the start ETA a queued job adds up from
the context's queued and running lists could change unseen.

Each case reads every eta_* field. The cache is a stand-in that answers by
bucket and records what it was asked; `queue_start_eta` and
`remaining_for_running` are the real ones.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from jobd.broker.jobinfo import _populate_eta, _to_info
from jobd.db import Job
from jobd.estimator import ColdStart, WallPrediction
from jobd.models import JobState

NOW = datetime(2026, 6, 1, 13, 0, 0, tzinfo=UTC)
NAIVE_NOW = NOW.replace(tzinfo=None)  # rows hold naive UTC, as SQLite gives it back

NO_ETA = {
    "eta_p50_s": None,
    "eta_p90_s": None,
    "eta_remaining_p50_s": None,
    "eta_remaining_p90_s": None,
    "eta_start_p50_s": None,
    "eta_basis": None,
    "eta_clipped": False,
}


@pytest.fixture(autouse=True)
def _no_ctest(monkeypatch):
    monkeypatch.delenv("JOBD_CTEST_PARSE", raising=False)


class _Cache:
    def __init__(self, preds: dict[tuple[str, str], WallPrediction | ColdStart]):
        self.preds = preds
        self.asked: list[tuple[str, str]] = []

    def get(self, project, head):
        self.asked.append((project, head))
        return self.preds[(project, head)]


def _job(
    job_id: int,
    state: str,
    cmd: list[str],
    *,
    started_s_ago: float | None = None,
    priority: int = 50,
    cwd: str = "/w",
) -> Job:
    return Job(
        id=job_id,
        project="proj",
        host_pin="any",
        priority=priority,
        state=state,
        cmd_json=json.dumps(cmd),
        cwd=cwd,
        preemptible=False,
        vram_gb=0.0,
        ram_gb=0.0,
        cpus=1,
        depends_on_any_exit=False,
        submitted_at=NAIVE_NOW - timedelta(hours=1),
        started_at=None if started_s_ago is None else NAIVE_NOW - timedelta(seconds=started_s_ago),
    )


def _eta(job: Job, cache, *, queued=(), running=()) -> dict:
    info = _to_info(job)
    ctx = {"cache": cache, "queued": list(queued), "running": list(running), "now": NOW}
    _populate_eta(info, job, ctx)
    return {k: v for k, v in info.model_dump().items() if k.startswith("eta_")}


TRAIN = ["python", "train.py", "--lr", "3"]
P_TRAIN = WallPrediction(p50_s=100.0, p90_s=200.0, n_samples=7, clipped=True)
WALL = {"eta_p50_s": 100.0, "eta_p90_s": 200.0, "eta_basis": "history-N=7", "eta_clipped": True}


def test_a_running_job_gets_its_wall_and_what_is_left_of_it():
    cache = _Cache({("proj", "python train.py"): P_TRAIN})
    job = _job(1, JobState.RUNNING.value, TRAIN, started_s_ago=30)

    assert _eta(job, cache) == {
        **NO_ETA,
        **WALL,
        "eta_remaining_p50_s": 70.0,
        "eta_remaining_p90_s": 170.0,
    }
    assert cache.asked == [("proj", "python train.py")]


def test_a_queued_job_gets_a_start_eta_from_the_context_s_queue_and_running_jobs():
    a = ["python", "a.py"]
    b = ["python", "b.py"]
    cache = _Cache(
        {
            ("proj", "python train.py"): P_TRAIN,
            ("proj", "python a.py"): WallPrediction(50.0, 90.0, 5, False),
            ("proj", "python b.py"): WallPrediction(25.0, 40.0, 5, False),
        }
    )
    target = _job(3, JobState.QUEUED.value, TRAIN)
    running = _job(1, JobState.RUNNING.value, a, started_s_ago=10)  # 40 s left
    ahead = _job(2, JobState.QUEUED.value, b, priority=60)  # 25 s

    assert _eta(target, cache, queued=[ahead, target], running=[running]) == {
        **NO_ETA,
        **WALL,
        "eta_start_p50_s": 65.0,
    }
    # Positive control: alone in the queue it starts now, and says so (0.0).
    assert _eta(target, cache, queued=[target]) == {**NO_ETA, **WALL, "eta_start_p50_s": 0.0}


def test_an_assigned_job_gets_its_wall_only():
    cache = _Cache({("proj", "python train.py"): P_TRAIN})
    job = _job(1, JobState.ASSIGNED.value, TRAIN, started_s_ago=30)

    assert _eta(job, cache) == {**NO_ETA, **WALL}


@pytest.mark.parametrize("state", [JobState.QUEUED.value, JobState.RUNNING.value])
def test_a_cold_bucket_names_its_basis_and_gives_no_figures(state):
    cache = _Cache({("proj", "python train.py"): ColdStart(n_samples=2)})
    job = _job(1, state, TRAIN, started_s_ago=30)

    assert _eta(job, cache) == {**NO_ETA, "eta_basis": "insufficient-history-N=2"}
    # Positive control: the same job with a warm bucket gets figures.
    warm = _Cache({("proj", "python train.py"): P_TRAIN})
    assert _eta(job, warm)["eta_p50_s"] == 100.0


@pytest.mark.parametrize("state", [JobState.QUEUED.value, JobState.RUNNING.value])
def test_a_ctest_prediction_wins_over_history_and_is_all_there_is(state, tmp_path, monkeypatch):
    costs = tmp_path / "build" / "Testing" / "Temporary" / "CTestCostData.txt"
    costs.parent.mkdir(parents=True)
    costs.write_text("A.x 1 1.5\nA.y 2 2.5\nB.z 3 8.0\n")
    cmd = ["ctest", "-R", "A"]
    cache = _Cache({("proj", "ctest"): P_TRAIN})
    job = _job(1, state, cmd, started_s_ago=30, cwd=str(tmp_path))

    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")
    assert _eta(job, cache, queued=[job]) == {
        **NO_ETA,
        "eta_p50_s": 4.0,
        "eta_p90_s": 4.0,
        "eta_basis": "ctest-cost-K=2",
    }
    assert cache.asked == []

    # Positive control: with the parser off, the same job is priced from history.
    monkeypatch.delenv("JOBD_CTEST_PARSE")
    assert _eta(job, cache, queued=[job])["eta_basis"] == "history-N=7"
    assert cache.asked == [("proj", "ctest")]
