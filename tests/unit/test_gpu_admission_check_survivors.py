"""`gpu_admission_check`: the live VRAM gate's whole answer, field by field.

A whole-module mutation sweep of `job_worker` (#189) left 13 of its 48
mutants alive: `tests/test_worker.py` reads `blocked` and one or two other
fields, so the early answer for a job that needs under 1 GB or a host without
NVML (its key names and zeros), a foreign holder with 0 or 1 MiB, the
rounding of the foreign total, and `blocked` when free equals required were
observed by nothing.

Here NVML's two readings are scripted and each answer is compared whole.
"""

from __future__ import annotations

import pytest

import jobd.worker.job_worker as jw


@pytest.fixture
def gpu(monkeypatch):
    def install(*, free: float, procs: list[tuple[int, int]], ok: bool = True) -> None:
        monkeypatch.setattr(jw, "_nvml_ok", lambda: ok)
        monkeypatch.setattr(jw, "nvidia_free_vram_gb", lambda: free)
        monkeypatch.setattr(jw, "nvidia_processes", lambda: list(procs))

    return install


def test_a_job_needing_nothing_is_never_blocked_and_reads_nothing(gpu, monkeypatch):
    gpu(free=0.0, procs=[(9, 4096)])
    unread = {"free": 0, "procs": 0}
    monkeypatch.setattr(jw, "nvidia_free_vram_gb", lambda: unread.__setitem__("free", 1))
    monkeypatch.setattr(jw, "nvidia_processes", lambda: unread.__setitem__("procs", 1))

    assert jw.gpu_admission_check(0, set()) == {
        "blocked": False,
        "required_gb": 0.0,
        "free_gb": 0.0,
        "foreign_pids": [],
        "foreign_vram_gb": 0.0,
    }
    assert unread == {"free": 0, "procs": 0}


def test_a_host_without_nvml_is_never_blocked(gpu):
    gpu(free=0.0, procs=[(9, 4096)], ok=False)
    answer = jw.gpu_admission_check(8, set())
    assert answer == {
        "blocked": False,
        "required_gb": 8.0,
        "free_gb": 0.0,
        "foreign_pids": [],
        "foreign_vram_gb": 0.0,
    }
    assert type(answer["required_gb"]) is float


def test_half_a_gigabyte_is_still_checked(gpu):
    # Under 1 GB is a GPU job too: only a request of 0 or less skips the gate.
    gpu(free=0.25, procs=[])
    assert jw.gpu_admission_check(0.5, set()) == {
        "blocked": True,
        "required_gb": 0.5,
        "free_gb": 0.25,
        "foreign_pids": [],
        "foreign_vram_gb": 0.0,
    }


def test_free_equal_to_required_is_admitted_and_a_hair_less_is_not(gpu):
    gpu(free=8.0, procs=[])
    assert jw.gpu_admission_check(8, set())["blocked"] is False
    gpu(free=7.99, procs=[])
    assert jw.gpu_admission_check(8, set())["blocked"] is True


def test_foreign_holders_are_untracked_pids_holding_memory_rounded_to_two_places(gpu):
    # 1000 MiB is 0.9765625 GiB: 0.98 to two places, 0.977 to three, 1 to none.
    # 1 MiB counts; 0 MiB (a context that holds nothing yet) does not; a
    # tracked pid is this worker's own.
    gpu(free=20.0, procs=[(30, 999), (10, 0), (20, 1), (40, 5000)])
    assert jw.gpu_admission_check(4, {40}) == {
        "blocked": False,
        "required_gb": 4.0,
        "free_gb": 20.0,
        "foreign_pids": [20, 30],
        "foreign_vram_gb": 0.98,
    }


def test_the_foreign_total_keeps_its_fraction(gpu):
    gpu(free=1.0, procs=[(5, 1536)])
    answer = jw.gpu_admission_check(2, set())
    assert answer["foreign_vram_gb"] == 1.5
    assert type(answer["foreign_vram_gb"]) is float
