"""`_in_flight_entry`: the ad a job reserves, a field it does not set as zero.

A whole-module mutation sweep of `job_worker` (#189) left 2 of its 19 mutants
alive: every test's job set `ram_gb` and `cpus`, so an unset one reserving 1
(`or 1`) passed, and a job asking for nothing would have held back a CPU and a
gigabyte of RAM for as long as it ran.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw


def test_a_job_that_sets_nothing_reserves_nothing():
    entry = jw._in_flight_entry({"id": 1})
    assert entry == {"vram_gb": 0.0, "ram_gb": 0.0, "cpus": 0}
    assert [type(v) for v in entry.values()] == [float, float, int]


def test_a_job_that_sets_each_field_reserves_it():
    job = {"id": 1, "vram_gb": 6, "ram_gb": 12, "cpus": 4}
    assert jw._in_flight_entry(job) == {"vram_gb": 6.0, "ram_gb": 12.0, "cpus": 4}
    assert jw._in_flight_entry({"id": 1, "ram_gb": None, "cpus": None}) == {
        "vram_gb": 0.0,
        "ram_gb": 0.0,
        "cpus": 0,
    }
