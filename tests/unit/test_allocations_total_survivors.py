"""`_allocations_total`: the in-flight ads summed, a missing field as zero.

A whole-module mutation sweep of `job_worker` (#189) left 3 of its 28 mutants
alive: every test's in-flight entries carried all three fields, so a missing or
zero field counting as 1 (`or 1`) passed. Adopted jobs and older entries can
lack them.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw


def test_a_missing_or_zero_field_adds_nothing(monkeypatch):
    monkeypatch.setattr(
        jw,
        "_in_flight",
        {
            1: {"vram_gb": 4.5, "ram_gb": 2.0, "cpus": 3},
            2: {},
            3: {"vram_gb": 0, "ram_gb": None, "cpus": 0},
        },
    )
    assert jw._allocations_total() == (4.5, 2.0, 3)


def test_nothing_in_flight_is_zero(monkeypatch):
    monkeypatch.setattr(jw, "_in_flight", {})
    out = jw._allocations_total()
    assert out == (0.0, 0.0, 0)
    assert [type(x) for x in out] == [float, float, int]
