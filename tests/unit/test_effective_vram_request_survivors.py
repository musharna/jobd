"""`effective_vram_request_gb_from_job`: the worker-side VRAM request.

A whole-module mutation sweep of `job_worker` (#189) left 5 of its 44 mutants
alive: no test asked for under 1 GB explicitly, for a `cuda-1gb` tier, or for a
`needs` tag that ends in `gb` without being a `cuda-` tier (or is not a string
at all), so `vram > 1`, `tier_max > 1` and the tag filter's `and` were
observed by nothing. One more (`n > tier_max` to `>=`) is equivalent: on equal
values both leave `tier_max` the same.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw


def test_an_explicit_request_under_one_gigabyte_is_kept():
    assert jw.effective_vram_request_gb_from_job({"vram_gb": 0.5, "requires": {"gpu": True}}) == 0.5
    assert jw.effective_vram_request_gb_from_job({"vram_gb": 6, "requires": {"gpu": True}}) == 6.0


def test_a_one_gigabyte_tier_is_one_gigabyte_not_the_gpu_floor():
    job = {"requires": {"gpu": True, "needs": ["cuda", "cuda-1gb"]}}
    out = jw.effective_vram_request_gb_from_job(job)
    assert out == 1.0
    assert type(out) is float


def test_only_cuda_tiers_count_and_other_tags_are_ignored():
    # `disk-500gb` ends in gb and its middle parses as 500; `cuda-12` starts
    # right and ends wrong; 7 is not a string at all.
    job = {"requires": {"needs": ["disk-500gb", "cuda-12", 7, "cuda-8gb"]}}
    assert jw.effective_vram_request_gb_from_job(job) == 8.0
    assert jw.effective_vram_request_gb_from_job({"requires": {"needs": ["disk-500gb"]}}) == 0.0
