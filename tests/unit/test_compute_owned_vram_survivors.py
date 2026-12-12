"""`compute_owned_vram`: this worker's own processes' MiB, in GiB to two places.

A whole-module mutation sweep of `job_worker` (#189) left 3 of its 10 mutants,
all on the rounding, alive: every test summed whole or half gigabytes, which
round the same to two places, to three and to none. Here the sum is 1000 MiB
(0.9765625 GiB): 0.98 to two places, 0.977 to three, 1 to none.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw

PROCS = [(1, 600), (2, 400), (3, 2048)]


def test_owned_is_the_tracked_sum_to_two_places():
    out = jw.compute_owned_vram(PROCS, {1, 2})
    assert out == 0.98
    assert type(out) is float
    assert jw.compute_owned_vram(PROCS, set()) == 0.0
