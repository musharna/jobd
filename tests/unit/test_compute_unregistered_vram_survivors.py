"""`compute_unregistered_vram`: the untracked processes' MiB, in GiB to two places.

A whole-module mutation sweep of `job_worker` (#189) left its rounding alive
(1 of 10): every test summed whole or half gigabytes, which round the same to
two places as to three. Here the sum is 1000 MiB (0.9765625 GiB): 0.98 to two
places, 0.977 to three.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw

PROCS = [(1, 600), (2, 400), (3, 2048)]


def test_unregistered_is_the_untracked_sum_to_two_places():
    out = jw.compute_unregistered_vram(PROCS, {3})
    assert out == 0.98
    assert type(out) is float
    assert jw.compute_unregistered_vram(PROCS, {1, 2, 3}) == 0.0
