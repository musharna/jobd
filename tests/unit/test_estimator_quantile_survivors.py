"""`_quantile`: the linear-interpolated quantile behind every p50/p90.

A local mutmut run over `jobd.estimator._quantile` (#189) left 1 of its 29
mutants alive: its tests used only q=0.5 and q=0.9, which never put `pos` on
the last element, so the clamp of `hi` to the end of the list was observed by
nothing. Each case is a value worked out by hand on binary-exact floats.
"""

from __future__ import annotations

import pytest

from jobd.estimator import _quantile


@pytest.mark.parametrize(
    ("vals", "q", "expected"),
    [
        ([], 0.5, 0.0),
        ([], 1.0, 0.0),
        ([7.0], 0.0, 7.0),
        ([7.0], 0.9, 7.0),
        ([7.0], 1.0, 7.0),
        # pos = 2 * 0.25 = 0.5 -> halfway between the first two.
        ([10.0, 20.0, 30.0], 0.25, 15.0),
        # pos = 2 * 0.75 = 1.5 -> halfway between the last two.
        ([10.0, 20.0, 30.0], 0.75, 25.0),
        # The ends of the list: no neighbour past either one.
        ([10.0, 20.0, 30.0], 0.0, 10.0),
        ([10.0, 20.0, 30.0], 1.0, 30.0),
        # pos = 4 * 0.25 = 1.0 lands on an element.
        ([1.0, 2.0, 4.0, 8.0, 16.0], 0.25, 2.0),
        # pos = 4 * 0.375 = 1.5 -> (2 + 4) / 2.
        ([1.0, 2.0, 4.0, 8.0, 16.0], 0.375, 3.0),
        # pos = 4 * 0.875 = 3.5 -> (8 + 16) / 2.
        ([1.0, 2.0, 4.0, 8.0, 16.0], 0.875, 12.0),
    ],
)
def test_each_quantile_is_the_hand_worked_value(
    vals: list[float], q: float, expected: float
) -> None:
    assert _quantile(vals, q) == expected
