"""Read a numeric JOBD_* environment variable, refusing one that is not a number.

The broker's sweep knobs and the worker's watchdog knobs each parsed their
variable with `except ValueError: <default>`, so a value written with a unit
(`JOBD_WORKER_MAX_WALL_S=4h`, `JOBD_JOB_RETENTION_DAYS=30d`) or any other typo
was replaced by the default without a word: no wall-clock cap at all, history
kept forever. A value that is set must parse; unset or blank still means the
default.

`float()` also parses "nan", which is not a number either: every comparison
with it is false, so `age >= nan` never fires and a window read as NaN never
closes (JOBD_ORPHAN_SETTLE_S=nan left a worker-gone orphan unsettled forever).
It is refused like any other non-number. Infinities are numbers and pass: a
caller decides what an infinite window means.
"""

from __future__ import annotations

import math
import os
from typing import TypeVar

N = TypeVar("N", int, float)


def env_number(name: str, default: N, kind: type[N], *, refuse_nan: bool = True) -> N:
    """`kind(os.environ[name])`, or `default` when it is unset or blank.

    Raises ValueError naming the variable and its value when it is set to
    something `kind` cannot parse, or (unless `refuse_nan` is False) to NaN.
    Pass `refuse_nan=False` only from a caller that refuses NaN itself, with
    the infinities, under its own diagnosis.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = kind(raw)
    except ValueError:
        parsed = False
    else:
        parsed = not (refuse_nan and math.isnan(value))
    if not parsed:
        what = "a whole number" if kind is int else "a number"
        raise ValueError(
            f"{name}={raw!r} is not {what}: write the bare number (a unit, where "
            f"there is one, is in the name), or unset it for the default, {default!r}"
        )
    return value
