"""Read a numeric JOBD_* environment variable, refusing one that is not a number.

The broker's sweep knobs and the worker's watchdog knobs each parsed their
variable with `except ValueError: <default>`, so a value written with a unit
(`JOBD_WORKER_MAX_WALL_S=4h`, `JOBD_JOB_RETENTION_DAYS=30d`) or any other typo
was replaced by the default without a word: no wall-clock cap at all, history
kept forever. A value that is set must parse; unset or blank still means the
default.
"""

from __future__ import annotations

import os
from typing import TypeVar

N = TypeVar("N", int, float)


def env_number(name: str, default: N, kind: type[N]) -> N:
    """`kind(os.environ[name])`, or `default` when it is unset or blank.

    Raises ValueError naming the variable and its value when it is set to
    something `kind` cannot parse.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return kind(raw)
    except ValueError:
        what = "a whole number" if kind is int else "a number"
        raise ValueError(
            f"{name}={raw!r} is not {what}: write the bare number (a unit, where "
            f"there is one, is in the name), or unset it for the default, {default!r}"
        ) from None
