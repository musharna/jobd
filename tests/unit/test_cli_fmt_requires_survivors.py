"""`_fmt_requires`: the `requires` row of `job submit --explain`.

The nightly mutation run (#189) left 21 of its mutants alive: `--explain`'s
tests rendered a `requires` that was null or had one field, so the order of
the parts, the separator, `gpu=false` (a set value that is falsy), the `any`
that hides arch and os, and `idempotent` were each observed by nothing. Every
case below is the whole string.
"""

from __future__ import annotations

import pytest

from job_cli.cli import _fmt_requires


@pytest.mark.parametrize(
    ("req", "shown"),
    [
        (None, "null"),
        ({}, "null"),
        # Everything at its default renders as null, not as an empty string.
        ({"gpu": None, "needs": [], "arch": "any", "os": "any", "idempotent": False}, "null"),
        ({"gpu": None, "needs": None, "arch": None, "os": None, "idempotent": None}, "null"),
        ({"gpu": True}, "gpu=true"),
        # gpu=False forbids a GPU: it is set, so it is shown.
        ({"gpu": False}, "gpu=false"),
        ({"needs": ["cuda"]}, "needs=['cuda']"),
        ({"needs": ("cuda", "cuda-24gb")}, "needs=['cuda', 'cuda-24gb']"),
        ({"arch": "arm64"}, "arch=arm64"),
        ({"arch": "any"}, "null"),
        ({"arch": ""}, "null"),
        ({"os": "darwin"}, "os=darwin"),
        ({"os": "any"}, "null"),
        ({"os": ""}, "null"),
        ({"idempotent": True}, "idempotent=true"),
        ({"idempotent": False}, "null"),
        (
            {
                "idempotent": True,
                "os": "linux",
                "arch": "x86_64",
                "needs": ["cuda"],
                "gpu": True,
            },
            "gpu=true needs=['cuda'] arch=x86_64 os=linux idempotent=true",
        ),
        (
            {"gpu": False, "needs": [], "arch": "any", "os": "windows", "idempotent": True},
            "gpu=false os=windows idempotent=true",
        ),
    ],
)
def test_each_requirement_renders_exactly(req: dict | None, shown: str) -> None:
    assert _fmt_requires(req) == shown
