"""Build this checkout's wheel for a test, with or without a network.

`uv build` resolves the build backend (`hatchling`, pyproject's
`build-system.requires`) against the package index before it builds, so the
offline CI run (guardrails.yml: an empty network namespace, PYTEST_OFFLINE=1)
failed on a DNS lookup although uv's cache already held the backend: the online
run before it built the same wheel. The wheel is therefore built with
`--offline` first, from the cached backend. Only when that fails is the index
asked. The one case that is skipped instead of failed is the offline run with
no backend in the cache, which uv names; every other failure fails the test,
with both attempts' output.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# uv's words when --offline cannot find a build requirement in its cache.
_NOT_CACHED = "was not found in the cache"


def _uv_build(out_dir: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["uv", "build", "--wheel", *flags, "-o", str(out_dir)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


def build_wheel(out_dir: Path) -> Path:
    """Build the project's wheel into `out_dir` and return its path."""
    offline = _uv_build(out_dir, "--offline")
    if offline.returncode != 0:
        if os.environ.get("PYTEST_OFFLINE") == "1" and _NOT_CACHED in offline.stderr:
            pytest.skip(
                "the build backend (hatchling) is not in uv's cache and this run has no "
                "network to fetch it; the online run builds and checks the wheel"
            )
        online = _uv_build(out_dir)
        assert online.returncode == 0, (
            f"uv build --wheel failed offline:\n{offline.stderr}\nand online:\n{online.stderr}"
        )
    (wheel,) = out_dir.glob("jobd-*.whl")
    return wheel
