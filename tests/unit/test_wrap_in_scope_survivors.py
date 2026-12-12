"""`_wrap_in_scope`: a scope's memory limits come from the worker's environment.

A whole-module mutation sweep of `job_worker` (#189) left 4 of its 44 mutants
alive: no test set `JOBD_WORKER_MEM_MAX` or `JOBD_WORKER_SWAP_MAX`, so reading
any other name (which always yields the 14G/4G defaults) passed. Here the
whole argv is compared with each set and with neither.
"""

from __future__ import annotations

from types import SimpleNamespace

import jobd.worker.job_worker as jw


def _argv(scope: str, mem: str, swap: str) -> list[str]:
    return [
        "/usr/bin/systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--same-dir",
        f"--unit={scope}",
        "-p",
        f"MemoryMax={mem}",
        "-p",
        f"MemorySwapMax={swap}",
        "--",
        "python",
        "train.py",
    ]


def test_the_limits_are_the_environments_else_14g_and_4g(monkeypatch):
    # jw's own name for the module, not shutil.which itself (process-wide).
    monkeypatch.setattr(jw, "shutil", SimpleNamespace(which=lambda name: f"/usr/bin/{name}"))
    monkeypatch.delenv("JOBD_WORKER_MEM_MAX", raising=False)
    monkeypatch.delenv("JOBD_WORKER_SWAP_MAX", raising=False)
    scope = jw.scope_unit_name(9)

    assert jw._wrap_in_scope(["python", "train.py"], {}, 9) == (_argv(scope, "14G", "4G"), scope)

    monkeypatch.setenv("JOBD_WORKER_MEM_MAX", "30G")
    monkeypatch.setenv("JOBD_WORKER_SWAP_MAX", "0")
    assert jw._wrap_in_scope(["python", "train.py"], {}, 9) == (_argv(scope, "30G", "0"), scope)
