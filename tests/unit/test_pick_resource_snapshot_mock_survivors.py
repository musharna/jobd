"""`pick_resource_snapshot_mock` is the fixed snapshot tests import.

A whole-module mutation sweep of `job_worker` (#189) left 21 of its 43
mutants alive: `tests/test_worker.py` checks its keys and two values. Here the
whole dict is compared, and it is checked to be a heartbeat the broker
accepts, which is what the tests importing it rely on.
"""

from __future__ import annotations

import jobd
import jobd.worker.job_worker as jw
from jobd.models import WorkerHeartbeat


def test_the_mock_is_this_exact_snapshot_and_a_valid_heartbeat():
    snap = jw.pick_resource_snapshot_mock()
    assert snap == {
        "host": "test",
        "free_vram_gb": 30.0,
        "unregistered_vram_gb": 0.0,
        "free_ram_gb": 28.0,
        "idle_cpus": 10,
        "host_aliases": ["any"],
        "arch": "unknown",
        "os": "unknown",
        "gpu": False,
        "tags": [],
        "mount_roots": [],
        "max_concurrent": 1,
        "running": 0,
        "version": jobd.__version__,
    }
    assert WorkerHeartbeat(**snap).host == "test"
