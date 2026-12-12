"""`_ensure_checkpoint_dir`: a job's checkpoint directory is private (0700).

A whole-module mutation sweep of `job_worker` (#189) left 2 of its 38 mutants
alive: the tests read where the directory was made, never its mode, so
dropping `mode=0o700` (0755 under the usual umask: every local user can read
a job's checkpoints) or setting 0701 passed. Here the umask is pinned and the
mode read back from the filesystem.
"""

from __future__ import annotations

import os
import stat

import pytest

import jobd.worker.job_worker as jw


@pytest.fixture
def umask_022():
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


def test_the_directory_is_made_owner_only_and_an_existing_one_is_kept(
    tmp_path, monkeypatch, umask_022
):
    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(tmp_path / "ckpt"))
    made = jw._ensure_checkpoint_dir(41)
    assert made == tmp_path / "ckpt" / "41"
    assert stat.S_IMODE(made.stat().st_mode) == 0o700
    (made / "step-1.pt").write_bytes(b"state")

    assert jw._ensure_checkpoint_dir(41) == made
    assert (made / "step-1.pt").read_bytes() == b"state"
