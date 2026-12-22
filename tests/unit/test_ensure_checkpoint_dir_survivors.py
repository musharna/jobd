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


def test_an_existing_directory_that_cannot_be_made_private_is_not_handed_over(
    tmp_path, monkeypatch, umask_022
):
    """Another user's directory: chmod is refused, so the caller must hear of it."""
    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(tmp_path / "ckpt"))
    refused: list[str] = []

    def chmod(self, mode, **kwargs):
        refused.append(str(self))
        raise PermissionError(1, "Operation not permitted", str(self))

    monkeypatch.setattr(jw.Path, "chmod", chmod)
    # Positive control: a directory this call makes needs no chmod, so a file
    # system that has none (vfat) still works.
    made = jw._ensure_checkpoint_dir(41)
    assert stat.S_IMODE(made.stat().st_mode) == 0o700
    assert refused == []

    with pytest.raises(PermissionError) as e:
        jw._ensure_checkpoint_dir(41)
    assert e.value.filename == str(made)
    assert refused == [str(made)]


def test_a_file_where_the_directory_goes_is_refused_untouched(tmp_path, monkeypatch, umask_022):
    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(tmp_path))
    blocker = tmp_path / "41"
    blocker.write_text("not a directory")
    before = stat.S_IMODE(blocker.stat().st_mode)
    with pytest.raises(FileExistsError):
        jw._ensure_checkpoint_dir(41)
    assert stat.S_IMODE(blocker.stat().st_mode) == before == 0o644
    # Positive control: the next id has nothing in its way.
    assert jw._ensure_checkpoint_dir(42).is_dir()
