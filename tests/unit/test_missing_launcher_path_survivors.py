"""`_missing_launcher_path`: which launchers are checked, and the path named.

A whole-module mutation sweep of `job_worker` (#189) left 2 of its 28 mutants
alive: no test ran a `../` launcher (so it could go unchecked), and no
absolute launcher held a `..`, so resolving an absolute path against the cwd
and normalising it (which changes the path the refusal names) passed.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw


def test_a_parent_relative_launcher_is_checked_against_the_cwd(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    assert jw._missing_launcher_path(["../run.sh"], str(work)) == str(tmp_path / "run.sh")
    (tmp_path / "run.sh").write_text("#!/bin/sh\n")
    (tmp_path / "run.sh").chmod(0o755)
    assert jw._missing_launcher_path(["../run.sh"], str(work)) is None


def test_an_absolute_launcher_is_named_as_written(tmp_path):
    head = str(tmp_path / "bin" / ".." / "gone.sh")
    assert jw._missing_launcher_path([head], "/elsewhere") == head
    (tmp_path / "bin").mkdir()
    (tmp_path / "gone.sh").write_text("#!/bin/sh\n")
    (tmp_path / "gone.sh").chmod(0o755)
    assert jw._missing_launcher_path([head], "/elsewhere") is None
