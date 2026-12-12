"""`_detect_mount_roots`: the worker's own home is advertised only when no
advertised root already covers it.

A whole-module mutation sweep of `job_worker` (#189) left 5 of its 29 mutants
alive: no test had a home under a root that exists, so the coverage test
(`home == r or home.startswith(r.rstrip("/") + "/")`) could become `and`,
strip the wrong side or the wrong characters, or join with something other
than `/`, and the home was appended twice-covered with nothing noticing.

Here the candidate list is a set of directories under `tmp_path` and `HOME`
points into them; each test compares the whole list.
"""

from __future__ import annotations

import pytest

import jobd.worker.job_worker as jw


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.delenv("JOBD_WORKER_MOUNT_ROOTS", raising=False)

    def install(candidates: list[str], home: str) -> None:
        monkeypatch.setattr(jw, "_ROOT_CANDIDATES", candidates)
        monkeypatch.setenv("HOME", home)

    return install


def test_a_home_under_an_existing_root_is_not_added_again(tmp_path, host):
    (tmp_path / "home" / "me").mkdir(parents=True)
    host([str(tmp_path / "home"), str(tmp_path / "absent")], str(tmp_path / "home" / "me"))
    assert jw._detect_mount_roots() == [str(tmp_path / "home")]


def test_a_root_written_with_a_trailing_slash_still_covers_the_home(tmp_path, host):
    (tmp_path / "data" / "me").mkdir(parents=True)
    root = str(tmp_path / "data") + "/"
    host([root], str(tmp_path / "data" / "me"))
    assert jw._detect_mount_roots() == [root]


def test_a_root_whose_name_ends_in_x_covers_the_home(tmp_path, host):
    # The strip removes "/" only: not an X, which is part of the name.
    (tmp_path / "mntX" / "me").mkdir(parents=True)
    host([str(tmp_path / "mntX")], str(tmp_path / "mntX" / "me"))
    assert jw._detect_mount_roots() == [str(tmp_path / "mntX")]


def test_a_home_that_is_a_root_is_not_added_again(tmp_path, host):
    (tmp_path / "root").mkdir()
    host([str(tmp_path / "root")], str(tmp_path / "root"))
    assert jw._detect_mount_roots() == [str(tmp_path / "root")]


def test_a_home_outside_every_root_is_added_and_a_sibling_prefix_is_not_cover(tmp_path, host):
    # /x/home2 starts with the text "/x/home" but is not under it.
    (tmp_path / "home").mkdir()
    (tmp_path / "home2").mkdir()
    host([str(tmp_path / "home")], str(tmp_path / "home2"))
    assert jw._detect_mount_roots() == [str(tmp_path / "home"), str(tmp_path / "home2")]
