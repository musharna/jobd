"""What `_persist_projects` leaves on disk, byte for byte, and where it writes first.

The nightly mutation run (#189) left 8 mutants of
`jobd.broker.projects._persist_projects` alive. tests/test_projects_yaml.py reads
the overlay back through `yaml.safe_load` (so key order is lost), always puts it
one directory below an existing one, and never looks at the temp file. So the
overlay's key order, `mkdir(parents=True)` and the temp file's name could all
change unseen.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from jobd.broker import projects
from jobd.config import ProjectEntry


def _state(overlay, baseline, current):
    return {
        "base_priorities": dict(baseline),
        "projects": {name: ProjectEntry(priority=p) for name, p in current.items()},
        "paths": {"project_overrides": overlay},
    }


def test_the_overlay_keeps_project_order_and_holds_only_the_changed_ones(tmp_path):
    overlay = tmp_path / "project-priorities.yaml"
    state = _state(
        overlay,
        baseline={"zeta": 10, "mid": 50, "alpha": 20},
        current={"zeta": 11, "mid": 50, "alpha": 21, "new": 7},
    )
    projects._persist_projects(state)
    # Insertion order, not sorted: zeta before alpha before new.
    assert overlay.read_text() == "priorities:\n  zeta: 11\n  alpha: 21\n  new: 7\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["project-priorities.yaml"]


def test_nothing_changed_writes_an_empty_mapping(tmp_path):
    overlay = tmp_path / "o.yaml"
    projects._persist_projects(_state(overlay, {"a": 1}, {"a": 1}))
    assert overlay.read_text() == "priorities: {}\n"


def test_a_state_dir_several_levels_missing_is_created(tmp_path):
    overlay = tmp_path / "a" / "b" / "c" / "project-priorities.yaml"
    projects._persist_projects(_state(overlay, {}, {"p": 3}))
    assert overlay.read_text() == "priorities:\n  p: 3\n"
    # Positive control: an existing directory is written into the same way.
    projects._persist_projects(_state(overlay, {}, {"p": 4}))
    assert overlay.read_text() == "priorities:\n  p: 4\n"


def test_it_writes_a_dot_tmp_sibling_then_renames_it_over_the_overlay(tmp_path, monkeypatch):
    overlay = tmp_path / "project-priorities.yaml"
    overlay.write_text("priorities:\n  old: 1\n")
    calls = []
    real_replace = os.replace

    def _replace(src, dst):
        calls.append((src, dst, Path(src).read_text(), Path(dst).read_text()))
        real_replace(src, dst)

    monkeypatch.setattr(projects.os, "replace", _replace)
    projects._persist_projects(_state(overlay, {}, {"p": 9}))
    assert calls == [
        (
            tmp_path / "project-priorities.yaml.tmp",
            overlay,
            "priorities:\n  p: 9\n",
            "priorities:\n  old: 1\n",
        )
    ]
    assert overlay.read_text() == "priorities:\n  p: 9\n"


def test_a_temp_file_left_by_a_crashed_write_is_consumed_by_the_next(tmp_path):
    overlay = tmp_path / "project-priorities.yaml"
    (tmp_path / "project-priorities.yaml.tmp").write_text("priorities:\n  half")
    projects._persist_projects(_state(overlay, {}, {"p": 2}))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["project-priorities.yaml"]
    assert overlay.read_text() == "priorities:\n  p: 2\n"


def test_a_failed_write_leaves_the_old_overlay_whole(tmp_path, monkeypatch):
    overlay = tmp_path / "project-priorities.yaml"
    overlay.write_text("priorities:\n  old: 1\n")

    def _boom(src, dst):
        raise OSError("disk gone")

    monkeypatch.setattr(projects.os, "replace", _boom)
    with pytest.raises(OSError, match="disk gone"):
        projects._persist_projects(_state(overlay, {}, {"p": 9}))
    assert overlay.read_text() == "priorities:\n  old: 1\n"
    # Positive control: with the rename restored the same call lands.
    monkeypatch.undo()
    projects._persist_projects(_state(overlay, {}, {"p": 9}))
    assert overlay.read_text() == "priorities:\n  p: 9\n"
