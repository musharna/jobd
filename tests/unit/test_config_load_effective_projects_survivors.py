"""`load_local_projects` and `load_effective_projects`: the git baseline, the
gitignored `projects.local.yaml` beside it, and the runtime priority overlay.

The nightly mutation run (#189) left the local file's log line unread, the
"only names the local file declares" filter observed with one name, and the
collision warning read for substrings. Every result below is compared whole
and every log record by logger, level and rendered message.
"""

from __future__ import annotations

import logging

from jobd.config import ProjectDefaults, ProjectEntry, load_effective_projects, load_local_projects


def _records(caplog) -> list[tuple[str, int, str]]:
    return [(r.name, r.levelno, r.getMessage()) for r in caplog.records]


# --- load_local_projects ----------------------------------------------------


def test_a_missing_local_file_is_empty_and_silent(tmp_path, caplog):
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert load_local_projects(tmp_path / "projects.local.yaml") == {}
    assert _records(caplog) == []


def test_only_the_names_the_local_file_declares_are_returned(tmp_path, caplog):
    """`load_projects` mints a `_default` for a file that has none; the local
    file did not declare one, so it must not be returned to overwrite the
    baseline's."""
    path = tmp_path / "projects.local.yaml"
    path.write_text(
        "projects:\n"
        "  zeta: {priority: 20, roots: [/srv/zeta]}\n"
        "  alpha: {priority: 80, defaults: {max_wall_s: 60}}\n"
    )
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert load_local_projects(path) == {
            "zeta": ProjectEntry(priority=20, roots=["/srv/zeta"]),
            "alpha": ProjectEntry(priority=80, defaults=ProjectDefaults(max_wall_s=60)),
        }
    assert _records(caplog) == [
        (
            "jobd.config",
            logging.INFO,
            f"projects.local.yaml at {path} overlays alpha, zeta",
        )
    ]


def test_a_local_file_may_declare_the_default_row(tmp_path):
    path = tmp_path / "projects.local.yaml"
    path.write_text("projects:\n  _default: {priority: 12}\n")
    assert load_local_projects(path) == {"_default": ProjectEntry(priority=12)}


def test_a_local_file_with_no_projects_is_empty_and_silent(tmp_path, caplog):
    path = tmp_path / "projects.local.yaml"
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        for text in ("", "other: 1\n", "projects: {}\n"):
            path.write_text(text)
            assert load_local_projects(path) == {}
    assert _records(caplog) == []


# --- load_effective_projects ------------------------------------------------


def test_baseline_then_local_then_overlay_with_baseline_priorities_before_the_overlay(
    tmp_path, caplog
):
    base = tmp_path / "projects.yaml"
    base.write_text(
        "projects:\n"
        "  alpha: {priority: 60, defaults: {idle_timeout_s: 30}}\n"
        "  beta: {priority: 50}\n"
        "  _default: {priority: 35}\n"
    )
    (tmp_path / "projects.local.yaml").write_text(
        "projects:\n  beta: {priority: 55, roots: [/srv/beta]}\n  private: {priority: 66}\n"
    )
    overrides = tmp_path / "state" / "project-priorities.yaml"
    overrides.parent.mkdir()
    overrides.write_text("priorities:\n  alpha: 90\n  minted: 5\n")

    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        effective, baseline_priorities = load_effective_projects(base, overrides)

    assert effective == {
        "alpha": ProjectEntry(priority=90, defaults=ProjectDefaults(idle_timeout_s=30)),
        "beta": ProjectEntry(priority=55, roots=["/srv/beta"]),
        "_default": ProjectEntry(priority=35),
        "private": ProjectEntry(priority=66),
        "minted": ProjectEntry(priority=5),
    }
    # The deltas `_persist_projects` writes back are measured against this, so
    # it is taken after the local file and before the overlay.
    assert baseline_priorities == {"alpha": 60, "beta": 55, "_default": 35, "private": 66}
    assert _records(caplog) == []


def test_without_a_local_file_or_overlay_the_baseline_stands(tmp_path):
    base = tmp_path / "projects.yaml"
    base.write_text("projects:\n  alpha: {priority: 60}\n")
    effective, baseline_priorities = load_effective_projects(base, tmp_path / "none.yaml")
    assert effective == {"alpha": ProjectEntry(priority=60), "_default": ProjectEntry(priority=40)}
    assert baseline_priorities == {"alpha": 60, "_default": 40}


def test_names_that_fold_together_are_reported_whole(tmp_path, caplog):
    base = tmp_path / "projects.yaml"
    base.write_text("projects:\n  leaf-assay: {priority: 60}\n  Leaf_Assay: {priority: 50}\n")
    overrides = tmp_path / "project-priorities.yaml"
    # The overlay can mint a clash long after the baseline was reviewed.
    overrides.write_text("priorities:\n  x-y: 10\n  X_Y: 11\n")
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        load_effective_projects(base, overrides)
    assert _records(caplog) == [
        (
            "jobd.config",
            logging.WARNING,
            "projects Leaf_Assay, leaf-assay differ only by case or -/_ (fold 'leaf_assay') "
            "— submits naming any other spelling fall back to exact matching; "
            "rename or merge them",
        ),
        (
            "jobd.config",
            logging.WARNING,
            "projects X_Y, x-y differ only by case or -/_ (fold 'x_y') "
            "— submits naming any other spelling fall back to exact matching; "
            "rename or merge them",
        ),
    ]
