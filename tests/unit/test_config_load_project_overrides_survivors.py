"""`load_project_overrides`: the runtime priority overlay beside the DB.

The nightly mutation run (#189) left the overlay's clamp untested at its edges,
both warnings unread, and a file with no `priorities:` key never loaded (that
file is valid and silent; one whose `priorities:` is not a map warns). Every
result below is compared whole and every log record by logger, level and
rendered message.
"""

from __future__ import annotations

import logging

from jobd.config import load_project_overrides


def _records(caplog) -> list[tuple[str, int, str]]:
    return [(r.name, r.levelno, r.getMessage()) for r in caplog.records]


def test_a_missing_file_is_an_empty_overlay(tmp_path, caplog):
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert load_project_overrides(tmp_path / "absent.yaml") == {}
    assert _records(caplog) == []


def test_priorities_are_read_coerced_and_clamped(tmp_path, caplog):
    path = tmp_path / "project-priorities.yaml"
    path.write_text(
        "priorities:\n"
        "  alpha: 50\n"
        "  low: 0\n"
        "  below: -5\n"
        "  high: 100\n"
        "  above: 101\n"
        "  quoted: '70'\n"
        "  7: 20\n"  # a YAML int key comes back as the string name
    )
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert load_project_overrides(path) == {
            "alpha": 50,
            "low": 0,
            "below": 0,
            "high": 100,
            "above": 100,
            "quoted": 70,
            "7": 20,
        }
    assert _records(caplog) == []


def test_a_non_int_priority_is_skipped_with_a_warning_and_the_rest_load(tmp_path, caplog):
    path = tmp_path / "project-priorities.yaml"
    path.write_text("priorities:\n  bad: high\n  none: null\n  good: 30\n")
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert load_project_overrides(path) == {"good": 30}
    assert _records(caplog) == [
        (
            "jobd.config",
            logging.WARNING,
            f"ignoring non-int priority override for 'bad' in {path}",
        ),
        (
            "jobd.config",
            logging.WARNING,
            f"ignoring non-int priority override for 'none' in {path}",
        ),
    ]


def test_priorities_that_are_not_a_map_are_ignored_with_a_warning(tmp_path, caplog):
    path = tmp_path / "project-priorities.yaml"
    path.write_text("priorities: [alpha, 50]\n")
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert load_project_overrides(path) == {}
    assert _records(caplog) == [
        (
            "jobd.config",
            logging.WARNING,
            f"project-priorities overlay at {path} has no `priorities:` map; ignoring",
        )
    ]
    # Positive control: a map in the same file is read.
    path.write_text("priorities: {alpha: 50}\n")
    assert load_project_overrides(path) == {"alpha": 50}


def test_a_file_without_the_key_or_empty_is_an_empty_overlay_and_silent(tmp_path, caplog):
    path = tmp_path / "project-priorities.yaml"
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        for text in ("", "other: 1\n"):
            path.write_text(text)
            assert load_project_overrides(path) == {}
    assert _records(caplog) == []
