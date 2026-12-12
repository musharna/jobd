"""`_parse_roots` and `load_projects`: reading projects.yaml.

The nightly mutation run (#189) left this loader's refusals read for a
substring or for "some ValueError", its log line unread, a file with no
`projects:` key never loaded, a skipped entry never placed before a valid one,
and a declared `_default` never checked to survive the "mint one if missing"
step. Every refusal below is compared by its whole message and sits beside a
valid input that loads; every result is compared whole.
"""

from __future__ import annotations

import logging

import pytest

from jobd.config import ProjectDefaults, ProjectEntry, _parse_roots, load_projects


def _records(caplog) -> list[tuple[str, int, str]]:
    return [(r.name, r.levelno, r.getMessage()) for r in caplog.records]


# --- _parse_roots -----------------------------------------------------------


def test_roots_are_normalized_onto_one_spelling():
    assert _parse_roots(["/home/x", "//home/y", "/home/z/", "/Xenon/data", "/a/./b"], "proj") == [
        "/home/x",
        "/home/y",
        "/home/z",
        "/Xenon/data",
        "/a/b",
    ]


def test_no_roots_is_an_empty_list():
    assert _parse_roots(None, "proj") == []
    assert _parse_roots([], "proj") == []


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (
            "/home/x",
            "projects.yaml 'proj': roots must be a list of absolute paths, got str",
        ),
        (
            {"a": "/x"},
            "projects.yaml 'proj': roots must be a list of absolute paths, got dict",
        ),
        (
            ["relative/dir"],
            "projects.yaml 'proj': roots entry 'relative/dir' is not an absolute path",
        ),
        ([5], "projects.yaml 'proj': roots entry 5 is not an absolute path"),
        (["/ok", "~/x"], "projects.yaml 'proj': roots entry '~/x' is not an absolute path"),
        (
            ["/home/x/../y"],
            "projects.yaml 'proj': roots entry '/home/x/../y' contains '..'; "
            "write the directory it denotes",
        ),
        (["/"], "projects.yaml 'proj': roots entry '/' would match every job"),
        (["//"], "projects.yaml 'proj': roots entry '/' would match every job"),
    ],
)
def test_a_bad_roots_value_is_refused_with_its_reason(raw, message):
    with pytest.raises(ValueError) as exc:
        _parse_roots(raw, "proj")
    assert str(exc.value) == message
    # Positive control: a valid list in the same place is accepted.
    assert _parse_roots(["/srv/proj"], "proj") == ["/srv/proj"]


# --- load_projects ----------------------------------------------------------


def test_a_missing_file_gives_one_default_row_and_says_so(tmp_path, caplog):
    path = tmp_path / "absent.yaml"
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert load_projects(path) == {"_default": ProjectEntry(priority=40)}
    assert _records(caplog) == [
        (
            "jobd.config",
            logging.INFO,
            f"no projects.yaml found at {path}; using global defaults",
        )
    ]


def test_a_full_file_is_read_entry_by_entry(tmp_path, caplog):
    path = tmp_path / "projects.yaml"
    path.write_text(
        "projects:\n"
        "  alpha:\n"
        "    priority: 70\n"
        "    defaults: {max_wall_s: 600, host_pin: desk}\n"
        "    roots: [/srv/alpha, //srv/alpha2]\n"
        "  beta: {priority: '15'}\n"
        "  _default: {priority: 33, defaults: {idle_timeout_s: 120}}\n"
    )
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert load_projects(path) == {
            "alpha": ProjectEntry(
                priority=70,
                defaults=ProjectDefaults(max_wall_s=600, host_pin="desk"),
                roots=["/srv/alpha", "/srv/alpha2"],
            ),
            "beta": ProjectEntry(priority=15),
            # Declared, so kept as declared: the minted 40 is only for a file
            # that has none.
            "_default": ProjectEntry(priority=33, defaults=ProjectDefaults(idle_timeout_s=120)),
        }
    assert _records(caplog) == []


def test_a_file_without_a_default_row_gets_one_minted_at_forty(tmp_path):
    path = tmp_path / "projects.yaml"
    path.write_text("projects:\n  alpha: {priority: 70}\n")
    assert load_projects(path) == {
        "alpha": ProjectEntry(priority=70),
        "_default": ProjectEntry(priority=40),
    }


@pytest.mark.parametrize("text", ["", "other: 1\n", "projects: {}\n"])
def test_a_file_with_no_projects_gives_the_default_row_only(tmp_path, text):
    path = tmp_path / "projects.yaml"
    path.write_text(text)
    assert load_projects(path) == {"_default": ProjectEntry(priority=40)}


def test_entries_that_are_not_projects_are_skipped_and_later_ones_still_load(tmp_path):
    path = tmp_path / "projects.yaml"
    path.write_text(
        "projects:\n"
        "  scalar: 5\n"  # not a mapping
        "  nopriority: {defaults: {max_wall_s: 9}}\n"  # no priority, no roots
        "  alpha: {priority: 70}\n"
    )
    assert load_projects(path) == {
        "alpha": ProjectEntry(priority=70),
        "_default": ProjectEntry(priority=40),
    }


def test_roots_without_a_priority_are_refused(tmp_path):
    path = tmp_path / "projects.yaml"
    path.write_text("projects:\n  alpha: {roots: [/srv/alpha]}\n")
    with pytest.raises(ValueError) as exc:
        load_projects(path)
    assert str(exc.value) == (
        "projects.yaml 'alpha': declares roots but no priority; "
        "a project with roots must be a full entry"
    )
    # Positive control: the same entry with a priority loads.
    path.write_text("projects:\n  alpha: {priority: 1, roots: [/srv/alpha]}\n")
    assert load_projects(path)["alpha"] == ProjectEntry(priority=1, roots=["/srv/alpha"])


def test_a_bad_root_is_refused_naming_its_project(tmp_path):
    path = tmp_path / "projects.yaml"
    path.write_text("projects:\n  alpha: {priority: 1, roots: [rel]}\n")
    with pytest.raises(ValueError) as exc:
        load_projects(path)
    assert str(exc.value) == "projects.yaml 'alpha': roots entry 'rel' is not an absolute path"


def test_the_default_row_may_not_declare_roots(tmp_path):
    path = tmp_path / "projects.yaml"
    path.write_text("projects:\n  _default: {priority: 40, roots: [/srv]}\n")
    with pytest.raises(ValueError) as exc:
        load_projects(path)
    assert str(exc.value) == (
        "projects.yaml '_default': may not declare roots; it is the fallback "
        "priority row, not a project"
    )
    # Positive control: the same roots on a project, and `_default` without
    # them, both load.
    path.write_text(
        "projects:\n  _default: {priority: 40, roots: []}\n  srv: {priority: 5, roots: [/srv]}\n"
    )
    assert load_projects(path) == {
        "_default": ProjectEntry(priority=40),
        "srv": ProjectEntry(priority=5, roots=["/srv"]),
    }
