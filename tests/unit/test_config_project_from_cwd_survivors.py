"""`_normalize_abs`, `_path_is_within`, `project_from_cwd`: identifying a
project by the directory a job runs in.

The nightly mutation run (#189) left the two-slash collapse, the relative-path
branch, the "same length, different path" case, and the ambiguity warning's
text unobserved. Every path below is compared whole, every log record by
logger, level and rendered message.
"""

from __future__ import annotations

import logging

import pytest

from jobd.config import ProjectEntry, _normalize_abs, _path_is_within, project_from_cwd


def _records(caplog) -> list[tuple[str, int, str]]:
    return [(r.name, r.levelno, r.getMessage()) for r in caplog.records]


# --- _normalize_abs ---------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/home/x", "/home/x"),
        ("//home/x", "/home/x"),  # POSIX keeps exactly two; Linux means one
        ("///home/x", "/home/x"),  # normpath already collapses three or more
        ("/home/x/../y/./z/", "/home/y/z"),
        ("/Xenon/data", "/Xenon/data"),  # only slashes are stripped, not letters
        ("//", "/"),
        ("a/b/../c", "a/c"),  # a relative path stays relative
        ("Xa/b", "Xa/b"),
    ],
)
def test_normalize_collapses_dotdot_and_leading_slashes(path, expected):
    assert _normalize_abs(path) == expected


# --- _path_is_within --------------------------------------------------------


@pytest.mark.parametrize(
    ("cwd", "root", "inside"),
    [
        ("/a/b", "/a/b", True),  # the root itself
        ("/a/b/c", "/a/b", True),
        ("/a/c", "/a/b", False),  # same depth, different directory
        ("/a", "/a/b", False),  # shallower than the root
        ("/a/bc", "/a/b", False),  # a name prefix is not a path prefix
        ("//a/b/c", "/a/b", True),
        ("/a/b/../c", "/a/b", False),
        ("a/b", "/a/b", False),  # a relative cwd matches no absolute root
    ],
)
def test_within_compares_normalized_components(cwd, root, inside):
    assert _path_is_within(cwd, root) is inside


# --- project_from_cwd -------------------------------------------------------


def test_default_listed_first_does_not_stop_the_search():
    """`_default` is skipped, not a stop sign: projects after it are still
    searched."""
    projects = {
        "_default": ProjectEntry(priority=40, roots=["/srv"]),
        "alpha": ProjectEntry(priority=60, roots=["/srv/alpha"]),
    }
    assert project_from_cwd(projects, "/srv/alpha/run") == ("alpha", "/srv/alpha")
    assert project_from_cwd(projects, "/srv/other") is None


def test_one_project_with_several_roots_matches_through_any_of_them():
    projects = {"alpha": ProjectEntry(priority=60, roots=["/a", "/b/c"])}
    assert project_from_cwd(projects, "/b/c/d") == ("alpha", "/b/c")
    assert project_from_cwd(projects, "/a") == ("alpha", "/a")


def test_a_single_match_yields_it_and_logs_nothing(caplog):
    projects = {"alpha": ProjectEntry(priority=60, roots=["/a/b"])}
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert project_from_cwd(projects, "/a/b/c") == ("alpha", "/a/b")
    assert _records(caplog) == []


def test_two_projects_at_the_deepest_level_yield_none_and_say_which(caplog):
    projects = {
        "zeta": ProjectEntry(priority=60, roots=["/w/shared"]),
        "alpha": ProjectEntry(priority=60, roots=["/w/shared"]),
        "outer": ProjectEntry(priority=60, roots=["/w"]),
    }
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert project_from_cwd(projects, "/w/shared/x") is None
    assert _records(caplog) == [
        (
            "jobd.config",
            logging.WARNING,
            "cwd '/w/shared/x' is claimed by more than one project (alpha, zeta) — "
            "no cwd identity applied; narrow their roots or merge the projects",
        )
    ]
    # Positive control: the shallower, unambiguous root still answers for a
    # cwd the two do not share.
    assert project_from_cwd(projects, "/w/other") == ("outer", "/w")
