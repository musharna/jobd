"""`project_key`, `canonical_project_name`, `project_key_collisions`: the
spelling-insensitive matching of project names.

The nightly mutation run (#189) left the warnings of the two ambiguity branches
read for a substring only, `_default` excluded from the fold by tests that
never typed a name folding onto it, and the collision table never compared
whole. Every result below is compared whole, every log record by logger,
level and rendered message.
"""

from __future__ import annotations

import logging

import pytest

from jobd.config import (
    ProjectEntry,
    canonical_project_name,
    project_key,
    project_key_collisions,
)


def _records(caplog) -> list[tuple[str, int, str]]:
    return [(r.name, r.levelno, r.getMessage()) for r in caplog.records]


def _table(*names: str) -> dict[str, ProjectEntry]:
    return {n: ProjectEntry(priority=50) for n in names}


# --- project_key ------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("Leaf-Assay", "leaf_assay"),
        ("leaf_assay", "leaf_assay"),
        ("A-B-C", "a_b_c"),  # every hyphen, not only the first
        ("Straße", "strasse"),  # casefold, not lower
        ("plain", "plain"),
    ],
)
def test_the_key_is_casefolded_with_hyphens_as_underscores(name, key):
    assert project_key(name) == key


# --- canonical_project_name -------------------------------------------------


def test_an_exact_hit_is_returned_as_typed():
    assert canonical_project_name(_table("_default", "Alpha", "beta"), "Alpha") == "Alpha"


def test_a_name_folding_onto_one_registered_project_takes_its_spelling(caplog):
    projects = _table("_default", "alpha-one", "beta")
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert canonical_project_name(projects, "ALPHA_ONE") == "alpha-one"
        assert canonical_project_name(projects, "Beta") == "beta"
    assert _records(caplog) == []


def test_a_name_folding_onto_nothing_is_returned_unchanged(caplog):
    projects = _table("_default", "alpha", "beta")
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert canonical_project_name(projects, "gamma") == "gamma"
    assert _records(caplog) == []


def test_default_is_never_a_fold_target():
    """`_DEFAULT` folds onto `_default`, which is the fallback row, not a
    project; the name must come back untouched so the job is reported as the
    unknown project it is. Positive control: a real project still folds."""
    projects = _table("_default", "alpha")
    assert canonical_project_name(projects, "_DEFAULT") == "_DEFAULT"
    assert canonical_project_name(projects, "ALPHA") == "alpha"


def test_an_ambiguous_fold_returns_the_typed_name_and_warns_once(caplog):
    projects = _table("_default", "foo-bar", "Foo_Bar", "other")
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert canonical_project_name(projects, "FOO-BAR") == "FOO-BAR"
    assert _records(caplog) == [
        (
            "jobd.config",
            logging.WARNING,
            "project 'FOO-BAR' folds onto more than one registered project "
            "(Foo_Bar, foo-bar) — matching it exactly instead; rename or merge them",
        )
    ]
    # Positive control: an exact spelling of either is still found.
    assert canonical_project_name(projects, "Foo_Bar") == "Foo_Bar"


# --- project_key_collisions -------------------------------------------------


def test_the_collision_table_lists_only_folds_shared_by_two_or_more_names():
    projects = _table("_default", "Leaf-Assay", "leaf_assay", "LEAF-ASSAY", "x-y", "X_Y", "solo")
    assert project_key_collisions(projects) == {
        "leaf_assay": ["LEAF-ASSAY", "Leaf-Assay", "leaf_assay"],
        "x_y": ["X_Y", "x-y"],
    }


def test_a_table_with_no_shared_fold_has_no_collisions():
    assert project_key_collisions(_table("_default", "alpha", "beta")) == {}


def test_default_is_left_out_of_the_collision_table():
    """`_default` is not a project, so a project spelled `_DEFAULT` does not
    collide with it. Positive control: two real names after it still do."""
    projects = _table("_default", "_DEFAULT", "a-b", "A_B")
    assert project_key_collisions(projects) == {"a_b": ["A_B", "a-b"]}


def test_only_the_exact_default_spelling_is_left_out():
    """Two registered names that fold onto `_default`'s key collide with each
    other; `_default` itself is still not one of them."""
    projects = _table("_default", "_DEFAULT", "_Default")
    assert project_key_collisions(projects) == {"_default": ["_DEFAULT", "_Default"]}
