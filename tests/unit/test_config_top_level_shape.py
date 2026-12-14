"""A config file whose top-level document is not a mapping is a config error,
not an AttributeError (#212, crashes 2-5).

Each loader read its file as `yaml.safe_load(text) or {}` and called `.get` on
the result. A document that parses to a truthy non-mapping (the YAML `1`,
`true`, `[a]`) raised `AttributeError: 'int' object has no attribute 'get'`;
a falsy one (`0`, `false`, `[]`) loaded as an empty file, the silent
coalescing `_section` already refuses one level down. The top level now
follows `_section`'s rule: an empty or comment-only document (null) is empty,
anything else that is not a mapping is refused naming its file and type. The
runtime overlay keeps its documented "malformed-shape file -> {}" and logs why.

Each test pairs the refusal with a well-formed file on the same path.
"""

from __future__ import annotations

import logging

import pytest

from jobd.app import build_app
from jobd.config import (
    ClassifierRule,
    ProjectEntry,
    load_classifier_rules,
    load_local_projects,
    load_profiles,
    load_project_overrides,
    load_projects,
)
from jobd.models import ProfileSpec

# Truthy documents raised AttributeError; falsy ones loaded as an empty file.
NOT_A_MAPPING = [
    ("1", "int"),
    ("true", "bool"),
    ("1.5", "float"),
    ("a string", "str"),
    ("[a]", "list"),
    ("0", "int"),
    ("false", "bool"),
    ("''", "str"),
    ("[]", "list"),
]


@pytest.mark.parametrize(("doc", "type_name"), NOT_A_MAPPING)
def test_a_projects_file_that_is_not_a_mapping_is_refused(tmp_path, doc, type_name):
    # Crash 2: load_projects on the document `1`.
    path = tmp_path / "projects.yaml"
    path.write_text(f"{doc}\n")
    with pytest.raises(ValueError) as exc:
        load_projects(path)
    assert str(exc.value) == f"projects.yaml: the top level must be a mapping, got {type_name}"
    path.write_text("projects: {alpha: {priority: 7}}\n")
    assert load_projects(path)["alpha"] == ProjectEntry(priority=7)


@pytest.mark.parametrize(("doc", "type_name"), NOT_A_MAPPING)
def test_a_profiles_file_that_is_not_a_mapping_is_refused(tmp_path, doc, type_name):
    # Crash 3: load_profiles on the document `true`.
    path = tmp_path / "profiles.yaml"
    path.write_text(f"{doc}\n")
    with pytest.raises(ValueError) as exc:
        load_profiles(path)
    assert str(exc.value) == f"profiles.yaml: the top level must be a mapping, got {type_name}"
    path.write_text("profiles: {small: {cpus: 2}}\n")
    assert load_profiles(path) == {"small": ProfileSpec(name="small", cpus=2)}


@pytest.mark.parametrize(("doc", "type_name"), NOT_A_MAPPING)
def test_a_classifier_file_that_is_not_a_mapping_is_refused(tmp_path, doc, type_name):
    # Crash 4: load_classifier_rules on the document `1`.
    path = tmp_path / "classifier.yaml"
    path.write_text(f"{doc}\n")
    with pytest.raises(ValueError) as exc:
        load_classifier_rules(path)
    assert str(exc.value) == f"classifier.yaml: the top level must be a mapping, got {type_name}"
    path.write_text(
        "rules:\n  - {id: r1, match: [{command_contains: x}], suggest_profile: s, confidence: low}\n"
    )
    assert load_classifier_rules(path) == [
        ClassifierRule(
            id="r1", match_regexes=[], match_contains=["x"], suggest_profile="s", confidence="low"
        )
    ]


@pytest.mark.parametrize(("doc", "type_name"), NOT_A_MAPPING)
def test_a_local_projects_file_that_is_not_a_mapping_is_refused(tmp_path, doc, type_name):
    # Same `safe_load(...) or {}` then `.get`, in the overlay beside projects.yaml.
    path = tmp_path / "projects.local.yaml"
    path.write_text(f"{doc}\n")
    with pytest.raises(ValueError) as exc:
        load_local_projects(path)
    assert str(exc.value) == (
        f"projects.local.yaml: the top level must be a mapping, got {type_name}"
    )
    path.write_text("projects: {alpha: {priority: 7}}\n")
    assert load_local_projects(path) == {"alpha": ProjectEntry(priority=7)}


@pytest.mark.parametrize(("doc", "type_name"), NOT_A_MAPPING)
def test_an_overrides_file_that_is_not_a_mapping_is_ignored_with_a_warning(
    tmp_path, caplog, doc, type_name
):
    # Crash 5: load_project_overrides on the document `1`. Its contract is
    # "malformed-shape file -> {}", so the refusal is logged, not raised.
    path = tmp_path / "project-priorities.yaml"
    path.write_text(f"{doc}\n")
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        assert load_project_overrides(path) == {}
    assert [r.getMessage() for r in caplog.records] == [
        f"project-priorities overlay at {path} ignored: "
        f"project-priorities.yaml: the top level must be a mapping, got {type_name}"
    ]
    path.write_text("priorities: {alpha: 70}\n")
    assert load_project_overrides(path) == {"alpha": 70}


@pytest.mark.parametrize("doc", ["", "# every line commented out\n", "~\n", "null\n"])
def test_an_empty_or_null_document_is_still_an_empty_file(tmp_path, doc):
    # The one coalescing that stays: a document with nothing in it.
    for name in ("projects.yaml", "projects.local.yaml", "profiles.yaml", "classifier.yaml"):
        (tmp_path / name).write_text(doc)
    (tmp_path / "overrides.yaml").write_text(doc)
    assert load_projects(tmp_path / "projects.yaml") == {"_default": ProjectEntry(priority=40)}
    assert load_local_projects(tmp_path / "projects.local.yaml") == {}
    assert load_profiles(tmp_path / "profiles.yaml") == {}
    assert load_classifier_rules(tmp_path / "classifier.yaml") == []
    assert load_project_overrides(tmp_path / "overrides.yaml") == {}


@pytest.mark.parametrize("name", ["projects.yaml", "profiles.yaml", "classifier.yaml"])
def test_the_broker_refuses_to_boot_on_a_non_mapping_file_naming_it(tmp_path, name):
    """The real boot path: `build_app` reads all three files at startup."""
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "projects.yaml").write_text("projects:\n")
    (cfg / "profiles.yaml").write_text("profiles:\n")
    (cfg / "classifier.yaml").write_text("rules:\n")

    def boot():
        return build_app(
            db_url=f"sqlite:///{tmp_path}/jobd.db",
            projects_path=cfg / "projects.yaml",
            profiles_path=cfg / "profiles.yaml",
            classifier_path=cfg / "classifier.yaml",
            logs_path=tmp_path / "logs",
        )

    assert boot() is not None  # positive control: the same layout boots
    (cfg / name).write_text("1\n")
    with pytest.raises(ValueError) as exc:
        boot()
    assert str(exc.value) == f"{name}: the top level must be a mapping, got int"
