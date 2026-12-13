"""A config file whose section key is present but empty loads as "no entries".

`projects:` with every entry commented out is the YAML mapping
`{"projects": None}`. The loaders read their section with
`data.get("projects", {})`, whose default applies only when the key is ABSENT,
so they got `None` and crashed: `load_projects`, `load_local_projects` and
`load_profiles` on `None.items()`, `load_classifier_rules` on iterating `None`
(and on a rule whose `match:` was empty). All four run in `build_app`, so the
broker did not boot; `POST /reload` would have answered 500. Found during the
#189 mutation sweep of `jobd.config`, not by a surviving mutant.

Each test sets the empty section beside a file of the same shape with entries,
which still loads.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from jobd.app import build_app
from jobd.config import (
    ClassifierRule,
    ProjectEntry,
    load_classifier_rules,
    load_effective_projects,
    load_local_projects,
    load_profiles,
    load_projects,
)
from jobd.models import ProfileSpec


def test_an_empty_projects_section_is_the_default_row_only(tmp_path):
    path = tmp_path / "projects.yaml"
    path.write_text("projects:\n#  alpha: {priority: 70}\n")
    assert load_projects(path) == {"_default": ProjectEntry(priority=40)}
    path.write_text("projects:\n  alpha: {priority: 70}\n")
    assert load_projects(path) == {
        "alpha": ProjectEntry(priority=70),
        "_default": ProjectEntry(priority=40),
    }


def test_an_empty_local_projects_section_overlays_nothing(tmp_path):
    base = tmp_path / "projects.yaml"
    base.write_text("projects:\n  alpha: {priority: 70}\n")
    local = tmp_path / "projects.local.yaml"
    local.write_text("projects:\n")
    assert load_local_projects(local) == {}
    effective, _ = load_effective_projects(base, tmp_path / "overlay.yaml")
    assert effective == {"alpha": ProjectEntry(priority=70), "_default": ProjectEntry(priority=40)}
    local.write_text("projects:\n  alpha: {priority: 5}\n")
    assert load_local_projects(local) == {"alpha": ProjectEntry(priority=5)}


def test_an_empty_profiles_section_is_no_profiles(tmp_path):
    path = tmp_path / "profiles.yaml"
    path.write_text("profiles:\n")
    assert load_profiles(path) == {}
    path.write_text("profiles:\n  small: {cpus: 2}\n")
    assert load_profiles(path) == {"small": ProfileSpec(name="small", cpus=2)}


def test_an_empty_rules_section_or_match_list_is_no_rules_or_matches(tmp_path):
    path = tmp_path / "classifier.yaml"
    path.write_text("rules:\n")
    assert load_classifier_rules(path) == []
    path.write_text(
        "rules:\n"
        "  - {id: a, match: , suggest_profile: s, confidence: low}\n"
        "  - {id: b, match: [{command_contains: x}], suggest_profile: s, confidence: low}\n"
    )
    assert load_classifier_rules(path) == [
        ClassifierRule(
            id="a", match_regexes=[], match_contains=[], suggest_profile="s", confidence="low"
        ),
        ClassifierRule(
            id="b", match_regexes=[], match_contains=["x"], suggest_profile="s", confidence="low"
        ),
    ]


def test_the_broker_boots_and_resolves_with_every_section_empty(tmp_path):
    """The real boot path: `build_app` reads all three files at startup."""
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "projects.yaml").write_text("projects:\n")
    (cfg / "projects.local.yaml").write_text("projects:\n")
    (cfg / "profiles.yaml").write_text("profiles:\n")
    (cfg / "classifier.yaml").write_text("rules:\n")
    app = build_app(
        db_url=f"sqlite:///{tmp_path}/jobd.db",
        projects_path=cfg / "projects.yaml",
        profiles_path=cfg / "profiles.yaml",
        classifier_path=cfg / "classifier.yaml",
        logs_path=tmp_path / "logs",
    )
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    r = client.post("/resolve", json={"cmd": ["true"], "cwd": "/tmp", "project": "anything"})
    assert r.status_code == 200, r.text
    assert r.json()["effective_priority"] == {"value": 40, "source": "global"}
    # Positive control: filling a section and reloading takes effect.
    (cfg / "projects.yaml").write_text("projects:\n  anything: {priority: 77}\n")
    assert client.post("/reload").status_code == 200
    r = client.post("/resolve", json={"cmd": ["true"], "cwd": "/tmp", "project": "anything"})
    assert r.json()["effective_priority"] == {"value": 77, "source": "project_default"}


# --- a section of the wrong type is refused, not read as empty ----------------
#
# The first fix read each section as `data.get(key) or {}`. `or` cannot tell
# None from any other falsy value, so a typo such as `rules: no` (YAML false) or
# `projects: 0` -- which crashed loudly before -- loaded silently as "no rules"
# and the broker booted looking healthy without them (PR #282 review). Only
# None is an empty section; anything else that is not the section's type is a
# config error, refused with its file, key and type.


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("projects: 0\n", "projects.yaml: `projects:` must be a mapping, got int"),
        ("projects: false\n", "projects.yaml: `projects:` must be a mapping, got bool"),
        ("projects: ''\n", "projects.yaml: `projects:` must be a mapping, got str"),
        ("projects: [alpha]\n", "projects.yaml: `projects:` must be a mapping, got list"),
    ],
)
def test_a_projects_section_of_the_wrong_type_is_refused(tmp_path, text, message):
    path = tmp_path / "projects.yaml"
    path.write_text(text)
    with pytest.raises(ValueError) as exc:
        load_projects(path)
    assert str(exc.value) == message
    path.write_text("projects: {alpha: {priority: 7}}\n")
    assert load_projects(path)["alpha"] == ProjectEntry(priority=7)


def test_a_local_projects_section_of_the_wrong_type_is_refused_naming_its_file(tmp_path):
    path = tmp_path / "projects.local.yaml"
    path.write_text("projects: no\n")
    with pytest.raises(ValueError) as exc:
        load_local_projects(path)
    assert str(exc.value) == "projects.local.yaml: `projects:` must be a mapping, got bool"
    path.write_text("projects: {alpha: {priority: 7}}\n")
    assert load_local_projects(path) == {"alpha": ProjectEntry(priority=7)}


@pytest.mark.parametrize(
    ("value", "type_name"), [("no", "bool"), ("0", "int"), ("[small]", "list")]
)
def test_a_profiles_section_of_the_wrong_type_is_refused(tmp_path, value, type_name):
    path = tmp_path / "profiles.yaml"
    path.write_text(f"profiles: {value}\n")
    with pytest.raises(ValueError) as exc:
        load_profiles(path)
    assert str(exc.value) == f"profiles.yaml: `profiles:` must be a mapping, got {type_name}"
    path.write_text("profiles: {small: {cpus: 2}}\n")
    assert load_profiles(path) == {"small": ProfileSpec(name="small", cpus=2)}


@pytest.mark.parametrize(("value", "type_name"), [("no", "bool"), ("0", "int"), ("{a: 1}", "dict")])
def test_a_rules_section_of_the_wrong_type_is_refused(tmp_path, value, type_name):
    path = tmp_path / "classifier.yaml"
    path.write_text(f"rules: {value}\n")
    with pytest.raises(ValueError) as exc:
        load_classifier_rules(path)
    assert str(exc.value) == f"classifier.yaml: `rules:` must be a list, got {type_name}"
    path.write_text("rules: []\n")
    assert load_classifier_rules(path) == []


@pytest.mark.parametrize(
    ("value", "type_name"), [("0", "int"), ("''", "str"), ("{command_regex: x}", "dict")]
)
def test_a_rule_match_of_the_wrong_type_is_refused_naming_its_rule(tmp_path, value, type_name):
    path = tmp_path / "classifier.yaml"
    path.write_text(
        f"rules:\n  - {{id: r1, match: {value}, suggest_profile: s, confidence: low}}\n"
    )
    with pytest.raises(ValueError) as exc:
        load_classifier_rules(path)
    assert str(exc.value) == f"classifier.yaml rule 'r1': `match:` must be a list, got {type_name}"
    path.write_text(
        "rules:\n  - {id: r1, match: [{command_regex: x}], suggest_profile: s, confidence: low}\n"
    )
    assert load_classifier_rules(path)[0].match_regexes == ["x"]
