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
