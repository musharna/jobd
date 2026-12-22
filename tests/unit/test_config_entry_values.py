"""Config entries whose VALUES (not whole sections) are of the wrong kind.

A deep review of `jobd.config` found loaders that validated a file's shape and
then trusted every value inside it:

- the runtime overlay skipped a non-int priority, but `.inf` raised
  OverflowError past that skip, so the broker could neither boot nor reload;
- a project name YAML reads as a non-string (`2024:`, `null:`) loaded, then
  `load_effective_projects` died on `.casefold()` with an AttributeError;
- a top-level `priority:` that is not a number escaped as a bare TypeError /
  OverflowError naming neither the file nor the project;
- a profile written with no body (`cpu-light:`) was a TypeError, though every
  other null mapping in these files reads as an empty one;
- a classifier rule with a regex that does not compile, a regex or substring
  that is not a string, an `id` that is not a string or a confidence outside
  high/medium/low LOADED, then made every `/classify` that reached it a 500;
  a rule that is not a mapping or lacks a required key was an AttributeError
  or KeyError; a `match:` item that is not a mapping was a TypeError or was
  dropped without a word.

The policy each fix follows: what used to stop the broker is still refused, now
as the documented ValueError naming file and entry; what used to LOAD and then
fail at request time is dropped at load with a warning naming it, so a broker
that booted before still boots and only the bad rule or item is lost.

Every refusal is paired with the valid spelling on the same path.
"""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient

from jobd.app import build_app
from jobd.config import (
    ClassifierRule,
    ProjectEntry,
    load_classifier_rules,
    load_effective_projects,
    load_profiles,
    load_project_overrides,
    load_projects,
)
from jobd.models import ProfileSpec


def _warnings(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == "jobd.config" and r.levelno == logging.WARNING
    ]


# --- runtime overlay: an infinite priority ----------------------------------


@pytest.mark.parametrize("value", [".inf", "-.inf"])
def test_an_infinite_overlay_priority_is_skipped_like_any_non_int(tmp_path, caplog, value):
    path = tmp_path / "project-priorities.yaml"
    path.write_text(f"priorities:\n  bad: {value}\n  good: 70\n")
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        assert load_project_overrides(path) == {"good": 70}
    assert _warnings(caplog) == [f"ignoring non-int priority override for 'bad' in {path}"]


def test_a_broker_with_an_infinite_overlay_priority_boots_on_its_baseline(tmp_path):
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "projects.yaml").write_text("projects:\n  alpha: {priority: 55}\n")
    (cfg / "profiles.yaml").write_text("profiles:\n")
    (cfg / "classifier.yaml").write_text("rules:\n")
    overlay = tmp_path / "project-priorities.yaml"
    overlay.write_text("priorities:\n  alpha: .inf\n")
    app = build_app(
        db_url=f"sqlite:///{tmp_path}/jobd.db",
        projects_path=cfg / "projects.yaml",
        profiles_path=cfg / "profiles.yaml",
        classifier_path=cfg / "classifier.yaml",
        logs_path=tmp_path / "logs",
        project_overrides_path=overlay,
    )
    with TestClient(app) as client:
        assert client.get("/projects").json()["alpha"]["priority"] == 55
        # Positive control: a finite overlay value on the same path still applies.
        overlay.write_text("priorities:\n  alpha: 70\n")
        assert client.post("/reload").json() == {"reloaded": True}
        assert client.get("/projects").json()["alpha"]["priority"] == 70


# --- projects.yaml: names that are not strings --------------------------------


@pytest.mark.parametrize(
    ("key", "shown", "type_name"),
    [
        ("2024", "2024", "int"),
        ("null", "None", "NoneType"),
        ("true", "True", "bool"),
        ("1.5", "1.5", "float"),
    ],
)
def test_a_project_name_that_is_not_a_string_is_refused_naming_it(tmp_path, key, shown, type_name):
    path = tmp_path / "projects.yaml"
    path.write_text(f"projects:\n  {key}: {{priority: 50}}\n")
    with pytest.raises(ValueError) as exc:
        load_effective_projects(path, tmp_path / "none.yaml")
    assert str(exc.value) == (
        f"projects.yaml: project name {shown} is not a string ({type_name}); quote it"
    )
    # Positive control: the quoted spelling loads under the name a submit sends.
    path.write_text(f"projects:\n  '{key}': {{priority: 50}}\n")
    effective, _ = load_effective_projects(path, tmp_path / "none.yaml")
    assert effective[key] == ProjectEntry(priority=50)


def test_a_non_string_name_in_projects_local_yaml_is_refused_too(tmp_path):
    (tmp_path / "projects.yaml").write_text("projects:\n  alpha: {priority: 50}\n")
    local = tmp_path / "projects.local.yaml"
    local.write_text("projects:\n  7: {priority: 60}\n")
    with pytest.raises(
        ValueError, match=r"projects\.local\.yaml: project name 7 is not a string \(int\)"
    ):
        load_effective_projects(tmp_path / "projects.yaml", tmp_path / "none.yaml")
    local.write_text("projects:\n  '7': {priority: 60}\n")
    effective, _ = load_effective_projects(tmp_path / "projects.yaml", tmp_path / "none.yaml")
    assert effective["7"] == ProjectEntry(priority=60)
    assert effective["alpha"] == ProjectEntry(priority=50)


# --- projects.yaml: a priority that is not a number ---------------------------


@pytest.mark.parametrize(
    ("value", "shown"),
    [("null", "None"), ("[1]", "[1]"), (".inf", "inf"), ("high", "'high'"), ("{}", "{}")],
)
def test_a_priority_that_is_not_a_number_is_a_value_error_naming_the_project(
    tmp_path, value, shown
):
    path = tmp_path / "projects.yaml"
    path.write_text(f"projects:\n  alpha: {{priority: {value}}}\n")
    with pytest.raises(ValueError) as exc:
        load_projects(path)
    assert str(exc.value) == (f"projects.yaml 'alpha': priority {shown} is not an integer")
    path.write_text("projects:\n  alpha: {priority: 55}\n")
    assert load_projects(path)["alpha"] == ProjectEntry(priority=55)


def test_priorities_that_loaded_before_still_load_the_same(tmp_path):
    # Not narrowed here (see the PR's "Needs owner decision"): a numeric string,
    # a float and an out-of-range int all loaded before and must still.
    path = tmp_path / "projects.yaml"
    path.write_text(
        "projects:\n  a: {priority: '50'}\n  b: {priority: 1.9}\n  c: {priority: 150}\n"
    )
    got = load_projects(path)
    assert (got["a"].priority, got["b"].priority, got["c"].priority) == (50, 1, 150)


# --- projects.yaml: a `requires:` default that is not a mapping ----------------


def test_a_requires_default_that_is_not_a_mapping_is_dropped_with_a_warning(tmp_path, caplog):
    path = tmp_path / "projects.yaml"
    path.write_text(
        "projects:\n"
        "  alpha: {priority: 50, defaults: {requires: [cuda], max_wall_s: 60}}\n"
        "  beta: {priority: 50, defaults: {requires: {gpu: true}}}\n"
    )
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        got = load_projects(path)
    assert got["alpha"].defaults.requires is None
    assert got["alpha"].defaults.max_wall_s == 60
    assert got["beta"].defaults.requires is not None and got["beta"].defaults.requires.gpu
    assert _warnings(caplog) == [
        "projects.yaml defaults.requires=['cuda'] is not a mapping — ignoring it"
    ]


# --- profiles.yaml -----------------------------------------------------------


def test_a_profile_with_no_body_is_a_profile_of_defaults(tmp_path):
    path = tmp_path / "profiles.yaml"
    path.write_text("profiles:\n  cpu-light:\n  gpu: {vram_gb: 8}\n")
    assert load_profiles(path) == {
        "cpu-light": ProfileSpec(name="cpu-light"),
        "gpu": ProfileSpec(name="gpu", vram_gb=8),
    }


@pytest.mark.parametrize(("body", "type_name"), [("[1]", "list"), ("8", "int"), ("x", "str")])
def test_a_profile_body_that_is_not_a_mapping_is_a_value_error_naming_it(tmp_path, body, type_name):
    path = tmp_path / "profiles.yaml"
    path.write_text(f"profiles:\n  gpu: {body}\n")
    with pytest.raises(ValueError) as exc:
        load_profiles(path)
    assert str(exc.value) == f"profiles.yaml profile 'gpu' must be a mapping, got {type_name}"
    path.write_text("profiles:\n  gpu: {vram_gb: 8}\n")
    assert load_profiles(path) == {"gpu": ProfileSpec(name="gpu", vram_gb=8)}


def test_a_profile_whose_name_key_disagrees_with_its_entry_is_refused(tmp_path):
    path = tmp_path / "profiles.yaml"
    path.write_text("profiles:\n  gpu: {name: cpu}\n")
    with pytest.raises(ValueError) as exc:
        load_profiles(path)
    assert str(exc.value) == (
        "profiles.yaml profile 'gpu' sets name: 'cpu'; a profile is named by its key"
    )
    # Positive control: a `name:` that agrees is redundant, not wrong.
    path.write_text("profiles:\n  gpu: {name: gpu, cpus: 2}\n")
    assert load_profiles(path) == {"gpu": ProfileSpec(name="gpu", cpus=2)}


# --- classifier.yaml: rules that loaded but broke /classify -------------------

_GOOD = "  - {id: good, suggest_profile: p, confidence: low, match: [{command_contains: zzz}]}\n"


@pytest.mark.parametrize(
    ("rule", "reason"),
    [
        (
            "{id: bad, suggest_profile: p, confidence: high, match: [{command_regex: '('}]}",
            "command_regex '(' does not compile: missing ), unterminated subpattern at position 0",
        ),
        (
            "{id: bad, suggest_profile: p, confidence: high, match: [{command_regex: null}]}",
            "command_regex None is not a string",
        ),
        (
            "{id: bad, suggest_profile: p, confidence: high, match: [{command_contains: 5}]}",
            "command_contains 5 is not a string",
        ),
        (
            "{id: bad, suggest_profile: p, confidence: huge, match: [{command_contains: x}]}",
            "confidence 'huge' is not one of high, medium, low",
        ),
        (
            "{id: bad, suggest_profile: [p], confidence: high, match: [{command_contains: x}]}",
            "suggest_profile ['p'] is not a string",
        ),
    ],
)
def test_a_rule_that_would_break_classify_is_dropped_at_load_naming_why(
    tmp_path, caplog, rule, reason
):
    path = tmp_path / "classifier.yaml"
    path.write_text(f"rules:\n  - {rule}\n{_GOOD}")
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        rules = load_classifier_rules(path)
    assert [r.id for r in rules] == ["good"]
    assert _warnings(caplog) == [f"classifier.yaml rule 'bad' ignored: {reason}"]

    # As /reload reads it, the same rule is refused by name.
    with pytest.raises(ValueError) as exc:
        load_classifier_rules(path, strict=True)
    assert str(exc.value) == f"classifier.yaml rule 'bad': {reason}"
    path.write_text(f"rules:\n{_GOOD}")
    assert [r.id for r in load_classifier_rules(path, strict=True)] == ["good"]


@pytest.mark.parametrize(("value", "shown"), [("5", "5"), ("null", "None")])
def test_a_rule_id_that_is_not_a_string_is_dropped_naming_its_position(
    tmp_path, caplog, value, shown
):
    # `id: null` loaded silently before review: a matching command then
    # answered `rule_id: null`, a hit nobody can trace back to its rule.
    path = tmp_path / "classifier.yaml"
    path.write_text(
        f"rules:\n  - {{id: {value}, suggest_profile: p, confidence: high, "
        "match: [{command_contains: x}]}\n" + _GOOD
    )
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        rules = load_classifier_rules(path)
    assert [r.id for r in rules] == ["good"]
    assert _warnings(caplog) == [f"classifier.yaml rule #1 ignored: id {shown} is not a string"]


def test_a_null_suggest_profile_still_loads_as_no_suggestion(tmp_path, caplog):
    # Positive control for the line above: `suggest_profile` IS optional in
    # ClassifyResult, so a null one is a rule that suggests nothing.
    path = tmp_path / "classifier.yaml"
    path.write_text(
        "rules:\n  - {id: r, suggest_profile: null, confidence: high, "
        "match: [{command_contains: x}]}\n"
    )
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        rules = load_classifier_rules(path)
    assert [(r.id, r.suggest_profile) for r in rules] == [("r", None)]
    assert _warnings(caplog) == []


@pytest.mark.parametrize(("value", "label"), [("5", "#1"), ("null", "#1"), ("r", "'r'")])
def test_a_match_that_is_not_a_list_names_the_rule_like_every_other_message(tmp_path, value, label):
    path = tmp_path / "classifier.yaml"
    path.write_text(
        f"rules:\n  - {{id: {value}, suggest_profile: p, confidence: high, match: oops}}\n"
    )
    with pytest.raises(ValueError) as exc:
        load_classifier_rules(path)
    assert str(exc.value) == f"classifier.yaml rule {label}: `match:` must be a list, got str"
    path.write_text(f"rules:\n{_GOOD}")
    assert [r.id for r in load_classifier_rules(path)] == ["good"]


def test_classify_answers_past_a_bad_rule_through_the_real_route(tmp_path):
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "projects.yaml").write_text("projects:\n")
    (cfg / "profiles.yaml").write_text("profiles:\n")
    (cfg / "classifier.yaml").write_text(
        "rules:\n"
        "  - {id: bad, suggest_profile: p, confidence: high, match: [{command_regex: '('}]}\n"
        "  - {id: odd, suggest_profile: p, confidence: huge, match: [{command_contains: e}]}\n"
        + _GOOD
    )
    app = build_app(
        db_url=f"sqlite:///{tmp_path}/jobd.db",
        projects_path=cfg / "projects.yaml",
        profiles_path=cfg / "profiles.yaml",
        classifier_path=cfg / "classifier.yaml",
        logs_path=tmp_path / "logs",
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        miss = client.post("/classify", json={"cmd": "echo hello"})
        assert miss.status_code == 200
        assert miss.json()["heavy"] is False
        hit = client.post("/classify", json={"cmd": "run zzz"})
        assert hit.status_code == 200
        assert hit.json()["rule_id"] == "good"


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ("foo", "classifier.yaml rule #1 'foo' must be a mapping, got str"),
        ("", "classifier.yaml rule #1 None must be a mapping, got NoneType"),
        (
            "{suggest_profile: p, confidence: high}",
            "classifier.yaml rule #1 is missing id",
        ),
        (
            "{id: r, confidence: high}",
            "classifier.yaml rule 'r' is missing suggest_profile",
        ),
        (
            "{id: r, suggest_profile: p}",
            "classifier.yaml rule 'r' is missing confidence",
        ),
    ],
)
def test_a_rule_that_stopped_the_broker_is_still_refused_now_naming_it(tmp_path, rule, message):
    path = tmp_path / "classifier.yaml"
    path.write_text(f"rules:\n  - {rule}\n")
    with pytest.raises(ValueError) as exc:
        load_classifier_rules(path)
    assert str(exc.value) == message
    path.write_text(f"rules:\n{_GOOD}")
    assert [r.id for r in load_classifier_rules(path)] == ["good"]


@pytest.mark.parametrize("item", ["foo", "[a, b]"])
def test_a_match_item_the_old_loader_skipped_is_still_skipped_now_with_a_warning(
    tmp_path, caplog, item
):
    # The old loader asked `"command_regex" in item`: False on a string or list
    # holding no key name, so it skipped the item without a word and booted.
    path = tmp_path / "classifier.yaml"
    path.write_text(
        "rules:\n"
        f"  - {{id: r, suggest_profile: p, confidence: high, match: [{item}, "
        "{command_contains: x}]}\n"
    )
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        rules = load_classifier_rules(path)
    assert rules == [
        ClassifierRule(
            id="r",
            match_regexes=[],
            match_contains=["x"],
            suggest_profile="p",
            confidence="high",
        )
    ]
    shown = "'foo'" if item == "foo" else "['a', 'b']"
    assert _warnings(caplog) == [
        f"classifier.yaml rule 'r' match item {shown} is not a mapping — ignoring it"
    ]


@pytest.mark.parametrize(
    ("item", "shown", "type_name"),
    [
        ("command_regex", "'command_regex'", "str"),
        ("xcommand_containsx", "'xcommand_containsx'", "str"),
        ("[command_regex]", "['command_regex']", "list"),
        ("5", "5", "int"),
        ("null", "None", "NoneType"),
    ],
)
def test_a_match_item_that_stopped_the_broker_is_still_refused_now_naming_it(
    tmp_path, item, shown, type_name
):
    # Each of these raised TypeError in the old loader (`in` on an int or None,
    # or indexing a string or list by a key name it held).
    path = tmp_path / "classifier.yaml"
    path.write_text(
        f"rules:\n  - {{id: r, suggest_profile: p, confidence: high, match: [{item}]}}\n"
    )
    with pytest.raises(ValueError) as exc:
        load_classifier_rules(path)
    assert str(exc.value) == (
        f"classifier.yaml rule 'r' match item {shown} must be a mapping, got {type_name}"
    )
    path.write_text(f"rules:\n{_GOOD}")
    assert [r.id for r in load_classifier_rules(path)] == ["good"]
