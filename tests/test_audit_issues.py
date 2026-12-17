"""Reproductions for the open bug reports (test-only audit, 2026-12-15).

Open issues read: #271 (feature: record GPU memory peaks; its observe-only part
is implemented and has its own tests in tests/test_vram_peak.py, the rest is a
feature, not a bug), #189 (mutation-survivor tracker: test gaps, not a bug
report), and #212 (fuzz crashes). #212's five reported repros no longer crash:
`relative_window` refuses a bad unit with ValueError, and the four YAML loaders
refuse a non-mapping top level with a ValueError naming the file. Those are
pinned below as passing controls.

The class #212 reports, though -- a readable config file of the wrong shape
escaping a loader as something other than the ValueError that names the file
-- is still open one level down: a non-mapping entry, a missing key, or a
non-number priority raises AttributeError, TypeError, KeyError or
OverflowError with no file or entry named, and the classifier loader accepts
a rule that later fails every POST /classify that reaches it. Each is a strict
xfail whose `raises=` pins the exception the bug produces today, so the test
cannot pass for some other reason, and each holds a positive control that runs
first: the same loader, same file name, with a valid document, read back to
exact values.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from jobd.app import build_app
from jobd.config import (
    ClassifierRule,
    load_classifier_rules,
    load_profiles,
    load_project_overrides,
    load_projects,
)
from jobd.models import ProfileSpec
from jobd.timewindow import relative_window


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def _refused_naming(fn, path: Path) -> ValueError:
    """Call loader `fn` on `path`; it must raise a ValueError naming the file."""
    with pytest.raises(ValueError) as excinfo:
        fn(path)
    assert path.name in str(excinfo.value), str(excinfo.value)
    return excinfo.value


# --- #212 as reported: fixed, pinned as controls ------------------------------


@pytest.mark.parametrize("unit", ["", "x", "H", "é", "hh"])
def test_212_relative_window_bad_unit_is_valueerror(unit):
    # Positive control: the documented units return exact deltas.
    assert relative_window("2", "h").total_seconds() == 7200.0
    assert relative_window("3", "d").total_seconds() == 3 * 86400.0
    assert relative_window("1", "w").total_seconds() == 7 * 86400.0
    with pytest.raises(ValueError, match=r"^must be digits followed by h, d or w$"):
        relative_window("1", unit)


@pytest.mark.parametrize(
    ("loader", "name", "valid", "expected"),
    [
        (load_projects, "projects.yaml", "projects: {a: {priority: 7}}", {"a": 7, "_default": 40}),
        (load_profiles, "profiles.yaml", "profiles: {p: {cpus: 3}}", {"p": 3}),
        (
            load_classifier_rules,
            "classifier.yaml",
            "rules: [{id: r, match: [{command_contains: x}], "
            "suggest_profile: p, confidence: high}]",
            ["r"],
        ),
    ],
)
@pytest.mark.parametrize("document", ["1", "true", "[1, 2]", "hello", "1.5"])
def test_212_top_level_non_mapping_is_valueerror_naming_the_file(
    tmp_path, loader, name, valid, expected, document
):
    # Positive control: a mapping document loads, read back to exact values.
    loaded = loader(_write(tmp_path, name, valid))
    if loader is load_projects:
        assert {k: v.priority for k, v in loaded.items()} == expected
    elif loader is load_profiles:
        assert {k: v.cpus for k, v in loaded.items()} == expected
    else:
        assert [r.id for r in loaded] == expected
    err = _refused_naming(loader, _write(tmp_path, name, document))
    assert "the top level must be a mapping" in str(err)


@pytest.mark.parametrize("document", ["1", "true", "[1, 2]", "hello"])
def test_212_overrides_top_level_non_mapping_reads_as_empty(tmp_path, document):
    # Positive control: a valid overlay is read and clamped to [0, 100].
    good = _write(tmp_path, "project-priorities.yaml", "priorities: {a: 70, b: 250}")
    assert load_project_overrides(good) == {"a": 70, "b": 100}
    bad = _write(tmp_path, "project-priorities.yaml", document)
    assert load_project_overrides(bad) == {}


# --- #212's class one level down: still open ----------------------------------


@pytest.mark.parametrize(
    "priority",
    [
        pytest.param(
            "null",
            marks=pytest.mark.xfail(
                strict=True,
                raises=TypeError,
                reason="config.py:272 int(cfg['priority']) on a null priority raises "
                "TypeError naming no file or project",
            ),
        ),
        pytest.param(
            "[1]",
            marks=pytest.mark.xfail(
                strict=True,
                raises=TypeError,
                reason="config.py:272 int(cfg['priority']) on a list priority raises "
                "TypeError naming no file or project",
            ),
        ),
        pytest.param(
            "{x: 1}",
            marks=pytest.mark.xfail(
                strict=True,
                raises=TypeError,
                reason="config.py:272 int(cfg['priority']) on a mapping priority raises "
                "TypeError naming no file or project",
            ),
        ),
        pytest.param(
            ".inf",
            marks=pytest.mark.xfail(
                strict=True,
                raises=OverflowError,
                reason="config.py:272 int(cfg['priority']) on priority .inf raises "
                "OverflowError naming no file or project",
            ),
        ),
    ],
)
def test_load_projects_non_number_priority_is_valueerror_naming_the_file(tmp_path, priority):
    # Positive control: a numeric priority loads exactly, and a non-numeric
    # string is already the documented ValueError.
    good = _write(tmp_path, "projects.yaml", "projects: {a: {priority: 7}}")
    assert {k: v.priority for k, v in load_projects(good).items()} == {"a": 7, "_default": 40}
    with pytest.raises(ValueError, match=r"invalid literal for int\(\)"):
        load_projects(_write(tmp_path, "projects.yaml", "projects: {a: {priority: x}}"))

    bad = _write(tmp_path, "projects.yaml", f"projects: {{a: {{priority: {priority}}}}}")
    _refused_naming(load_projects, bad)


@pytest.mark.parametrize("value", [".inf", "-.inf"])
@pytest.mark.xfail(
    strict=True,
    raises=OverflowError,
    reason="config.py:325 int(priority) on an overlay priority of +/-.inf raises "
    "OverflowError, so the broker cannot boot from its git baseline",
)
def test_overrides_infinite_priority_is_ignored_not_raised(tmp_path, value):
    # Positive control: an int is kept, a non-int string and NaN are dropped
    # with a log line, which is the documented "ignore a bad entry" path.
    good = _write(tmp_path, "project-priorities.yaml", "priorities: {a: 70, b: x, c: .nan}")
    assert load_project_overrides(good) == {"a": 70}

    bad = _write(tmp_path, "project-priorities.yaml", f"priorities: {{a: 70, b: {value}}}")
    assert load_project_overrides(bad) == {"a": 70}


@pytest.mark.xfail(
    strict=True,
    raises=OverflowError,
    reason="config.py:325 an overlay priority of .inf escapes build_app as "
    "OverflowError: the broker does not start",
)
def test_overrides_infinite_priority_does_not_stop_build_app(
    tmp_path, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
):
    overlay = tmp_path / "project-priorities.yaml"

    def boot():
        app = build_app(
            db_url=f"sqlite:///{tmp_path}/jobd.db",
            projects_path=sample_projects_yaml,
            profiles_path=sample_profiles_yaml,
            classifier_path=sample_classifier_yaml,
            logs_path=tmp_path / "logs",
            project_overrides_path=overlay,
        )
        return TestClient(app).get("/projects").json()

    # Positive control: a valid overlay is applied over the baseline.
    overlay.write_text("priorities: {project-a: 66}")
    assert boot()["project-a"]["priority"] == 66

    overlay.write_text("priorities: {project-a: .inf}")
    # Documented: a malformed overlay is ignored and the baseline stands.
    assert boot()["project-a"]["priority"] == 55


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param(
            "1",
            marks=pytest.mark.xfail(
                strict=True,
                raises=TypeError,
                reason="config.py:426 ProfileSpec(**cfg) on a scalar profile entry "
                "raises TypeError naming no file",
            ),
        ),
        pytest.param(
            "[1]",
            marks=pytest.mark.xfail(
                strict=True,
                raises=TypeError,
                reason="config.py:426 ProfileSpec(**cfg) on a list profile entry "
                "raises TypeError naming no file",
            ),
        ),
        pytest.param(
            "{name: other}",
            marks=pytest.mark.xfail(
                strict=True,
                raises=TypeError,
                reason="config.py:426 a profile entry with its own `name:` key raises "
                "TypeError (multiple values for 'name') naming no file",
            ),
        ),
    ],
)
def test_load_profiles_non_mapping_entry_is_valueerror_naming_the_file(tmp_path, entry):
    # Positive control: a mapping entry loads to exact values; a bad field
    # value is already a ValueError (pydantic's ValidationError).
    good = _write(tmp_path, "profiles.yaml", "profiles: {p: {cpus: 3, vram_gb: 4}}")
    assert load_profiles(good) == {"p": ProfileSpec(name="p", cpus=3, vram_gb=4)}
    with pytest.raises(ValueError, match="cpus"):
        load_profiles(_write(tmp_path, "profiles.yaml", "profiles: {p: {cpus: many}}"))

    bad = _write(tmp_path, "profiles.yaml", f"profiles: {{p: {entry}}}")
    _refused_naming(load_profiles, bad)


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="config.py:426 a profile with every key commented out (null) raises "
    "TypeError, where `_section` reads null as empty",
)
def test_load_profiles_null_entry_is_empty_or_refused_by_name(tmp_path):
    # Positive control: an empty mapping entry is a profile of all defaults.
    good = _write(tmp_path, "profiles.yaml", "profiles: {p: {}}")
    assert load_profiles(good) == {"p": ProfileSpec(name="p")}

    bad = _write(tmp_path, "profiles.yaml", "profiles:\n  p:\n    # cpus: 3\n")
    try:
        loaded = load_profiles(bad)
    except ValueError as e:
        assert "profiles.yaml" in str(e), str(e)
    else:
        assert loaded == {"p": ProfileSpec(name="p")}


_VALID_RULE = "{id: r, match: [{command_regex: '^train'}], suggest_profile: p, confidence: high}"


@pytest.mark.parametrize(
    ("rules", "raised", "why"),
    [
        ("[1]", AttributeError, "a scalar rule entry: `r.get` on an int (config.py:447)"),
        ("[null]", AttributeError, "a null rule entry: `r.get` on None (config.py:447)"),
        ("[[1]]", AttributeError, "a list rule entry: `r.get` on a list (config.py:447)"),
        (
            "[{id: r, match: [], confidence: high}]",
            KeyError,
            "a rule missing `suggest_profile` (config.py:457)",
        ),
        (
            "[{match: [], suggest_profile: p, confidence: high}]",
            KeyError,
            "a rule missing `id` (config.py:454)",
        ),
        (
            "[{id: r, match: [], suggest_profile: p}]",
            KeyError,
            "a rule missing `confidence` (config.py:458)",
        ),
        (
            "[{id: r, match: [1], suggest_profile: p, confidence: high}]",
            TypeError,
            "a scalar match entry: `in` on an int (config.py:448)",
        ),
        (
            "[{id: r, match: [null], suggest_profile: p, confidence: high}]",
            TypeError,
            "a null match entry: `in` on None (config.py:448)",
        ),
        (
            "[{id: r, match: [command_regex], suggest_profile: p, confidence: high}]",
            TypeError,
            "a bare-string match entry: str indexed by str (config.py:449)",
        ),
    ],
    ids=[
        "scalar-rule",
        "null-rule",
        "list-rule",
        "no-suggest_profile",
        "no-id",
        "no-confidence",
        "scalar-match",
        "null-match",
        "bare-string-match",
    ],
)
def test_load_classifier_rules_bad_rule_is_valueerror_naming_the_file(
    tmp_path, request, rules, raised, why
):
    request.applymarker(
        pytest.mark.xfail(
            strict=True,
            raises=raised,
            reason=f"load_classifier_rules on {why} raises {raised.__name__} naming no file",
        )
    )
    # Positive control: a valid rule loads to the exact ClassifierRule.
    good = _write(tmp_path, "classifier.yaml", f"rules: [{_VALID_RULE}]")
    assert load_classifier_rules(good) == [
        ClassifierRule(
            id="r",
            match_regexes=["^train"],
            match_contains=[],
            suggest_profile="p",
            confidence="high",
        )
    ]

    bad = _write(tmp_path, "classifier.yaml", f"rules: {rules}")
    _refused_naming(load_classifier_rules, bad)


@pytest.mark.parametrize(
    ("rule", "why"),
    [
        (
            "{id: r, match: [{command_regex: '('}], suggest_profile: p, confidence: high}",
            "an uncompilable command_regex: re.error in classifier.py:15",
        ),
        (
            "{id: r, match: [{command_regex: 1}], suggest_profile: p, confidence: high}",
            "a non-string command_regex: TypeError in classifier.py:15",
        ),
        (
            "{id: r, match: [{command_contains: 1}], suggest_profile: p, confidence: high}",
            "a non-string command_contains: TypeError in classifier.py:24",
        ),
        (
            "{id: r, match: [{command_regex: '.'}], suggest_profile: p, confidence: certain}",
            "a confidence outside high/medium/low: ClassifyResult validation in classifier.py:16",
        ),
    ],
    ids=["bad-regex", "int-regex", "int-contains", "bad-confidence"],
)
def test_classifier_rule_accepted_at_load_does_not_500_classify(
    tmp_path, sample_projects_yaml, sample_profiles_yaml, request, rule, why
):
    request.applymarker(
        pytest.mark.xfail(
            strict=True,
            raises=AssertionError,
            reason=f"load_classifier_rules (config.py:430) accepts {why}; the broker "
            "boots and every POST /classify reaching the rule returns 500",
        )
    )
    classifier = tmp_path / "classifier.yaml"

    def boot() -> TestClient:
        app = build_app(
            db_url=f"sqlite:///{tmp_path}/jobd.db",
            projects_path=sample_projects_yaml,
            profiles_path=sample_profiles_yaml,
            classifier_path=classifier,
            logs_path=tmp_path / "logs",
        )
        return TestClient(app, raise_server_exceptions=False)

    # Positive control: a valid rule classifies a matching command exactly.
    classifier.write_text(f"rules: [{_VALID_RULE}]")
    resp = boot().post("/classify", json={"cmd": "train now"})
    assert resp.status_code == 200
    assert resp.json() == {
        "heavy": True,
        "rule_id": "r",
        "suggest_profile": "p",
        "confidence": "high",
        "reason": "matched regex: ^train",
    }

    classifier.write_text(f"rules: [{rule}]")
    try:
        client = boot()
    except ValueError as e:  # refused at load, naming the file: the fix
        assert "classifier.yaml" in str(e), str(e)
        return
    resp = client.post("/classify", json={"cmd": "train now"})
    # Loaded and kept: /classify must still answer, not 500 on every call.
    assert resp.status_code == 200, (resp.status_code, resp.text)
