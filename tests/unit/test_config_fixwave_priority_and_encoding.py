"""Regression tests for the config.py fix wave of 2026-12-19.

- `defaults.priority` stands in for an absent top-level `priority`
  (docs/projects-yaml.md §9). Before, such an entry was skipped as
  not-a-project, so a project with `roots:` and only `defaults.priority` was
  refused as having "no priority".
- A `defaults.priority` the `defaults:` bounds refuse cannot stand in. The
  entry is skipped as before, but the refusal is logged; before, the entry
  vanished without a word.
- A fractional top-level priority still loads truncated (#305 pins that), but
  the truncation is logged naming the value.
- The overlay and `projects.local.yaml` are read as UTF-8 whatever the locale.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from jobd.config import ProjectEntry, load_classifier_rules, load_profiles, load_projects

REPO = Path(__file__).resolve().parents[2]


def test_a_project_with_roots_and_only_defaults_priority_loads(tmp_path):
    path = tmp_path / "projects.yaml"
    path.write_text("projects:\n  alpha: {roots: [/srv/alpha], defaults: {priority: 65}}\n")
    got = load_projects(path)["alpha"]
    assert (got.priority, got.defaults.priority, got.roots) == (65, 65, ["/srv/alpha"])
    # Control: with neither priority, roots are still refused as before.
    path.write_text("projects:\n  alpha: {roots: [/srv/alpha], defaults: {max_wall_s: 9}}\n")
    with pytest.raises(ValueError, match="declares roots but no priority"):
        load_projects(path)


@pytest.mark.parametrize(
    ("bad", "shown"), [("150", "150"), ("7.9", "7.9"), ("high", "'high'"), ("true", "True")]
)
def test_a_refused_defaults_priority_cannot_stand_in_and_says_so(tmp_path, caplog, bad, shown):
    path = tmp_path / "projects.yaml"
    # Positive control: a valid one stands in.
    path.write_text("projects:\n  alpha: {defaults: {priority: 90, max_wall_s: 9}}\n")
    assert load_projects(path)["alpha"].priority == 90

    path.write_text(
        f"projects:\n  alpha: {{defaults: {{priority: {bad}, max_wall_s: 9}}}}\n"
        "  beta: {priority: 50}\n"
    )
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        got = load_projects(path)
    # Skipped as an entry with no priority always was; the rest still loads.
    assert got == {"beta": ProjectEntry(priority=50), "_default": ProjectEntry(priority=40)}
    assert f"defaults.priority={shown} is not an int in [0, 100]" in caplog.text
    # With roots, the entry is refused rather than dropped (audit 2026-09-02 C-2).
    path.write_text(f"projects:\n  alpha: {{roots: [/srv/a], defaults: {{priority: {bad}}}}}\n")
    with pytest.raises(ValueError, match="declares roots but no priority"):
        load_projects(path)


def test_the_top_level_priority_still_wins_over_defaults_priority(tmp_path, caplog):
    path = tmp_path / "projects.yaml"
    path.write_text("projects:\n  alpha: {priority: 30, defaults: {priority: 150}}\n")
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        got = load_projects(path)["alpha"]
    assert (got.priority, got.defaults.priority) == (30, None)
    # The refused default is warned about once, not once per lookup.
    assert caplog.text.count("defaults.priority=150") == 1


def test_a_fractional_priority_is_truncated_out_loud(tmp_path, caplog):
    path = tmp_path / "projects.yaml"
    # Control: whole numbers, including a whole float, load without a word.
    path.write_text("projects:\n  a: {priority: 55}\n  b: {priority: 60.0}\n")
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        got = load_projects(path)
    assert (got["a"].priority, got["b"].priority) == (55, 60)
    assert caplog.text == ""

    path.write_text("projects:\n  a: {priority: 1.9}\n")
    with caplog.at_level(logging.WARNING, logger="jobd.config"):
        assert load_projects(path)["a"].priority == 1
    assert "projects.yaml 'a': priority 1.9 is not a whole number — using 1" in caplog.text


_LOAD_OVERLAYS = """
import json, sys
from jobd import config
out = {}
for name, call in (
    ("overrides", lambda: config.load_project_overrides(sys.argv[1])),
    ("local", lambda: sorted(config.load_local_projects(sys.argv[2]))),
):
    try:
        out[name] = call()
    except Exception as e:
        out[name] = f"{type(e).__name__}: {e}"
print(json.dumps(out))
"""


def test_the_overlay_and_local_projects_read_utf8_under_an_ascii_locale(tmp_path):
    overlay = tmp_path / "project-priorities.yaml"
    overlay.write_text("# naïve — comment\npriorities:\n  café: 60\n", encoding="utf-8")
    local = tmp_path / "projects.local.yaml"
    local.write_text("# — private\nprojects:\n  café: {priority: 70}\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LC_", "PYTHON"))}
    env.update(LC_ALL="C", LANG="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")

    def run(extra: dict[str, str]) -> dict:
        proc = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(_LOAD_OVERLAYS), str(overlay), str(local)],
            env={**env, **extra},
            cwd=REPO,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        return json.loads(proc.stdout)

    expected = {"overrides": {"café": 60}, "local": ["café"]}
    # Positive control: in UTF-8 mode both load.
    assert run({"PYTHONUTF8": "1"}) == expected
    # The ASCII locale reads them the same.
    assert run({}) == expected


@pytest.mark.parametrize(
    ("loader", "filename", "good", "empty"),
    [
        (load_profiles, "profiles.yaml", "profiles:\n  gpu: {cpus: 2}\n", {}),
        (
            load_classifier_rules,
            "classifier.yaml",
            "rules:\n  - {id: r, match: [], suggest_profile: s, confidence: low}\n",
            [],
        ),
    ],
)
def test_an_optional_config_that_is_not_utf8_is_skipped_like_an_unreadable_one(
    tmp_path, caplog, loader, filename, good, empty
):
    """`load_profiles` / `load_classifier_rules` document that a file which
    cannot be read must not stop the broker, and caught OSError for it. A file
    that is not UTF-8 cannot be read either (UnicodeDecodeError, a ValueError),
    and since reads became UTF-8 on every locale, a legacy-encoded file that
    loaded under a matching locale reaches it."""
    path = tmp_path / filename
    # Positive control: the valid file loads.
    path.write_text(good)
    assert len(loader(path)) == 1

    path.write_bytes(good.replace("s,", "caf\xe9,").encode("latin-1") + b"# \xe9\n")
    with caplog.at_level(logging.INFO, logger="jobd.config"):
        assert loader(path) == empty
    assert str(path) in caplog.text
    assert "can't decode" in caplog.text
