"""`load_profiles` and `load_classifier_rules`: the two optional config files
besides projects.yaml.

The nightly mutation run (#189) left both "no usable file" log lines unread,
a file without its top-level key never loaded, a rule with no `match:` or no
`host_aware` never read, and a `match:` item carrying only one of its two keys
never offered. Every result below is compared whole and every log record by
logger, level and rendered message.
"""

from __future__ import annotations

import logging

from jobd.config import ClassifierRule, load_classifier_rules, load_profiles
from jobd.models import JobRequires, ProfileSpec


def _records(caplog) -> list[tuple[str, int, str]]:
    return [(r.name, r.levelno, r.getMessage()) for r in caplog.records]


# --- load_profiles ----------------------------------------------------------


def test_a_missing_profiles_file_is_empty_and_says_why(tmp_path, caplog):
    path = tmp_path / "profiles.yaml"
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert load_profiles(path) == {}
    assert _records(caplog) == [
        (
            "jobd.config",
            logging.INFO,
            f"no usable profiles.yaml at {path} "
            f"([Errno 2] No such file or directory: '{path}'); no profiles defined",
        )
    ]


def test_every_profile_is_read_whole_under_its_own_name(tmp_path, caplog):
    path = tmp_path / "profiles.yaml"
    path.write_text(
        "profiles:\n"
        "  big:\n"
        "    vram_gb: 20\n"
        "    preemptible: true\n"
        "    host_hint: desk\n"
        "    requires: {gpu: true}\n"
        "  small: {cpus: 2}\n"
    )
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert load_profiles(path) == {
            "big": ProfileSpec(
                name="big",
                vram_gb=20,
                preemptible=True,
                host_hint="desk",
                requires=JobRequires(gpu=True),
            ),
            "small": ProfileSpec(name="small", cpus=2),
        }
    assert _records(caplog) == []


def test_a_profiles_file_with_no_profiles_is_empty(tmp_path):
    path = tmp_path / "profiles.yaml"
    for text in ("", "other: 1\n", "profiles: {}\n"):
        path.write_text(text)
        assert load_profiles(path) == {}


# --- load_classifier_rules --------------------------------------------------


def test_a_missing_classifier_file_is_empty_and_says_why(tmp_path, caplog):
    path = tmp_path / "classifier.yaml"
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert load_classifier_rules(path) == []
    assert _records(caplog) == [
        (
            "jobd.config",
            logging.INFO,
            f"no usable classifier.yaml at {path} "
            f"([Errno 2] No such file or directory: '{path}'); no classifier rules",
        )
    ]


def test_every_rule_is_read_whole(tmp_path):
    path = tmp_path / "classifier.yaml"
    path.write_text(
        "rules:\n"
        "  - id: train\n"
        "    match:\n"
        "      - command_regex: 'train\\.py'\n"
        "      - command_contains: accelerate\n"
        "      - {command_regex: 'lora', command_contains: sdxl}\n"
        "    suggest_profile: big\n"
        "    confidence: high\n"
        "    host_aware: true\n"
        "  - id: bare\n"
        "    suggest_profile: small\n"
        "    confidence: low\n"
    )
    assert load_classifier_rules(path) == [
        ClassifierRule(
            id="train",
            match_regexes=["train\\.py", "lora"],
            match_contains=["accelerate", "sdxl"],
            suggest_profile="big",
            confidence="high",
            host_aware=True,
        ),
        # No `match:` and no `host_aware`: empty lists and False, not None.
        ClassifierRule(
            id="bare",
            match_regexes=[],
            match_contains=[],
            suggest_profile="small",
            confidence="low",
            host_aware=False,
        ),
    ]
    assert load_classifier_rules(path)[1].host_aware is False


def test_a_classifier_file_with_no_rules_is_empty(tmp_path):
    path = tmp_path / "classifier.yaml"
    for text in ("", "other: 1\n", "rules: []\n"):
        path.write_text(text)
        assert load_classifier_rules(path) == []
