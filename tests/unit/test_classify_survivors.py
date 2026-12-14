"""`classify`'s whole verdict, compared as one value, for each way a rule can match.

The nightly mutation run (#189) left 8 mutants of `jobd.classifier.classify`
alive. tests/test_classifier.py reads `heavy`, `rule_id` and sometimes the profile
and confidence, but never `reason`, and its one substring-match test reads only
`heavy` and `rule_id`. So the reason text of both match kinds, the profile and
confidence a substring match carries, and the order the two kinds are tried in
could all change unseen. Each test here compares the whole `ClassifyResult`.
"""

from __future__ import annotations

from jobd.classifier import classify
from jobd.config import ClassifierRule
from jobd.models import ClassifyResult


def _rule(rule_id, *, regexes=(), contains=(), profile="small", confidence="high"):
    return ClassifierRule(
        id=rule_id,
        match_regexes=list(regexes),
        match_contains=list(contains),
        suggest_profile=profile,
        confidence=confidence,
    )


def test_a_regex_match_carries_the_rule_and_names_the_pattern():
    rules = [_rule("lora", regexes=[r"^train_\d+"], profile="gpu-heavy", confidence="medium")]
    assert classify("train_5 --fast", rules) == ClassifyResult(
        heavy=True,
        rule_id="lora",
        suggest_profile="gpu-heavy",
        confidence="medium",
        reason=r"matched regex: ^train_\d+",
    )
    # Positive control for the miss: the same rule leaves an unrelated command light.
    assert classify("ls -la", rules) == ClassifyResult(heavy=False)


def test_a_substring_match_carries_the_rule_and_names_the_substring():
    rules = [_rule("gan", contains=["stylegan2"], profile="gpu-xl", confidence="low")]
    assert classify("python train.py --cfg stylegan2-ada", rules) == ClassifyResult(
        heavy=True,
        rule_id="gan",
        suggest_profile="gpu-xl",
        confidence="low",
        reason="contains: stylegan2",
    )
    assert classify("python train.py --cfg resnet", rules) == ClassifyResult(heavy=False)


def test_a_regex_is_searched_anywhere_in_the_command_not_only_at_its_start():
    rules = [_rule("make", regexes=[r"make -j\d+"])]
    assert classify("cd build && make -j8", rules).reason == r"matched regex: make -j\d+"


def test_a_rule_tries_every_regex_then_every_substring_before_the_next_rule():
    first = _rule("first", regexes=[r"^nomatch", r"^bash "], contains=["zzz", "train"])
    second = _rule("second", regexes=[r"train"])
    # The first rule's second regex wins over its own substrings and over the next rule.
    assert classify("bash train.sh", [first, second]).reason == "matched regex: ^bash "
    # No regex of the first rule matches: its second substring is tried before rule two.
    got = classify("python train.py", [first, second])
    assert (got.rule_id, got.reason) == ("first", "contains: train")
    # Neither kind in the first rule matches: the second rule is reached.
    got = classify("x-train-y", [_rule("first", regexes=[r"^a"], contains=["b"]), second])
    assert (got.rule_id, got.reason) == ("second", "matched regex: train")


def test_no_rules_means_not_heavy_with_nothing_else_set():
    assert classify("anything", []) == ClassifyResult(heavy=False)
    assert classify("anything", []).model_dump() == {
        "heavy": False,
        "rule_id": None,
        "suggest_profile": None,
        "confidence": None,
        "reason": None,
    }
