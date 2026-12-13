"""`_parse_defaults`: one project's `defaults:` block from projects.yaml.

The nightly mutation run (#189) left 10 of this function's mutants alive: the
tests set several keys at once and only ever valid ones, so the bounds were
never hit exactly, a bool posing as an int was never offered, `requires: null`
was never written, and neither warning was read. Every result below is the
whole `ProjectDefaults`, every warning is compared by logger, level and
rendered text, and every refusal sits beside the same key accepted.

`_DEFAULTS_KEYS` is a set, so the order the keys are visited in changes with
the hash seed. The cases that guard the loop's `continue`s therefore run once
per key: whichever order the run has, all but one of them puts a key after
the one that is skipped.
"""

from __future__ import annotations

import logging

import pytest

from jobd.config import _DEFAULTS_KEYS, ProjectDefaults, _parse_defaults
from jobd.models import JobRequires

_VALID = {
    "max_wall_s": 7200,
    "idle_timeout_s": 900,
    "checkpoint_grace_s": 45,
    "host_pin": "desk",
    "requires": {"gpu": True, "needs": ["cuda"]},
    "preemptible": False,
    "priority": 55,
    "escalate_to_arc": False,
}
_VALID_PARSED = ProjectDefaults(
    max_wall_s=7200,
    idle_timeout_s=900,
    checkpoint_grace_s=45,
    host_pin="desk",
    requires=JobRequires(gpu=True, needs=["cuda"]),
    preemptible=False,
    priority=55,
    escalate_to_arc=False,
)


def _records(caplog) -> list[tuple[str, int, str]]:
    return [(r.name, r.levelno, r.getMessage()) for r in caplog.records]


def test_the_table_of_keys_is_every_field_of_project_defaults():
    assert set(_VALID) == _DEFAULTS_KEYS


@pytest.mark.parametrize("raw", [None, [], "max_wall_s: 5", 7])
def test_a_block_that_is_not_a_mapping_gives_empty_defaults(raw):
    assert _parse_defaults(raw) == ProjectDefaults()
    # Positive control: a mapping in the same place is read.
    assert _parse_defaults({"priority": 3}) == ProjectDefaults(priority=3)


def test_every_valid_key_is_read_and_nothing_is_logged(caplog):
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert _parse_defaults(dict(_VALID)) == _VALID_PARSED
    assert _records(caplog) == []


@pytest.mark.parametrize("key", sorted(_VALID))
def test_each_key_alone_is_read(key):
    """A key is read whatever other keys are absent (the absent ones are
    skipped, not a reason to stop)."""
    assert _parse_defaults({key: _VALID[key]}) == ProjectDefaults(
        **{key: getattr(_VALID_PARSED, key)}
    )


@pytest.mark.parametrize("key", sorted(_VALID))
def test_each_key_set_to_null_is_unset(key, caplog):
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert _parse_defaults({key: None}) == ProjectDefaults()
    assert _records(caplog) == []


def test_requires_null_is_none_not_an_empty_value():
    parsed = _parse_defaults({"requires": None, "priority": 1})
    assert parsed.requires is None
    assert parsed == ProjectDefaults(priority=1)


def test_a_requires_that_is_not_a_mapping_is_ignored():
    assert _parse_defaults({"requires": ["cuda"], "priority": 1}) == ProjectDefaults(priority=1)
    # Positive control: a mapping is read into JobRequires.
    assert _parse_defaults({"requires": {"arch": "arm64"}}) == ProjectDefaults(
        requires=JobRequires(arch="arm64")
    )


@pytest.mark.parametrize(
    ("key", "lo", "hi"),
    [
        ("max_wall_s", 1, 7 * 24 * 3600),
        ("idle_timeout_s", 1, 24 * 3600),
        ("checkpoint_grace_s", 1, 300),
        ("priority", 0, 100),
    ],
)
def test_each_bound_is_inclusive_and_one_past_it_is_dropped_with_a_warning(key, lo, hi, caplog):
    assert _parse_defaults({key: lo}) == ProjectDefaults(**{key: lo})
    assert _parse_defaults({key: hi}) == ProjectDefaults(**{key: hi})
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert _parse_defaults({key: lo - 1}) == ProjectDefaults()
        assert _parse_defaults({key: hi + 1}) == ProjectDefaults()
    assert _records(caplog) == [
        (
            "jobd.config",
            logging.WARNING,
            f"projects.yaml defaults.{key}={v!r} is not an int in [{lo}, {hi}] — ignoring it",
        )
        for v in (lo - 1, hi + 1)
    ]


@pytest.mark.parametrize("bad", [True, False, "60", 60.0])
def test_a_bounded_key_that_is_not_a_plain_int_is_dropped(bad, caplog):
    """`True` is an int to Python and inside [0, 100]; it is still not a
    priority."""
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert _parse_defaults({"priority": bad}) == ProjectDefaults()
    assert _records(caplog) == [
        (
            "jobd.config",
            logging.WARNING,
            f"projects.yaml defaults.priority={bad!r} is not an int in [0, 100] — ignoring it",
        )
    ]
    assert _parse_defaults({"priority": 1}) == ProjectDefaults(priority=1)


@pytest.mark.parametrize(
    ("key", "bad", "type_name"),
    [
        ("host_pin", 5, "str"),
        ("preemptible", "yes", "bool"),
        ("escalate_to_arc", 1, "bool"),
    ],
)
def test_a_typed_key_of_the_wrong_type_is_dropped_with_a_warning(key, bad, type_name, caplog):
    with caplog.at_level(logging.DEBUG, logger="jobd.config"):
        assert _parse_defaults({key: bad}) == ProjectDefaults()
    assert _records(caplog) == [
        (
            "jobd.config",
            logging.WARNING,
            f"projects.yaml defaults.{key}={bad!r} is not a {type_name} — ignoring it",
        )
    ]
    # Positive control: the right type in the same key is read.
    assert _parse_defaults({key: _VALID[key]}) == ProjectDefaults(**{key: _VALID[key]})


@pytest.mark.parametrize(
    "bad_key", ["max_wall_s", "idle_timeout_s", "checkpoint_grace_s", "priority"]
)
def test_one_out_of_bounds_key_drops_only_itself(bad_key):
    raw = dict(_VALID)
    raw[bad_key] = -5
    expected = dict(_VALID_PARSED.__dict__)
    expected[bad_key] = None
    assert _parse_defaults(raw) == ProjectDefaults(**expected)


def test_unknown_keys_are_ignored():
    assert _parse_defaults({"priority": 9, "future_key": 1}) == ProjectDefaults(priority=9)
