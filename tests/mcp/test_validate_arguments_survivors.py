"""What `_validate_arguments` tells an agent, compared whole (#189).

The nightly mutation run left `_validate_arguments`' mutants alive (23 there,
18 of 64 locally): its tests checked the error kind, or that "extra" appeared
somewhere in the hint, so the separators joining the error paths, the moves and
the messages, the rule that a key under `extra` which is also a top-level
argument is misplaced (and one that is unknown at both levels is not), and the
same rule for an object without declared `properties`, were observed by no test.

Every expected message and hint below is spelled out literally, not built from
`jobd.mcp.server` or `jsonschema` (a value read from the code under test agrees
with it whatever it says). Each refusal runs beside a valid call that returns
None in the same test.
"""

from __future__ import annotations

import pytest
from jsonschema import Draft202012Validator

import jobd.mcp.server as server_mod
from jobd.mcp.server import InvalidArguments, _validate_arguments

BASE = {"command": "x", "project": "p", "cwd": "/x"}
SUBMIT_HINT = "Check the inputSchema for jobd_submit: allowed keys, required fields and types."


def _refusal(name: str, arguments: dict) -> tuple[str, str]:
    with pytest.raises(InvalidArguments) as ei:
        _validate_arguments(name, arguments)
    return str(ei.value), ei.value.hint


def test_valid_submit_returns_none():
    assert _validate_arguments("jobd_submit", dict(BASE, extra={"vram_gb": 20})) is None
    assert _validate_arguments("jobd_status", {"job_id": 7}) is None


def test_keys_at_the_wrong_level_point_both_ways_joined_with_semicolons():
    # Positive control: the same keys at the right levels pass.
    assert _validate_arguments("jobd_submit", dict(BASE, gpu=True, extra={"vram_gb": 20})) is None
    message, hint = _refusal(
        "jobd_submit",
        dict(BASE, vram_gb=1, extra={"vram_gb": "x", "gpu": True, "cwd": "/y"}),
    )
    assert message == (
        "<arguments>: Additional properties are not allowed ('vram_gb' was unexpected); "
        "extra: Additional properties are not allowed ('cwd', 'gpu' were unexpected); "
        "extra/vram_gb: 'x' is not of type 'number'"
    )
    assert hint == (
        "`vram_gb` belongs under `extra`; "
        "`extra.gpu` belongs at the top level; "
        "`extra.cwd` belongs at the top level. " + SUBMIT_HINT
    )


def test_a_top_level_key_sent_under_extra_is_named():
    assert _validate_arguments("jobd_submit", dict(BASE, wait=True)) is None
    message, hint = _refusal("jobd_submit", dict(BASE, extra={"wait": True}))
    assert message == "extra: Additional properties are not allowed ('wait' was unexpected)"
    assert hint == "`extra.wait` belongs at the top level. " + SUBMIT_HINT


def test_a_nested_error_path_is_slash_joined():
    assert _validate_arguments("jobd_submit", dict(BASE, extra={"vram_gb": 8})) is None
    message, hint = _refusal("jobd_submit", dict(BASE, extra={"vram_gb": "x"}))
    assert message == "extra/vram_gb: 'x' is not of type 'number'"
    assert hint == SUBMIT_HINT


def test_a_key_unknown_at_every_level_gets_no_move():
    assert _validate_arguments("jobd_submit", dict(BASE)) is None
    # Unknown at the top: not a property of `extra` either.
    message, hint = _refusal("jobd_submit", dict(BASE, bogus=1))
    assert message == "<arguments>: Additional properties are not allowed ('bogus' was unexpected)"
    assert hint == SUBMIT_HINT
    # Unknown under `extra`: not a top-level argument either.
    message, hint = _refusal("jobd_submit", dict(BASE, extra={"bogus": 1}))
    assert message == "extra: Additional properties are not allowed ('bogus' was unexpected)"
    assert hint == SUBMIT_HINT


def test_an_object_sent_for_a_property_without_declared_properties():
    # `needs` declares no `properties`; an object sent for it is a type error,
    # and its unknown keys are not reported as misplaced.
    assert _validate_arguments("jobd_submit", dict(BASE, needs=["cuda"])) is None
    message, hint = _refusal("jobd_submit", dict(BASE, needs={"bogus": 1}))
    assert message == "needs: {'bogus': 1} is not of type 'array'"
    assert hint == SUBMIT_HINT


def test_a_schema_without_properties_still_refuses_with_the_plain_hint(monkeypatch):
    """The hint is derived from whatever schema is registered, so a tool with
    no `properties` must refuse an extra key, not crash on the lookup."""
    schema = {"type": "object", "additionalProperties": False}
    monkeypatch.setitem(server_mod._VALIDATORS, "bare", Draft202012Validator(schema))
    assert _validate_arguments("bare", {}) is None
    message, hint = _refusal("bare", {"x": 1})
    assert message == "<arguments>: Additional properties are not allowed ('x' was unexpected)"
    assert hint == "Check the inputSchema for bare: allowed keys, required fields and types."


def test_a_key_valid_at_both_levels_is_not_called_misplaced(monkeypatch):
    """No live schema has a key that is valid both at the top level and inside
    a nested object; the rule must hold when one does."""
    schema = {
        "type": "object",
        "properties": {
            "a": {"type": "integer"},
            "z": {"type": "integer"},
            "opts": {
                "type": "object",
                "properties": {"a": {"type": "integer"}},
                "additionalProperties": False,
            },
        },
        "required": ["z"],
        "additionalProperties": False,
    }
    monkeypatch.setitem(server_mod._VALIDATORS, "both", Draft202012Validator(schema))
    assert _validate_arguments("both", {"z": 1, "opts": {"a": 1}}) is None
    message, hint = _refusal("both", {"opts": {"a": 1}})
    assert message == "<arguments>: 'z' is a required property"
    assert hint == "Check the inputSchema for both: allowed keys, required fields and types."
