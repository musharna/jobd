"""Tests for the 24 mutants of `jobd.mcp.schemas._extra_properties` that the
nightly mutation run (#189) left alive.

Why every one of them survived: the function has one call, made while `schemas`
is imported (`_EXTRA_PROPERTIES, _SUBMIT_DEFS = _extra_properties()`), and every
existing test read those two constants. mutmut chooses the mutant when the
function is CALLED, in a process that imported the module before it chose, so
the import-time call always ran the original and no mutant ever executed. Its
stats credit a call made outside any test to the first test that tears down, so
the only test "covering" the function was an unrelated one (the first in the
suite, tests/integration/test_adopt_live.py).

A test that reads the constants cannot see a mutant; one that calls the function
can. These tests call it themselves, at test time, and compare what it returns
with the broker's own models and with what the server's validator does with it.
"""

from __future__ import annotations

from collections.abc import Iterator

from jsonschema import Draft202012Validator

from jobd.mcp import schemas
from jobd.models import JobRequires, JobSubmit

# The keys `extra` takes, spelled out. This set is the surface an agent is told
# about (SUBMIT_INPUT's `extra` description names each one). A field added to
# JobSubmit reaches `extra` on its own, so the first test below fails until this
# list and that description name it too: a change to what agents may send is
# made on purpose.
EXPECTED_EXTRA_KEYS = frozenset(
    {
        "profile",
        "preemptible",
        "env",
        "session_id",
        "depends_on",
        "depends_on_any_exit",
        "vram_gb",
        "ram_gb",
        "max_wall_s",
        "idle_timeout_s",
        "scheduling_timeout_s",
        "max_retries",
        "retry_delay_s",
        "checkpoint_grace_s",
        "count",
        "sweep",
        "priority",
        "arch",
        "os",
        "idempotent",
    }
)

# `extra` keys that are the schema of a field of JobRequires, not of JobSubmit.
FROM_REQUIRES = ("arch", "os", "idempotent")


def _refs(node: object) -> Iterator[str]:
    """Every `$ref` string anywhere under `node`."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "$ref" and isinstance(value, str):
                yield value
            else:
                yield from _refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _refs(value)


class _ModelWithoutDefs:
    """`JobSubmit` as `_extra_properties` reads it, for a model with no nested
    models: its own JSON schema, minus `$defs`."""

    @staticmethod
    def model_json_schema() -> dict:
        schema = JobSubmit.model_json_schema()
        schema.pop("$defs", None)
        return schema


def test_extra_takes_exactly_the_documented_keys_and_none_the_server_owns():
    props, _ = schemas._extra_properties()

    assert set(props) == EXPECTED_EXTRA_KEYS, (
        f"extra's keys changed: added {sorted(set(props) - EXPECTED_EXTRA_KEYS)}, "
        f"removed {sorted(EXPECTED_EXTRA_KEYS - set(props))}. If that is intended, update "
        "EXPECTED_EXTRA_KEYS and the `extra` description in SUBMIT_INPUT."
    )
    # The other half, beside the check above that everything it does take is
    # there: what the server sets or a top-level argument carries is refused.
    for refused in (
        "dry_run",
        "submitted_via",
        "priority_delta",
        "cmd",
        "cwd",
        "project",
        "host_pin",
        "requires",
        "fast_path",
        "gpu",
        "needs",
        "host",
    ):
        assert refused not in props, refused

    # `tools._build_submit_payload` merges `extra` into the top-level arguments
    # with `setdefault`, and relies on the two key sets being disjoint. The
    # check is not vacuous: the top level does name the keys it must not share.
    top_level = set(schemas.SUBMIT_INPUT["properties"])
    assert {"dry_run", "host", "gpu", "needs"} <= top_level
    assert not set(props) & top_level, sorted(set(props) & top_level)


def test_each_extra_property_is_the_brokers_own_schema_for_its_field():
    props, _ = schemas._extra_properties()
    submit = JobSubmit.model_json_schema()["properties"]
    requires = JobRequires.model_json_schema()["properties"]

    for key in sorted(EXPECTED_EXTRA_KEYS):
        if key in FROM_REQUIRES:
            want = requires[key]
        elif key == "priority":
            want = submit["priority_delta"]  # extra's name for it
        else:
            want = submit[key]
        assert props[key] == want, key

    # By value as well, so a source mix-up cannot make both sides agree.
    count = props["count"]
    assert (count["type"], count["minimum"], count["maximum"], count["default"]) == (
        "integer",
        1,
        1000,
        1,
    )
    assert (props["priority"]["type"], props["priority"]["default"]) == ("integer", 0)
    assert (props["arch"]["type"], props["arch"]["default"]) == ("string", "any")
    assert (props["os"]["type"], props["os"]["default"]) == ("string", "any")
    assert (props["idempotent"]["type"], props["idempotent"]["default"]) == ("boolean", False)


def test_extra_defs_are_the_submit_models_and_every_ref_in_extra_resolves():
    props, defs = schemas._extra_properties()

    assert defs == JobSubmit.model_json_schema()["$defs"]
    assert "SweepAxis" in defs

    refs = set(_refs(props))
    assert refs, "no $ref found under extra: the walk below would pass on nothing"
    for ref in sorted(refs):
        assert ref.startswith("#/$defs/"), ref
        assert ref.removeprefix("#/$defs/") in defs, ref

    # With the validator the server uses, on the two return values together.
    schema = {"type": "object", "additionalProperties": False, "properties": props, "$defs": defs}
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    assert list(validator.iter_errors({"sweep": [{"key": "lr", "values": ["0.1", "0.01"]}]})) == []
    refused = list(validator.iter_errors({"sweep": [{"key": "", "values": []}]}))
    assert sorted(e.validator for e in refused) == ["minItems", "minLength"]


def test_extra_defs_are_an_empty_object_when_the_model_has_none(monkeypatch):
    # Control: the real model has defs, and they come back whole.
    _, real_defs = schemas._extra_properties()
    assert real_defs
    assert real_defs == JobSubmit.model_json_schema()["$defs"]

    monkeypatch.setattr(schemas, "JobSubmit", _ModelWithoutDefs)
    props, defs = schemas._extra_properties()

    assert defs == {}
    assert type(defs) is dict
    assert set(props) == EXPECTED_EXTRA_KEYS
    # `{}` is a schema's `$defs`; None is not, and SUBMIT_INPUT embeds this value.
    Draft202012Validator.check_schema({"type": "object", "$defs": defs})


def test_submit_input_advertises_what_the_function_returns():
    # What an agent is told, and what the server enforces, is this function's
    # result. A hand edit of SUBMIT_INPUT that drifts from it fails here.
    props, defs = schemas._extra_properties()

    assert schemas.SUBMIT_INPUT["properties"]["extra"]["properties"] == props
    assert schemas.SUBMIT_INPUT["$defs"] == defs
