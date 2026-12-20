"""Property and table tests for the invariants of `jobd.mcp.schemas`.

The schemas are the MCP surface's only argument check (server._validate_arguments
runs each one before its tool), so the invariants are about agreement:

* every schema is well formed, closed at every level, and its advertised
  defaults satisfy its own constraints;
* a submit the schema accepts is one the broker's JobSubmit model accepts, and
  an `extra` integer the broker would refuse is refused here first;
* the blank-string and repeated-state rules hold for arbitrary text, not just
  the hand-picked cases in test_schemas_correctness.py;
* the bounds and defaults the schemas advertise are the ones the tools apply.

Values JSON cannot carry (NaN, infinities) and NUL bytes (refused by the broker's
own launchability validators, which no JSON Schema keyword expresses) are out of
the generated domain.
"""

from __future__ import annotations

import json
from typing import Any

import pydantic
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator, ValidationError

from jobd.mcp import schemas, tools
from jobd.mcp.server import _TOOLS, InvalidArguments, _validate_arguments
from jobd.mcp.tools import _build_submit_payload
from jobd.mcp.translate import xlate_submit_payload
from jobd.models import INT64_MAX, INT64_MIN, JobRequires, JobState, JobSubmit

ALL_SCHEMAS = {name: schema for name, _, schema, _, _ in _TOOLS}
SUBMIT = Draft202012Validator(schemas.SUBMIT_INPUT)
LIST = Draft202012Validator(schemas.LIST_INPUT)
EVENTS = Draft202012Validator(schemas.EVENTS_INPUT)
LOGS = Draft202012Validator(schemas.LOGS_INPUT)
STATES = [s.value for s in JobState]
BASE = {"command": "true", "project": "p", "cwd": "/home/u"}


def _subschemas(node: Any, path: str = "#"):
    """Every dict reachable from `node`, with a JSON-pointer-ish path."""
    if isinstance(node, dict):
        yield path, node
        for k, v in node.items():
            yield from _subschemas(v, f"{path}/{k}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _subschemas(v, f"{path}/{i}")


# --- structure -------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(ALL_SCHEMAS))
def test_every_schema_is_valid_draft_2020_12_and_json_serialisable(name):
    schema = ALL_SCHEMAS[name]
    Draft202012Validator.check_schema(schema)
    # tools/list ships it as JSON; a tuple or set inside would not round-trip.
    assert json.loads(json.dumps(schema)) == schema


@pytest.mark.parametrize("name", sorted(ALL_SCHEMAS))
def test_every_object_with_properties_is_closed(name):
    # An open object silently drops a key the tool never reads (audit
    # 2026-09-22 H2/M3). Walk every level, $defs included.
    for path, node in _subschemas(ALL_SCHEMAS[name]):
        if node.get("type") == "object" and "properties" in node:
            assert node.get("additionalProperties") is False, f"{name} {path} is open"
        for req in node.get("required", []):
            assert req in node["properties"], f"{name} {path} requires undeclared {req}"


@pytest.mark.parametrize("name", sorted(ALL_SCHEMAS))
def test_every_advertised_default_satisfies_its_own_schema(name):
    # A default the validator would refuse tells an agent to send a value
    # that is then rejected (or, unvalidated, misread by the tool).
    root = ALL_SCHEMAS[name]
    defs = root.get("$defs", {})
    checked = 0
    for _path, node in _subschemas(root):
        if "default" in node:
            Draft202012Validator({**node, "$defs": defs}).validate(node["default"])
            checked += 1
    if name in ("jobd_submit", "jobd_list", "jobd_logs", "jobd_events", "jobd_status"):
        assert checked, f"{name}: the walk found no defaults; it is not looking"


def test_the_default_walk_can_fail():
    # Positive control for the walk above: a default outside its own bounds is
    # caught by the same validate call.
    node = {"type": "integer", "maximum": 10, "default": 11}
    with pytest.raises(ValidationError, match="greater than the maximum"):
        Draft202012Validator(node).validate(node["default"])
    Draft202012Validator(node).validate(10)


# --- schema-valid submit => broker-valid JobSubmit ----------------------------

_TEXT = st.text(st.characters(exclude_characters="\x00", codec="utf-8"), max_size=20)
_NONBLANK = _TEXT.filter(lambda s: s.strip() != "")
# host and needs are exact-match identifiers: non-blank AND not padded.
_TRIMMED = _TEXT.filter(lambda s: s != "" and s == s.strip())
_TAG = st.sampled_from(["python3", "R", "cuda", "cuda-8gb", "cuda-24gb"]) | _TRIMMED


def _int_in(node: dict) -> st.SearchStrategy[int | None]:
    if "anyOf" in node:
        (num,) = [b for b in node["anyOf"] if b.get("type") == "integer"]
        return st.none() | _int_in(num)
    return st.integers(node.get("minimum", INT64_MIN), node.get("maximum", INT64_MAX))


_P = schemas._EXTRA_PROPERTIES
_EXTRA = st.fixed_dictionaries(
    {},
    optional={
        "idempotent": st.booleans(),
        "depends_on": st.lists(st.integers(1, 10**6), max_size=3),
        "depends_on_any_exit": st.booleans(),
        "priority": _int_in(_P["priority"]),
        "max_wall_s": _int_in(_P["max_wall_s"]),
        "idle_timeout_s": _int_in(_P["idle_timeout_s"]),
        "scheduling_timeout_s": _int_in(_P["scheduling_timeout_s"]),
        "max_retries": _int_in(_P["max_retries"]),
        "retry_delay_s": _int_in(_P["retry_delay_s"]),
        "checkpoint_grace_s": _int_in(_P["checkpoint_grace_s"]),
        "vram_gb": st.floats(0, 1e6, allow_nan=False, allow_infinity=False) | st.integers(0, 80),
        "count": _int_in(_P["count"]),
        "profile": st.none() | _TEXT,
        "preemptible": st.none() | st.booleans(),
        "session_id": st.none() | _TEXT,
        "arch": _TEXT,
        "os": _TEXT,
    },
)
_SUBMIT_ARGS = st.fixed_dictionaries(
    {"command": _NONBLANK, "project": _TEXT, "cwd": _TEXT},
    optional={
        "needs": st.lists(_TAG, max_size=4),
        "gpu": st.booleans(),
        "host": _TRIMMED,
        "wait": st.booleans(),
        "wait_timeout_s": st.integers(0, 10**6),
        "dry_run": st.booleans(),
        "extra": _EXTRA,
    },
)


@settings(max_examples=300)
@given(_SUBMIT_ARGS)
def test_a_submit_the_schema_accepts_is_a_body_the_broker_model_accepts(args):
    _validate_arguments("jobd_submit", args)
    body = xlate_submit_payload(_build_submit_payload(args))
    job = JobSubmit.model_validate(body)
    assert job.cmd == ["bash", "-c", args["command"]]
    assert job.submitted_via == "mcp"
    assert job.host_pin == args.get("host", "any")
    if "extra" in args and "priority" in args["extra"]:
        assert job.priority_delta == max(-50, min(50, args["extra"]["priority"]))


_INT_EXTRAS = {
    k: v
    for k, v in _P.items()
    if v.get("type") == "integer" or any(b.get("type") == "integer" for b in v.get("anyOf", []))
}


def test_the_integer_extras_table_is_not_empty():
    assert {"count", "max_retries", "priority", "checkpoint_grace_s"} <= set(_INT_EXTRAS)


def _broker_accepts(key: str, value: int) -> bool:
    try:
        if key in JobRequires.model_fields:
            JobRequires.model_validate({key: value})
        else:
            field = "priority_delta" if key == "priority" else key
            JobSubmit.model_validate({"cmd": ["x"], "cwd": "/", "project": "p", field: value})
    except pydantic.ValidationError:
        return False
    return True


@settings(max_examples=400)
@given(
    st.sampled_from(sorted(_INT_EXTRAS)),
    st.integers(-(2**65), 2**65)
    | st.sampled_from([0, 1, -1, 20, 21, 300, 301, 1000, 1001, 86400, 86401, 604800, 604801])
    | st.sampled_from([INT64_MIN - 1, INT64_MIN, INT64_MAX, INT64_MAX + 1]),
)
def test_an_integer_extra_is_accepted_here_iff_the_broker_model_accepts_it(key, value):
    # Bounds are derived from the pydantic schema, so the MCP refuses exactly
    # what the broker would 422, without the round trip.
    here = SUBMIT.is_valid({**BASE, "extra": {key: value}})
    assert here == _broker_accepts(key, value), (key, value)


# --- blank strings and repeated states ---------------------------------------

_WS_HEAVY = st.text(
    st.sampled_from(" \t\n\r\x0b\x0c\x1c\x1d\x1e\x1f\x85\xa0   　​xé"),
    max_size=6,
)


@settings(max_examples=300)
@example("laptop\n")
@example(" laptop")
@example("my laptop")
@given(_WS_HEAVY | st.text(max_size=6))
def test_command_is_accepted_iff_not_blank_and_host_and_needs_iff_trimmed(s):
    # str.strip and re's \s share the str.isspace table.
    blank = s.strip() == ""
    # A shell ignores whitespace around a command, so only a blank one is refused.
    assert SUBMIT.is_valid({**BASE, "command": s}) is not blank
    # host and needs are matched by exact equality against worker values that
    # are never padded, so a padded one is refused as well as a blank one.
    trimmed = not blank and s == s.strip()
    assert SUBMIT.is_valid({**BASE, "host": s}) is trimmed
    assert SUBMIT.is_valid({**BASE, "needs": ["python3", s]}) is trimmed
    if not trimmed:
        with pytest.raises(InvalidArguments):
            _validate_arguments("jobd_submit", {**BASE, "host": s})


@settings(max_examples=300)
@given(st.lists(st.sampled_from(STATES) | st.text(max_size=12), max_size=12))
def test_a_state_list_is_accepted_iff_every_entry_is_a_known_distinct_state(states):
    ok = all(s in STATES for s in states) and len(set(states)) == len(states)
    assert LIST.is_valid({"state": states}) is ok


# --- advertised bounds and defaults == what the tools apply ------------------


@given(st.integers(-(10**6), 10**6))
def test_events_limit_bounds_and_the_tools_clamp_agree(n):
    accepted = EVENTS.is_valid({"limit": n})
    assert accepted is (1 <= n <= tools._EVENTS_LIMIT_MAX)
    if accepted:  # the backstop clamp never changes a schema-valid value
        assert max(1, min(n, tools._EVENTS_LIMIT_MAX)) == n


@given(st.integers(-(10**6), 10**7))
def test_list_limit_and_logs_tail_bytes_upper_bounds(n):
    assert LIST.is_valid({"limit": n}) is (n <= tools._LIST_LIMIT_MAX)
    # Bounded below too: a negative tail was clamped to 0 by the broker and
    # answered as an empty, truncated log (2026-12-19).
    assert LOGS.is_valid({"job_id": 1, "tail_bytes": n}) is (0 <= n <= 1_048_576)


def test_advertised_defaults_are_the_defaults_the_tools_apply():
    props = schemas.LIST_INPUT["properties"]
    assert tuple(props["state"]["default"]) == tools._LIST_DEFAULT_STATES
    assert props["limit"]["default"] == tools._LIST_LIMIT_DEFAULT
    assert props["limit"]["maximum"] == tools._LIST_LIMIT_MAX
    ev = schemas.EVENTS_INPUT["properties"]["limit"]
    assert (ev["default"], ev["maximum"]) == (tools._EVENTS_LIMIT_DEFAULT, tools._EVENTS_LIMIT_MAX)
    for schema in (schemas.SUBMIT_INPUT, schemas.STATUS_INPUT):
        assert (
            f"clamps to {tools.MAX_WAIT_S}" in schema["properties"]["wait_timeout_s"]["description"]
        )


def test_the_list_state_description_names_every_state():
    desc = schemas.LIST_INPUT["properties"]["state"]["description"]
    assert [s for s in STATES if s not in desc] == []
