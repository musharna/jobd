"""Invariants of `jobd.mcp.server`, held by property and by table.

- Validation agrees with an independent oracle: a call is refused exactly when
  the tool's JSON Schema refuses it or it holds a non-finite number anywhere
  (JSON has neither NaN nor Infinity), and nothing but `InvalidArguments`
  ever comes out of it.
- A refusal's message names only paths that exist in the arguments, says each
  thing once, and its hint ends with the pointer to the schema.
- Every key at the wrong nesting level of `jobd_submit` gets its move hint.
- Over the real protocol, a call is `is_error` exactly when the call log gives
  it an `error_kind`, and every call writes exactly one log line.
- The import-time check that `_ANNOTATIONS` and `_TOOLS` name the same tools
  fires on a mismatch, and `python -m jobd.mcp.server` runs `main()`.

Deterministic (`derandomize=True`, no example database) and bounded. The
broker is `respx`; nothing is started.
"""

from __future__ import annotations

import asyncio
import json
import math
import tempfile
from pathlib import Path

import httpx
import pytest
import respx
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from mcp.client import Client

import jobd.mcp.server as server_mod
from jobd.client import JobdClient
from jobd.mcp.server import (
    _TOOLS,
    InvalidArguments,
    _error_result,
    _validate_arguments,
    build_server,
)

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=300,
    suppress_health_check=[HealthCheck.too_slow],
)

SCHEMAS = {name: schema for name, _, schema, _, _ in _TOOLS}
# The smallest call each tool accepts; checked to validate below.
BASE = {
    "jobd_submit": {"command": "true", "project": "p", "cwd": "/tmp"},
    "jobd_status": {"job_id": 7},
    "jobd_logs": {"job_id": 7},
    "jobd_cancel": {"job_id": 7},
    "jobd_preempt": {"job_id": 7},
    "jobd_list": {},
    "jobd_events": {},
    "jobd_workers": {},
    "jobd_worker_delete": {"host": "h"},
}
NON_FINITE = st.sampled_from([math.nan, math.inf, -math.inf])
FLOATS = st.floats() | NON_FINITE | st.sampled_from([0.0, -0.0, 1e308, 2.5])
INTS = st.integers(-(2**64), 2**64) | st.sampled_from([0, 1, 7, 270, 1048576, 1048577])
TEXT = st.text(max_size=8) | st.sampled_from(
    ["", " ", "\ud800", "queued", "failed", "2h", "worker"]
)
SCALARS = st.none() | st.booleans() | INTS | FLOATS | TEXT
JSON = st.recursive(
    SCALARS,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(TEXT, inner, max_size=3),
    max_leaves=8,
)
CHECK_SCHEMA = "Check the inputSchema for {name}: allowed keys, required fields and types."


def _all_finite(value) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_all_finite(v) for v in value.values())
    if isinstance(value, list):
        return all(_all_finite(v) for v in value)
    return True


def _oracle_valid(name: str, args: dict) -> bool:
    # A plain Draft 2020-12 validator (NaN passes its `number` type and its
    # `minimum`) plus a separate finiteness walk: not the server's own checker.
    return Draft202012Validator(SCHEMAS[name]).is_valid(args) and _all_finite(args)


def _typed(schema: dict, defs: dict):
    """Values of the schema's own type, bounds ignored, `number` including NaN
    and Infinity: what a careless or hostile client sends for that field."""
    if "$ref" in schema:
        return _typed(defs[schema["$ref"].rsplit("/", 1)[-1]], defs)
    if "anyOf" in schema:
        return st.one_of([_typed(s, defs) for s in schema["anyOf"]])
    if "enum" in schema:
        return st.sampled_from(schema["enum"]) | TEXT
    kind = schema.get("type")
    if kind == "number":
        return FLOATS
    if kind == "integer":
        return INTS
    if kind == "string":
        return TEXT
    if kind == "boolean":
        return st.booleans()
    if kind == "null":
        return st.none()
    if kind == "array":
        return st.lists(_typed(schema.get("items", {}), defs), max_size=3)
    if kind == "object" and "properties" in schema:
        return st.fixed_dictionaries(
            {
                k: _typed(v, defs)
                for k, v in schema["properties"].items()
                if k in schema.get("required", ())
            },
            optional={
                k: _typed(v, defs)
                for k, v in schema["properties"].items()
                if k not in schema.get("required", ())
            },
        )
    return JSON


@st.composite
def _calls(draw):
    """(tool name, arguments): the tool's base call, then up to four edits:
    a field set to a value of its type, `extra` filled the same way, a field
    set to any JSON value, an unknown key added, or a key removed."""
    name = draw(st.sampled_from(sorted(SCHEMAS)))
    schema = SCHEMAS[name]
    defs = schema.get("$defs", {})
    props = schema["properties"]
    args = dict(BASE[name])
    for _ in range(draw(st.integers(0, 4))):
        edit = draw(st.sampled_from(["typed", "typed", "extra", "any", "unknown", "remove"]))
        if edit in ("typed", "any") and props:
            key = draw(st.sampled_from(sorted(props)))
            args[key] = draw(_typed(props[key], defs) if edit == "typed" else JSON)
        elif edit == "extra" and "extra" in props:
            extra_props = props["extra"]["properties"]
            # Mostly one field, as an agent sends it; `vram_gb` is the one
            # `number`, so it is weighted.
            key = draw(st.just("vram_gb") | st.sampled_from(sorted(extra_props)))
            args["extra"] = {key: draw(_typed(extra_props[key], defs))}
        elif edit == "unknown":
            args[draw(TEXT)] = draw(JSON)
        elif edit == "remove" and args:
            del args[draw(st.sampled_from(sorted(args)))]
    return name, args


def _resolves(args, path: str) -> bool:
    node = args
    for part in path.split("/"):
        if isinstance(node, dict) and part in node:
            node = node[part]
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return False
    return True


def test_every_base_call_validates():
    for name in SCHEMAS:
        _validate_arguments(name, dict(BASE[name]))
    assert set(BASE) == set(SCHEMAS)


@PROPS
@given(call=_calls())
@example(call=("jobd_submit", {**BASE["jobd_submit"], "extra": {"vram_gb": math.nan}}))
@example(call=("jobd_submit", {**BASE["jobd_submit"], "extra": {"vram_gb": math.inf}}))
@example(call=("jobd_submit", {**BASE["jobd_submit"], "extra": {"vram_gb": 2.5}}))
def test_validation_refuses_exactly_what_the_schema_or_finiteness_refuses(call):
    name, args = call
    expected = _oracle_valid(name, args)
    try:
        _validate_arguments(name, args)
    except InvalidArguments as e:
        assert not expected, f"refused a call the schema accepts: {e}"
        parts = str(e).split("; ")
        assert parts and len(parts) == len(set(parts)), str(e)
        for part in parts:
            where = part.split(": ", 1)[0]
            assert where == "<arguments>" or _resolves(args, where), (where, args)
        assert e.hint.endswith(CHECK_SCHEMA.format(name=name)), e.hint
    else:
        assert expected, f"accepted a call the schema refuses: {name} {args!r}"


@PROPS
@given(
    good=st.floats(min_value=0, allow_nan=False, allow_infinity=False),
    bad=NON_FINITE,
    where=st.sampled_from(["vram_gb", "priority", "max_wall_s", "count"]),
)
def test_a_non_finite_number_in_extra_is_refused_where_a_finite_one_is_not(good, bad, where):
    base = BASE["jobd_submit"]
    _validate_arguments("jobd_submit", {**base, "extra": {"vram_gb": good}})
    with pytest.raises(InvalidArguments) as exc:
        _validate_arguments("jobd_submit", {**base, "extra": {where: bad}})
    assert str(exc.value) == (
        f"extra/{where}: {bad!r} is not a finite number (JSON has no NaN or Infinity)"
    )


_SUBMIT = SCHEMAS["jobd_submit"]["properties"]
_EXTRA_KEYS = sorted(set(_SUBMIT["extra"]["properties"]) - set(_SUBMIT))
_TOP_KEYS = sorted(set(_SUBMIT) - set(_SUBMIT["extra"]["properties"]) - {"extra"})


@pytest.mark.parametrize("key", _EXTRA_KEYS)
def test_an_extra_key_sent_at_the_top_level_is_pointed_under_extra(key):
    base = BASE["jobd_submit"]
    _validate_arguments("jobd_submit", dict(base))  # positive control
    with pytest.raises(InvalidArguments) as exc:
        _validate_arguments("jobd_submit", {**base, key: 1})
    assert exc.value.hint == f"`{key}` belongs under `extra`. " + CHECK_SCHEMA.format(
        name="jobd_submit"
    )


@pytest.mark.parametrize("key", _TOP_KEYS)
def test_a_top_level_key_sent_inside_extra_is_pointed_to_the_top_level(key):
    base = BASE["jobd_submit"]
    with pytest.raises(InvalidArguments) as exc:
        _validate_arguments("jobd_submit", {**base, "extra": {key: 1}})
    assert exc.value.hint == f"`extra.{key}` belongs at the top level. " + CHECK_SCHEMA.format(
        name="jobd_submit"
    )


def test_an_unknown_key_gets_no_move_hint():
    with pytest.raises(InvalidArguments) as exc:
        _validate_arguments("jobd_submit", {**BASE["jobd_submit"], "nonsense": 1})
    assert exc.value.hint == CHECK_SCHEMA.format(name="jobd_submit")


@PROPS
@given(kind=TEXT, message=TEXT, hint=TEXT)
def test_an_error_result_is_strict_json_that_round_trips(kind, message, hint):
    result = _error_result(kind, message, hint)
    assert result.is_error is True

    def no_constants(token):
        raise AssertionError(f"non-JSON constant {token}")

    body = json.loads(result.content[0].text, parse_constant=no_constants)
    assert body == {"error": {"kind": kind, "message": message, "hint": hint}}


# --- over the protocol --------------------------------------------------------

BROKER = "http://broker.test"


def _broker(request: httpx.Request) -> httpx.Response:
    # One job exists and is finished (so a wait returns at once); everything
    # else is a 404 refusal.
    if request.method == "GET" and request.url.path == "/jobs/7":
        return httpx.Response(200, json={"id": 7, "state": "completed", "exit_code": 0})
    return httpx.Response(404, json={"detail": "not found"})


# Text a JSON-RPC line can carry: the transport's parser refuses a lone
# surrogate escape ("\ud800") before the server sees the message.
WIRE_TEXT = st.text(st.characters(blacklist_categories=("Cs",)), max_size=8)
WIRE_JSON = st.recursive(
    st.none() | st.booleans() | INTS | FLOATS | WIRE_TEXT,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(WIRE_TEXT, inner, max_size=3),
    max_leaves=8,
)


@settings(PROPS, max_examples=80)
@given(
    name=st.sampled_from(sorted(SCHEMAS)) | WIRE_TEXT,
    args=st.dictionaries(
        st.sampled_from(["job_id", "host", "limit", "state"]) | WIRE_TEXT, WIRE_JSON, max_size=3
    ),
)
def test_over_the_protocol_is_error_matches_the_logged_error_kind(name, args):
    args = {k: v for k, v in args.items() if k != "wait"}  # waits have their own tests
    with tempfile.TemporaryDirectory() as log_dir, pytest.MonkeyPatch.context() as mp:
        mp.setenv("JOBD_MCP_LOG_DIR", log_dir)
        with respx.mock(assert_all_called=False) as broker:
            broker.route(host="broker.test").mock(side_effect=_broker)
            server = build_server(client=JobdClient(base_url=BROKER))

            async def go():
                async with Client(server) as c:
                    return await c.call_tool(name, args)

            result = asyncio.run(go())
        lines = (Path(log_dir) / "calls.jsonl").read_text().splitlines()

    assert len(lines) == 1, lines
    entry = json.loads(lines[0])
    assert entry["tool"] == name
    sent_job_id = args.get("job_id")
    # The in-process client writes a non-finite float as null.
    if isinstance(sent_job_id, float) and not math.isfinite(sent_job_id):
        sent_job_id = None
    assert entry["job_id"] == sent_job_id or entry["job_id"] == json.loads(json.dumps(sent_job_id))
    assert result.is_error is ("error_kind" in entry), (result, entry)
    if name not in SCHEMAS:
        assert entry["error_kind"] == "unknown_tool"


# --- module-level code --------------------------------------------------------

_SOURCE = Path(server_mod.__file__).read_text()


def _exec_module(source: str, run_name: str) -> dict:
    namespace: dict = {"__name__": run_name}
    exec(compile(source, server_mod.__file__, "exec"), namespace)  # noqa: S102 — our own module's source
    return namespace


def test_import_fails_when_a_tool_has_no_annotations_and_succeeds_when_all_do():
    ns = _exec_module(_SOURCE, "jobd_mcp_server_copy")  # positive control
    assert set(ns["_ANNOTATIONS"]) == set(SCHEMAS)

    entry = '    "jobd_logs": _READ_ONLY,\n'
    assert _SOURCE.count(entry) == 1
    broken = _SOURCE.replace(entry, "", 1)
    with pytest.raises(RuntimeError) as exc:
        _exec_module(broken, "jobd_mcp_server_copy")
    assert str(exc.value) == "_ANNOTATIONS and _TOOLS disagree: ['jobd_logs']"


def test_running_the_module_as_main_runs_main(monkeypatch):
    ran: list = []

    def fake_run(coro):
        ran.append(coro.cr_code.co_name)
        coro.close()

    monkeypatch.setattr(asyncio, "run", fake_run)
    _exec_module(_SOURCE, "not_main")
    assert ran == []  # positive control: an import runs nothing
    _exec_module(_SOURCE, "__main__")
    assert ran == ["_run"]
