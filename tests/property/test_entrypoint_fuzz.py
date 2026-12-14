"""Property-based fuzz of jobd's public entry points: the broker's HTTP routes,
the MCP tools, the `job` CLI and the pure parsers they share.

What every property here says is the same: whatever a caller sends, jobd
answers with its own deliberate refusal (a 4xx, an MCP `invalid_arguments` or
broker-refusal result, a CLI usage error) or with a result, never with an
uncaught exception, a 5xx, or an MCP `internal_error`. The broker under test is
the real one, in process, on a throwaway SQLite file; nothing here starts a
service, a worker or a subprocess.

Deterministic (`derandomize=True`, no example database) and bounded, so the
module runs in seconds on every CI pass. Each crash this harness found is
pinned by its own regression test; this module is the net for the next one.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

import job_cli.cli as cli
from jobd import arrays, config, estimator, matcher, timewindow
from jobd.app import build_app
from jobd.client import BrokerRefusal, JobdClient
from jobd.mcp import tools
from jobd.mcp.server import _TOOLS, InvalidArguments, build_server
from jobd.models import INT64_MAX, INT64_MIN, JobRequires

FUZZ = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=60,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

# Values that have broken a parser somewhere: integers either side of SQLite's
# range, non-finite floats (Python's json reads and writes NaN/Infinity), Unicode
# digits int() rejects, timestamps at the edges of datetime, empty strings.
BIG_INTS = st.sampled_from([INT64_MAX, INT64_MAX + 1, INT64_MIN, INT64_MIN - 1, 2**200, -1, 0])
INTS = st.integers(-(2**70), 2**70) | BIG_INTS
FLOATS = st.floats() | st.sampled_from([math.inf, -math.inf, math.nan, 1e308, -0.0])
EDGE_TEXT = st.sampled_from(
    ["", " ", "²", "A²", "a1", "A" + "9" * 40, "inf", "nan", "1h", "0h", "9" * 30 + "w",
     "0001-01-01T00:00:00+05:00", "9999-12-31T23:59:59-05:00", "2026-04-26Z", "{i}", "\x00"]
)  # fmt: skip
TEXT = st.text(max_size=12) | EDGE_TEXT
SCALARS = st.none() | st.booleans() | INTS | FLOATS | TEXT
JSON = st.recursive(
    SCALARS,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(TEXT, inner, max_size=3),
    max_leaves=6,
)


@pytest.fixture(scope="module")
def broker(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("fuzz-broker")
    (tmp / "projects.yaml").write_text(
        "projects:\n  p: {priority: 50}\n  _default: {priority: 40}\n"
    )
    (tmp / "profiles.yaml").write_text(
        "profiles:\n  small: {vram_gb: 0, ram_gb: 1, cpus: 1, expected_runtime: 1m}\n"
    )
    (tmp / "classifier.yaml").write_text("rules: []\n")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JOBD_ALLOW_NO_AUTH", "1")
        mp.setenv("JOBD_DISABLE_TAILNET_ACL", "1")
        app = build_app(
            db_url=f"sqlite:///{tmp}/jobd.db",
            projects_path=tmp / "projects.yaml",
            profiles_path=tmp / "profiles.yaml",
            classifier_path=tmp / "classifier.yaml",
            logs_path=tmp / "logs",
            project_overrides_path=tmp / "project-priorities.yaml",
        )
        # raise_server_exceptions: a handler that raises fails the example with
        # its own traceback rather than a bare 500.
        yield TestClient(app, raise_server_exceptions=True), tmp / "logs"


def _post(client: TestClient, path: str, body) -> int:
    # Python's json writes NaN/Infinity, as a hook in Python would; httpx refuses.
    data = json.dumps(body, allow_nan=True)
    r = client.post(path, content=data, headers={"content-type": "application/json"})
    assert r.status_code < 500, (path, body, r.status_code, r.text[:300])
    return r.status_code


SUBMIT_FIELDS = sorted(
    {"cmd", "cwd", "project", "profile", "host_pin", "priority_delta", "env", "requires",
     "depends_on", "vram_gb", "max_wall_s", "max_retries", "count", "sweep", "dry_run"}
)  # fmt: skip
SUBMIT_VALUES = (
    JSON
    | st.lists(INTS, max_size=3)
    | st.lists(
        st.fixed_dictionaries({"key": TEXT, "values": st.lists(TEXT, max_size=3)}), max_size=3
    )
    | st.fixed_dictionaries(
        {}, optional={"gpu": SCALARS, "needs": st.lists(TEXT | st.just("cuda-99gb"), max_size=2)}
    )
)


@FUZZ
@given(over=st.dictionaries(st.sampled_from(SUBMIT_FIELDS), SUBMIT_VALUES, max_size=3))
@example(over={"vram_gb": "inf", "dry_run": False})  # found by a 1000-example run
def test_submit_and_resolve_answer_without_a_server_error(broker, over):
    client, _ = broker
    body = {"cmd": ["true"], "cwd": "/tmp", "project": "p", "dry_run": True, **over}
    _post(client, "/resolve", body)
    _post(client, "/submit", body)


@FUZZ
@given(
    payload=st.dictionaries(
        TEXT | st.sampled_from(["logs_dir", "event", "source", "ts", "payload"]), JSON, max_size=3
    ),
    job_id=st.none() | INTS,
)
def test_an_ingested_event_is_written_as_sent_or_refused(broker, payload, job_id):
    client, logs = broker
    body = {"source": "hook", "event": "fuzz", "job_id": job_id, "payload": payload}
    if _post(client, "/events", body) == 204:
        row = json.loads((logs / "events.jsonl").read_text().splitlines()[-1])
        assert (row["event"], row["job_id"]) == ("fuzz", job_id)
        assert json.dumps(row["payload"], sort_keys=True) == json.dumps(payload, sort_keys=True)


@FUZZ
@given(
    job_id=INTS,
    route=st.sampled_from(["", "/signal", "/output"]),
    action=st.sampled_from(["started", "cancel", "preempt", "checkpoint-complete"]),
    exit_code=st.none() | INTS,
)
def test_job_routes_answer_any_integer_without_a_server_error(
    broker, job_id, route, action, exit_code
):
    client, _ = broker
    assert client.get(f"/jobs/{job_id}{route}").status_code < 500
    _post(client, f"/jobs/{job_id}/{action}", {})
    _post(client, f"/jobs/{job_id}/complete", {"exit_code": exit_code})


JOB_ID_KEYS = TEXT | INTS.map(str)


@FUZZ
@given(
    over=st.dictionaries(
        st.sampled_from(
            [
                "idle_cpus",
                "max_concurrent",
                "running",
                "free_vram_gb",
                "unregistered_vram_gb",
                "free_ram_gb",
                "in_flight_job_ids",
                "in_flight_pids",
                "tags",
            ]
        ),
        SCALARS
        | st.lists(INTS, max_size=2)
        | st.dictionaries(JOB_ID_KEYS, st.lists(INTS, max_size=2), max_size=2),
        max_size=3,
    )  # fmt: skip
)
@example(over={"free_vram_gb": "nan"})  # found by a 1000-example run
def test_a_heartbeat_answers_and_leaves_the_worker_views_readable(broker, monkeypatch, over):
    client, _ = broker
    # /gpu-holders reads every worker's stored inventory; the probe itself
    # (NVML, fuser) is the host's, so it reports nothing here.
    monkeypatch.setattr("jobd.gpu_holder_probe.probe_gpu_holders", lambda known_pids=None: [])
    hb = {"host": "fuzz-h", "free_vram_gb": 0, "unregistered_vram_gb": 0, "free_ram_gb": 4,
          "idle_cpus": 2, **over}  # fmt: skip
    _post(client, "/heartbeat", hb)
    assert client.get("/workers").status_code == 200
    assert client.get("/gpu-holders").status_code == 200


@FUZZ
@given(since=TEXT | st.datetimes(timezones=st.timezones()).map(datetime.isoformat), limit=INTS)
def test_reading_events_answers_without_a_server_error(broker, since, limit):
    client, _ = broker
    r = client.get("/events", params={"since": since, "limit": limit})
    assert r.status_code < 500, r.text


# --- MCP ---------------------------------------------------------------------


def _from_schema(s: dict, defs: dict):
    """A strategy for values valid under the JSON-schema subset jobd's tools use."""
    if "$ref" in s:
        return _from_schema(defs[s["$ref"].rsplit("/", 1)[-1]], defs)
    if "anyOf" in s:
        return st.one_of([_from_schema(x, defs) for x in s["anyOf"]])
    if "enum" in s:
        return st.sampled_from(s["enum"])
    kind = s.get("type")
    if kind == "string":
        return TEXT.filter(lambda v: len(v) >= s.get("minLength", 0) and v.strip() != "")
    if kind == "integer":
        lo, hi = s.get("minimum", -(2**70)), s.get("maximum", 2**70)
        return st.integers(lo, hi) | BIG_INTS.filter(lambda v: lo <= v <= hi)
    if kind == "number":
        return st.floats(s.get("minimum", -1e9), s.get("maximum", 1e9))
    if kind == "boolean":
        return st.booleans()
    if kind == "null":
        return st.none()
    if kind == "array":
        item = _from_schema(s.get("items", {"type": "string"}), defs)
        return st.lists(item, min_size=s.get("minItems", 0), max_size=2)
    props, required = s.get("properties", {}), set(s.get("required", ()))
    if not props and isinstance(s.get("additionalProperties"), dict):
        return st.dictionaries(TEXT, _from_schema(s["additionalProperties"], defs), max_size=2)
    return st.fixed_dictionaries(
        {k: _from_schema(v, defs) for k, v in props.items() if k in required},
        optional={k: _from_schema(v, defs) for k, v in props.items() if k not in required},
    )


_SCHEMAS = {name: schema for name, _, schema, _, _ in _TOOLS}


def _tool_args(name: str):
    schema = _SCHEMAS[name]
    # wait=true polls on a wall clock; the wait loops have their own tests.
    return _from_schema(schema, schema.get("$defs", {})).map(
        lambda a: {k: v for k, v in a.items() if k != "wait"}
    )


@pytest.fixture(scope="module")
def dispatch(broker, tmp_path_factory):
    client, _ = broker
    jc = JobdClient(base_url="http://testserver")
    jc._client = client
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JOBD_MCP_LOG_DIR", str(tmp_path_factory.mktemp("mcp-log")))
        yield build_server(client=jc)._jobd_dispatch


@FUZZ
@given(data=st.data(), name=st.sampled_from(sorted(_SCHEMAS)))
def test_a_schema_valid_tool_call_never_ends_in_an_internal_error(dispatch, data, name):
    args = data.draw(_tool_args(name), label="arguments")
    try:
        result = dispatch(name, args)
    except (InvalidArguments, tools.ArgumentError):
        return  # the caller's to fix, reported as invalid_arguments
    json.dumps(result)


# --- CLI ---------------------------------------------------------------------

# Edge tokens first: a command line is text, and these are the texts that
# parse as a number Python accepts and the code behind the option does not.
CLI_TOKEN = (
    st.sampled_from(["inf", "-inf", "nan", "-1", "1e400", str(INT64_MAX + 1), "A²", "a①"])
    | EDGE_TEXT
    | TEXT
    | INTS.map(str)
)
CLI_COMMANDS = [
    ["status"], ["logs"], ["cancel"], ["preempt"], ["list", "--array"], ["audit", "--since"],
    ["graph", "--since"], ["projects", "nudge", "p"], ["adopt", "--project", "p", "--pid"],
]  # fmt: skip
SUBMIT_OPTIONS = ["--vram-required", "--priority-delta", "--depends-on", "--count", "--sweep",
                  "--max-wall", "--retries", "--needs", "--host"]  # fmt: skip


@pytest.fixture(scope="module")
def run_cli(broker):
    client, _ = broker

    def _client() -> JobdClient:
        # A client of its own: the commands close theirs (`with _client() as c`).
        jc = JobdClient(base_url="http://testserver")
        jc._client = TestClient(client.app, raise_server_exceptions=True)
        return jc

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cli, "_client", _client)
        runner = CliRunner()

        def run(argv: list[str]) -> None:
            r = runner.invoke(cli.app, argv)
            # SystemExit is every deliberate exit; main() turns a broker refusal
            # into exit 1 (CliRunner calls the app, not main).
            if r.exception is not None and not isinstance(r.exception, SystemExit | BrokerRefusal):
                raise r.exception

        yield run


@FUZZ
@given(command=st.sampled_from(CLI_COMMANDS), token=CLI_TOKEN)
def test_a_cli_argument_is_used_or_refused(run_cli, command, token):
    run_cli([*command, token])


@FUZZ
@given(options=st.lists(st.tuples(st.sampled_from(SUBMIT_OPTIONS), CLI_TOKEN), max_size=3))
def test_job_submit_options_are_used_or_refused(run_cli, options):
    argv = ["submit", "--project", "p", "--cwd", "/tmp", "--explain"]
    for flag, value in options:
        argv += [flag, value]
    run_cli([*argv, "--", "true"])


# --- pure parsers ------------------------------------------------------------


@FUZZ
@given(count=TEXT | st.from_regex(r"\d{1,30}", fullmatch=True), unit=TEXT | st.sampled_from("hdw"))
def test_relative_window_returns_a_window_or_raises_value_error(count, unit):
    now = datetime.now(UTC)
    try:
        delta = timewindow.relative_window(count, unit, now)
    except ValueError:
        return
    assert delta.total_seconds() > 0 and now - delta <= now


@FUZZ
@given(value=TEXT | st.datetimes(timezones=st.timezones()).map(datetime.isoformat))
def test_parse_when_returns_utc_or_raises_argument_error(value):
    try:
        when = tools.parse_when("since", value)
    except tools.ArgumentError:
        return
    assert when.utcoffset().total_seconds() == 0


@FUZZ
@given(cmd=st.lists(TEXT, max_size=4))
def test_cmd_head_is_a_bounded_string(cmd):
    head = estimator.cmd_head(cmd)
    assert isinstance(head, str) and len(head) <= estimator.CMD_HEAD_MAX


@FUZZ
@given(registered=st.lists(TEXT, max_size=4), name=TEXT, cwd=TEXT)
def test_project_name_resolution_returns_the_name_or_a_registered_one(registered, name, cwd):
    projects = {n: config.ProjectEntry(priority=50) for n in registered}
    assert config.canonical_project_name(projects, name) in {name, *projects}
    assert config.project_key(config.project_key(name)) == config.project_key(name)
    hit = config.project_from_cwd(projects, cwd)
    assert hit is None or hit[0] in projects


@FUZZ
@given(axes=st.lists(st.tuples(TEXT, st.lists(TEXT, max_size=3)), max_size=3))
def test_a_sweep_has_one_member_per_combination_numbered_in_order(axes):
    members = arrays.sweep_member_subs(axes)
    assert len(members) == math.prod(len(values) for _, values in axes)
    assert [m["i"] for m in members] == [str(i) for i in range(len(members))]


@FUZZ
@given(
    vram=st.floats(min_value=0, allow_infinity=False),
    needs=st.lists(TEXT | st.from_regex(r"cuda-[0-9²]{0,25}gb", fullmatch=True), max_size=3),
    gpu=st.none() | st.booleans(),
)
def test_a_vram_request_is_a_non_negative_float(vram, needs, gpu):
    got = matcher.vram_request_gb(vram, JobRequires(needs=needs, gpu=gpu))
    assert isinstance(got, float) and got >= 0
    assert got == vram if vram > 0 else True
