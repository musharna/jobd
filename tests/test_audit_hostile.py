"""Hostile and malformed input at jobd's public entry points (audit 2026-12-15).

Truncated, oversized, wrong-type, Unicode, path-traversal and injection-shaped
input, sent to the broker's HTTP routes, the `job` CLI and the pure helpers they
share. The broker is the real one, in process, on a throwaway SQLite file
(conftest's `app`); nothing here starts a service, a worker or a subprocess.

Every test pairs the hostile request with the legitimate one beside it (the
positive control), and asserts exact values. A test marked
`xfail(strict=True)` reproduces a defect that is still in the code: it fails
today for the reason in its `reason=`, and an XPASS (the bug fixed) fails the
suite so the marker is removed with the fix.

Two hostile inputs recur:

* A lone UTF-16 surrogate, `"\\ud800"` in JSON. RFC 8259 lets a string carry
  the escape, `json.loads` turns it into a Python str holding U+D800, and that
  str cannot be encoded as UTF-8: not by SQLite, not by the JSON response
  writer, not by `os.fsencode` when a worker launches the job. A file name
  that is not UTF-8 reaches Python the same way (`os.fsdecode` maps byte 0xFF
  to U+DCFF), so the CLI meets it without anyone being hostile.
* A number literal too large for a float, `1e400`. It is valid JSON, but
  `json.loads` reads it as `inf`, so it walks past `jobd.strict_json`, which
  only refuses the NaN/Infinity *tokens*.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from jobd import arrays, strict_json, timewindow
from jobd.broker.joblog import job_log_path
from tests.unit import cli_rig

SURROGATE = "\\ud800"  # the JSON escape, as it appears on the wire
GOOD = {"cmd": ["echo", "hi"], "cwd": "/tmp", "project": "project-a"}
HEARTBEAT = {
    "host": "w1",
    "free_vram_gb": 0,
    "unregistered_vram_gb": 0,
    "free_ram_gb": 8,
    "idle_cpus": 4,
}


@pytest.fixture
def api(app):
    """A TestClient that hands back a 500 as a response, so a test can assert on
    the status a real caller sees instead of on a re-raised server exception."""
    return TestClient(app, raise_server_exceptions=False)


def _post_raw(api: TestClient, path: str, body: str | bytes):
    """POST `body` byte-for-byte: httpx's `json=` cannot encode a lone surrogate
    or write `1e400`, and those are what a hostile client puts on the wire."""
    data = body.encode() if isinstance(body, str) else body
    return api.post(path, content=data, headers={"content-type": "application/json"})


def _submit_with(api: TestClient, **fields_raw: str):
    """Submit GOOD with each named field replaced by a raw JSON fragment."""
    obj = {k: v for k, v in GOOD.items() if k not in fields_raw}
    parts = [f"{json.dumps(k)}:{json.dumps(v)}" for k, v in obj.items()]
    parts += [f"{json.dumps(k)}:{raw}" for k, raw in fields_raw.items()]
    return _post_raw(api, "/submit", "{" + ",".join(parts) + "}")


def _job_ids(api: TestClient) -> list[int]:
    r = api.get("/jobs")
    assert r.status_code == 200, r.text
    return sorted(j["id"] for j in r.json())


# --------------------------------------------------------------------------
# Lone surrogates at the broker
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="a lone surrogate in a cmd arg is stored, then /submit, GET /jobs and "
    "GET /jobs/{id} all answer 500 because the JobInfo cannot be encoded",
)
def test_surrogate_in_cmd_is_refused_before_it_poisons_the_job_list(api):
    ok = api.post("/submit", json=GOOD)
    assert ok.status_code == 200
    assert _job_ids(api) == [1]

    r = _submit_with(api, cmd=f'["echo", "{SURROGATE}"]')

    # Refused at the door, like the NUL byte models.py already refuses, and
    # nothing stored: the job list a human reads is still answerable.
    assert r.status_code == 422, (r.status_code, r.text)
    assert _job_ids(api) == [1]


@pytest.mark.parametrize("field", ["project", "cwd", "host_pin", "session_id"])
@pytest.mark.xfail(
    strict=True,
    reason="a lone surrogate in a str field of /submit reaches SQLite and is a 500, not a 422",
)
def test_surrogate_in_submit_string_field_is_a_422(api, field):
    ok = api.post("/submit", json=GOOD)
    assert ok.status_code == 200

    r = _submit_with(api, **{field: f'"{SURROGATE}"'})

    assert r.status_code == 422, (r.status_code, r.text)
    assert _job_ids(api) == [1]


@pytest.mark.xfail(
    strict=True,
    reason="a lone surrogate in an env value is accepted (200); /next-job then "
    "answers 500 and leaves the job ASSIGNED to a worker that never received it",
)
def test_surrogate_in_env_value_never_strands_a_job_assigned(api):
    assert api.post("/heartbeat", json=HEARTBEAT).status_code == 200
    ok = api.post("/submit", json={**GOOD, "env": {"A": "fine"}})
    assert ok.status_code == 200
    claimed = api.post("/next-job", json=HEARTBEAT)
    assert claimed.status_code == 200
    assert claimed.json()["env"] == {"A": "fine"}

    r = _submit_with(api, env=f'{{"A": "{SURROGATE}"}}')
    # Either refused at submit (os.fsencode cannot launch it, as with NUL)...
    if r.status_code == 422:
        return
    # ...or, if the broker keeps it, a worker must be able to claim it.
    assert r.status_code == 200, r.text
    nxt = api.post("/next-job", json=HEARTBEAT)
    assert nxt.status_code == 200, (nxt.status_code, nxt.text)
    assert nxt.json()["id"] == r.json()["id"]


@pytest.mark.xfail(
    strict=True,
    reason="a 422 whose echoed `input` holds a lone surrogate cannot be encoded: "
    "the caller gets a 500 instead of the validation error",
)
def test_validation_error_echoing_a_surrogate_is_still_a_422(api):
    wrong_type = _submit_with(api, priority_delta='"x"')
    assert wrong_type.status_code == 422
    assert wrong_type.json()["detail"][0]["loc"] == ["body", "priority_delta"]

    r = _submit_with(api, priority_delta=f'"{SURROGATE}"')

    assert r.status_code == 422, (r.status_code, r.text)
    assert r.json()["detail"][0]["loc"] == ["body", "priority_delta"]


@pytest.mark.xfail(
    strict=True,
    reason="POST /events with a lone surrogate in the event name: pydantic refuses it "
    "(string_unicode), but the 422 echoes the input and cannot be encoded: a 500",
)
def test_surrogate_event_name_is_refused(api):
    ok = api.post("/events", json={"source": "hook", "event": "fine"})
    assert ok.status_code == 204

    r = _post_raw(api, "/events", f'{{"source": "hook", "event": "{SURROGATE}"}}')

    assert r.status_code == 422, (r.status_code, r.text)


@pytest.mark.xfail(
    strict=True,
    reason="POST /events with a lone surrogate in the payload is a 204, and every "
    "later GET /events is a 500 until the line is removed from events.jsonl",
)
def test_surrogate_event_payload_cannot_break_the_event_feed(api):
    assert api.post("/events", json={"source": "hook", "event": "before"}).status_code == 204
    feed = api.get("/events", params={"source": "hook"})
    assert feed.status_code == 200
    assert [e["event"] for e in feed.json()] == ["before"]

    _post_raw(
        api, "/events", f'{{"source": "hook", "event": "bad", "payload": {{"a": "{SURROGATE}"}}}}'
    )
    after = api.get("/events", params={"source": "hook"})

    assert after.status_code == 200, (after.status_code, after.text)
    assert after.json()[0]["event"] == "before"


def _nested_event(name: str, depth: int) -> str:
    return f'{{"source":"hook","event":"{name}","payload":{{"a":' + "[" * depth + "]" * depth + "}}"


@pytest.mark.xfail(
    strict=True,
    reason="POST /events stores a payload nested deeper than the response encoder's "
    "recursion limit (204), and every later GET /events is a 500 (RecursionError "
    "in fastapi.encoders.jsonable_encoder)",
)
def test_deeply_nested_event_payload_cannot_break_the_event_feed(api):
    # Depth 1500 is parsed by the C decoder and written by the C encoder on every
    # supported interpreter and stack size (checked on 3.13 and 3.14 at 1 MB to
    # 64 MB and unlimited), and is past the ~1000 Python frames the response
    # encoder may use: so the outcome below does not depend on the runner.
    assert api.post("/events", json={"source": "hook", "event": "before"}).status_code == 204
    assert _post_raw(api, "/events", _nested_event("shallow", 50)).status_code == 204
    feed = api.get("/events", params={"source": "hook"})
    assert feed.status_code == 200
    assert [e["event"] for e in feed.json()] == ["before", "shallow"]

    r = _post_raw(api, "/events", _nested_event("deep", 1500))
    after = api.get("/events", params={"source": "hook"})

    # Refused at ingest, or kept and readable: never a 204 that breaks the feed.
    assert after.status_code == 200, (r.status_code, after.status_code, after.text)
    assert [e["event"] for e in after.json()][:2] == ["before", "shallow"]


@pytest.mark.xfail(
    strict=True,
    reason="POST /heartbeat with a lone surrogate in host is a 500 from SQLite, not a 422",
)
def test_surrogate_worker_host_is_a_422(api):
    assert api.post("/heartbeat", json=HEARTBEAT).status_code == 200

    body = json.dumps({**HEARTBEAT, "host": "PLACEHOLDER"}).replace("PLACEHOLDER", SURROGATE)
    r = _post_raw(api, "/heartbeat", body)

    assert r.status_code == 422, (r.status_code, r.text)
    assert [w["host"] for w in api.get("/workers").json()] == ["w1"]


# --------------------------------------------------------------------------
# Number literals that overflow a float
# --------------------------------------------------------------------------


def test_strict_json_refuses_the_nan_and_infinity_tokens():
    """The tokens are refused; the control is that ordinary numbers still parse."""
    assert strict_json.loads('{"a": 1.5e300}') == {"a": 1.5e300}
    for token in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(json.JSONDecodeError, match=f"{token} is not valid JSON"):
            strict_json.loads(f'{{"a": {token}}}')


@pytest.mark.xfail(
    strict=True,
    reason="strict_json.loads reads the literal 1e400 as inf, so the non-finite "
    "float it exists to refuse gets in through an overflowing number",
)
def test_strict_json_refuses_a_literal_that_overflows_to_infinity():
    assert strict_json.loads("1e300") == 1e300

    with pytest.raises(json.JSONDecodeError):
        strict_json.loads('{"a": 1e400}')


@pytest.mark.xfail(
    strict=True,
    reason="POST /submit with priority_delta 1e400 is a 500: the 422 echoes inf "
    "and the response writer refuses it",
)
def test_overflowing_number_in_submit_is_a_422(api):
    big = _submit_with(api, priority_delta="1e300")
    assert big.status_code == 422
    assert big.json()["detail"][0]["loc"] == ["body", "priority_delta"]

    r = _submit_with(api, priority_delta="1e400")

    assert r.status_code == 422, (r.status_code, r.text)


@pytest.mark.xfail(
    strict=True,
    reason="POST /events with 1e400 in the payload answers 204, but the stored line "
    "holds Infinity and GET /events skips it: an accepted event is lost",
)
def test_overflowing_number_in_event_payload_is_not_silently_lost(api):
    assert (
        _post_raw(
            api, "/events", '{"source":"hook","event":"big","payload":{"a":1e300}}'
        ).status_code
        == 204
    )

    r = _post_raw(api, "/events", '{"source":"hook","event":"ovf","payload":{"a":1e400}}')

    names = [e["event"] for e in api.get("/events", params={"source": "hook"}).json()]
    # Refused, or kept and readable; never a 204 for a row nobody can read back.
    assert r.status_code == 422 or names == ["big", "ovf"], (r.status_code, names)


# --------------------------------------------------------------------------
# Oversized and injection-shaped values
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="a cuda-<N>gb tag with 309+ digits makes matcher._vram_request_gb's "
    "float(int) raise OverflowError: /submit is a 500",
)
def test_cuda_tier_tag_too_large_for_a_float_is_not_a_500(api):
    ok = api.post("/submit", json={**GOOD, "requires": {"needs": ["cuda-8gb"]}})
    assert ok.status_code == 200
    # More digits than int() reads (>4300) is skipped as a malformed tag today.
    skipped = api.post(
        "/submit", json={**GOOD, "requires": {"needs": ["cuda-" + "9" * 5000 + "gb"]}}
    )
    assert skipped.status_code == 200

    r = api.post("/submit", json={**GOOD, "requires": {"needs": ["cuda-" + "9" * 400 + "gb"]}})

    assert r.status_code in (200, 422), (r.status_code, r.text)


@pytest.mark.xfail(
    strict=True,
    reason="arrays.render_template substitutes keys one after another, so a sweep "
    "value holding {i} or another axis's {key} is expanded again",
)
def test_sweep_value_holding_a_placeholder_is_substituted_literally(api):
    plain = api.post(
        "/submit",
        json={**GOOD, "cmd": ["run", "--lr={lr}"], "sweep": [{"key": "lr", "values": ["0.1"]}]},
    )
    assert plain.status_code == 200
    assert api.get(f"/jobs/{plain.json()['job_ids'][0]}").json()["cmd"] == ["run", "--lr=0.1"]

    r = api.post(
        "/submit",
        json={
            **GOOD,
            "cmd": ["run", "--tpl={lr}"],
            "sweep": [{"key": "lr", "values": ["out_{i}"]}],
        },
    )

    assert r.status_code == 200
    # The value is data: `{i}` inside it is the user's text, not a placeholder.
    assert api.get(f"/jobs/{r.json()['job_ids'][0]}").json()["cmd"] == ["run", "--tpl=out_{i}"]


@pytest.mark.xfail(
    strict=True,
    reason="arrays.render_template: the result depends on key order when one value "
    "holds another key's placeholder, though its docstring says order is irrelevant",
)
def test_render_template_is_independent_of_key_order():
    assert arrays.render_template("{a}-{b}-{c}", {"a": "1", "b": "2"}) == "1-2-{c}"

    forward = arrays.render_template("{a}", {"a": "{b}", "b": "2"})
    backward = arrays.render_template("{a}", {"b": "2", "a": "{b}"})

    assert forward == backward == "{b}", (forward, backward)


@pytest.mark.xfail(
    strict=True,
    reason="matcher._covers compares mount roots as string prefixes: root /data "
    "makes /data2/x look routable, so the unroutable-cwd 400 is skipped",
)
def test_mount_root_is_a_path_prefix_not_a_string_prefix(api):
    assert api.post("/heartbeat", json={**HEARTBEAT, "mount_roots": ["/data"]}).status_code == 200
    assert api.post("/submit", json={**GOOD, "cwd": "/data/x"}).status_code == 200
    other = api.post("/submit", json={**GOOD, "cwd": "/other"})
    assert other.status_code == 400
    assert other.json()["detail"].startswith("cwd '/other' is under no known worker's mount_roots")

    r = api.post("/submit", json={**GOOD, "cwd": "/data2/x"})

    assert r.status_code == 400, (r.status_code, r.text)
    assert r.json()["detail"].startswith("cwd '/data2/x' is under no known worker's mount_roots")


def test_nul_and_equals_in_launch_strings_are_refused_with_the_field_named(api):
    assert api.post("/submit", json=GOOD).status_code == 200

    cases = {
        "cmd": ({**GOOD, "cmd": ["echo", "a\x00b"]}, "cmd[1] contains a NUL byte"),
        "cwd": ({**GOOD, "cwd": "/tmp\x00"}, "cwd contains a NUL byte"),
        "env-name": ({**GOOD, "env": {"A=B": "x"}}, "env name 'A=B' contains '='"),
        "env-value": ({**GOOD, "env": {"A": "\x00"}}, "env['A'] contains a NUL byte"),
        "sweep": (
            {**GOOD, "cmd": ["{k}"], "sweep": [{"key": "k", "values": ["\x00"]}]},
            "sweep value[0] contains a NUL byte",
        ),
    }
    for name, (body, message) in cases.items():
        r = api.post("/submit", json=body)
        assert r.status_code == 422, name
        assert message in json.dumps(r.json()["detail"]), (name, r.text)
    assert _job_ids(api) == [1]


def test_sweep_cannot_shadow_the_index_or_repeat_a_key(api):
    ok = api.post(
        "/submit", json={**GOOD, "cmd": ["{k}"], "sweep": [{"key": "k", "values": ["a", "b"]}]}
    )
    assert ok.status_code == 200
    assert ok.json()["count"] == 2

    reserved = api.post("/submit", json={**GOOD, "sweep": [{"key": "i", "values": ["x"]}]})
    dup = api.post(
        "/submit",
        json={**GOOD, "sweep": [{"key": "k", "values": ["1"]}, {"key": "k", "values": ["2"]}]},
    )
    huge = api.post(
        "/submit",
        json={**GOOD, "sweep": [{"key": k, "values": [str(n) for n in range(11)]} for k in "abc"]},
    )

    assert reserved.status_code == dup.status_code == huge.status_code == 422
    assert "'i' is reserved" in reserved.text
    assert "sweep axis keys must be unique" in dup.text
    assert "sweep expands to 1331 members; cap is 1000" in huge.text


# --------------------------------------------------------------------------
# Truncated and malformed bodies
# --------------------------------------------------------------------------


def test_truncated_and_malformed_bodies_are_refused_not_crashed(api):
    whole = json.dumps(GOOD)
    assert _post_raw(api, "/submit", whole).status_code == 200

    truncated = _post_raw(api, "/submit", whole[:-1])
    assert truncated.status_code == 422
    assert truncated.json()["detail"][0]["type"] == "json_invalid"
    assert truncated.json()["detail"][0]["ctx"] == {"error": "Expecting ',' delimiter"}

    nan = _post_raw(api, "/submit", whole[:-1] + ', "vram_gb": NaN}')
    assert nan.status_code == 422
    assert nan.json()["detail"][0]["ctx"] == {"error": "NaN is not valid JSON"}

    for body in (b"\xff\xfe\x00", b'{"cmd":["\xff"],"cwd":"/tmp","project":"project-a"}'):
        r = _post_raw(api, "/submit", body)
        assert r.status_code == 400, body
        assert r.json() == {"detail": "There was an error parsing the body"}

    # Nesting depth is deliberately not asserted here: where the C JSON parser
    # gives up depends on the interpreter and, on 3.14, on the thread's stack
    # size (100k levels is a 400 under an 8 MB stack and a 204 under 64 MB).
    # test_deeply_nested_event_payload_cannot_break_the_event_feed uses a depth
    # every parser takes.
    assert _job_ids(api) == [1]


@pytest.mark.parametrize(
    "body,loc",
    [
        ({**GOOD, "cmd": "echo hi"}, ["body", "cmd"]),
        ({**GOOD, "cmd": []}, ["body", "cmd"]),
        ({**GOOD, "cmd": [1, 2]}, ["body", "cmd", 0]),
        ({**GOOD, "env": ["A=1"]}, ["body", "env"]),
        ({**GOOD, "depends_on": [2**63]}, ["body", "depends_on", 0]),
        ({**GOOD, "count": 1001}, ["body", "count"]),
        ({**GOOD, "vram_gb": "inf"}, ["body", "vram_gb"]),
        ({**GOOD, "submitted_via": "curl"}, ["body", "submitted_via"]),
        ({k: v for k, v in GOOD.items() if k != "cwd"}, ["body", "cwd"]),
    ],
)
def test_wrong_typed_submit_fields_are_a_422_naming_the_field(api, body, loc):
    assert api.post("/submit", json=GOOD).status_code == 200

    r = api.post("/submit", json=body)

    assert r.status_code == 422, r.text
    assert r.json()["detail"][0]["loc"] == loc
    assert _job_ids(api) == [1]


# --------------------------------------------------------------------------
# Path traversal
# --------------------------------------------------------------------------


def test_job_log_path_cannot_leave_the_logs_dir(tmp_path):
    logs = tmp_path / "logs"
    assert job_log_path(logs, 7) == logs / "7.log"
    assert job_log_path(logs, "7") == logs / "7.log"

    for hostile in ("../7", "7/../../etc/passwd", "/etc/passwd", "7.log"):
        with pytest.raises(ValueError, match="invalid literal for int"):
            job_log_path(logs, hostile)


def test_traversal_shaped_job_ids_and_profiles_never_reach_the_filesystem(api, tmp_path):
    ok = api.post("/submit", json=GOOD)
    assert ok.status_code == 200
    assert api.get("/jobs/1/output").json()["tail"] == ""

    for path in ("/jobs/..%2F..%2Fetc%2Fpasswd/output", "/jobs/1.log/output", "/jobs/-1e3/output"):
        r = api.get(path)
        assert r.status_code in (404, 422), (path, r.status_code)
    assert api.get("/jobs/-1/output").json() == {"detail": "no such job: -1"}

    r = api.post("/submit", json={**GOOD, "profile": "../../etc/passwd"})
    assert r.status_code == 404
    assert r.json() == {"detail": "unknown profile: ../../etc/passwd"}
    assert sorted(p.name for p in (tmp_path / "logs").iterdir()) == ["events.jsonl"]


def test_traversal_shaped_project_name_is_a_key_not_a_path(api, tmp_path):
    ok = api.post("/projects/project-a", json={"priority": 60})
    assert ok.status_code == 200
    assert ok.json()["projects"]["project-a"] == {"priority": 60}
    before = sorted(p.name for p in tmp_path.iterdir())

    r = api.post("/projects/..%2F..%2Fescape", json={"priority": 5})

    # Either the router refuses the encoded slash, or it is stored as a name.
    if r.status_code == 200:
        assert r.json()["project"] == "../../escape"
        assert r.json()["projects"]["../../escape"] == {"priority": 5}
    else:
        assert r.status_code == 404
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert not (tmp_path.parent / "escape").exists()


# --------------------------------------------------------------------------
# Query-string parsers
# --------------------------------------------------------------------------


def test_relative_window_refuses_hostile_counts():
    assert timewindow.relative_window("24", "h").total_seconds() == 86_400

    with pytest.raises(ValueError, match="must be digits followed by h, d or w"):
        timewindow.relative_window("1e3", "h")
    with pytest.raises(ValueError, match="must be digits followed by h, d or w"):
        timewindow.relative_window("24", "s")
    with pytest.raises(ValueError, match="must be positive"):
        timewindow.relative_window("0", "d")
    with pytest.raises(ValueError, match="must not reach back before year 1"):
        timewindow.relative_window("9" * 5000, "w")


def test_events_since_refuses_oversized_and_edge_values(api):
    assert api.post("/events", json={"source": "hook", "event": "e"}).status_code == 204
    assert [
        e["event"] for e in api.get("/events", params={"since": "1h", "source": "hook"}).json()
    ] == ["e"]

    r = api.get("/events", params={"since": "9" * 5000 + "h"})
    assert r.status_code == 400
    assert r.json()["detail"].startswith("invalid since=")

    early = api.get("/events", params={"since": "0001-01-01T00:00:00+05:00", "source": "hook"})
    assert early.status_code in (200, 400), early.text


def test_output_tail_clamps_hostile_sizes(api, tmp_path):
    assert api.post("/submit", json=GOOD).status_code == 200
    (tmp_path / "logs" / "1.log").write_bytes(b"0123456789")

    assert api.get("/jobs/1/output", params={"tail": 4}).json()["tail"] == "6789"
    negative = api.get("/jobs/1/output", params={"tail": -5}).json()
    assert (negative["tail"], negative["returned_bytes"], negative["truncated"]) == ("", 0, True)
    huge = api.get("/jobs/1/output", params={"tail": 2**63 - 1}).json()
    assert (huge["tail"], huge["truncated"]) == ("0123456789", False)
    assert api.get("/jobs/1/output", params={"tail": 2**63}).status_code == 422


# --------------------------------------------------------------------------
# The `job` CLI
# --------------------------------------------------------------------------


def test_cli_sweep_parser_refuses_malformed_axes(monkeypatch):
    assert cli_mod._parse_sweep_axes(["lr=0.1,,0.01", " seed =1"]) == [
        {"key": "lr", "values": ["0.1", "0.01"]},
        {"key": "seed", "values": ["1"]},
    ]
    import typer

    for spec in ("lr", "=1,2", "lr=", "lr=,,"):
        with cli_rig.captured() as out:
            with pytest.raises(typer.Exit) as exc:
                cli_mod._parse_sweep_axes([spec])
            stderr = out()[1]
        assert exc.value.exit_code == 2
        assert f"invalid --sweep {spec!r}; expected KEY=v1,v2,v3" in stderr


@pytest.mark.xfail(
    strict=True,
    reason="`job submit` with an argument or cwd that is not UTF-8 (a lone "
    "surrogate after os.fsdecode) dies with a raw UnicodeEncodeError traceback",
)
def test_cli_submit_with_a_non_utf8_argument_fails_cleanly(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    reply = {"id": 1, "state": "queued", "project": "p", "cmd": ["cat"], "warning": None}
    broker = cli_rig.use(
        monkeypatch, cli_rig.Broker(routes={("POST", "/submit"): [cli_rig.ok(reply)]})
    )
    good = CliRunner().invoke(cli_mod.app, ["submit", "-p", "p", "--", "cat", "ok"])
    assert good.exit_code == 0, good.output
    assert broker.requests[0].body["cmd"] == ["cat", "ok"]

    # What Python hands the CLI for the file name b"/tmp/\xff".
    r = CliRunner().invoke(cli_mod.app, ["submit", "-p", "p", "--", "cat", "/tmp/\udcff"])

    assert not isinstance(r.exception, UnicodeEncodeError), repr(r.exception)
    assert r.exit_code in (1, 2), (r.exit_code, r.output)
    assert len(broker.requests) == 1
