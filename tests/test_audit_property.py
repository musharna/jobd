"""Cross-module property audit: round-trips, ordering and conservation laws that
hold only if two or more modules agree with each other.

Each property names the modules whose agreement it checks. Every test pairs the
law it states with a positive control (the legitimate path gives the exact
expected value) and, where the law has a refusal side, the refusal. Tests marked
``xfail(strict=True)`` reproduce a bug that exists on the code they were written
against; the reason names it, and the test turns into an XPASS failure the day
the bug is fixed, so the marker has to come off with the fix.

Nothing here starts a service, worker, systemd scope or GPU process: the broker
is the real FastAPI app in process on a throwaway SQLite file, as in the rest
of the suite. Hypothesis runs derandomized with no example database, so a run
is reproducible and leaves nothing behind.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest import mock

import pytest
import typer
from fastapi import HTTPException
from fastapi.testclient import TestClient
from hypothesis import example, given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from pydantic import ValidationError

import job_cli.cli as cli
from jobd import arrays, events, matcher
from jobd.app import build_app
from jobd.broker import events as broker_events
from jobd.broker.scheduling import _build_snapshots
from jobd.db import Job, Worker
from jobd.mcp import tools as mcp_tools
from jobd.mcp.schemas import SUBMIT_INPUT
from jobd.mcp.translate import _parse_iso, xlate_job_info, xlate_submit_payload
from jobd.models import JobSubmit
from jobd.worker import capabilities

PROPS = settings(derandomize=True, database=None, deadline=None, max_examples=60)
# The API properties build requests against a real app; fewer examples keep the
# module to a few seconds.
API_PROPS = settings(derandomize=True, database=None, deadline=None, max_examples=25)

_PROJECTS = "projects:\n  project-a: { priority: 55 }\n  _default: { priority: 40 }\n"


def _broker(root: Path) -> tuple[TestClient, Path]:
    """The real broker app on a SQLite file under `root`; returns (client, logs_dir).

    raise_server_exceptions=False so a 500 is observed as the status a caller
    gets, not re-raised into the test.
    """
    (root / "projects.yaml").write_text(_PROJECTS)
    (root / "profiles.yaml").write_text("profiles: {}\n")
    (root / "classifier.yaml").write_text("rules: []\n")
    app = build_app(
        db_url=f"sqlite:///{root}/jobd.db",
        projects_path=root / "projects.yaml",
        profiles_path=root / "profiles.yaml",
        classifier_path=root / "classifier.yaml",
        logs_path=root / "logs",
    )
    return TestClient(app, raise_server_exceptions=False), root / "logs"


@pytest.fixture
def broker(tmp_path):
    return _broker(tmp_path)


# JSON values the broker can write back: finite floats, integers inside
# JSON's exact range, and text without lone surrogates (hypothesis' text()
# excludes the surrogate category by default).
_json_scalars = (
    st.none()
    | st.booleans()
    | st.integers(min_value=-(2**53), max_value=2**53)
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=12)
)
_json_values = st.recursive(
    _json_scalars,
    lambda inner: (
        st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=6), inner, max_size=3)
    ),
    max_leaves=8,
)
_RESERVED = {"ts", "source", "event", "job_id", "project"}
_payloads = st.dictionaries(
    st.text(min_size=1, max_size=8).filter(lambda k: k not in _RESERVED),
    _json_values,
    max_size=4,
)


# --------------------------------------------------------------------------
# events.append_event  x  strict_json  x  events.read_events
# --------------------------------------------------------------------------


@PROPS
@given(st.lists(_payloads, min_size=1, max_size=8), st.integers(min_value=0, max_value=8))
def test_appended_events_read_back_equal_and_in_order(payloads, junk_at):
    """Round trip + ordering: every row `append_event` writes, `read_events`
    (through `strict_json`) returns equal, oldest first, none lost or added.

    Negative control in the same file: a line that is not JSON and a line with
    a NaN token are both skipped, and the valid rows around them still come
    back whole.
    """
    with tempfile.TemporaryDirectory() as d:
        logs = Path(d)
        rows = [
            {
                "ts": f"2026-12-15T00:00:{i:02d}+00:00",
                "source": "hook",
                "event": f"e{i}",
                "job_id": i,
                "project": "p",
                "payload": p,
            }  # fmt: skip
            for i, p in enumerate(payloads)
        ]
        for i, row in enumerate(rows):
            if i == min(junk_at, len(rows) - 1):
                with (logs / events.EVENTS_FILENAME).open("a") as f:
                    f.write("{not json\n")
                    f.write('{"ts": "2026-12-15T00:00:00+00:00", "source": "hook", "x": NaN}\n')
            events.append_event(logs, row)

        got = events.read_events(logs, match=lambda r: True, cutoff=None, limit=10_000)
        assert got == rows

        # limit keeps the newest `k`, still oldest first.
        k = max(1, len(rows) // 2)
        assert events.read_events(logs, match=lambda r: True, cutoff=None, limit=k) == rows[-k:]


@PROPS
@given(
    st.integers(min_value=1, max_value=40),
    st.integers(min_value=1, max_value=40),
    st.sampled_from([-1, 0, 1]),
    st.integers(min_value=1, max_value=50),
)
def test_rotation_keeps_exactly_the_live_file_and_one_backup(n_rows, k, offset, limit):
    """Conservation across rotation (events.append_event / _maybe_rotate /
    read_events): what comes back is exactly the rows of the last backup plus
    the live file, in append order -- computed here by an independent model of
    the rotation rule (rotate before an append once the live file has reached
    max_bytes). The threshold is the size of the first `k` lines, plus or minus
    one byte, so the "reached" boundary itself is exercised. Positive control:
    with a threshold no file reaches, every row comes back.
    """

    def model(lines: list[str], threshold: int) -> list[int]:
        backup: list[int] = []
        live: list[int] = []
        size = 0
        for i, line in enumerate(lines):
            if live and size >= threshold:
                backup, live, size = live, [], 0
            live.append(i)
            size += len(line.encode())
        return backup + live

    rows = [{"ts": "2026-12-15T00:00:00+00:00", "source": "hook", "seq": i} for i in range(n_rows)]
    lines = [json.dumps(r, default=str) + "\n" for r in rows]
    max_bytes = max(1, sum(len(ln.encode()) for ln in lines[:k]) + offset)
    for threshold, expect_all in ((max_bytes, False), (10**9, True)):
        with (
            tempfile.TemporaryDirectory() as d,
            mock.patch.dict(os.environ, {"JOBD_EVENTS_MAX_BYTES": str(threshold)}),
        ):
            logs = Path(d)
            for r in rows:
                events.append_event(logs, r)
            got = [
                r["seq"]
                for r in events.read_events(logs, match=lambda r: True, cutoff=None, limit=10_000)
            ]
            expected = model(lines, threshold)
            assert got == expected
            assert got[-1] == n_rows - 1  # the newest row is never the one dropped
            if expect_all:
                assert got == list(range(n_rows))
            limited = events.read_events(logs, match=lambda r: True, cutoff=None, limit=limit)
            assert [r["seq"] for r in limited] == expected[-limit:]


@PROPS
@given(
    st.lists(st.integers(min_value=0, max_value=3), min_size=1, max_size=25),
    st.integers(min_value=0, max_value=30),
    st.integers(min_value=-5, max_value=80),
)
def test_since_cutoff_returns_exactly_the_rows_at_or_after_it(gaps, limit_raw, cutoff_s):
    """Ordering law read_events relies on (broker ts is append order): with a
    cutoff, the result is exactly the rows with ts >= cutoff (newest `limit`),
    and the early stop never drops one. Gaps of 0 give equal timestamps, so a
    cutoff equal to a ts includes every row carrying it. Rows with an
    unparseable ts are skipped under a cutoff (negative control) and kept
    without one (positive control).
    """
    base = datetime(2026, 12, 15, tzinfo=UTC)
    secs = list(itertools.accumulate(gaps))
    rows = [
        {"ts": (base + timedelta(seconds=s)).isoformat(), "source": "hook", "seq": i}
        for i, s in enumerate(secs)
    ]
    bad = {"ts": "not-a-time", "source": "hook", "seq": -1}
    limit = max(1, limit_raw)
    cutoff = base + timedelta(seconds=cutoff_s)
    with tempfile.TemporaryDirectory() as d:
        logs = Path(d)
        for r in [*rows[:1], bad, *rows[1:]]:
            events.append_event(logs, r)
        got = events.read_events(logs, match=lambda r: True, cutoff=cutoff, limit=limit)
        expected = [r for r, s in zip(rows, secs, strict=True) if s >= cutoff_s][-limit:]
        assert got == expected
        everything = events.read_events(logs, match=lambda r: True, cutoff=None, limit=10_000)
        assert [r["seq"] for r in everything] == [0, -1, *range(1, len(rows))]


# --------------------------------------------------------------------------
# POST /events (StrictJSONRoute, EventIngest)  x  _emit_event  x  GET /events
# --------------------------------------------------------------------------


@API_PROPS
@given(st.lists(_payloads, min_size=1, max_size=4))
def test_ingested_events_come_back_from_get_events_unchanged(payloads):
    """Round trip through the broker: what POST /events accepts, GET /events
    returns with the same envelope and payload, in post order. Refusal side in
    the same test: a payload key shadowing an envelope field and a NaN token
    are 422, and neither leaves a row.
    """
    with tempfile.TemporaryDirectory() as d:
        c, _ = _broker(Path(d))
        for n, p in enumerate(payloads):
            body = {"source": "hook", "event": "audit", "job_id": n, "project": "p", "payload": p}
            r = c.post("/events", json=body)
            assert r.status_code == 204, r.text
        r = c.post("/events", json={"source": "hook", "event": "audit", "payload": {"ts": "x"}})
        assert r.status_code == 422
        r = c.post(
            "/events",
            content='{"source": "hook", "event": "audit", "payload": {"x": NaN}}',
            headers={"content-type": "application/json"},
        )
        assert r.status_code == 422

        got = c.get("/events", params={"event": "audit"})
        assert got.status_code == 200
        rows = got.json()
        assert [(r["source"], r["event"], r["job_id"], r["project"]) for r in rows] == [
            ("hook", "audit", n, "p") for n in range(len(payloads))
        ]
        assert [r["payload"] for r in rows] == payloads
        for r in rows:
            assert datetime.fromisoformat(r["ts"]).tzinfo is not None


@pytest.mark.xfail(
    strict=True,
    reason="strict_json accepts a lone-surrogate escape in POST /events; the row is "
    "written and every later GET /events that reaches it is a 500",
)
def test_an_event_the_broker_accepts_can_be_read_back(broker):
    """strict_json (ingest) x events.jsonl x the JSON response encoder: a body
    POST /events accepts (2xx) must be one GET /events can send back.

    Positive control first: a non-ASCII and an astral character written as an
    escaped surrogate PAIR round-trip. Then the bug: the lone surrogate
    `\\ud800` is valid JSON syntax, strict_json.loads returns it, the row is
    stored, and the response encoder (UTF-8) cannot encode it.
    """
    c, _ = broker
    ok = c.post(
        "/events",
        content='{"source":"hook","event":"good","payload":{"k":"\\u00e9\\ud83d\\ude00"}}',
        headers={"content-type": "application/json"},
    )
    assert ok.status_code == 204
    back = c.get("/events", params={"event": "good"})
    assert back.status_code == 200
    assert back.json()[0]["payload"] == {"k": "é😀"}

    posted = c.post(
        "/events",
        content='{"source":"hook","event":"bad","payload":{"k":"\\ud800"}}',
        headers={"content-type": "application/json"},
    )
    if posted.status_code == 422:  # refused at the door: the fixed behaviour
        assert c.get("/events").status_code == 200
        return
    assert posted.status_code == 204
    # The row was accepted, so reading the stream (even filtered to the good
    # event, which the reverse scan reaches only after the bad one) must work.
    assert c.get("/events", params={"event": "good"}).status_code == 200
    assert c.get("/events").status_code == 200


@pytest.mark.xfail(
    strict=True,
    reason="strict_json accepts a lone-surrogate escape in a /submit cmd; the job is "
    "inserted, the submit answers 500, and every later GET /jobs is a 500",
)
def test_a_job_the_broker_accepts_can_be_listed(broker):
    """strict_json x JobSubmit validation x submit_job x JobInfo response: a
    submit either refuses a cmd (4xx, no row) or the job it inserts can be
    listed. Positive control: an escaped surrogate PAIR submits and lists.
    """
    c, _ = broker
    pair = c.post(
        "/submit",
        content='{"cmd":["echo","\\ud83d\\ude00"],"cwd":"/tmp","project":"project-a"}',
        headers={"content-type": "application/json"},
    )
    assert pair.status_code == 200, pair.text
    assert c.get(f"/jobs/{pair.json()['id']}").json()["cmd"] == ["echo", "😀"]

    lone = c.post(
        "/submit",
        content='{"cmd":["echo","\\ud800"],"cwd":"/tmp","project":"project-a"}',
        headers={"content-type": "application/json"},
    )
    listed = c.get("/jobs")
    assert listed.status_code == 200, "GET /jobs is a 500 after a lone-surrogate submit"
    if lone.status_code == 422:
        assert int(listed.headers["X-Total-Count"]) == 1
    else:
        assert lone.status_code == 200
        assert int(listed.headers["X-Total-Count"]) == 2


# --------------------------------------------------------------------------
# JobSubmit  x  submit_job  x  JobInfo (_to_info)  x  MCP xlate_job_info
# --------------------------------------------------------------------------

_args = st.text(
    alphabet=st.characters(blacklist_characters="\x00", blacklist_categories=("Cs",)), max_size=10
)


@API_PROPS
@given(st.lists(_args, min_size=1, max_size=4), st.integers(min_value=-60, max_value=60))
def test_submitted_job_reads_back_through_broker_and_mcp(cmd, delta):
    """Round trip: the cmd a submit carries is the cmd GET /jobs/{id} returns,
    byte for byte (braces and all: a non-array submit substitutes nothing),
    and the MCP translation of that response renames without losing a field.
    Refusal side: a NUL in an argument is 422 and inserts nothing.
    """
    with tempfile.TemporaryDirectory() as d:
        c, _ = _broker(Path(d))
        bad = c.post("/submit", json={"cmd": ["a\x00b"], "cwd": "/tmp", "project": "project-a"})
        assert bad.status_code == 422
        assert c.get("/jobs").headers["X-Total-Count"] == "0"

        r = c.post(
            "/submit",
            json={"cmd": cmd, "cwd": "/tmp", "project": "project-a", "priority_delta": delta},
        )
        assert r.status_code == 200, r.text
        jid = r.json()["id"]
        info = c.get(f"/jobs/{jid}").json()
        assert info["cmd"] == cmd
        assert info["state"] == "queued"
        # config.resolve_priority: project base + the delta clamped to +-50,
        # the sum clamped to 0..100.
        assert info["priority"] == max(0, min(100, 55 + max(-50, min(50, delta))))
        assert info["array_id"] is None and info["array_index"] is None

        mcp = xlate_job_info(info)
        assert mcp["job_id"] == jid and "id" not in mcp
        assert mcp["queued_at"] == info["submitted_at"] and "submitted_at" not in mcp
        assert mcp["host"] is None and "worker" not in mcp
        assert mcp["duration_s"] is None
        renamed = {"id", "worker", "submitted_at"}
        assert {k: v for k, v in info.items() if k not in renamed} == {
            k: v for k, v in mcp.items() if k not in {"job_id", "host", "queued_at", "duration_s"}
        }
        queued = _parse_iso(mcp["queued_at"])
        assert queued is not None and queued.utcoffset() == timedelta(0)


@API_PROPS
@given(st.integers(min_value=2, max_value=12))
def test_count_array_fans_out_one_member_per_index(n):
    """Conservation (models.count x arrays.index_subs/render_cmd x submit_job x
    GET /jobs?array_id): N members, indices 0..N-1 each once, `{i}` replaced
    everywhere it appears, an unknown `{j}` and bare braces left alone.
    Refusal side: count above the cap is 422 and inserts nothing.
    """
    with tempfile.TemporaryDirectory() as d:
        c, _ = _broker(Path(d))
        over = c.post(
            "/submit", json={"cmd": ["x"], "cwd": "/tmp", "project": "project-a", "count": 1001}
        )
        assert over.status_code == 422
        cmd = ["echo", "{i}", "{i}-{i}", "{j}", "{}", '{"k": 1}']
        r = c.post("/submit", json={"cmd": cmd, "cwd": "/tmp", "project": "project-a", "count": n})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["count"] == n and len(body["job_ids"]) == n
        members = c.get("/jobs", params={"array_id": body["array_id"]})
        assert members.headers["X-Total-Count"] == str(n)
        got = members.json()
        assert [m["array_index"] for m in got] == list(range(n))
        assert {m["array_size"] for m in got} == {n}
        assert [m["id"] for m in got] == body["job_ids"]
        assert [m["cmd"] for m in got] == [
            ["echo", str(k), f"{k}-{k}", "{j}", "{}", '{"k": 1}'] for k in range(n)
        ]


# --------------------------------------------------------------------------
# job CLI _parse_sweep_axes  x  models.SweepAxis/JobSubmit  x  arrays
# --------------------------------------------------------------------------

_sweep_keys = st.from_regex(r"[a-hj-z][a-z0-9_]{0,5}", fullmatch=True)
_sweep_values = st.text(
    alphabet=st.characters(blacklist_characters=",{}\x00", blacklist_categories=("Cs",)),
    min_size=1,
    max_size=6,
)


@PROPS
# A value may contain `=` (the spec splits on the first one only).
@example(axes=[("opt", ["k=v", "a==b"]), ("seed", ["1", "2"])])
@given(
    st.lists(
        st.tuples(_sweep_keys, st.lists(_sweep_values, min_size=1, max_size=4)),
        min_size=1,
        max_size=3,
        unique_by=lambda ax: ax[0],
    )
)
def test_cli_sweep_specs_round_trip_into_one_member_per_combination(axes):
    """Round trip + conservation across three modules: `KEY=v1,v2` specs the
    CLI parses are exactly the axes written; JobSubmit accepts them; the
    broker's fan-out gives one member per element of the cartesian product,
    each once, in odometer order, `{i}` the flat index, and each `{key}`
    rendered to that member's value. Refusal side: a spec without `=` exits
    2, and a product over 1000 is refused by the model.
    """
    specs = [f"{k}={','.join(vs)}" for k, vs in axes]
    parsed = cli._parse_sweep_axes(specs)
    assert parsed == [{"key": k, "values": vs} for k, vs in axes]

    req = JobSubmit(
        cmd=["run", *(f"{{{k}}}" for k, _ in axes), "{i}"], cwd="/tmp", project="p", sweep=parsed
    )
    members = arrays.sweep_member_subs([(ax.key, ax.values) for ax in req.sweep])
    combos = list(itertools.product(*(vs for _, vs in axes)))
    assert len(members) == math.prod(len(vs) for _, vs in axes) == len(combos)
    for i, (subs, combo) in enumerate(zip(members, combos, strict=True)):
        assert subs["i"] == str(i)
        assert arrays.render_cmd(req.cmd, subs) == ["run", *combo, str(i)]

    with pytest.raises(typer.Exit) as exc:
        cli._parse_sweep_axes([axes[0][0]])
    assert exc.value.exit_code == 2
    with pytest.raises(ValidationError, match="cap is 1000"):
        JobSubmit(
            cmd=["x"], cwd="/tmp", project="p",
            sweep=[{"key": "a", "values": [str(v) for v in range(40)]},
                   {"key": "b", "values": [str(v) for v in range(26)]}],
        )  # fmt: skip


@pytest.mark.xfail(
    strict=True,
    reason="arrays.render_template substitutes into values it already substituted, so a "
    "sweep value holding another axis's {key} renders differently by --sweep order",
)
def test_sweep_member_command_does_not_depend_on_axis_order(broker):
    """Ordering law stated in jobd.arrays ("Order across keys is irrelevant"),
    checked through the real /submit fan-out and GET /jobs?array_id.

    Positive control: brace-free values give the same member commands whatever
    the axis order. Then the bug: with axes a=["{b}"], b=["1"] and cmd
    ["echo", "{a}"], one order runs `echo 1` and the other `echo {b}`. The
    literal reading the module documents gives `echo {b}` both times.
    """
    c, _ = broker

    def members(sweep: list[dict]) -> list[list[str]]:
        r = c.post(
            "/submit",
            json={
                "cmd": ["echo", "{a}", "{b}"],
                "cwd": "/tmp",
                "project": "project-a",
                "sweep": sweep,
            },
        )
        assert r.status_code == 200, r.text
        rows = c.get("/jobs", params={"array_id": r.json()["array_id"]}).json()
        return sorted(m["cmd"] for m in rows)

    plain_ab = members([{"key": "a", "values": ["x", "y"]}, {"key": "b", "values": ["1"]}])
    plain_ba = members([{"key": "b", "values": ["1"]}, {"key": "a", "values": ["x", "y"]}])
    assert plain_ab == plain_ba == [["echo", "x", "1"], ["echo", "y", "1"]]

    nested_ab = members([{"key": "a", "values": ["{b}"]}, {"key": "b", "values": ["1"]}])
    nested_ba = members([{"key": "b", "values": ["1"]}, {"key": "a", "values": ["{b}"]}])
    assert nested_ab == nested_ba == [["echo", "{b}", "1"]]


# --------------------------------------------------------------------------
# timewindow.relative_window  x  broker since=  x  MCP parse_when  x  CLI --since
# --------------------------------------------------------------------------

_NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)


class _FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):  # noqa: D102 - the broker parser's clock, pinned
        return _NOW if tz is not None else _NOW.replace(tzinfo=None)


def _three_windows(s: str) -> tuple[timedelta | None, timedelta | None, timedelta | None]:
    """The relative window the broker, the MCP tools and the CLI read from `s`,
    or None where that surface refuses it."""
    with mock.patch.object(broker_events, "datetime", _FrozenDatetime):
        try:
            b: timedelta | None = _NOW - broker_events._parse_since(s)
        except HTTPException as e:
            assert e.status_code == 400
            b = None
    try:
        m: timedelta | None = _NOW - mcp_tools.parse_when("since", s, _NOW)
    except mcp_tools.ArgumentError:
        m = None
    try:
        c: timedelta | None = cli._parse_since(s)
    except typer.BadParameter:
        c = None
    return b, m, c


@PROPS
@given(st.integers(min_value=1, max_value=100_000), st.sampled_from("hdw"))
def test_the_three_since_parsers_read_a_canonical_window_alike(n, unit):
    """The same canonical `Nh|Nd|Nw` gives the same window on all three
    surfaces, equal to relative_window's; `0h`, a bad unit and a window
    reaching before year 1 are refused by all three.
    """
    per = {"h": timedelta(hours=1), "d": timedelta(days=1), "w": timedelta(weeks=1)}[unit]
    assert _three_windows(f"{n}{unit}") == (n * per, n * per, n * per)
    assert _three_windows(f"0{unit}") == (None, None, None)
    assert _three_windows(f"{n}x") == (None, None, None)
    assert _three_windows("999999999w") == (None, None, None)


@pytest.mark.xfail(
    strict=True,
    reason="MCP parse_when accepts whitespace between count and unit ('2 h'); the "
    "broker's since= and the CLI's --since refuse it, against timewindow's contract",
)
@PROPS
@example(n="2", gap=" ", unit="h", pad="")
@given(
    st.from_regex(r"[0-9]{1,3}", fullmatch=True),
    st.sampled_from(["", " ", "\t"]),
    st.sampled_from("hdw"),
    st.sampled_from(["", " "]),
)
def test_the_three_since_parsers_accept_and_refuse_the_same_strings(n, gap, unit, pad):
    """jobd.timewindow says the broker's `since=`, the MCP tools and the CLI
    "accept and refuse the same values". Generated around the canonical form:
    surrounding padding (all three strip it) and a gap inside (the MCP regex
    has `\\s*` there; the other two do not).
    """
    s = f"{pad}{n}{gap}{unit}{pad}"
    b, m, c = _three_windows(s)
    assert (b is None, m is None, c is None) in {(True, True, True), (False, False, False)}, (
        f"{s!r}: broker {'refuses' if b is None else 'accepts'}, "
        f"MCP {'refuses' if m is None else 'accepts'}, CLI {'refuses' if c is None else 'accepts'}"
    )
    assert b == m == c


# --------------------------------------------------------------------------
# worker.capabilities tier tags  x  db.Worker  x  scheduling._build_snapshots  x  matcher
# --------------------------------------------------------------------------


def _worker_row(host: str, *, free_vram=0.0, ram=64.0, cpus=16, gpu=False, tags=(), aliases=("any",),
                arch="x86_64", os_="linux", roots=()) -> Worker:  # fmt: skip
    return Worker(
        host=host,
        host_aliases_json=json.dumps(list(aliases)),
        free_vram_gb=free_vram,
        unregistered_vram_gb=0.0,
        free_ram_gb=ram,
        idle_cpus=cpus,
        arch=arch,
        os=os_,
        gpu=gpu,
        tags_json=json.dumps(list(tags)),
        mount_roots_json=json.dumps(list(roots)),
    )


def _job_row(jid: int, *, priority=50, submitted_s=0, host_pin="any", vram=0.0, ram=0.0, cpus=0,
             requires=None) -> Job:  # fmt: skip
    return Job(
        id=jid,
        priority=priority,
        submitted_at=datetime(2026, 12, 15, tzinfo=UTC) + timedelta(seconds=submitted_s),
        host_pin=host_pin,
        vram_gb=vram,
        ram_gb=ram,
        cpus=cpus,
        requires_json=json.dumps(requires) if requires is not None else None,
    )


@PROPS
@given(st.integers(min_value=0, max_value=80), st.floats(min_value=0, max_value=80))
def test_a_cuda_tier_tag_reads_back_as_its_vram_request(total_gb, free_gb):
    """Round trip worker -> broker: every tier tag capabilities advertises for
    a card of `total_gb` is read by the matcher as a request of exactly that
    many GB, and a job needing `cuda-Ngb` fits that worker exactly when the
    card advertises the tier and N GB fit under free VRAM minus the margin.
    """
    tags = ["cuda", *capabilities._cuda_tier_tags(total_gb)]
    (snap,) = _build_snapshots(
        [_worker_row("gpu1", free_vram=free_gb, gpu=True, tags=tags, aliases=("any", "any-gpu"))]
    )
    assert snap.tags == tags
    assert [int(t[len("cuda-") : -len("gb")]) for t in tags[1:]] == [
        t for t in capabilities._CUDA_TIERS_GB if t <= total_gb
    ]
    for tier in capabilities._CUDA_TIERS_GB:
        job = _job_row(1, requires={"needs": [f"cuda-{tier}gb"]})
        assert matcher.effective_vram_request_gb(job) == float(tier)
        expected = tier <= total_gb and tier <= free_gb - matcher.SAFETY_MARGIN_VRAM_GB
        assert matcher.fits_on_worker(job, snap) is expected
        reason = matcher.explain_skip([job], snap)
        if expected:
            assert reason == []
        else:
            assert reason == [(1, "tags" if tier > total_gb else "vram")]
    # Several tier tags: the request is the largest, in whatever order they come.
    for a, b in itertools.permutations(capabilities._CUDA_TIERS_GB, 2):
        two = _job_row(1, requires={"needs": [f"cuda-{a}gb", f"cuda-{b}gb"]})
        assert matcher.effective_vram_request_gb(two) == float(max(a, b))
    # An explicit vram_gb replaces the tag's request.
    assert (
        matcher.effective_vram_request_gb(_job_row(1, vram=3.5, requires={"needs": ["cuda-32gb"]}))
        == 3.5
    )


_requires = st.none() | st.fixed_dictionaries(
    {},
    optional={
        "arch": st.sampled_from(["any", "x86_64", "aarch64"]),
        "os": st.sampled_from(["any", "linux", "darwin"]),
        "gpu": st.none() | st.booleans(),
        "needs": st.lists(
            st.sampled_from(["cuda", "cuda-8gb", "cuda-24gb", "R", "big"]), max_size=2
        ),
    },
)
_jobs = st.lists(
    st.builds(
        lambda p, s, pin, v, r, c, req: (p, s, pin, v, r, c, req),
        st.integers(min_value=0, max_value=3),
        st.integers(min_value=0, max_value=3),
        st.sampled_from(["any", "any-gpu", "w0", "w1", "nowhere"]),
        st.sampled_from([0.0, 4.0, 30.0]),
        st.sampled_from([0.0, 8.0, 100.0]),
        st.sampled_from([0, 4, 40]),
        _requires,
    ),
    min_size=1,
    max_size=6,
)
_workers = st.lists(
    st.builds(
        lambda free, ram, cpus, gpu, tags, arch, os_: (free, ram, cpus, gpu, tags, arch, os_),
        st.sampled_from([0.0, 1.5, 10.0, 40.0]),
        st.sampled_from([4.0, 64.0]),
        st.sampled_from([0, 16]),
        st.booleans(),
        st.lists(
            st.sampled_from(["cuda", "cuda-8gb", "cuda-24gb", "R", "big"]), max_size=3, unique=True
        ),
        st.sampled_from(["x86_64", "aarch64"]),
        st.sampled_from(["linux", "darwin"]),
    ),
    min_size=1,
    max_size=3,
)


@PROPS
# Both jobs fit; the older one has the lower priority, so priority must win.
@example(
    job_specs=[(0, 0, "any", 0.0, 0.0, 0, None), (3, 1, "any", 0.0, 0.0, 0, None)],
    worker_specs=[(0.0, 64.0, 16, False, [], "x86_64", "linux")],
)
# Equal priority: the older job first, though it comes second in the input.
@example(
    job_specs=[(2, 3, "any", 0.0, 0.0, 0, None), (2, 1, "any", 0.0, 0.0, 0, None)],
    worker_specs=[(0.0, 64.0, 16, False, [], "x86_64", "linux")],
)
@given(_jobs, _workers)
def test_every_matcher_view_agrees_with_the_dispatcher(job_specs, worker_specs):
    """Agreement across the views the broker builds from one snapshot list
    (db rows -> scheduling._build_snapshots -> matcher):

    - explain_skip names exactly the jobs fits_on_worker refuses;
    - a job that fits is capability-matched and in eligible_workers;
    - submit_preflight warns exactly when eligible_workers is empty;
    - pick_next_job returns the fitting job with the highest priority, oldest
      first, input order breaking ties (the order /next-job's SQL hands it);
      None exactly when nothing fits.
    """
    workers = [
        _worker_row(
            f"w{k}",
            free_vram=f,
            ram=r,
            cpus=c,
            gpu=g,
            tags=t,
            arch=a,
            os_=o,
            aliases=("any", "any-gpu") if f > 0 else ("any",),
        )  # fmt: skip
        for k, (f, r, c, g, t, a, o) in enumerate(worker_specs)
    ]
    snaps = _build_snapshots(workers)
    jobs = [
        _job_row(
            i + 1, priority=p, submitted_s=s, host_pin=pin, vram=v, ram=r, cpus=c, requires=req
        )
        for i, (p, s, pin, v, r, c, req) in enumerate(job_specs)
    ]
    for w in snaps:
        fits = {j.id: matcher.fits_on_worker(j, w) for j in jobs}
        assert {jid for jid, _ in matcher.explain_skip(jobs, w)} == {
            jid for jid, f in fits.items() if not f
        }
        for j in jobs:
            elig_hosts = [
                e.host
                for e in matcher.eligible_workers(j.requires, j.host_pin, snaps, vram_gb=j.vram_gb)
            ]
            if fits[j.id]:
                assert matcher.selectors_only_match(j, w)
                assert w.host in elig_hosts
        ordered = sorted(
            enumerate(jobs), key=lambda ij: (-ij[1].priority, ij[1].submitted_at, ij[0])
        )
        expected = next((j for _, j in ordered if fits[j.id]), None)
        assert matcher.pick_next_job(jobs, w) is expected

    for j in jobs:
        elig = matcher.eligible_workers(j.requires, j.host_pin, snaps, vram_gb=j.vram_gb)
        warning = matcher.submit_preflight(j.requires, j.host_pin, snaps, vram_gb=j.vram_gb)
        assert (warning is None) == bool(elig), (j.host_pin, j.requires_json, warning)
    # Positive control: a bare job pinned to "any" fits a worker with room.
    roomy = _build_snapshots([_worker_row("r", ram=64.0, cpus=16)])[0]
    assert matcher.pick_next_job([_job_row(9)], roomy).id == 9


# --------------------------------------------------------------------------
# worker _detect_mount_roots (advertised roots)  x  matcher.cwd_routability  x  /submit
# --------------------------------------------------------------------------


def _heartbeat(c: TestClient, host: str, roots: list[str]) -> None:
    r = c.post(
        "/heartbeat",
        json={
            "host": host,
            "free_vram_gb": 0,
            "unregistered_vram_gb": 0,
            "free_ram_gb": 64,
            "idle_cpus": 16,
            "mount_roots": roots,
        },  # fmt: skip
    )
    assert r.status_code == 200, r.text


@pytest.mark.xfail(
    strict=True,
    reason="matcher._covers and /next-job test mount_roots with a bare startswith, so "
    "root /data 'covers' cwd /database/x; the submit-time hard deny never fires",
)
def test_a_mount_root_covers_only_paths_under_it(broker):
    """The worker builds its roots with a path-boundary rule
    (`home.startswith(r.rstrip('/') + '/')` in _detect_mount_roots). The
    broker's submit check should read them the same way: a cwd is under a
    root when it is the root or a path below it.

    Positive controls: cwd /data/x submits (200), cwd /srv/x is refused (400,
    "under no known worker's mount_roots"). Then the bug: /database/x is under
    no advertised root either, but `"/database/x".startswith("/data")` lets it
    through, and the job sits queued until a worker claims it and refuses it.
    """
    c, _ = broker
    _heartbeat(c, "w1", ["/data", "/tmp"])

    def submit(cwd: str):
        return c.post("/submit", json={"cmd": ["true"], "cwd": cwd, "project": "project-a"})

    assert submit("/data/x").status_code == 200
    assert submit("/data").status_code == 200
    refused = submit("/srv/x")
    assert refused.status_code == 400
    assert "under no known worker's mount_roots" in refused.json()["detail"]

    sibling = submit("/database/x")
    assert sibling.status_code == 400, f"accepted with {sibling.status_code}: {sibling.text[:120]}"


# --------------------------------------------------------------------------
# MCP SUBMIT_INPUT schema  x  tools._build_submit_payload  x  xlate_submit_payload  x  JobSubmit
# --------------------------------------------------------------------------

_SUBMIT_VALIDATOR = Draft202012Validator(SUBMIT_INPUT)


@PROPS
@given(
    st.text(
        alphabet=st.characters(blacklist_characters="\x00", blacklist_categories=("Cs",)),
        min_size=1,
        max_size=20,
    ).filter(lambda s: any(not ch.isspace() for ch in s)),
    st.none() | st.sampled_from(["laptop", "any-gpu", "desktop"]),
    st.none() | st.lists(st.sampled_from(["cuda", "R", "cuda-8gb"]), max_size=2),
    st.none() | st.booleans(),
    st.none() | st.integers(min_value=-200, max_value=200),
    st.none() | st.sampled_from(["aarch64", ""]),
)
def test_mcp_submit_arguments_become_the_job_the_caller_described(
    command, host, needs, gpu, priority, arch
):
    """Round trip MCP -> broker body -> JobSubmit: every argument the MCP
    schema accepts lands in the broker model under its broker name with the
    same meaning: command wrapped as bash -c, host as host_pin (default
    "any"), needs and gpu=true under requires, gpu=false as no preference,
    priority as the clamped delta, an empty arch as unset.
    Refusal side: a blank command fails the MCP schema.
    """
    args: dict = {"command": command, "project": "p", "cwd": "/tmp"}
    extra: dict = {}
    if host is not None:
        args["host"] = host
    if needs is not None:
        args["needs"] = needs
    if gpu is not None:
        args["gpu"] = gpu
    if priority is not None:
        extra["priority"] = priority
    if arch is not None:
        extra["arch"] = arch
    if extra:
        args["extra"] = extra
    assert list(_SUBMIT_VALIDATOR.iter_errors(args)) == []

    body = xlate_submit_payload(mcp_tools._build_submit_payload(args))
    req = JobSubmit.model_validate(body)
    assert req.cmd == ["bash", "-c", command]
    assert (req.cwd, req.project, req.submitted_via) == ("/tmp", "p", "mcp")
    assert req.host_pin == (host if host is not None else "any")
    assert req.priority_delta == (max(-50, min(50, priority)) if priority is not None else 0)
    want_requires = {}
    if gpu is True:
        want_requires["gpu"] = True
    if needs:
        want_requires["needs"] = needs
    if arch:
        want_requires["arch"] = arch
    if want_requires:
        assert req.requires is not None
        assert req.requires.model_dump(exclude_defaults=True) == want_requires
    else:
        assert req.requires is None

    assert list(_SUBMIT_VALIDATOR.iter_errors({**args, "command": " \t"})) != []
