"""Property tests for `jobd.mcp.translate`'s invariants, and a real-broker round trip.

The example tests in test_translate.py pin one value per behaviour. These state
what must hold for EVERY input of a shape:

- `_parse_iso` never raises; it gives None or an AWARE datetime, and gives back
  the instant `isoformat()` wrote (an offset-less one read as UTC).
- `xlate_job_info` never raises on a dict, renames exactly id/worker/submitted_at,
  passes every other key through untouched, does not mutate its input, and
  `duration_s` is finished - started whenever both are timestamps.
- `wrap_jobs` keeps every row in order and `counts` tallies every row.
- `wrap_workers` returns the rows as a new list.
- `xlate_submit_payload` turns any schema-valid MCP-flat payload into a body
  the broker's own `JobSubmit` accepts, with every forwarded value intact and
  nothing that is not a JobSubmit field.

Each property's expected values come from the generated inputs (datetime
objects, the dict built), not from a second copy of the code under test. The
last test drives the real broker app: a translated submit body goes in, the
broker's own JobInfo JSON comes back out through `xlate_job_info`.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from datetime import UTC, datetime, timedelta, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from jobd.mcp.translate import (
    _JOB_RENAMES,
    _REQUIRES_FLAT_STR,
    _SUBMIT_PASSTHROUGH,
    _SUBMIT_SYNTHESIZED,
    _parse_iso,
    wrap_jobs,
    wrap_workers,
    xlate_job_info,
    xlate_submit_payload,
)
from jobd.models import JobRequires, JobState, JobSubmit

_SETTINGS = settings(max_examples=200, deadline=None)

# ---------------------------------------------------------------- timestamps

_OFFSETS = st.integers(min_value=-(24 * 60 - 1), max_value=24 * 60 - 1).map(
    lambda m: timezone(timedelta(minutes=m))
)
_AWARE = st.datetimes(timezones=st.one_of(st.just(UTC), _OFFSETS))
_NAIVE = st.datetimes()
_NOT_A_STRING = st.one_of(
    st.none(),
    st.integers(),
    st.floats(allow_nan=False),
    st.booleans(),
    st.binary(),
    st.lists(st.integers(), max_size=3),
    st.dictionaries(st.text(max_size=3), st.integers(), max_size=2),
    _AWARE,  # a datetime object is not the broker's JSON either
)


@_SETTINGS
@given(dt=_AWARE)
def test_parse_iso_reads_back_an_aware_timestamp_exactly(dt):
    parsed = _parse_iso(dt.isoformat())
    assert parsed == dt
    assert parsed.utcoffset() == dt.utcoffset()


@_SETTINGS
@given(dt=_NAIVE)
def test_parse_iso_reads_an_offsetless_timestamp_as_utc(dt):
    parsed = _parse_iso(dt.isoformat())
    assert parsed.tzinfo is not None
    assert parsed == dt.replace(tzinfo=UTC)


@_SETTINGS
@given(value=st.one_of(st.text(), _NOT_A_STRING))
def test_parse_iso_never_raises_and_never_returns_naive(value):
    parsed = _parse_iso(value)
    assert parsed is None or (isinstance(parsed, datetime) and parsed.tzinfo is not None)
    if not isinstance(value, str):
        assert parsed is None


# ------------------------------------------------------------ xlate_job_info

# (raw broker value, the instant it names or None). The instant is the
# generated datetime itself, so the expected duration never re-parses text.
_TS = st.one_of(
    _AWARE.map(lambda d: (d.isoformat(), d)),
    _NAIVE.map(lambda d: (d.isoformat(), d.replace(tzinfo=UTC))),
    _NOT_A_STRING.map(lambda v: (v, None)),
    st.sampled_from(["", "not a time", "2026-04-26Z", "2026-04-26T00:00:30z"]).map(
        lambda v: (v, None)
    ),
)
_SCALAR = st.one_of(st.none(), st.integers(), st.text(max_size=8), st.booleans())
_ROW_KEYS = st.sampled_from(
    ["id", "worker", "submitted_at", "state", "project", "host_pin", "exit_code", "job_id", "host"]
)


_STATES = st.sampled_from([s.value for s in JobState])


@st.composite
def _rows(draw):
    row = draw(st.dictionaries(_ROW_KEYS, _SCALAR, max_size=6))
    row["state"] = draw(_STATES)
    started = draw(st.one_of(st.none(), _TS))
    finished = draw(st.one_of(st.none(), _TS))
    expected = None
    if started is not None:
        row["started_at"] = started[0]
    if finished is not None:
        row["finished_at"] = finished[0]
    if started is not None and finished is not None and started[1] and finished[1]:
        expected = (finished[1] - started[1]).total_seconds()
    return row, expected


@_SETTINGS
@given(case=_rows())
def test_xlate_job_info_renames_passes_through_and_computes_duration(case):
    row, expected = case
    before = copy.deepcopy(row)
    out = xlate_job_info(row)

    assert row == before, "the broker's dict was mutated"
    assert out["duration_s"] == expected
    for src, dst in _JOB_RENAMES:
        assert src not in out
        if src in row:
            assert out[dst] == row[src]
    renamed = {dst for _, dst in _JOB_RENAMES}
    sources = {src for src, _ in _JOB_RENAMES}
    for k, v in row.items():
        if k not in sources and k not in renamed and k != "duration_s":
            assert out[k] == v, f"passthrough {k!r} changed"
    expected_keys = (set(row) - sources) | {d for s, d in _JOB_RENAMES if s in row} | {"duration_s"}
    assert set(out) == expected_keys


# ---------------------------------------------------------------- wrap_jobs


@_SETTINGS
@given(cases=st.lists(_rows(), max_size=12))
def test_wrap_jobs_keeps_every_row_in_order_and_counts_every_row(cases):
    rows = [r for r, _ in cases]
    out = wrap_jobs(rows)
    assert out["jobs"] == [xlate_job_info(r) for r in rows]
    assert out["counts"] == dict(Counter(r["state"] for r in rows))
    assert sum(out["counts"].values()) == len(rows)
    json.dumps(out["counts"])  # the counts reach the agent as JSON


@_SETTINGS
@given(rows=st.lists(st.dictionaries(st.text(max_size=4), _SCALAR, max_size=3), max_size=5))
def test_wrap_workers_returns_the_rows_in_a_new_list(rows):
    out = wrap_workers(rows)
    assert out == {"workers": rows}
    assert out["workers"] is not rows
    out["workers"].append({"host": "extra"})
    assert len(rows) == len(out["workers"]) - 1


# ------------------------------------------------------ xlate_submit_payload

_NO_NUL = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"),
    max_size=12,
)
_INT64 = st.integers(min_value=-(2**63), max_value=2**63 - 1)
_ENV_NAME = st.from_regex(r"[A-Z_][A-Z0-9_]{0,8}", fullmatch=True)

# One schema-valid strategy per forwarded JobSubmit field. Derived coverage is
# asserted below: a new forwarded field without a strategy fails the suite.
_PASSTHROUGH_VALUES: dict[str, st.SearchStrategy] = {
    "profile": st.one_of(st.none(), st.sampled_from(["small", "default"])),
    "preemptible": st.one_of(st.none(), st.booleans()),
    "env": st.dictionaries(_ENV_NAME, _NO_NUL, max_size=3),
    "session_id": st.one_of(st.none(), _NO_NUL),
    "depends_on": st.lists(_INT64, max_size=3),
    "depends_on_any_exit": st.booleans(),
    "vram_gb": st.floats(min_value=0, max_value=1e6, allow_nan=False),
    "ram_gb": st.floats(min_value=0, max_value=1e6, allow_nan=False),
    "max_wall_s": st.one_of(st.none(), st.integers(1, 7 * 24 * 3600)),
    "idle_timeout_s": st.one_of(st.none(), st.integers(1, 24 * 3600)),
    "scheduling_timeout_s": st.one_of(st.none(), st.integers(1, 7 * 24 * 3600)),
    "max_retries": st.integers(0, 20),
    "retry_delay_s": st.integers(0, 24 * 3600),
    "checkpoint_grace_s": st.one_of(st.none(), st.integers(1, 300)),
    "count": st.integers(1, 1000),
    "sweep": st.just([]),
    "submitted_via": st.just("mcp"),
    "dry_run": st.booleans(),
}


def test_every_forwarded_field_has_a_strategy():
    assert set(_PASSTHROUGH_VALUES) == set(_SUBMIT_PASSTHROUGH)


_UNKNOWN_KEY = _NO_NUL.filter(
    lambda k: (
        k not in JobSubmit.model_fields
        and k
        not in {"command", "host", "priority", "gpu", "needs", "idempotent", *_REQUIRES_FLAT_STR}
    )
)


@st.composite
def _mcp_payloads(draw):
    mcp: dict = {
        "command": draw(_NO_NUL.filter(lambda s: s.strip())),
        "project": draw(_NO_NUL),
        "cwd": draw(_NO_NUL),
    }
    optional = {
        "host": _NO_NUL,
        "gpu": st.booleans(),
        "needs": st.lists(_NO_NUL, max_size=3),
        "idempotent": st.booleans(),
        "priority": _INT64,
        **{k: _NO_NUL for k in _REQUIRES_FLAT_STR},
        **_PASSTHROUGH_VALUES,
    }
    for k in draw(st.sets(st.sampled_from(sorted(optional)))):
        mcp[k] = draw(optional[k])
    for k in draw(st.lists(_UNKNOWN_KEY, max_size=2)):
        mcp[k] = draw(_SCALAR)
    return mcp


@_SETTINGS
@given(mcp=_mcp_payloads())
def test_xlate_submit_payload_builds_a_body_the_broker_model_accepts(mcp):
    before = copy.deepcopy(mcp)
    body = xlate_submit_payload(mcp)
    assert mcp == before, "the caller's payload was mutated"

    JobSubmit.model_validate(body)
    assert set(body) <= set(JobSubmit.model_fields)
    assert "fast_path" not in body

    assert body["cmd"] == ["bash", "-c", mcp["command"]]
    assert (body["cwd"], body["project"]) == (mcp["cwd"], mcp["project"])
    assert body["host_pin"] == mcp.get("host", "any")
    for k in _SUBMIT_PASSTHROUGH:
        assert (k in body) == (k in mcp)
        if k in mcp:
            assert body[k] == mcp[k]
    if "priority" in mcp:
        assert body["priority_delta"] == mcp["priority"]
    else:
        assert "priority_delta" not in body

    want: dict = {}
    if mcp.get("gpu") is True:  # false is "no preference", never requires.gpu=False
        want["gpu"] = True
    if mcp.get("needs"):
        want["needs"] = mcp["needs"]
    if mcp.get("idempotent"):
        want["idempotent"] = True
    want.update({k: mcp[k] for k in _REQUIRES_FLAT_STR if mcp.get(k)})
    if want:
        assert body["requires"] == want
        JobRequires.model_validate(body["requires"])
    else:
        assert "requires" not in body


def test_synthesized_fields_are_never_taken_from_the_caller():
    """Deny-listed names in the MCP payload do not reach the body as given."""
    spoof = {k: "spoofed" for k in _SUBMIT_SYNTHESIZED}
    body = xlate_submit_payload({**spoof, "command": "echo hi", "project": "p", "cwd": "/x"})
    # Positive control: the synthesized fields are present, built from MCP fields.
    assert body["cmd"] == ["bash", "-c", "echo hi"]
    assert (body["cwd"], body["project"], body["host_pin"]) == ("/x", "p", "any")
    for k in ("host_pin", "priority_delta", "requires", "fast_path"):
        assert body.get(k) != "spoofed", k


# ---------------------------------------------------- the real broker, in-process

_HB = {
    "host": "desktop",
    "free_vram_gb": 30.0,
    "unregistered_vram_gb": 0.0,
    "free_ram_gb": 28.0,
    "idle_cpus": 10,
}


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"priority": 7, "idempotent": True, "env": {"K": "v"}, "max_wall_s": 600},
        {"max_retries": 2, "retry_delay_s": 5, "scheduling_timeout_s": 900, "session_id": "s"},
    ],
)
def test_a_translated_submit_round_trips_through_the_real_broker(client, extra):
    """Real broker JSON in, `xlate_job_info` out: no fixture stands for its shape."""
    mcp = {"command": "echo hi", "project": "project-a", "cwd": "/tmp", "submitted_via": "mcp"}
    body = xlate_submit_payload({**mcp, **extra})
    sub = client.post("/submit", json=body)
    assert sub.status_code == 200, sub.text
    job_id = sub.json()["id"]

    submitted = xlate_job_info(sub.json())
    assert submitted["job_id"] == job_id
    assert submitted["state"] == "queued"
    assert submitted["duration_s"] is None  # not started
    assert _parse_iso(submitted["queued_at"]) is not None
    for k in ("max_wall_s", "max_retries", "retry_delay_s", "scheduling_timeout_s"):
        if k in extra:
            assert submitted[k] == extra[k], k
    if "env" in extra:  # the broker redacts env VALUES in its replies; names survive
        assert set(submitted["env"]) == set(extra["env"])
    if extra.get("idempotent"):
        assert submitted["requires"]["idempotent"] is True

    assert client.post("/heartbeat", json=_HB).status_code == 200
    assert client.post("/next-job", json=_HB).json()["id"] == job_id
    done = client.post(
        f"/jobs/{job_id}/complete", json={"exit_code": 0, "final_state": "completed"}
    )
    assert done.status_code == 200, done.text

    raw = client.get(f"/jobs/{job_id}").json()
    out = xlate_job_info(raw)
    assert (out["job_id"], out["host"], out["queued_at"]) == (
        job_id,
        "desktop",
        raw["submitted_at"],
    )
    assert not {"id", "worker", "submitted_at"} & set(out)
    started = datetime.fromisoformat(raw["started_at"])
    finished = datetime.fromisoformat(raw["finished_at"])
    assert out["duration_s"] == (finished - started).total_seconds() >= 0

    listed = wrap_jobs(client.get("/jobs").json())
    assert [j["job_id"] for j in listed["jobs"]] == [job_id]
    assert listed["counts"] == {"completed": 1}
