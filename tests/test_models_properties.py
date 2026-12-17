"""Property-based tests of jobd.models' invariants.

Each property states, for any input, which requests the model accepts and what
it does with the ones it accepts: the priority clamp, the launchability rules
for cmd / cwd / env / sweep values, the Unicode rule for request text, the sweep
shape rules, the envelope-key rule for events, the int64 and finite-float
bounds, the terminal-state sets and the UTC timestamp serializer. The oracle in
each is written from the rule as documented, not from the validator's code.

Deterministic (`derandomize=True`, no example database), like the fuzz module.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta, timezone

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from jobd import models
from jobd.models import (
    INT64_MAX,
    INT64_MIN,
    TERMINAL_FAIL_STATES,
    TERMINAL_STATES,
    EventIngest,
    JobState,
    JobSubmit,
    _as_utc_iso,
)

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=150,
    suppress_health_check=[HealthCheck.too_slow],
)

SUBMIT = {"cmd": ["true"], "cwd": "/tmp", "project": "p"}

# Ordinary text, plus the characters each rule is about, often enough to matter.
SPECIAL = ["\x00", "\ud800", "\udcff", "\udfff", "=", "{", "}", "é", "\U0001f600", " "]
CHARS = st.characters() | st.sampled_from(SPECIAL)
TEXT = st.text(CHARS, max_size=8)


def _unicode(s: str) -> bool:
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _launchable_arg(s: str) -> bool:
    return "\x00" not in s and _unicode(s)


def _locs(exc: ValidationError) -> list[tuple]:
    return [tuple(e["loc"]) for e in exc.errors()]


# -- priority_delta ------------------------------------------------------------


@PROPS
@given(st.integers(INT64_MIN, INT64_MAX))
@example(-51)
@example(-50)
@example(50)
@example(51)
def test_priority_delta_is_clamped_to_plus_minus_50(delta):
    assert JobSubmit(**SUBMIT, priority_delta=delta).priority_delta == max(-50, min(50, delta))


@PROPS
@given(st.integers(INT64_MAX + 1, 2**80) | st.integers(-(2**80), INT64_MIN - 1))
def test_priority_delta_outside_int64_is_refused_not_clamped(delta):
    with pytest.raises(ValidationError) as refused:
        JobSubmit(**SUBMIT, priority_delta=delta)
    assert _locs(refused.value) == [("priority_delta",)]
    # Positive control: the int64 edges themselves are clamped, not refused.
    assert JobSubmit(**SUBMIT, priority_delta=INT64_MAX).priority_delta == 50
    assert JobSubmit(**SUBMIT, priority_delta=INT64_MIN).priority_delta == -50


# -- what a process can be started with ---------------------------------------


@PROPS
@given(st.lists(TEXT, min_size=1, max_size=4), TEXT)
@example(["a\x00b"], "/tmp")
@example(["ok"], "/t\x00")
@example(["\ud800"], "/tmp")
def test_cmd_and_cwd_are_accepted_exactly_when_launchable(cmd, cwd):
    good = all(_launchable_arg(a) for a in cmd) and _launchable_arg(cwd)
    try:
        job = JobSubmit(cmd=cmd, cwd=cwd, project="p")
    except ValidationError as exc:
        assert not good, exc
        assert set(_locs(exc)) <= {("cmd",), ("cwd",)}
        for err in exc.errors():
            # The refusal names what is wrong in a message that can be written.
            assert "NUL byte" in err["msg"] or "lone surrogate" in err["msg"], err
            err["msg"].encode("utf-8")
    else:
        assert good
        assert (job.cmd, job.cwd) == (cmd, cwd)  # accepted values are kept exactly


@PROPS
@given(st.dictionaries(TEXT, TEXT, max_size=4))
@example({"A=B": "1"})
@example({"A\x00": "1"})
@example({"A": "x\x00y"})
@example({"A": "x=1 y"})
@example({"": "x"})
def test_env_is_accepted_exactly_when_every_name_and_value_is_launchable(env):
    good = all("=" not in k and _launchable_arg(k) and _launchable_arg(v) for k, v in env.items())
    try:
        job = JobSubmit(**SUBMIT, env=env)
    except ValidationError as exc:
        assert not good, exc
        assert _locs(exc) == [("env",)]
    else:
        assert good
        assert job.env == env


@PROPS
@given(st.lists(TEXT, min_size=1, max_size=4))
def test_sweep_values_are_accepted_exactly_when_launchable(values):
    good = all(_launchable_arg(v) for v in values)
    sweep = [{"key": "lr", "values": values}]
    try:
        job = JobSubmit(**SUBMIT, sweep=sweep)
    except ValidationError as exc:
        assert not good, exc
        assert _locs(exc) == [("sweep", 0, "values")]
    else:
        assert good
        assert job.sweep[0].values == values


# -- the sweep's shape ---------------------------------------------------------

KEYS = st.sampled_from(["i", "lr", "seed", "bs", "x"])


@PROPS
@given(
    st.lists(st.tuples(KEYS, st.integers(1, 40)), min_size=1, max_size=4),
    st.integers(1, 3),
)
@example([("lr", 10), ("seed", 10), ("bs", 10)], 1)
@example([("lr", 10), ("seed", 10), ("bs", 11)], 1)
@example([("lr", 2)], 2)
@example([("i", 2)], 1)
@example([("lr", 2), ("lr", 3)], 1)
def test_a_sweep_is_accepted_exactly_when_its_shape_is_legal(axes, count):
    keys = [k for k, _ in axes]
    members = math.prod(n for _, n in axes)
    good = count == 1 and "i" not in keys and len(set(keys)) == len(keys) and members <= 1000
    sweep = [{"key": k, "values": [str(v) for v in range(n)]} for k, n in axes]
    try:
        job = JobSubmit(**SUBMIT, sweep=sweep, count=count)
    except ValidationError as exc:
        assert not good, exc
        [err] = exc.errors()
        assert err["loc"] == ()
        if count == 1 and "i" not in keys and len(set(keys)) == len(keys):
            assert err["msg"] == f"Value error, sweep expands to {members} members; cap is 1000"
    else:
        assert good
        assert [(ax.key, len(ax.values)) for ax in job.sweep] == axes


@PROPS
@given(st.integers(-5, 2000))
@example(0)
@example(1)
@example(1000)
@example(1001)
def test_count_alone_is_bounded_and_needs_no_sweep(n):
    if 1 <= n <= 1000:
        assert JobSubmit(**SUBMIT, count=n).count == n
    else:
        with pytest.raises(ValidationError) as refused:
            JobSubmit(**SUBMIT, count=n)
        assert _locs(refused.value) == [("count",)]


# -- request text --------------------------------------------------------------

JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | TEXT,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(TEXT, inner, max_size=3),
    max_leaves=8,
)


def _all_text(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [t for k, v in value.items() for t in (k, *_all_text(v))]
    if isinstance(value, list):
        return [t for v in value for t in _all_text(v)]
    return []


@PROPS
@given(st.dictionaries(TEXT | st.sampled_from(sorted(EventIngest._RESERVED_ENVELOPE_KEYS)), JSON,
                       max_size=4))  # fmt: skip
def test_an_event_payload_is_accepted_exactly_when_unreserved_and_unicode(payload):
    reserved = set(payload) & EventIngest._RESERVED_ENVELOPE_KEYS
    unicode = all(_unicode(t) for t in _all_text(payload))
    good = not reserved and unicode
    try:
        ev = EventIngest(source="hook", event="x", payload=payload)
    except ValidationError as exc:
        assert not good, exc
        assert _locs(exc) == [("payload",)]
        msg = exc.errors()[0]["msg"]
        # One refusal per field: when both rules are broken, either may be named.
        if not reserved:
            assert "lone surrogate" in msg
        elif unicode:
            assert "reserved event envelope fields" in msg
    else:
        assert good
        assert ev.payload == payload


def test_a_deeply_nested_payload_is_checked_without_recursing():
    """The text check walks a payload iteratively: JSON nested near the
    interpreter's recursion limit (json.loads reads it) must be judged, not
    turned into a RecursionError, which the broker would answer with a 500."""
    depth = 5000
    good: object = "leaf"
    bad: object = "\ud800"
    for _ in range(depth):
        good, bad = {"a": good}, {"a": bad}
    assert EventIngest(source="hook", event="x", payload={"p": good}).payload == {"p": good}
    with pytest.raises(ValidationError) as refused:
        EventIngest(source="hook", event="x", payload={"p": bad})
    assert "lone surrogate" in refused.value.errors()[0]["msg"]


# -- numeric bounds ------------------------------------------------------------


@PROPS
@given(st.lists(st.integers(-(2**70), 2**70), max_size=4))
def test_depends_on_holds_int64_ids_only(ids):
    good = all(INT64_MIN <= i <= INT64_MAX for i in ids)
    try:
        assert JobSubmit(**SUBMIT, depends_on=ids).depends_on == ids
    except ValidationError as exc:
        assert not good, exc
        assert {loc[0] for loc in _locs(exc)} == {"depends_on"}
    else:
        assert good


@PROPS
@given(st.floats() | st.sampled_from(["nan", "inf", "-inf", "1.5", "-0.0"]))
def test_vram_gb_is_a_finite_non_negative_float(v):
    as_float = float(v)
    good = math.isfinite(as_float) and as_float >= 0
    try:
        got = JobSubmit(**SUBMIT, vram_gb=v).vram_gb
    except ValidationError as exc:
        assert not good, exc
        assert _locs(exc) == [("vram_gb",)]
    else:
        assert good
        assert got == as_float


# -- states and timestamps -----------------------------------------------------


def test_terminal_state_sets_agree_with_each_other_and_with_raw_strings():
    assert TERMINAL_STATES - {JobState.COMPLETED} == TERMINAL_FAIL_STATES
    assert JobState.COMPLETED in TERMINAL_STATES
    live = {JobState.QUEUED, JobState.ASSIGNED, JobState.RUNNING}
    assert set(JobState) == TERMINAL_STATES | live and not (TERMINAL_STATES & live)
    for state in JobState:
        # A status string from the HTTP API is judged like the enum member.
        assert (state.value in TERMINAL_STATES) == (state in TERMINAL_STATES)
        assert (state.value in TERMINAL_FAIL_STATES) == (state in TERMINAL_FAIL_STATES)
    assert "no-such-state" not in TERMINAL_STATES


OFFSETS = st.integers(-23 * 60, 23 * 60).map(lambda m: timezone(timedelta(minutes=m)))


@PROPS
@given(st.datetimes(), st.none() | OFFSETS)
def test_a_timestamp_is_sent_with_an_offset_that_names_its_instant(dt, tz):
    aware = dt.replace(tzinfo=tz) if tz else dt
    text = _as_utc_iso(aware)
    assert text is not None
    back = datetime.fromisoformat(text)
    assert back.tzinfo is not None  # never a bare, local-looking time
    # A naive value is read as UTC; an aware one keeps its own instant.
    assert back == (aware if tz else dt.replace(tzinfo=UTC))


def test_no_timestamp_is_sent_as_null():
    assert _as_utc_iso(None) is None


def test_every_request_model_checks_its_text_and_no_response_model_does():
    """Response models are built from stored rows: if one checked text, one bad
    row would fail every listing it is in. Request models that the broker stores
    from must check it, or the bad row gets stored."""
    request = {
        models.SweepAxis, models.JobSubmit, models.CancelRequest,
        models.JobAdopt, models.WorkerHeartbeat, models.NextJobQuery,
        models.AdmissionRefusal, models.EventIngest,
    }  # fmt: skip
    # JobRequires is parsed from every stored row on the scheduler's and the
    # listings' paths; the request that carries it checks it instead.
    response = {
        models.JobInfo, models.WorkerInfo, models.ResolvedConfig, models.ClassifyResult,
        models.JobRequires,
    }  # fmt: skip
    for cls in request:
        assert issubclass(cls, models._RequestModel), cls
    for cls in response:
        assert not issubclass(cls, models._RequestModel), cls
    # CompletePayload is a request, but refusing it would lose the job's outcome.
    assert not issubclass(models.CompletePayload, models._RequestModel)
