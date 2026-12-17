"""Property tests for `jobd.broker.jobinfo`: the invariants every read surface relies on.

1. `presentable_warning_clause` (SQL, on real SQLite) selects exactly the rows
   `_presentable_warning` (Python) shows a warning for, over generated states
   and warnings: the durable prefixes in any case, LIKE metacharacters, unicode,
   empty and None.
2. `_presentable_warning` never rewrites a warning: it returns the stored text
   or None, and None only for an empty warning or a non-queued job whose
   warning is not durable.
3. `_redact_env` / `_to_info(redact_env=...)`: keys preserved, no submitted
   value survives redaction, and the claim path gets the dict back unchanged.
4. `_to_info` puts eta_* on non-terminal jobs only, and `not_before` on queued
   jobs only.
5. `_populate_eta`: a queued job's start ETA is never negative and never
   earlier than its retry hold; with no hold (or an ended one) it is the
   estimator's own figure.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from jobd.broker.constants import _AUTO_PREEMPT_WARNING_PREFIX, _PARENT_FAILED_WARNING_PREFIX
from jobd.broker.jobinfo import (
    ENV_REDACTED_PLACEHOLDER,
    _populate_eta,
    _presentable_warning,
    _redact_env,
    _to_info,
    presentable_warning_clause,
)
from jobd.db import Job, init_db, migrate
from jobd.estimator import ColdStart, WallPrediction, queue_start_eta
from jobd.models import TERMINAL_STATES, JobState

NOW = datetime(2026, 6, 1, 13, 0, 0, tzinfo=UTC)
NAIVE_NOW = NOW.replace(tzinfo=None)
PREFIXES = (_PARENT_FAILED_WARNING_PREFIX, _AUTO_PREEMPT_WARNING_PREFIX)
STATES = st.sampled_from([s.value for s in JobState])

_ENGINE = create_engine(
    "sqlite://", future=True, poolclass=StaticPool, connect_args={"check_same_thread": False}
)
init_db(_ENGINE)
migrate(_ENGINE)
_Session = sessionmaker(_ENGINE, future=True)


def _recase(s: str, flips: list[bool]) -> str:
    flips = (flips + [False] * len(s))[: len(s)]
    return "".join(c.swapcase() if f else c for c, f in zip(s, flips, strict=True))


_prefix_lookalike = st.builds(
    lambda p, flips, tail: _recase(p, flips) + tail,
    st.sampled_from(PREFIXES),
    st.lists(st.booleans(), max_size=40),
    st.text(max_size=12),
)
_meta = st.text(alphabet="%_/\\ -:aApP→éİ", max_size=20)
WARNINGS = st.one_of(
    st.none(),
    st.just(""),
    st.sampled_from(PREFIXES),
    _prefix_lookalike,
    _meta,
    st.text(max_size=30),
)


def _job(state: str, warning: str | None = None, **kw) -> Job:
    fields = dict(
        project="p",
        host_pin="any",
        priority=50,
        state=state,
        cmd_json=json.dumps(["python", "train.py"]),
        cwd="/w",
        env_json="{}",
        preemptible=False,
        vram_gb=0.0,
        ram_gb=0.0,
        cpus=1,
        depends_on_any_exit=False,
        submitted_at=NAIVE_NOW - timedelta(hours=1),
        warning=warning,
    )
    fields.update(kw)
    return Job(**fields)


@settings(max_examples=300, deadline=None)
@given(st.lists(st.tuples(STATES, WARNINGS), min_size=1, max_size=12))
def test_the_sql_warning_filter_is_exactly_the_python_rule(rows):
    with _Session() as s:
        s.execute(delete(Job))
        jobs = [_job(state, w) for state, w in rows]
        s.add_all(jobs)
        s.commit()
        picked = set(s.execute(select(Job.id).where(presentable_warning_clause())).scalars())
        shown = {j.id for j in s.execute(select(Job)).scalars() if _presentable_warning(j)}
    assert picked == shown


@given(STATES, WARNINGS)
def test_a_warning_is_shown_verbatim_or_not_at_all(state, warning):
    out = _presentable_warning(_job(state, warning))
    assert out is None or out == warning
    if out is None and warning:
        assert state != JobState.QUEUED.value
        assert not warning.startswith(PREFIXES)
    if warning and (state == JobState.QUEUED.value or warning.startswith(PREFIXES)):
        assert out == warning


ENVS = st.dictionaries(st.text(min_size=1, max_size=10), st.text(max_size=20), max_size=8)


@given(ENVS)
def test_redaction_keeps_every_key_and_no_value(env):
    red = _redact_env(env)
    assert list(red) == list(env)
    assert set(red.values()) <= {ENV_REDACTED_PLACEHOLDER}


@given(ENVS, STATES)
def test_to_info_redacts_by_default_and_hands_the_claim_path_the_real_env(env, state):
    job = _job(state, id=1, env_json=json.dumps(env))
    assert _to_info(job).env == _redact_env(env)
    assert _to_info(job, redact_env=False).env == env


@given(STATES, st.one_of(st.none(), st.integers(-3600, 3600)))
def test_eta_only_on_live_jobs_and_a_hold_only_on_queued_ones(state, hold_s):
    not_before = None if hold_s is None else NAIVE_NOW + timedelta(seconds=hold_s)
    job = _job(state, id=1, not_before=not_before, started_at=NAIVE_NOW - timedelta(seconds=5))

    class _Cache:
        def get(self, project, head):
            return WallPrediction(p50_s=100.0, p90_s=200.0, n_samples=5, clipped=False)

    ctx = {"cache": _Cache(), "queued": [job], "running": [], "now": NOW}
    info = _to_info(job, ctx)
    etas = {k: v for k, v in info.model_dump().items() if k.startswith("eta_")}
    if JobState(state) in TERMINAL_STATES:
        assert etas == {**{k: None for k in etas}, "eta_clipped": False}
    else:
        assert info.eta_basis == "history-N=5"
    assert (info.not_before is not None) == (state == JobState.QUEUED.value and hold_s is not None)


_PRED = st.one_of(
    st.builds(
        lambda a, b, n, c: WallPrediction(min(a, b), max(a, b), n, c),
        st.floats(0, 1e6),
        st.floats(0, 1e6),
        st.integers(3, 50),
        st.booleans(),
    ),
    st.builds(ColdStart, st.integers(0, 2)),
)


@settings(max_examples=200, deadline=None)
@given(
    hold_s=st.one_of(st.none(), st.floats(-1e5, 1e5)),
    aware=st.booleans(),
    preds=st.lists(_PRED, min_size=1, max_size=4),
    others=st.lists(
        st.tuples(st.sampled_from(["queued", "running"]), st.integers(0, 100), st.integers(0, 3)),
        max_size=5,
    ),
)
def test_a_queued_start_eta_is_never_before_its_hold_and_never_negative(
    hold_s, aware, preds, others
):
    """`others`: (state, priority, which prediction bucket) for competing jobs."""
    not_before = None
    if hold_s is not None:
        not_before = NAIVE_NOW + timedelta(seconds=hold_s)
        if aware:
            not_before = not_before.replace(tzinfo=UTC)
    target = _job("queued", id=100, not_before=not_before, cmd_json=json.dumps(["b0"]))
    comp = [
        _job(
            st_,
            id=i + 1,
            priority=prio,
            cmd_json=json.dumps([f"b{k % len(preds)}"]),
            started_at=NAIVE_NOW - timedelta(seconds=30) if st_ == "running" else None,
        )
        for i, (st_, prio, k) in enumerate(others)
    ]

    class _Cache:
        def get(self, project, head):
            return preds[int(head[1:])]

    queued = [target] + [j for j in comp if j.state == "queued"]
    running = [j for j in comp if j.state == "running"]
    ctx = {"cache": _Cache(), "queued": queued, "running": running, "now": NOW}
    info = _to_info(target, ctx)

    if not isinstance(preds[0], WallPrediction):
        assert info.eta_start_p50_s is None
        return
    base = queue_start_eta(target, queued, running, _Cache(), NOW)
    assert info.eta_start_p50_s is not None
    assert info.eta_start_p50_s >= 0.0
    # timedelta keeps microseconds, so the hold is what the row can hold.
    held = 0.0 if hold_s is None else max(0.0, timedelta(seconds=hold_s).total_seconds())
    assert info.eta_start_p50_s >= held
    assert info.eta_start_p50_s >= base
    # The later of the two decides; the hold is not added to the queue ahead.
    assert info.eta_start_p50_s == max(base, held)
    # Calling it again on the same info is idempotent (list endpoints share ctx).
    again = info.eta_start_p50_s
    _populate_eta(info, target, ctx)
    assert info.eta_start_p50_s == again
