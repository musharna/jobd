"""Property tests for `jobd.metrics`: the invariants /metrics dashboards rely on.

1. `_ordered_states` lists every known state once, first and in order, then
   each other state present in the counts once, in count order.
2. The TTL cache never serves counts older than the TTL, and queries only when
   the counts it holds have reached it (so a scrape flood is one query per
   TTL); a TTL at or below zero queries on every scrape.
3. `_query_counts` against a real SQLite database returns exactly the
   per-state job and worker counts and one (host, version) per worker in host
   order, a missing or empty version reading "unknown".
4. What the collector yields survives Prometheus exposition: parsing the text
   `/metrics` serves gives back every count and every worker's labels, for
   any unicode a state, host or version can hold (quotes, backslashes and
   newlines included).
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from types import SimpleNamespace

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.parser import text_string_to_metric_families
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from jobd import __version__
from jobd import metrics as metrics_mod
from jobd.db import Base, Job, Worker
from jobd.metrics import _WORKER_STATES, _JobdCollector, _ordered_states
from jobd.models import JobState

KNOWN_JOB_STATES = [s.value for s in JobState]
NOW = datetime(2026, 1, 1, tzinfo=UTC)

# Any text a str column can hold: no lone surrogates (JSON bodies cannot carry
# one past pydantic, and SQLite cannot store one).
label_text = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=20)
state_text = st.one_of(st.sampled_from(KNOWN_JOB_STATES + list(_WORKER_STATES)), label_text)
counts = st.dictionaries(state_text, st.integers(min_value=0, max_value=10**12), max_size=12)


# --- 1. state ordering --------------------------------------------------------


@given(known=st.lists(label_text, unique=True, max_size=12), counts=counts)
def test_known_states_come_first_then_each_other_counted_state_once(known, counts):
    out = _ordered_states(known, counts)

    assert out[: len(known)] == known
    assert out[len(known) :] == [s for s in counts if s not in set(known)]
    assert len(out) == len(set(out)), "a state was emitted twice: a duplicate series"
    assert set(out) == set(known) | set(counts)


# --- 2. cache freshness -------------------------------------------------------


class _ClockedCollector(_JobdCollector):
    def __init__(self, clock, ttl):
        super().__init__(None, cache_ttl_s=ttl)
        self.clock = clock
        self.query_times: list[float] = []

    def _query_counts(self):
        self.query_times.append(self.clock["t"])
        return {"queued": len(self.query_times)}, {}, []


def _served(collector) -> int:
    jobs = next(iter(collector.collect()))
    return int({s.labels["state"]: s.value for s in jobs.samples}["queued"])


@given(
    ttl=st.floats(min_value=1e-3, max_value=1e6, allow_nan=False),
    start=st.floats(min_value=0.0, max_value=1e6, allow_nan=False),
    steps=st.lists(st.floats(min_value=0.0, max_value=2e6, allow_nan=False), max_size=30),
)
def test_a_positive_ttl_serves_nothing_older_than_the_ttl_and_queries_only_on_expiry(
    ttl, start, steps
):
    clock = {"t": start}
    saved = metrics_mod.time
    metrics_mod.time = SimpleNamespace(monotonic=lambda: clock["t"])
    try:
        c = _ClockedCollector(clock, ttl)
        for step in [0.0, *steps]:
            clock["t"] += step
            before = len(c.query_times)
            served = _served(c)
            queried_at = c.query_times[served - 1]
            # Fresh: the counts served were queried less than one TTL ago.
            assert clock["t"] - queried_at < ttl
            # Minimal: a query happened only if the cache was empty or expired.
            if len(c.query_times) > before:
                assert before == 0 or clock["t"] - c.query_times[before - 1] >= ttl
            else:
                assert clock["t"] - c.query_times[-1] < ttl
    finally:
        metrics_mod.time = saved


@given(
    ttl=st.one_of(st.just(float("-inf")), st.floats(max_value=0.0, allow_nan=False)),
    scrapes=st.integers(min_value=1, max_value=10),
)
def test_a_ttl_at_or_below_zero_queries_on_every_scrape(ttl, scrapes):
    c = _ClockedCollector({"t": 0.0}, ttl)
    assert [_served(c) for _ in range(scrapes)] == list(range(1, scrapes + 1))


# --- 3. real SQLite counts ----------------------------------------------------

db_state = st.one_of(st.sampled_from(KNOWN_JOB_STATES), st.text(min_size=1, max_size=30))
db_text = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=30)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    job_states=st.lists(db_state.filter(lambda s: "\x00" not in s), max_size=25),
    workers=st.dictionaries(
        db_text.filter(lambda s: "\x00" not in s),
        st.tuples(st.sampled_from(_WORKER_STATES), st.one_of(st.none(), st.just(""), db_text)),
        max_size=10,
    ),
)
def test_query_counts_matches_the_rows_in_a_real_sqlite_database(job_states, workers):
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    try:
        Base.metadata.create_all(engine)
        session_local = sessionmaker(bind=engine)
        with session_local() as s:
            for state in job_states:
                s.add(
                    Job(
                        project="p",
                        priority=50,
                        state=state,
                        cmd_json="[]",
                        cwd="/tmp",
                        submitted_at=NOW,
                    )
                )
            for host, (state, version) in workers.items():
                s.add(Worker(host=host, state=state, version=version, last_heartbeat=NOW))
            s.commit()

        job_counts, worker_counts, versions = _JobdCollector(
            session_local, cache_ttl_s=0
        )._query_counts()
    finally:
        engine.dispose()

    assert job_counts == dict(Counter(job_states))
    assert worker_counts == dict(Counter(state for state, _ in workers.values()))
    assert [h for h, _ in versions] == sorted(workers)  # SQLite BINARY = code-point order
    assert dict(versions) == {h: (v or "unknown") for h, (_, v) in workers.items()}


# --- 4. exposition round-trip -------------------------------------------------


class _FixedCollector(_JobdCollector):
    def __init__(self, result):
        super().__init__(None, cache_ttl_s=0)
        self.result = result

    def _query_counts(self):
        return self.result


@given(
    job_counts=counts,
    worker_counts=counts,
    worker_versions=st.dictionaries(label_text, label_text, max_size=8),
)
def test_every_count_and_worker_label_survives_prometheus_exposition(
    job_counts, worker_counts, worker_versions
):
    versions = sorted(worker_versions.items())
    registry = CollectorRegistry()
    registry.register(_FixedCollector((job_counts, worker_counts, versions)))
    text = generate_latest(registry).decode("utf-8")

    families = {f.name: f for f in text_string_to_metric_families(text)}

    def by_state(name):
        samples = families[name].samples
        got = [s.labels["state"] for s in samples]
        assert len(got) == len(set(got)), f"{name}: a state was exposed twice"
        return {s.labels["state"]: s.value for s in samples}

    jobs = by_state("jobd_jobs")
    assert set(jobs) == set(KNOWN_JOB_STATES) | set(job_counts)
    assert all(jobs[s] == float(job_counts.get(s, 0)) for s in jobs)

    workers = by_state("jobd_workers")
    assert set(workers) == set(_WORKER_STATES) | set(worker_counts)
    assert all(workers[s] == float(worker_counts.get(s, 0)) for s in workers)

    info = families["jobd_build_info"].samples
    assert [(s.labels, s.value) for s in info] == [({"version": __version__}, 1.0)]

    worker_info = families["jobd_worker_version_info"].samples
    assert [(s.labels["host"], s.labels["version"]) for s in worker_info] == versions
    assert all(s.value == 1.0 for s in worker_info)
