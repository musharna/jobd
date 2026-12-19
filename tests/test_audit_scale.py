"""Scale audit: large inputs held to work-count and memory bounds, never to a clock.

Each test drives one code path with an input far larger than the suite's other
tests use (thousands of rows, megabytes of log, hundreds of dependency levels)
and asserts an exact result beside a bound on the work or memory it took:
a count of calls, statements or bytes copied, or a `tracemalloc` peak. Each
also carries a positive control: the same path on a small input, or the valid
half of the boundary, giving the exact answer.

The tests marked `xfail(strict=True)` reproduce a defect this audit found; the
reason names it. They fail on the current code for that reason (each pins the
exception it raises, or asserts the bound the defect breaks) and turn into a
strict-xfail error when the defect is fixed, so whoever fixes it drops the mark.

SQLite's bound-variable limit is read from the linked library rather than
written down: it is a compile-time setting (32766 by default, 250000 in
Debian's build), and a test that hard-coded either would pass or fail by host.
"""

from __future__ import annotations

import io
import json
import math
import sqlite3
import subprocess
import sys
import threading
import tracemalloc
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, insert, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker
from typer.testing import CliRunner

import jobd.estimator as estimator
from jobd import events as events_mod
from jobd import strict_json
from jobd.arrays import render_cmd, sweep_member_subs
from jobd.broker import sweeper
from jobd.broker.state import _cascade_on_parent_terminal, _deps_satisfied_bulk
from jobd.db import Job
from jobd.mcp import tools
from jobd.worker import job_worker

from .unit.state_rig import StateDB

HB = {"free_vram_gb": 0, "unregistered_vram_gb": 0, "free_ram_gb": 8, "idle_cpus": 4}
T0 = datetime(2026, 1, 2, 3, 4, 5)


def _sqlite_bind_limit(engine) -> int:
    """SQLITE_LIMIT_VARIABLE_NUMBER of the connection the broker's engine opens."""
    raw = engine.raw_connection()
    try:
        return raw.driver_connection.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)
    finally:
        raw.close()


def _bulk_jobs(engine, n: int, **values) -> None:
    """Insert `n` job rows in one executemany (Python-side column defaults apply)."""
    row = {
        "project": "proj",
        "priority": 50,
        "state": "completed",
        "cmd_json": '["true"]',
        "cwd": "/tmp",
        "submitted_at": T0,
    }
    row.update(values)
    with engine.begin() as conn:
        conn.execute(insert(Job), [dict(row) for _ in range(n)])


def _job_ids(engine, *where) -> list[int]:
    with engine.connect() as conn:
        return list(conn.execute(select(Job.id).where(*where).order_by(Job.id)).scalars())


class _StatementCounter:
    """Counts the SQL statements an engine executes while armed."""

    def __init__(self, engine) -> None:
        self.n = 0
        self._engine = engine

    def _before(self, *_a, **_k) -> None:
        self.n += 1

    def __enter__(self) -> _StatementCounter:
        event.listen(self._engine, "before_cursor_execute", self._before)
        return self

    def __exit__(self, *_a) -> None:
        event.remove(self._engine, "before_cursor_execute", self._before)


# --------------------------------------------------------------------------
# Job arrays: a sweep value is substituted literally, never expanded again
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "arrays.render_template re-scans substituted text, so a sweep value naming "
        "another key is expanded again: k chained axes of a few bytes grow one arg to 2^k copies"
    ),
)
def test_sweep_values_are_substituted_once_so_a_chain_of_axes_cannot_amplify(client):
    # Positive control: ordinary named axes and {i} render exactly, through the
    # real /submit and back out of the stored row.
    ok = client.post(
        "/submit",
        json={
            "cmd": ["train", "--lr", "{lr}", "--seed", "{seed}", "--out", "run-{i}"],
            "cwd": "/tmp",
            "project": "project-a",
            "sweep": [{"key": "lr", "values": ["0.1", "0.01"]}, {"key": "seed", "values": ["7"]}],
        },
    )
    assert ok.status_code == 200, ok.text
    assert ok.json()["count"] == 2
    second = client.get(f"/jobs/{ok.json()['job_ids'][1]}").json()
    assert second["cmd"] == ["train", "--lr", "0.01", "--seed", "7", "--out", "run-1"]

    # 16 one-value axes, each value naming the next key twice: a 1-member array
    # whose request is under 1 KiB. Literal substitution replaces `{k0}` with
    # its value once: "{k1}{k1}". Re-scanning doubles it at every axis.
    k = 16
    axes = [{"key": f"k{j}", "values": [f"{{k{j + 1}}}{{k{j + 1}}}"]} for j in range(k)]
    body = {"cmd": ["echo", "{k0}"], "cwd": "/tmp", "project": "project-a", "sweep": axes}
    assert len(json.dumps(body)) < 1024
    r = client.post("/submit", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["count"] == 1
    stored = client.get(f"/jobs/{r.json()['job_ids'][0]}").json()["cmd"]
    # Memory bound: a rendered arg is at most the template plus every value it
    # names, never a power of the axis count.
    assert len(stored[1]) <= len("{k0}") + sum(len(a["values"][0]) for a in axes)
    assert stored == ["echo", "{k1}{k1}"]


def test_sweep_member_count_is_the_product_and_one_past_the_cap_is_refused(client):
    # 10 x 10 x 10 = 1000 members: exactly the cap, accepted, and every member's
    # substitution map is built (dry-run reports the live count).
    axes = [{"key": n, "values": [str(v) for v in range(10)]} for n in ("a", "b", "c")]
    base = {"cmd": ["run", "{a}{b}{c}"], "cwd": "/tmp", "project": "project-a", "dry_run": True}
    plan = client.post("/submit", json={**base, "sweep": axes})
    assert plan.status_code == 200, plan.text
    assert plan.json()["array_count"] == 1000
    subs = sweep_member_subs([(a["key"], a["values"]) for a in axes])
    assert len(subs) == 1000
    assert render_cmd(["{a}{b}{c}", "{i}"], subs[999]) == ["999", "999"]
    assert render_cmd(["{a}{b}{c}", "{i}"], subs[123]) == ["123", "123"]

    # One more value on one axis: 11 x 10 x 10 = 1100, refused before any work.
    axes[0]["values"].append("10")
    refused = client.post("/submit", json={**base, "sweep": axes})
    assert refused.status_code == 422
    assert "sweep expands to 1100 members; cap is 1000" in refused.text
    assert _job_ids(client.app.state.engine) == []


# --------------------------------------------------------------------------
# events.jsonl: deep nesting and long lines
# --------------------------------------------------------------------------


def test_a_deeply_nested_event_payload_cannot_break_later_event_reads(client):
    # Positive control: an ordinary hook event is stored and read back.
    ok = client.post("/events", json={"source": "hook", "event": "control", "payload": {"a": 1}})
    assert ok.status_code == 204
    rows = client.get("/events").json()
    assert [(r["event"], r["payload"]) for r in rows] == [("control", {"a": 1})]

    # 2000 levels: past Python's default recursion limit (1000), inside the C
    # JSON parser's own limit on 3.12+ (so the body is accepted there; 3.11's
    # parser counts against the Python limit and refuses it with a 400).
    depth = 2000
    body = '{"source":"hook","event":"deep","payload":{"k":' + "[" * depth + "]" * depth + "}}"
    r = client.post("/events", content=body, headers={"content-type": "application/json"})
    assert r.status_code in (204, 400, 422)
    # Whatever the ingest did, a read of the stream still answers, and still
    # holds the control event.
    after = client.get("/events")
    assert after.status_code == 200
    assert ("control", {"a": 1}) in [(row["event"], row["payload"]) for row in after.json()]

    # The deepest payload the broker accepts (strict_json.MAX_DEPTH levels with
    # the body's object and `payload`) is stored and read back whole beside the
    # control; one level more is refused at ingest, before anything is stored.
    edge = strict_json.MAX_DEPTH - 2
    for name, depth, status in (("edge", edge, 204), ("past", edge + 1, 422)):
        body = f'{{"source":"hook","event":"{name}","payload":{{"k":' + "[" * depth
        body += "]" * depth + "}}"
        r = client.post("/events", content=body, headers={"content-type": "application/json"})
        assert r.status_code == status, (name, r.status_code, r.text[:200])
    after = client.get("/events")
    assert after.status_code == 200
    rows = [(row["event"], row["payload"]) for row in after.json()]
    assert rows == [("control", {"a": 1}), ("edge", {"k": json.loads("[" * edge + "]" * edge)})]


def test_reading_the_newest_events_of_a_large_file_is_memory_bounded(tmp_path):
    # ~19 MiB of short lines; the newest 5 matching rows are asked for.
    n = 150_000
    pad = "x" * 80
    lines = [
        json.dumps(
            {
                "ts": (T0 + timedelta(seconds=i)).replace(tzinfo=UTC).isoformat(),
                "source": "hook",
                "event": "odd" if i % 2 else "even",
                "job_id": i,
                "project": "p",
                "payload": {"pad": pad},
            }
        )
        for i in range(n)
    ]
    (tmp_path / events_mod.EVENTS_FILENAME).write_text("\n".join(lines) + "\n")
    size = (tmp_path / events_mod.EVENTS_FILENAME).stat().st_size
    assert size > 18 * 1024 * 1024

    tracemalloc.start()
    try:
        got = events_mod.read_events(
            tmp_path, match=lambda r: r["event"] == "odd", cutoff=None, limit=5
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Exact: the five newest odd rows, newest last.
    assert [r["job_id"] for r in got] == [n - 9, n - 7, n - 5, n - 3, n - 1]
    # Bounded: a few 64 KiB chunks, not the file.
    assert peak < 1024 * 1024, peak

    # A cutoff stops the scan at the first older row: exact rows at the edge.
    cutoff = (T0 + timedelta(seconds=n - 4)).replace(tzinfo=UTC)
    edge = events_mod.read_events(tmp_path, match=lambda r: True, cutoff=cutoff, limit=1000)
    assert [r["job_id"] for r in edge] == [n - 4, n - 3, n - 2, n - 1]


class _CountingBytes(bytes):
    """bytes that report every byte they hand over to be copied or scanned.

    Counted: concatenation (`+`), a scan by `split` (whose pieces are counted
    the same way), a slice, and every read through the buffer protocol, which
    is how `bytes.join`, `bytearray(...)` and `memoryview` take a subclass's
    bytes (an exact `bytes` takes join's fast path and is never seen). So a
    reader that stitches a long line with `+`, re-splits a growing buffer, or
    rebuilds it with `b"".join` each chunk is counted on every pass, whichever
    of them it uses. `__buffer__` is PEP 688: from Python 3.12 only, so on
    3.11 a join is not counted (the bounds below still hold there).

    Out of reach: a reader that re-joins an exact `bytes` it built itself
    (`acc = b"".join([chunk, acc])`): a join returns an exact `bytes`, and its
    later copies are never handed to this class. Timing sees that kind:
    tests/unit/test_events_bad_records.py::test_a_line_longer_than_a_chunk_is_read_in_linear_time.
    """

    tally = [0]

    def __add__(self, other):
        _CountingBytes.tally[0] += len(self) + len(other)
        return _CountingBytes(bytes(self) + bytes(other))

    def __radd__(self, other):
        _CountingBytes.tally[0] += len(self) + len(other)
        return _CountingBytes(bytes(other) + bytes(self))

    def split(self, *a, **k):
        _CountingBytes.tally[0] += len(self)
        return [_CountingBytes(part) for part in bytes.split(self, *a, **k)]

    def __getitem__(self, key):
        got = bytes.__getitem__(self, key)
        if isinstance(key, slice):
            _CountingBytes.tally[0] += len(got)
            return _CountingBytes(got)
        return got

    def __buffer__(self, flags):
        _CountingBytes.tally[0] += len(self)
        return memoryview(bytes(self))


class _CountingReader:
    def __init__(self, f) -> None:
        self._f = f

    def __enter__(self):
        return self

    def __exit__(self, *a) -> None:
        self._f.close()

    def seek(self, *a):
        return self._f.seek(*a)

    def tell(self):
        return self._f.tell()

    def read(self, n=-1):
        return _CountingBytes(self._f.read(n))


def _bytes_copied_reading_reverse(path: Path, chunk: int) -> tuple[list[str], int]:
    class _P(type(path)):  # a Path whose open() counts concatenation copies
        def open(self, *a, **k):  # noqa: A003 - mirrors Path.open
            return _CountingReader(Path(str(self)).open(*a, **k))

    _CountingBytes.tally[0] = 0
    out = list(events_mod._iter_lines_reverse(_P(str(path)), chunk_size=chunk))
    return out, _CountingBytes.tally[0]


def test_reverse_line_reader_copies_each_byte_a_bounded_number_of_times(tmp_path):
    chunk = 1024
    # Positive control: many short lines come back exactly, newest first, and
    # each byte is copied a small constant number of times.
    short = tmp_path / "short.jsonl"
    short_lines = [f"line-{i:06d}" for i in range(20_000)]
    short.write_text("\n".join(short_lines) + "\n")
    got, copied = _bytes_copied_reading_reverse(short, chunk)
    assert got == short_lines[::-1]
    # The counter sees the reader's work: every byte is scanned at least once.
    # A count of 0 would mean the reader went around the instrumentation, and
    # the upper bounds below would pass on anything.
    assert short.stat().st_size <= copied <= 4 * short.stat().st_size, copied

    # One 256 KiB line between two short ones: same exact answer, same bound.
    long_ = tmp_path / "long.jsonl"
    long_lines = ["first", "y" * (256 * 1024), "last"]
    long_.write_text("\n".join(long_lines) + "\n")
    got, copied = _bytes_copied_reading_reverse(long_, chunk)
    assert got == long_lines[::-1]
    assert long_.stat().st_size <= copied <= 4 * long_.stat().st_size, copied


# --------------------------------------------------------------------------
# SQLite's bound-variable limit: id lists that grow with the queue or history
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=OperationalError,
    reason=(
        "state._deps_satisfied_bulk binds every distinct parent of every queued job into one "
        "IN (...); past SQLite's variable limit /next-job raises 'too many SQL variables' for all"
    ),
)
def test_next_job_dispatches_while_the_queue_names_more_parents_than_sqlite_binds(client):
    engine = client.app.state.engine
    limit = _sqlite_bind_limit(engine)
    # Positive control: a plain queued job is claimed.
    _bulk_jobs(engine, 1, state="queued", priority=90, cmd_json='["first"]')
    first = client.post("/next-job", json={"host": "w1", **HB})
    assert first.status_code == 200, first.text
    assert first.json()["cmd"] == ["first"]

    # A fan-in job waiting on limit+1 parents (all since pruned, which the gate
    # treats as satisfied), behind an ordinary job at higher priority.
    _bulk_jobs(engine, 1, state="queued", priority=90, cmd_json='["second"]')
    parents = list(range(10_000_000, 10_000_000 + limit + 1))
    _bulk_jobs(
        engine,
        1,
        state="queued",
        priority=10,
        cmd_json='["fan-in"]',
        depends_on_json=json.dumps(parents),
    )
    second = client.post("/next-job", json={"host": "w1", **HB})
    assert second.status_code == 200, second.text
    assert second.json()["cmd"] == ["second"]


def test_dispatch_gate_reads_all_parents_in_bulk_at_the_bind_limit(tmp_path):
    db = StateDB(tmp_path)
    limit = _sqlite_bind_limit(db.engine)
    # Exactly `limit` distinct parents across the queue: the largest list one
    # statement can bind. Half completed, the rest never existed (pruned), and
    # one running.
    _bulk_jobs(db.engine, limit // 2)
    done = _job_ids(db.engine)
    assert len(done) == limit // 2
    # One slot is the running parent of `blocked` below.
    pruned = list(range(10_000_000, 10_000_000 + (limit - len(done) - 1)))
    ok = db.add_job(depends_on=done + pruned)
    running = db.add_job(state="running")
    blocked = db.add_job(depends_on=[done[0], running])
    free = db.add_job()
    with db.session() as s, _StatementCounter(db.engine) as stmts:
        jobs = [s.get(Job, i) for i in (ok, blocked, free)]
        stmts.n = 0
        got = _deps_satisfied_bulk(jobs, s)
    assert got == {ok, free}
    # Work: the parents are read in bulk, never one statement per parent.
    assert stmts.n <= len(done + pruned) // 100, stmts.n


def test_log_retention_settles_a_backlog_larger_than_sqlite_binds_and_the_env_scrub_runs(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", "60")
    monkeypatch.setenv("JOBD_ENV_SCRUB_HOURS", "1")
    monkeypatch.delenv("JOBD_JOB_RETENTION_DAYS", raising=False)
    db = StateDB(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    session_local = sessionmaker(db.engine, expire_on_commit=False)
    limit = _sqlite_bind_limit(db.engine)
    now = datetime.now(UTC).replace(tzinfo=None)
    old = now - timedelta(days=400)

    # Positive control: 3 old terminal jobs with logs, one recent, one secret.
    _bulk_jobs(db.engine, 3, finished_at=old)
    recent = db.add_job(state="completed", finished_at=now)
    secret = db.add_job(
        state="completed", finished_at=now - timedelta(hours=2), env_json='{"TOKEN": "s3"}'
    )
    for jid in (1, 2, 3, recent):
        (logs / f"{jid}.log").write_text("out\n")
    sweeper.sweep_once(session_local, logs, lambda: None)
    assert sorted(p.name for p in logs.glob("*.log")) == [f"{recent}.log"]
    assert _job_ids(db.engine, Job.log_pruned_at.is_not(None)) == [1, 2, 3]
    assert db.job(secret).env_json == '{"TOKEN": "***"}'

    # limit+1 more old terminal jobs (no logs on disk) and another secret.
    _bulk_jobs(db.engine, limit + 1, finished_at=old)
    secret2 = db.add_job(
        state="completed", finished_at=now - timedelta(hours=2), env_json='{"TOKEN": "t4"}'
    )
    sweeper.sweep_once(session_local, logs, lambda: None)
    assert _job_ids(db.engine, Job.log_pruned_at.is_(None)) == [recent, secret, secret2]
    assert db.job(secret2).env_json == '{"TOKEN": "***"}'


def test_job_retention_prunes_a_backlog_larger_than_sqlite_binds(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "30")
    db = StateDB(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    session_local = sessionmaker(db.engine, expire_on_commit=False)
    limit = _sqlite_bind_limit(db.engine)
    now = datetime.now(UTC).replace(tzinfo=None)
    old = now - timedelta(days=400)

    # Positive control: 3 expired rows (one with a log) go; the live ones stay.
    _bulk_jobs(db.engine, 3, finished_at=old)
    keep_recent = db.add_job(state="completed", finished_at=now)
    keep_queued = db.add_job(state="queued")
    (logs / "2.log").write_text("out\n")
    assert sweeper.prune_old_jobs(session_local, logs, now) == 3
    assert _job_ids(db.engine) == [keep_recent, keep_queued]
    assert not (logs / "2.log").exists()

    _bulk_jobs(db.engine, limit + 1, finished_at=old)
    assert sweeper.prune_old_jobs(session_local, logs, now) == limit + 1
    assert _job_ids(db.engine) == [keep_recent, keep_queued]


# --------------------------------------------------------------------------
# Dependency cascade over a deep chain
# --------------------------------------------------------------------------


def test_a_failed_root_cancels_a_3000_deep_chain_in_linear_statements(tmp_path):
    db = StateDB(tmp_path)
    depth = 3000
    root = db.add_job(state="failed", finished_at=T0)
    # One INSERT per level would be slow; ids are sequential, so each level
    # depends on the id before it.
    with db.engine.begin() as conn:
        conn.execute(
            insert(Job),
            [
                {
                    "project": "proj",
                    "priority": 50,
                    "state": "queued",
                    "cmd_json": '["true"]',
                    "cwd": "/tmp",
                    "submitted_at": T0,
                    "depends_on_json": json.dumps([root + i]),
                }
                for i in range(depth)
            ],
        )
    chain = list(range(root + 1, root + depth + 1))
    # Controls that must survive: an any-exit child of the root, and an
    # unrelated queued job.
    any_exit = db.add_job(depends_on=[root], depends_on_any_exit=True)
    unrelated = db.add_job()

    with db.session() as s, _StatementCounter(db.engine) as stmts:
        parent = s.get(Job, root)
        stmts.n = 0
        cancelled = _cascade_on_parent_terminal(s, parent)
        s.commit()
        n_statements = stmts.n
    # Exact: every level, in chain order, nothing else.
    assert [jid for jid, _ in cancelled] == chain
    assert _job_ids(db.engine, Job.state == "cancelled") == chain
    assert db.job(any_exit).state == "queued"
    assert db.job(unrelated).state == "queued"
    # The deepest child names its own parent, not the root.
    assert db.job(chain[-1]).warning == f"parent_failed: {chain[-2]} → cancelled"
    # Work: one snapshot SELECT plus one CAS UPDATE per cancelled child (and the
    # COMMIT, which is not a cursor execute) — linear in the chain.
    assert n_statements == 1 + depth


# --------------------------------------------------------------------------
# ETA over a deep queue
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "estimator.queue_start_eta rescans and re-parses every queued job's cmd for each queued "
        "row it prices, so GET /jobs over N queued jobs does O(N^2) work"
    ),
)
def test_listing_a_deep_queue_prices_each_job_in_linear_work(client, monkeypatch):
    engine = client.app.state.engine
    n = 300
    # Three completed runs of 60 s give the bucket a prediction (p50 = 60 s).
    _bulk_jobs(
        engine,
        3,
        project="project-a",
        cmd_json='["train"]',
        started_at=T0,
        finished_at=T0 + timedelta(seconds=60),
    )
    _bulk_jobs(engine, n, project="project-a", state="queued", cmd_json='["train"]')

    parses = [0]
    lookups = [0]
    real_head = estimator.cmd_head
    real_get = estimator._PredictCache.get

    def counting_head(cmd):
        parses[0] += 1
        return real_head(cmd)

    def counting_get(self, project, head):
        lookups[0] += 1
        return real_get(self, project, head)

    monkeypatch.setattr(estimator, "cmd_head", counting_head)
    monkeypatch.setattr(estimator._PredictCache, "get", counting_get)
    r = client.get("/jobs", params={"state_filter": "queued"})
    assert r.status_code == 200
    rows = r.json()
    # Exact: newest first; the oldest has nothing ahead, the newest has n-1
    # equal-priority jobs ahead of it at 60 s each.
    assert len(rows) == n
    assert r.headers["x-total-count"] == str(n)
    assert rows[-1]["eta_start_p50_s"] == 0.0
    assert rows[0]["eta_start_p50_s"] == 60.0 * (n - 1)
    assert rows[1]["eta_start_p50_s"] == 60.0 * (n - 2)
    # Work: a bounded number of command parses and prediction lookups per
    # listed job (memoising the parse alone would leave n^2/2 lookups).
    assert parses[0] <= 4 * n, parses[0]
    assert lookups[0] <= 4 * n, lookups[0]


# --------------------------------------------------------------------------
# job graph over a long chain
# --------------------------------------------------------------------------


class _AppClient:
    """`job`'s client, backed by the real broker app in-process (no lifespan)."""

    def __init__(self, app) -> None:
        self._tc = TestClient(app)

    def __enter__(self):
        return self._tc

    def __exit__(self, *_a) -> None:
        pass


def _insert_chain(engine, n: int) -> list[int]:
    now = datetime.now(UTC).replace(tzinfo=None)
    first = _job_ids(engine)
    start = (first[-1] if first else 0) + 1
    with engine.begin() as conn:
        conn.execute(
            insert(Job),
            [
                {
                    "project": "chain",
                    "priority": 50,
                    "state": "completed",
                    "cmd_json": json.dumps(["step", str(i)]),
                    "cwd": "/tmp",
                    "submitted_at": now,
                    "finished_at": now,
                    "depends_on_json": json.dumps([start + i - 1] if i else []),
                }
                for i in range(n)
            ],
        )
    return list(range(start, start + n))


def _graph(app, monkeypatch, project: str):
    from job_cli import cli

    monkeypatch.setattr(cli, "_client", lambda: _AppClient(app))
    return CliRunner().invoke(cli.app, ["graph", "--project", project])


def test_job_graph_renders_a_dependency_chain_deeper_than_the_recursion_limit(app, monkeypatch):
    engine = app.state.engine
    # Positive control: a 40-deep chain renders one line per job, each one
    # level deeper than its parent.
    short = _insert_chain(engine, 40)
    res = _graph(app, monkeypatch, "chain")
    assert res.exit_code == 0, res.output
    out = res.output.splitlines()
    assert len(out) == 40
    assert out[0] == f"[{short[0]} ✓ completed chain] step 0"
    assert out[-1] == "  " * 39 + f"[{short[-1]} ✓ completed chain] step 39"

    # 1500 deep, past the interpreter's default recursion limit, under another
    # project so the window holds only this chain.
    with engine.begin() as conn:
        conn.execute(Job.__table__.update().values(project="old-chain"))
    deep = _insert_chain(engine, 1500)
    res = _graph(app, monkeypatch, "chain")
    if res.exception is not None:
        raise res.exception
    assert res.exit_code == 0
    out = res.output.splitlines()
    assert len(out) == 1500
    assert out[-1].lstrip() == f"[{deep[-1]} ✓ completed chain] step 1499"


# --------------------------------------------------------------------------
# Job output: large logs are read by bounded tail
# --------------------------------------------------------------------------


def test_job_output_reads_only_the_clamped_tail_of_a_large_log(client_logs):
    client, logs = client_logs
    r = client.post("/submit", json={"cmd": ["x"], "cwd": "/tmp", "project": "project-a"})
    jid = r.json()["id"]
    # 32 MiB log whose every 1 KiB block names its own offset.
    block = 1024
    n_blocks = 32 * 1024
    logs.mkdir(exist_ok=True)
    with (logs / f"{jid}.log").open("wb") as f:
        for b in range(n_blocks):
            f.write(f"{b:08d}".encode().ljust(block - 1, b".") + b"\n")
    size = n_blocks * block

    # Positive control: a small tail is the exact last bytes.
    small = client.get(f"/jobs/{jid}/output", params={"tail": 2 * block}).json()
    assert small["size_bytes"] == size
    assert small["returned_bytes"] == 2 * block
    assert small["truncated"] is True
    assert small["tail"].splitlines()[0].startswith(f"{n_blocks - 2:08d}")

    # A tail far past the clamp returns exactly 1 MiB, without loading the file.
    tracemalloc.start()
    try:
        big = client.get(f"/jobs/{jid}/output", params={"tail": 64 * 1024 * 1024}).json()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert big["returned_bytes"] == 1_048_576
    assert big["size_bytes"] == size
    assert big["truncated"] is True
    assert big["tail"].splitlines()[0].startswith(f"{n_blocks - 1024:08d}")
    assert peak < 16 * 1024 * 1024, peak


# --------------------------------------------------------------------------
# MCP finished-window scan: the page cap at its real size
# --------------------------------------------------------------------------


class _PagedClient:
    """`list_jobs_with_total` over `total` synthetic terminal jobs, newest first."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.calls: list[tuple[int, int]] = []

    def list_jobs_with_total(self, *, state, project, limit, offset):
        self.calls.append((offset, limit))
        hi = self.total - offset
        ids = range(hi, max(hi - limit, 0), -1)
        page = [
            {"id": i, "state": "completed", "finished_at": "2026-06-01T00:00:00+00:00"} for i in ids
        ]
        return page, self.total


def test_finished_window_scans_exactly_the_page_cap_and_refuses_one_job_more():
    after = datetime(2026, 5, 1, tzinfo=UTC)
    cap = tools._WINDOW_MAX_PAGES * tools._WINDOW_PAGE
    assert cap == 100_000

    # Positive control: exactly the cap is scanned in exactly 100 requests.
    fake = _PagedClient(cap)
    out = tools._list_finished_window(fake, ["completed"], None, after, None, limit=5)
    assert len(fake.calls) == 100
    assert fake.calls[0] == (0, 1000) and fake.calls[-1] == (99_000, 1000)
    assert out["counts"] == {"completed": cap}
    assert [j["job_id"] for j in out["jobs"]] == [cap, cap - 1, cap - 2, cap - 3, cap - 4]
    assert out["truncated"] == cap - 5

    # One job more: refused after the same 100 requests, never a 101st.
    fake = _PagedClient(cap + 1)
    with pytest.raises(tools.ArgumentError) as ei:
        tools._list_finished_window(fake, ["completed"], None, after, None, limit=5)
    assert len(fake.calls) == 100
    assert str(ei.value) == "the finished_at window scan passed 100000 jobs"
    assert ei.value.hint == "Narrow it with `project` or a single `state`."


# --------------------------------------------------------------------------
# Worker output pump: megabytes in 4 KiB posts, checkpoint token across a seam
# --------------------------------------------------------------------------


class _RecordingClient:
    def __init__(self) -> None:
        self.posts: list[bytes] = []

    def post(self, path, *, content, timeout):
        assert path == "/jobs/7/log"
        self.posts.append(bytes(content))


class _Proc:
    def __init__(self, stdout) -> None:
        self.stdout = stdout


def _run(stdout, *, preempt: bool) -> tuple[job_worker._WorkloadRun, _RecordingClient]:
    client = _RecordingClient()
    run = job_worker._WorkloadRun(
        client,  # type: ignore[arg-type]
        {"id": 7},
        _Proc(stdout),  # type: ignore[arg-type]
        None,
        checkpoint_grace_s=None,
        max_wall_s=None,
        idle_timeout_s=None,
    )
    if preempt:
        run.got_signal = "preempt"
    return run, client


def test_output_pump_finds_the_checkpoint_token_split_across_a_chunk_seam():
    token = b"jobd-checkpoint-complete"
    # 1 MiB of filler, then the token straddling the 4096-byte read boundary at
    # byte 256 * 4096 (half on each side), then more filler.
    seam = 256 * 4096
    half = len(token) // 2
    data = b"a" * (seam - half) + token + b"b" * (seam - half)

    run, client = _run(io.BytesIO(data), preempt=True)
    run.stream_output()
    assert run.checkpoint_complete is True
    assert len(client.posts) == math.ceil(len(data) / 4096)
    assert all(len(p) <= 4096 for p in client.posts)
    assert b"".join(client.posts) == data
    assert run.stdout_closed is True

    # Control: the same stream before any preempt signal does not count.
    run, client = _run(io.BytesIO(data), preempt=False)
    run.stream_output()
    assert run.checkpoint_complete is False
    assert b"".join(client.posts) == data

    # Control: the token broken by one byte is not found, even under preempt.
    broken = data.replace(token, token[:-1] + b"X")
    run, _ = _run(io.BytesIO(broken), preempt=True)
    run.stream_output()
    assert run.checkpoint_complete is False


def test_output_pump_relays_megabytes_from_a_real_pipe_byte_exact():
    # A real child writing 3 MiB to a real pipe, read unbuffered as the worker
    # does: whatever sizes the kernel hands back, every post is at most 4 KiB
    # and the posts reassemble the stream exactly.
    n = 3 * 1024 * 1024
    code = (
        "import sys\n"
        "w = sys.stdout.buffer\n"
        f"for i in range({n} // 1024):\n"
        "    w.write(('%07d' % i).encode().ljust(1024, b'-'))\n"
        "w.flush()\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, bufsize=0)
    try:
        run, client = _run(proc.stdout, preempt=False)
        t = threading.Thread(target=run.stream_output)
        t.start()
        t.join()
    finally:
        assert proc.wait() == 0
    data = b"".join(client.posts)
    assert len(data) == n
    assert all(0 < len(p) <= 4096 for p in client.posts)
    assert len(client.posts) >= n // 4096
    expected = b"".join(f"{i:07d}".encode().ljust(1024, b"-") for i in range(n // 1024))
    assert data == expected
