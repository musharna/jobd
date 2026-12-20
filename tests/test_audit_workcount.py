"""Work-count guards for the broker's and worker's hot paths.

Every test here counts work (SQL statements on the app's own engine, calls
into a named function, bytes and opens on a named file, subprocess launches)
and compares the count with an exact number, never with a clock. The perf
ratchet (benchmarks/perf) pins one fixed-size fleet; these pin how the work
SCALES: each one measures the same operation at two sizes, or at a size where
a per-row cost would show, beside a positive control that the operation did
its real job (the right job claimed, the right bytes returned, the right ETA).

Nothing here starts a broker service, a worker daemon, a systemd scope or a
GPU process. The broker is ``build_app`` behind Starlette's TestClient,
entered without ``with`` so the lifespan's background sweep loop never runs;
the only child processes are a short-lived Python interpreter (the subreaper
walk needs a real child) and ``true`` (the positive control of a counter).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event, text

from jobd import __version__ as BROKER_VERSION
from jobd.app import build_app
from jobd.broker.constants import (
    _BLOCKED_WARNING_PREFIX,
    WAIT_STREAM_CHUNK_BYTES,
)
from jobd.broker.joblog import job_log_path

# ---------------------------------------------------------------------------
# Rig
# ---------------------------------------------------------------------------

PROJECTS_YAML = "projects:\n  project-a: { priority: 55 }\n  _default: { priority: 40 }\n"
WORKER_KEYS = ("host", "free_vram_gb", "unregistered_vram_gb", "free_ram_gb", "idle_cpus",
               "arch", "os", "gpu", "tags", "mount_roots")  # fmt: skip


class Broker:
    """One in-process broker on its own SQLite file, plus a worker body."""

    def __init__(self, root: Path, *, max_concurrent: int = 1) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "projects.yaml").write_text(PROJECTS_YAML)
        self.root = root
        self.logs = root / "logs"
        self.app = build_app(
            db_url=f"sqlite:///{root}/jobd.db",
            projects_path=root / "projects.yaml",
            profiles_path=root / "profiles.yaml",
            classifier_path=root / "classifier.yaml",
            logs_path=self.logs,
        )
        # No `with`: the lifespan would start the timer-driven sweep loop, and
        # its work would land in the counts.
        self.client = TestClient(self.app)
        self.cwd = str(root / "work")
        self.worker: dict[str, Any] = {
            "host": "w1",
            "host_aliases": ["any"],
            "free_vram_gb": 0.0,
            "unregistered_vram_gb": 0.0,
            "free_ram_gb": 256.0,
            "idle_cpus": 64,
            "arch": "x86_64",
            "os": "linux",
            "gpu": False,
            "tags": ["python3"],
            "mount_roots": [str(root)],
            "max_concurrent": max_concurrent,
            "running": 0,
            # The broker's own release, as a fleet on one release reports: a
            # worker with none is a version-drift episode the sweep stamps.
            "version": BROKER_VERSION,
        }
        self.heartbeat()

    def heartbeat(self, **extra: Any) -> dict:
        r = self.client.post("/heartbeat", json={**self.worker, **extra})
        r.raise_for_status()
        return r.json()

    def submit(self, **over: Any) -> dict:
        body: dict[str, Any] = {"cmd": ["python3", "train.py"], "cwd": self.cwd,
                                "project": "project-a"}  # fmt: skip
        body.update(over)
        r = self.client.post("/submit", json=body)
        r.raise_for_status()
        return r.json()

    def submit_ids(self, **over: Any) -> list[int]:
        """Ids of the job(s) one submit created (an array submit makes many)."""
        before = {j["id"] for j in self.jobs()}
        self.submit(**over)
        return sorted({j["id"] for j in self.jobs()} - before)

    def claim(self) -> dict | None:
        r = self.client.post("/next-job", json={k: self.worker[k] for k in WORKER_KEYS})
        r.raise_for_status()
        return r.json()

    def run(self, jid: int, *, final: str = "completed") -> None:
        """Claim `jid` (it must be next) and take it to `final`."""
        got = self.claim()
        assert got is not None and got["id"] == jid, got
        self.client.post(f"/jobs/{jid}/started").raise_for_status()
        if final != "running":
            self.client.post(
                f"/jobs/{jid}/complete",
                json={"exit_code": 0 if final == "completed" else 1, "final_state": final},
            ).raise_for_status()

    def jobs(self) -> list[dict]:
        r = self.client.get("/jobs")
        r.raise_for_status()
        return r.json()

    def sql(self, stmt: str, **params: Any) -> None:
        """Raw SQL on the app's engine. Datetimes are sent as the text
        SQLAlchemy's SQLite DateTime stores, not through sqlite3's deprecated
        default adapter."""
        sent = {k: v.strftime("%Y-%m-%d %H:%M:%S.%f") if isinstance(v, datetime) else v
                for k, v in params.items()}  # fmt: skip
        with self.app.state.engine.begin() as conn:
            conn.execute(text(stmt), sent)

    @contextmanager
    def statements(self) -> Iterator[list[str]]:
        """Every SQL statement the app's engine sends while the block runs."""
        seen: list[str] = []

        def before(conn, cursor, statement, parameters, context, executemany):
            seen.append(" ".join(statement.split()))

        engine = self.app.state.engine
        event.listen(engine, "before_cursor_execute", before)
        try:
            yield seen
        finally:
            event.remove(engine, "before_cursor_execute", before)


def _verbs(stmts: list[str]) -> list[str]:
    """Each statement's verb and first table, so two runs compare by shape."""
    out = []
    for s in stmts:
        words = s.split()
        table = next((w for i, w in enumerate(words) if i and words[i - 1] in ("FROM", "INTO",
                      "UPDATE")), "")  # fmt: skip
        out.append(f"{words[0]} {table}".strip())
    return out


class Counter:
    """Wrap `obj.name` so each call is counted; the wrapped function still runs."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, obj: Any, name: str) -> None:
        self.calls = 0
        real: Callable[..., Any] = getattr(obj, name)

        def counted(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(obj, name, counted)


class FileReads:
    """Opens and bytes read on chosen files, counted at `Path.open`.

    `before_open`, when set, runs just before a counted open: the point
    between a reader's stat and its read, where a concurrent writer lands."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *paths: Path) -> None:
        self.targets = {os.path.realpath(p) for p in paths}
        self.opens = 0
        self.bytes = 0
        self.before_open: Callable[[], None] | None = None
        real_open = Path.open
        rec = self

        class Counting:
            def __init__(self, f: Any) -> None:
                self._f = f

            def read(self, n: int = -1) -> bytes:
                data = self._f.read(n)
                rec.bytes += len(data)
                return data

            def __enter__(self) -> Counting:
                return self

            def __exit__(self, *exc: object) -> None:
                self._f.close()

            def __getattr__(self, name: str) -> Any:
                return getattr(self._f, name)

        def open_(path: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
            if "r" in mode and os.path.realpath(path) in rec.targets:
                if rec.before_open is not None:
                    rec.before_open()
                rec.opens += 1
                return Counting(real_open(path, mode, *args, **kwargs))
            return real_open(path, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_)


@pytest.fixture
def broker(tmp_path: Path) -> Broker:
    return Broker(tmp_path / "b")


# ---------------------------------------------------------------------------
# /next-job: the claim path every parked worker re-runs on every wake
# ---------------------------------------------------------------------------


def _claim_statements(root: Path, queued: int) -> tuple[list[str], int, int]:
    """A broker with `queued` jobs that each depend on one completed parent;
    return (statements of one claim, id claimed, id expected)."""
    b = Broker(root)
    parent = b.submit()["id"]
    b.run(parent)
    ids = b.submit_ids(count=queued, depends_on=[parent])
    assert len(ids) == queued
    with b.statements() as seen:
        got = b.claim()
    assert got is not None
    return seen, got["id"], ids[0]


def test_a_claim_sends_the_same_statements_for_4_and_40_queued_dependents(tmp_path: Path) -> None:
    """The dependency check is one bulk read (`_deps_satisfied_bulk`), not one
    read per queued job, so ten times the queue costs not one more statement."""
    small, got_small, want_small = _claim_statements(tmp_path / "q4", 4)
    large, got_large, want_large = _claim_statements(tmp_path / "q40", 40)
    # Positive control: each claim handed out the oldest dependent.
    assert got_small == want_small
    assert got_large == want_large
    assert _verbs(large) == _verbs(small)
    assert _verbs(small) == [
        "SELECT jobs",  # the queue
        "SELECT jobs",  # every parent's state, in one read
        "SELECT workers",  # the claiming worker's row
        "SELECT jobs",  # adoption_fills_host
        "UPDATE jobs",  # the CAS claim
        "SELECT jobs",  # refresh of the claimed row
    ]


def test_the_fit_walk_stops_at_the_first_fit_and_a_miss_walks_each_job_once(
    broker: Broker, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jobd.matcher as matcher

    first = broker.submit()["id"]
    unfit = broker.submit_ids(count=29, requires={"needs": ["cuda"]})  # w1 has no cuda tag
    last = broker.submit()["id"]
    fits = Counter(monkeypatch, matcher, "fits_on_worker")
    explains = Counter(monkeypatch, matcher, "_first_failing_predicate")

    assert broker.claim()["id"] == first  # type: ignore[index]
    assert (fits.calls, explains.calls) == (1, 0)

    fits.calls = 0
    assert broker.claim()["id"] == last  # type: ignore[index]
    assert (fits.calls, explains.calls) == (30, 0)  # 29 misses, then the fit

    fits.calls = 0
    assert broker.claim() is None
    assert (fits.calls, explains.calls) == (29, 29)  # each miss judged once, explained once
    skips = [
        row
        for row in map(json.loads, (broker.logs / "events.jsonl").read_text().splitlines())
        if row.get("event") == "dispatch_skip"
    ]
    assert sorted(r["job_id"] for r in skips) == unfit  # one event per skipped job
    assert {r["payload"]["reason"] for r in skips} == {"tags"}


# ---------------------------------------------------------------------------
# GET /jobs: `job list`, `jobd_list`, `graph` and `--array` all read it
# ---------------------------------------------------------------------------


def _set_history(b: Broker, ids: list[int], walls: list[int]) -> None:
    """Make `ids` completed runs with exactly these wall times (seconds)."""
    t0 = datetime(2026, 1, 1)
    for jid, wall in zip(ids, walls, strict=True):
        b.sql(
            "UPDATE jobs SET state='completed', worker='w1', exit_code=0, "
            "started_at=:s, finished_at=:f WHERE id=:id",
            s=t0, f=t0 + timedelta(seconds=wall), id=jid,
        )  # fmt: skip


def test_list_statements_do_not_grow_with_rows_only_with_distinct_command_buckets(
    tmp_path: Path,
) -> None:
    """GET /jobs: one count, one page, the queued and running snapshots, and one
    history read per distinct (project, command) bucket among the active rows,
    however many rows share a bucket."""

    def measure(root: Path, queued: int, heads: int) -> tuple[list[str], int]:
        b = Broker(root)
        _set_history(b, b.submit_ids(count=3), [10, 20, 30])
        per = queued // heads
        for h in range(heads):
            b.submit(cmd=["python3", f"step{h}.py"] if h else ["python3", "train.py"], count=per)
        with b.statements() as seen:
            rows = b.jobs()
        return seen, len(rows)

    one_bucket_5, n5 = measure(tmp_path / "a", 5, 1)
    one_bucket_50, n50 = measure(tmp_path / "b", 50, 1)
    five_buckets_50, n50b = measure(tmp_path / "c", 50, 5)
    assert (n5, n50, n50b) == (8, 53, 53)  # positive control: every row listed
    assert _verbs(one_bucket_5) == _verbs(one_bucket_50) == ["SELECT jobs"] * 5
    assert len(five_buckets_50) == 4 + 5  # one history read per bucket, not per row


def test_list_eta_work_is_linear_in_the_queue(
    broker: Broker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every queued row's start ETA is priced from one `QueueStartPricer` per
    request, which parses each queued job's command at most once. Before it,
    `_populate_eta` called `queue_start_eta` once per queued row and each call
    walked every queued job ahead, `json.loads` + `cmd_head` on each one:
    Q(Q-1)/2 head computations per request, so a 1000-member array (`count`
    allows 1000 in one submit) cost 499,500 of them and ~3.5 s per `job list`."""
    import jobd.estimator as estimator

    _set_history(broker, broker.submit_ids(count=3), [10, 20, 30])  # p50 = 20 s
    q = 60
    queued = broker.submit_ids(count=q)
    heads = Counter(monkeypatch, estimator, "cmd_head")
    rows = {j["id"]: j for j in broker.jobs()}

    # Positive control: the ETA is right. Job k waits behind k jobs of p50 20 s.
    assert [rows[jid]["eta_start_p50_s"] for jid in queued] == [20.0 * k for k in range(q)]
    assert heads.calls > 0  # the counter sees the work
    # At most one head computation per queued job plus one per history row.
    # Before the shared pricer: q*(q-1)/2 + 3 = 1773.
    assert heads.calls <= q + 3, heads.calls


def test_list_eta_prefix_work_is_linear_across_rows_and_pools(
    broker: Broker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sums of the queue ahead are shared across a listing's rows, not
    rebuilt per row. Counting parses and lookups cannot see that: each job's
    prediction is memoised by id, so a pricer that re-walked the queue ahead of
    every row from scratch (dropping its per-pool cache, or copying `sums`)
    gives the same ETAs and the same parse counts in O(Q^2) steps. Each step
    of the walk reads one job's memoised p50, so that read is the count here.
    Two pools (`any` and `h1`), each walked once over at most every queued job."""
    import jobd.estimator as estimator

    _set_history(broker, broker.submit_ids(count=3), [10, 20, 30])  # p50 = 20 s
    q = 60
    queued = broker.submit_ids(count=q)
    pinned = queued[1::2]
    for jid in pinned:
        broker.sql("UPDATE jobs SET host_pin='h1' WHERE id=:id", id=jid)

    steps = [0]

    class _CountedReads(dict):
        def __getitem__(self, key: Any) -> Any:
            steps[0] += 1
            return super().__getitem__(key)

        def get(self, key: Any, default: Any = None) -> Any:
            steps[0] += 1
            return super().get(key, default)

    real_init = estimator.QueueStartPricer.__init__

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        real_init(self, *args, **kwargs)
        self._queued_p50 = _CountedReads()

    monkeypatch.setattr(estimator.QueueStartPricer, "__init__", init)
    rows = {j["id"]: j for j in broker.jobs()}

    # Positive control: both pools are priced, and right. An `any` job competes
    # with every pool and an `h1` job with `h1` and `any`, so here job k waits
    # behind all k jobs ahead of it at p50 20 s, whichever pin it has.
    assert {rows[jid]["host_pin"] for jid in queued} == {"any", "h1"}
    assert [rows[jid]["eta_start_p50_s"] for jid in queued] == [20.0 * k for k in range(q)]
    assert steps[0] > 0  # the counter sees the walk
    # One walk per pool, each over at most the q queued jobs. Re-walking per
    # row is about q*(q-1)/2 = 1770 steps.
    assert steps[0] <= 2 * q, steps[0]


def test_a_single_job_read_walks_the_queue_once(
    broker: Broker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /jobs/{id} of the last queued job: one pass over the queue ahead of it."""
    import jobd.estimator as estimator

    _set_history(broker, broker.submit_ids(count=3), [10, 20, 30])
    queued = broker.submit_ids(count=40)
    heads = Counter(monkeypatch, estimator, "cmd_head")
    with broker.statements() as seen:
        r = broker.client.get(f"/jobs/{queued[-1]}")
    r.raise_for_status()
    assert r.json()["eta_start_p50_s"] == 20.0 * 39  # positive control
    assert heads.calls == 39 + 3  # each job ahead once, plus the 3 history rows
    assert _verbs(seen) == ["SELECT jobs"] * 4  # the row, queued, running, one bucket


# ---------------------------------------------------------------------------
# GET /jobs/{id}/output and GET /wait/{id}: the log readers
# ---------------------------------------------------------------------------


def _job_with_log(b: Broker, size: int) -> tuple[int, Path, bytes]:
    jid = b.submit()["id"]
    path = job_log_path(b.logs, jid)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = bytes((ord("a") + i % 26) for i in range(size))
    path.write_bytes(body)
    return jid, path, body


def test_output_reads_only_the_tail_it_returns_and_never_past_the_1_mib_clamp(
    broker: Broker, monkeypatch: pytest.MonkeyPatch
) -> None:
    jid, path, body = _job_with_log(broker, 3 * 1024 * 1024 + 5)
    reads = FileReads(monkeypatch, path)
    for tail, want in ((100, 100), (0, 0), (50 * 1024 * 1024, 1024 * 1024)):
        reads.bytes = reads.opens = 0
        out = broker.client.get(f"/jobs/{jid}/output", params={"tail": tail}).json()
        assert out["tail"] == body[len(body) - want :].decode()  # positive control
        assert (out["returned_bytes"], out["size_bytes"]) == (want, len(body))
        assert (reads.opens, reads.bytes) == (1, want)


def test_output_read_is_bounded_while_the_log_is_being_appended(
    broker: Broker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The route stats the log, then opens it and calls `f.read()` with no size.
    A worker streaming output appends through POST /jobs/{id}/log (a different
    request, concurrently) — here the append lands at the open, just after the
    stat, which is where a concurrent one would."""
    jid, path, body = _job_with_log(broker, 2 * 1024 * 1024)
    reads = FileReads(monkeypatch, path)
    # Positive control, no concurrent writer: exactly the clamp is read.
    out = broker.client.get(f"/jobs/{jid}/output", params={"tail": 1024 * 1024}).json()
    assert (out["returned_bytes"], reads.bytes) == (1024 * 1024, 1024 * 1024)

    reads.bytes = 0

    def append() -> None:
        reads.before_open = None
        with open(path, "ab") as f:  # noqa: PTH123 - not through the counted Path.open
            f.write(b"z" * 65536)

    reads.before_open = append
    out = broker.client.get(f"/jobs/{jid}/output", params={"tail": 1024 * 1024}).json()
    assert reads.bytes <= 1024 * 1024, reads.bytes  # today: 1 MiB + 64 KiB
    assert out["returned_bytes"] <= out["size_bytes"]


def _sse(raw: str) -> list[dict[str, str]]:
    out = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        ev: dict[str, str] = {}
        for line in block.split("\n"):
            if ":" in line and not line.startswith(":"):
                k, _, v = line.partition(":")
                ev[k] = ev.get(k, "") + (v[1:] if v.startswith(" ") else v)
        if ev:
            out.append(ev)
    return out


def test_wait_reads_each_log_byte_once_in_bounded_slices(
    broker: Broker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """/wait on a finished job: every byte past `offset` read exactly once, in
    64 KiB slices, plus one empty probe per drain (two drains: the loop's and
    the terminal one)."""
    size = 2 * WAIT_STREAM_CHUNK_BYTES + 1000
    jid, path, body = _job_with_log(broker, size)
    broker.run(jid)
    reads = FileReads(monkeypatch, path)
    for offset, data_slices in ((0, 3), (1000, 2), (size, 0)):
        reads.bytes = reads.opens = 0
        events = _sse(broker.client.get(f"/wait/{jid}", params={"offset": offset}).text)
        got = "".join(e["data"] for e in events if e.get("event") == "log")
        assert got == body[offset:].decode()  # positive control
        assert events[-1]["event"] == "terminal"
        assert reads.bytes == size - offset
        assert reads.opens == data_slices + 2


# ---------------------------------------------------------------------------
# events.jsonl: GET /events and jobd_events read it backwards
# ---------------------------------------------------------------------------


def _write_events(path: Path, n: int, t0: datetime, first_id: int = 0) -> None:
    with open(path, "w") as f:  # noqa: PTH123
        for i in range(n):
            ts = (t0 + timedelta(seconds=i)).isoformat()
            row = {"ts": ts, "source": "broker", "event": "e", "job_id": first_id + i,
                   "payload": {"pad": "x" * 40}}  # fmt: skip
            f.write(json.dumps(row) + "\n")


def test_events_read_stops_at_the_limit_and_at_the_cutoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jobd.events import EVENTS_FILENAME, ROTATED_FILENAME, read_events

    t0 = datetime(2026, 3, 1, tzinfo=UTC)
    live, rotated = tmp_path / EVENTS_FILENAME, tmp_path / ROTATED_FILENAME
    _write_events(rotated, 1000, t0 - timedelta(days=1), first_id=-1000)
    _write_events(live, 3000, t0)
    reads = FileReads(monkeypatch, live, rotated)

    def ids(rows: list[dict]) -> list[int]:
        return [r["job_id"] for r in rows]

    rows = read_events(tmp_path, match=lambda r: True, cutoff=None, limit=5)
    assert ids(rows) == list(range(2995, 3000))
    assert (reads.opens, reads.bytes) == (1, 65536)  # one chunk from the end; no backup

    reads.opens = reads.bytes = 0
    rows = read_events(tmp_path, match=lambda r: True, cutoff=t0 + timedelta(seconds=2990),
                       limit=10_000)  # fmt: skip
    assert ids(rows) == list(range(2990, 3000))
    assert (reads.opens, reads.bytes) == (1, 65536)  # the first older row stops the scan

    # Positive control of the counter and the merge: a filter nothing matches
    # reads both files whole, each byte exactly once.
    reads.opens = reads.bytes = 0
    assert read_events(tmp_path, match=lambda r: False, cutoff=None, limit=5) == []
    assert (reads.opens, reads.bytes) == (2, live.stat().st_size + rotated.stat().st_size)


# ---------------------------------------------------------------------------
# /heartbeat: every worker, every few seconds
# ---------------------------------------------------------------------------


def _steady_heartbeat(root: Path, in_flight: int) -> list[str]:
    b = Broker(root, max_concurrent=in_flight)
    ids = [b.submit()["id"] for _ in range(in_flight)]
    for jid in ids:
        b.run(jid, final="running")
    report = {"in_flight_job_ids": ids, "in_flight_pids": {str(j): [1000 + j] for j in ids},
              "running": in_flight}  # fmt: skip
    b.heartbeat(**report)  # acks every claim
    with b.statements() as seen:
        b.heartbeat(**report)
    assert {j["id"]: j["state"] for j in b.jobs()} == dict.fromkeys(ids, "running")
    return seen


def test_a_steady_heartbeat_costs_the_same_for_1_and_8_jobs_in_flight(tmp_path: Path) -> None:
    one = _steady_heartbeat(tmp_path / "k1", 1)
    eight = _steady_heartbeat(tmp_path / "k8", 8)
    assert _verbs(eight) == _verbs(one)
    assert _verbs(one) == [
        # #312: register-if-absent under the write lock (inserts nothing for a
        # known host), then one Core UPDATE of the report; no read of the row.
        "INSERT workers",
        "UPDATE workers",  # the heartbeat's fields
        "SELECT jobs",  # _promote_launched: ASSIGNED jobs with pids (none)
        "SELECT jobs",  # _reconcile_worker_in_flight: claimed jobs
        "SELECT jobs",  # adopted_jobs_for_host
    ]


# ---------------------------------------------------------------------------
# sweep_once: every SWEEP_INTERVAL_SECONDS, whether or not anything changed
# ---------------------------------------------------------------------------


def _sweep_statements(b: Broker) -> list[str]:
    with b.statements() as seen:
        b.app.state.sweep_once()
    return seen


def test_a_no_op_sweep_is_constant_in_the_queue_and_reads_one_worker_per_running_job(
    tmp_path: Path,
) -> None:
    def measure(root: Path, queued: int, running: int) -> list[str]:
        b = Broker(root, max_concurrent=running)
        for _ in range(running):
            b.run(b.submit()["id"], final="running")
        b.submit_ids(count=queued)
        b.heartbeat(running=running)
        seen = _sweep_statements(b)
        states = sorted(j["state"] for j in b.jobs())
        assert states == ["queued"] * queued + ["running"] * running  # nothing changed
        return seen

    q3 = measure(tmp_path / "a", 3, 1)
    q30 = measure(tmp_path / "b", 30, 1)
    r3 = measure(tmp_path / "c", 3, 3)
    assert _verbs(q30) == _verbs(q3)
    assert not [s for s in q3 if s.startswith(("UPDATE", "INSERT", "DELETE"))]
    assert len(r3) - len(q3) == 2  # one worker read per extra running job
    assert _verbs(q3) == [
        "SELECT jobs",  # queued jobs with a scheduling timeout
        "SELECT workers",  # going offline
        "SELECT workers",  # going stale
        "SELECT jobs",  # ASSIGNED
        "SELECT jobs",  # RUNNING
        "SELECT workers",  # the one running job's worker
        "SELECT jobs",  # queued past the unmatcheable threshold (none yet)
        "SELECT workers",  # online snapshots
        "SELECT jobs",  # log retention candidates (row retention is off)
        "SELECT jobs",  # env scrub candidates
        "SELECT workers",  # version drift
    ]


def test_a_blocked_queue_costs_two_probes_per_job_and_rewrites_no_warning_twice(
    tmp_path: Path,
) -> None:
    """A queue starved behind a non-preemptible job: each stale job runs one
    preemptible-candidate probe and one blocker probe per eligible worker. The
    warning is the dedup key, so the second sweep writes nothing."""

    def measure(root: Path, queued: int) -> tuple[list[str], list[str], Broker, int]:
        b = Broker(root)
        holder = b.submit(preemptible=False)["id"]
        b.run(holder, final="running")
        ids = b.submit_ids(count=queued)
        b.sql("UPDATE jobs SET submitted_at=:t WHERE state='queued'",
              t=datetime.now(UTC).replace(tzinfo=None) - timedelta(seconds=400))  # fmt: skip
        b.heartbeat(running=1)
        first = _sweep_statements(b)
        second = _sweep_statements(b)
        warnings = {j["id"]: j["warning"] for j in b.jobs() if j["id"] in ids}
        assert set(warnings.values()) == {
            f"{_BLOCKED_WARNING_PREFIX}non-preemptible job {holder} on w1 is holding the "
            f"only eligible worker; preempt with `job preempt {holder}`"
        }  # positive control: the sweep did its job on every row
        return first, second, b, len(ids)

    first2, second2, _, n2 = measure(tmp_path / "a", 2)
    first10, second10, _, n10 = measure(tmp_path / "b", 10)
    assert (n2, n10) == (2, 10)
    assert len(second10) - len(second2) == 2 * (10 - 2)
    assert not [s for s in second10 if s.startswith("UPDATE jobs")]
    assert len([s for s in first10 if s.startswith("UPDATE jobs")]) == 10  # one write each


# ---------------------------------------------------------------------------
# The wall-time predictor's history scan
# ---------------------------------------------------------------------------


def test_the_history_scan_is_bounded_by_its_window(
    broker: Broker, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jobd.estimator as estimator

    other = broker.submit_ids(count=300, cmd=["python3", "other.py"])
    _set_history(broker, other, [5] * 300)
    heads = Counter(monkeypatch, estimator, "cmd_head")
    with broker.app.state.SessionLocal() as session:
        cold = estimator.predict_wall(session, "project-a", "python3 train.py")
        assert cold == estimator.ColdStart(n_samples=0)
        assert heads.calls == estimator.HISTORY_WINDOW * 4  # 200 of the 300 rows, no more

        heads.calls = 0
        warm = estimator.predict_wall(session, "project-a", "python3 other.py")
        assert isinstance(warm, estimator.WallPrediction)  # positive control
        assert (warm.n_samples, warm.p50_s) == (estimator.HISTORY_WINDOW, 5.0)
        assert heads.calls == estimator.HISTORY_WINDOW  # stops once the window is full


# ---------------------------------------------------------------------------
# Worker side: the heartbeat snapshot and the reparented-orphan /proc walk
# ---------------------------------------------------------------------------


def test_heartbeat_snapshots_launch_no_process_and_detect_capabilities_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jobd.worker import job_worker

    monkeypatch.setenv("JOBD_WORKER_MOUNT_ROOTS", "/srv/a,/srv/b")
    monkeypatch.setattr(job_worker, "_CAPS", None)
    detects = Counter(monkeypatch, job_worker, "_detect_caps")
    launches = Counter(monkeypatch, subprocess.Popen, "__init__")
    snaps = [job_worker.resource_snapshot(set()) for _ in range(5)]
    assert (detects.calls, launches.calls) == (1, 0)
    assert {s["host"] for s in snaps} == {job_worker.hostname()}  # positive control
    assert all(s["mount_roots"] == ["/srv/a", "/srv/b"] for s in snaps)
    # Positive control of the launch counter: a real process is seen.
    subprocess.run(["true"], check=True)
    assert launches.calls == 1


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_the_orphan_sweep_reads_each_proc_entry_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from jobd import subreaper

    listed: list[list[str]] = []
    real_listdir = os.listdir

    def listdir(path: Any = ".") -> list[str]:
        out = real_listdir(path)
        if path == "/proc":
            listed.append(out)
        return out

    monkeypatch.setattr(os, "listdir", listdir)
    stats = Counter(monkeypatch, subreaper, "_read_ppid")
    child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                             stdin=subprocess.PIPE)  # fmt: skip
    try:
        assert child.pid in subreaper.sweep_reparented_orphans(set())  # positive control
        assert subreaper.sweep_reparented_orphans({child.pid}) == [
            p for p in subreaper.sweep_reparented_orphans(set()) if p != child.pid
        ]
    finally:
        assert child.stdin is not None
        child.stdin.close()
        child.wait(timeout=30)
    assert len(listed) == 3  # one listdir per sweep
    me = str(os.getpid())
    assert stats.calls == sum(
        len([n for n in names if n.isdigit() and n != me]) for names in listed
    )
