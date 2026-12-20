"""Issue #271, PR A: each job's GPU memory peak, recorded and shown at submit.

Worker half: real `run_job` threads run real processes; only NVML is scripted
(a stand-in `pynvml`, the seam the worker has always read). Each sample is a
real `resource_snapshot`, as the heartbeat takes it. Broker half: the real app,
the real /complete and /submit routes, the real CLI and MCP tool on top.
The real-NVML check (a known torch tensor on a native-Linux card) is run by hand
and reported in the PR: it needs a GPU.
"""

from __future__ import annotations

import json
import os
import threading
import time
from types import SimpleNamespace

import psutil
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session
from typer.testing import CliRunner

import jobd.worker.job_worker as jw
from jobd.app import build_app
from jobd.client import JobdClient
from jobd.db import Base, Job, migrate
from jobd.mcp.tools import jobd_submit
from jobd.worker.capabilities import Capabilities

MIB = 1024 * 1024


# ---- worker ---------------------------------------------------------------


class _NVMLError(Exception):
    pass


class _Nvml:
    """One device. `procs` is [(pid, MiB or None)]; None is the driver's [N/A]."""

    NVMLError = _NVMLError

    def __init__(self) -> None:
        self.procs: list[tuple[int, int | None]] = []
        self.used_mib = 0
        self.fail_query = False  # the process query raises (skipped, as always)
        self.fail_count = False  # the device count raises (the snapshot raises)
        self.fail_mem = False  # the memory-info query raises
        self.mem_calls = 0  # memory-info queries other than the free-VRAM read

    def nvmlDeviceGetCount(self) -> int:
        if self.fail_count:
            raise _NVMLError("device count failed")
        return 1

    def nvmlDeviceGetHandleByIndex(self, i):
        return f"handle-{i}"

    def nvmlDeviceGetComputeRunningProcesses(self, _handle):
        if self.fail_query:
            raise _NVMLError("process query failed")
        return [
            SimpleNamespace(pid=pid, usedGpuMemory=None if mib is None else mib * MIB)
            for pid, mib in self.procs
        ]

    def nvmlDeviceGetMemoryInfo(self, _handle):
        if self.fail_mem:
            raise _NVMLError("memory info failed")
        return SimpleNamespace(used=self.used_mib * MIB, free=8 * 1024 * MIB, total=12 * 1024 * MIB)


def _counting_mem_calls(fake: _Nvml):
    """Count the card-total reads the peak makes, apart from the free-VRAM read
    every snapshot has always made (jw.nvidia_free_vram_gb)."""
    real = fake.nvmlDeviceGetMemoryInfo

    def counted(handle):
        fake.mem_calls += 1
        return real(handle)

    fake.nvmlDeviceGetMemoryInfo = counted  # type: ignore[method-assign]


class _Resp:
    status_code = 200

    def __init__(self, body: dict) -> None:
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


class _Client:
    def __init__(self) -> None:
        self.posts: list[tuple[str, object]] = []
        self.lock = threading.Lock()

    def get(self, path, **_kw):
        return _Resp({"signal": None})

    def post(self, path, json=None, content=None, **_kw):
        with self.lock:
            self.posts.append((path, json))
        return _Resp({})

    def complete(self, job_id: int) -> dict:
        with self.lock:
            (body,) = [b for p, b in self.posts if p == f"/jobs/{job_id}/complete"]
        assert isinstance(body, dict)
        return body


def _until(cond, timeout: float = 10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        got = cond()
        if got:
            return got
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


class _Worker:
    """Dispatches real jobs the way the worker's poll loop does."""

    def __init__(self, tmp_path) -> None:
        self.tmp = tmp_path
        self.client = _Client()
        self.tracked: set[int] = set()
        self.threads: list[threading.Thread] = []

    def _run(self, job: dict) -> None:
        try:
            jw.run_job(self.client, job, self.tracked)
        finally:
            jw._unregister_in_flight(int(job["id"]))

    def start(self, job_id: int, *, forked: bool = False) -> _Job:
        """A job that runs until its stop file exists. `forked`: its GPU work is
        in a grandchild, as when a launcher a fast-path job starts forks workers."""
        stop = self.tmp / f"stop-{job_id}"
        loop = f"while [ ! -e {stop} ]; do sleep 0.05; done"
        script = f"( ({loop}) & wait ) & wait" if forked else loop
        job = {"id": job_id, "cmd": ["bash", "-c", script], "cwd": str(self.tmp)}
        jw._reserve_and_dispatch(job, job_threads=self.threads, run_in_thread=self._run)
        top = _until(lambda: (jw._in_flight_pid_map().get(str(job_id)) or [None])[0])
        holder = top
        if forked:
            holder = _until(
                lambda: next(
                    (
                        g.pid
                        for c in psutil.Process(top).children()
                        for g in c.children()
                        if g.name() == "bash"
                    ),
                    None,
                )
            )
        return _Job(self, job_id, stop, top, holder)

    def sample(self) -> None:
        jw.resource_snapshot(self.tracked)

    def peak(self, job_id: int) -> dict:
        """The peak fields of a job's /complete (empty when none was sent)."""
        body = self.client.complete(job_id)
        return {k: v for k, v in body.items() if k.startswith("peak_vram")}


class _Job:
    def __init__(self, worker: _Worker, job_id: int, stop, top: int, gpu_pid: int) -> None:
        self.worker, self.id, self.stop_file = worker, job_id, stop
        self.top, self.gpu_pid = top, gpu_pid

    def stop(self) -> None:
        self.stop_file.touch()
        _until(lambda: any(p == f"/jobs/{self.id}/complete" for p, _ in self.worker.client.posts))
        assert self.worker.client.complete(self.id)["final_state"] == "completed"
        _until(lambda: self.id not in jw._in_flight_ids())


@pytest.fixture
def gpu(monkeypatch) -> _Nvml:
    fake = _Nvml()
    monkeypatch.setattr(jw, "pynvml", fake)
    monkeypatch.setattr(jw, "_NVML_OK", True)
    monkeypatch.setattr(jw, "_caps", lambda: Capabilities("x86_64", "linux", True, ["cuda"]))
    # No systemd scope: jobs run as plain children (the fast path), hermetically.
    monkeypatch.setattr(jw.shutil, "which", lambda _n: None)
    monkeypatch.setattr(jw._cgroup_walk, "resolve_user_scope_path", lambda _u: None)
    _counting_mem_calls(fake)
    free = jw.nvidia_free_vram_gb

    def free_uncounted():
        before = fake.mem_calls
        try:
            return free()
        finally:
            fake.mem_calls = before

    monkeypatch.setattr(jw, "nvidia_free_vram_gb", free_uncounted)
    return fake


@pytest.fixture
def worker(tmp_path):
    def reset():
        with jw._in_flight_lock:
            jw._in_flight.clear()
        with jw._in_flight_pids_lock:
            jw._in_flight_pids.clear()

    reset()
    w = _Worker(tmp_path)
    yield w
    # Release any job a failed test left running, so its thread can finish.
    for job_id in list(jw._in_flight_ids()):
        (tmp_path / f"stop-{job_id}").touch()
    for t in w.threads:
        t.join(timeout=10)
    reset()


def test_each_of_two_concurrent_jobs_gets_the_peak_of_its_own_pids(gpu, worker):
    a = worker.start(101, forked=True)  # its GPU memory is held by a grandchild
    b = worker.start(102)
    foreign = os.getpid()  # on the card, but no job's
    gpu.procs = []  # before either has initialized CUDA
    worker.sample()
    gpu.procs = [(a.gpu_pid, 1000), (b.gpu_pid, 3000), (foreign, 9000)]
    worker.sample()
    gpu.procs = [(a.gpu_pid, 2500), (b.gpu_pid, 500), (foreign, 9000)]
    worker.sample()
    a.stop()
    b.stop()

    # Each job's max over the samples, of its own pids only: not the other
    # job's memory, not the foreign 9000, not the card total.
    assert worker.peak(101) == {"peak_vram_gb": 2.44, "peak_vram_method": "process"}
    assert worker.peak(102) == {"peak_vram_gb": 2.93, "peak_vram_method": "process"}
    # Per-process figures were there, so the card total was never read.
    assert gpu.mem_calls == 0


def test_a_lone_job_without_per_process_figures_records_the_card_as_an_upper_bound(gpu, worker):
    """WSL: every process's memory is [N/A]. The card's used memory stands in,
    flagged, while the job is alone on the card."""
    gpu.procs = [(os.getpid(), None)]
    gpu.used_mib = 9999
    worker.sample()  # no job tracked: no card read, and nothing to record it on
    assert gpu.mem_calls == 0

    c = worker.start(201, forked=True)
    gpu.procs = [(c.gpu_pid, None)]
    for used in (5000, 6200, 5500):
        gpu.used_mib = used
        worker.sample()
    # One figure known and one not is still not per-process: the card stands in.
    gpu.procs = [(c.top, 100), (c.gpu_pid, None)]
    gpu.used_mib = 7000
    worker.sample()
    c.stop()

    assert worker.peak(201) == {"peak_vram_gb": 6.84, "peak_vram_method": "card"}
    assert gpu.mem_calls == 4


def test_the_method_is_the_one_that_measured_the_peak(gpu, worker):
    """A card sample that is not the maximum must not label a per-process peak
    as a card upper bound, and a card sample that is the maximum must."""
    c = worker.start(202, forked=True)
    gpu.procs = [(c.gpu_pid, None)]
    gpu.used_mib = 3000
    worker.sample()  # card, 3000
    gpu.procs = [(c.gpu_pid, 5000)]
    worker.sample()  # process, 5000: the peak
    c.stop()
    assert worker.peak(202) == {"peak_vram_gb": 4.88, "peak_vram_method": "process"}

    d = worker.start(203, forked=True)
    gpu.procs = [(d.gpu_pid, 5000)]
    worker.sample()  # process, 5000
    gpu.procs = [(d.gpu_pid, None)]
    gpu.used_mib = 6000
    worker.sample()  # card, 6000: the peak
    d.stop()
    assert worker.peak(203) == {"peak_vram_gb": 5.86, "peak_vram_method": "card"}

    # A tie goes to the per-process figure, whichever sample came first.
    for job_id, order in ((204, (None, 5000)), (205, (5000, None))):
        e = worker.start(job_id, forked=True)
        gpu.used_mib = 5000
        for used in order:
            gpu.procs = [(e.gpu_pid, used)]
            worker.sample()
        e.stop()
        assert worker.peak(job_id) == {"peak_vram_gb": 4.88, "peak_vram_method": "process"}


def test_a_shared_card_without_per_process_figures_records_no_peak(gpu, worker):
    a = worker.start(301)
    gpu.procs = [(a.gpu_pid, None)]
    gpu.used_mib = 4000
    worker.sample()  # alone so far: a card reading would be fine
    b = worker.start(302)
    gpu.procs = [(a.gpu_pid, None), (b.gpu_pid, None)]
    gpu.used_mib = 7000
    worker.sample()  # shared: this card total is both jobs' memory
    a.stop()
    b.stop()

    # Neither job gets a number, and both outcomes still land (stop() checks).
    assert worker.peak(301) == {}
    assert worker.peak(302) == {}
    # The worker's only job, but a process that is not the job's is on the card
    # (another session's, under WSL): the card total is that process's too.
    d = worker.start(304)
    gpu.procs = [(d.gpu_pid, None), (os.getpid(), None)]
    gpu.used_mib = 9000
    worker.sample()
    d.stop()
    assert worker.peak(304) == {}
    # Positive control: the same harness alone on the card does record one.
    c = worker.start(303)
    gpu.procs = [(c.gpu_pid, None)]
    gpu.used_mib = 3000
    worker.sample()
    c.stop()
    assert worker.peak(303) == {"peak_vram_gb": 2.93, "peak_vram_method": "card"}


def test_a_failed_sample_leaves_the_peak_null_and_is_logged(gpu, worker, caplog):
    # A device whose process query fails: the sample is skipped by the VRAM
    # sums as it always was, so the peak would silently miss that moment.
    a = worker.start(401)
    gpu.procs = [(a.gpu_pid, 1000)]
    worker.sample()
    gpu.fail_query = True
    worker.sample()
    worker.sample()  # still failing: the peak is already void, logged once
    gpu.fail_query = False
    gpu.procs = [(a.gpu_pid, 1200)]
    worker.sample()
    a.stop()
    assert worker.peak(401) == {}

    # A sample that raises outright: the heartbeat logs it and carries on.
    b = worker.start(402)
    gpu.procs = [(b.gpu_pid, 700)]
    worker.sample()
    gpu.fail_count = True
    with pytest.raises(_NVMLError, match="device count failed"):
        worker.sample()
    gpu.fail_count = False
    worker.sample()
    b.stop()
    assert worker.peak(402) == {}

    # WSL: the card total that stands in for the [N/A] figures cannot be read.
    d = worker.start(404)
    gpu.procs = [(d.gpu_pid, None)]
    gpu.used_mib = 2000
    worker.sample()
    gpu.fail_mem = True
    worker.sample()
    gpu.fail_mem = False
    worker.sample()
    d.stop()
    assert worker.peak(404) == {}

    voided = [r for r in caplog.records if "peak voided" in r.getMessage()]
    assert [r.levelname for r in voided] == ["ERROR", "ERROR", "ERROR"]
    assert "job 401" in voided[0].getMessage() and "process query failed" in voided[0].getMessage()
    assert "job 402" in voided[1].getMessage() and "device count failed" in voided[1].getMessage()
    assert "job 404" in voided[2].getMessage() and "memory info failed" in voided[2].getMessage()

    # Positive control: an unbroken run in the same harness records its peak.
    c = worker.start(403)
    gpu.procs = [(c.gpu_pid, 700)]
    worker.sample()
    c.stop()
    assert worker.peak(403) == {"peak_vram_gb": 0.68, "peak_vram_method": "process"}


def test_a_worker_without_nvml_records_no_peak(gpu, worker, monkeypatch):
    monkeypatch.setattr(jw, "_NVML_OK", False)
    a = worker.start(501)
    gpu.procs = [(a.gpu_pid, 1000)]  # what the driver would say, were it up
    worker.sample()
    a.stop()
    assert worker.peak(501) == {}
    # Positive control: the same run with NVML up is measured.
    monkeypatch.setattr(jw, "_NVML_OK", True)
    b = worker.start(502)
    gpu.procs = [(b.gpu_pid, 1000)]
    worker.sample()
    b.stop()
    assert worker.peak(502) == {"peak_vram_gb": 0.98, "peak_vram_method": "process"}


def test_the_card_counts_as_the_jobs_only_if_it_was_alone_before_and_after_the_sample(
    monkeypatch,
):
    """The in-flight list can change while a sample is taken (a job starts or
    ends). A card total read then holds the other job's memory too."""
    na = jw.GpuSample(True, ((7, None),), 4096, None)
    pids = {"601": [7], "603": [7]}  # pid 7 is the job's, whichever job id asks
    monkeypatch.setattr(jw, "_in_flight_ids", lambda: [601])
    for job_id, before in ((601, [601, 602]), (603, [])):
        jw._vram_peak_begin(job_id)
        jw._observe_vram_peaks(na, pids, before)
        assert jw._vram_peak_end(job_id) == {}
    monkeypatch.setattr(jw, "_in_flight_ids", lambda: [601, 604])
    jw._vram_peak_begin(601)
    jw._observe_vram_peaks(na, pids, [601])
    assert jw._vram_peak_end(601) == {}
    # Positive control: alone before and after.
    monkeypatch.setattr(jw, "_in_flight_ids", lambda: [601])
    jw._vram_peak_begin(601)
    jw._observe_vram_peaks(na, pids, [601])
    assert jw._vram_peak_end(601) == {"peak_vram_gb": 4.0, "peak_vram_method": "card"}
    # A job whose tracking began after the card total was skipped for the
    # sample (it is read only while something is tracked): no number, no crash.
    jw._vram_peak_begin(601)
    jw._observe_vram_peaks(na, pids, [601])
    jw._observe_vram_peaks(jw.GpuSample(True, ((7, None),), None, None), pids, [601])
    assert jw._vram_peak_end(601) == {}


# ---- broker ---------------------------------------------------------------

_HOST = "gpu-box"
_CAPACITY = {
    "host": _HOST,
    "free_vram_gb": 24,
    "unregistered_vram_gb": 0,
    "free_ram_gb": 64,
    "idle_cpus": 16,
    "gpu": True,
}


def _finish(client, project: str, payload: dict, *, gpu: bool = True, vram_gb: float = 8) -> int:
    """Submit, claim and complete one job the way a worker does; return its id."""
    body: dict = {"cmd": ["python", "train.py"], "cwd": "/tmp", "project": project}
    if gpu:
        body |= {"requires": {"gpu": True}, "vram_gb": vram_gb}
    jid = client.post("/submit", json=body).json()["id"]
    assert client.post("/heartbeat", json=_CAPACITY).status_code == 200
    got = client.post("/next-job", json=_CAPACITY).json()
    assert got and got["id"] == jid, got
    headers = {"X-Jobd-Worker": _HOST, "X-Jobd-Dispatch": str(got["dispatch_seq"])}
    r = client.post(
        f"/jobs/{jid}/complete",
        json={"exit_code": 0, "final_state": "completed", **payload},
        headers=headers,
    )
    assert r.status_code == 200, r.text
    return jid


def test_migrate_adds_the_peak_columns_to_an_old_database(tmp_path, app_paths):
    # A fresh database built from the models alone has the history index too,
    # so the two paths converge on one index (db.py migrate builds indexes from the models).
    fresh = create_engine(f"sqlite:///{tmp_path / 'fresh.db'}")
    Base.metadata.create_all(fresh)
    fresh_ix = {i["name"]: i["column_names"] for i in inspect(fresh).get_indexes("jobs")}
    assert fresh_ix.get("ix_jobs_project_finished_at") == ["project", "finished_at"]

    url = f"sqlite:///{tmp_path / 'old.db'}"
    engine = create_engine(url)
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        s.add(
            Job(
                project="legacy",
                priority=50,
                state="completed",
                cmd_json='["true"]',
                cwd="/tmp",
                submitted_at=jw_now(),
            )
        )
        s.commit()
    with engine.begin() as conn:  # back to the schema before this change
        conn.execute(text("DROP INDEX IF EXISTS ix_jobs_project_finished_at"))
        for col in ("peak_vram_gb", "peak_vram_method"):
            if col in {c["name"] for c in inspect(engine).get_columns("jobs")}:
                conn.execute(text(f"ALTER TABLE jobs DROP COLUMN {col}"))
    assert "peak_vram_gb" not in {c["name"] for c in inspect(engine).get_columns("jobs")}

    migrate(engine)

    cols = {c["name"]: c for c in inspect(engine).get_columns("jobs")}
    assert {"peak_vram_gb", "peak_vram_method"} <= set(cols)
    # The history line's index, which an in-place upgrade must build too.
    indexes = {i["name"]: i["column_names"] for i in inspect(engine).get_indexes("jobs")}
    assert indexes.get("ix_jobs_project_finished_at") == ["project", "finished_at"]
    assert cols["peak_vram_gb"]["nullable"] and cols["peak_vram_method"]["nullable"]
    # The broker boots on the migrated file and reads the old row as unmeasured.
    from fastapi.testclient import TestClient

    client = TestClient(build_app(db_url=url, logs_path=tmp_path / "logs", **app_paths))
    info = client.get("/jobs/1").json()
    assert (info["project"], info["peak_vram_gb"], info["peak_vram_method"]) == (
        "legacy",
        None,
        None,
    )


def jw_now():
    from datetime import UTC, datetime

    return datetime.now(UTC).replace(tzinfo=None)


@pytest.fixture
def app_paths(sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml):
    return {
        "projects_path": sample_projects_yaml,
        "profiles_path": sample_profiles_yaml,
        "classifier_path": sample_classifier_yaml,
    }


def test_completion_stores_the_peak_and_drops_a_malformed_one(client, caplog):
    measured = _finish(client, "proj", {"peak_vram_gb": 9.31, "peak_vram_method": "process"})
    bound = _finish(client, "proj", {"peak_vram_gb": 10.5, "peak_vram_method": "card"})
    old_worker = _finish(client, "proj", {})
    # A report with no peak is not malformed: nothing to warn about.
    assert not [r for r in caplog.records if "GPU memory peak" in r.getMessage()]
    garbled = _finish(client, "proj", {"peak_vram_gb": 3.0, "peak_vram_method": "guess"})
    negative = _finish(client, "proj", {"peak_vram_gb": -1.0, "peak_vram_method": "process"})
    unbounded = _finish(client, "proj", {"peak_vram_gb": "inf", "peak_vram_method": "card"})
    held_none = _finish(client, "proj", {"peak_vram_gb": 0.0, "peak_vram_method": "process"})

    def stored(jid):
        j = client.get(f"/jobs/{jid}").json()
        return j["state"], j["peak_vram_gb"], j["peak_vram_method"]

    assert stored(measured) == ("completed", 9.31, "process")
    assert stored(bound) == ("completed", 10.5, "card")
    # Nothing measured, or nothing believable: no number, and the outcome still lands.
    assert stored(old_worker) == ("completed", None, None)
    assert stored(garbled) == ("completed", None, None)
    assert stored(negative) == ("completed", None, None)
    assert stored(unbounded) == ("completed", None, None)
    dropped = [r.getMessage() for r in caplog.records if "GPU memory peak" in r.getMessage()]
    assert [m.split(":")[0] for m in dropped] == [
        f"job {j}" for j in (garbled, negative, unbounded)
    ]
    # A job that held no GPU memory was measured: zero, not null.
    assert stored(held_none) == ("completed", 0.0, "process")


def _history(client) -> None:
    """project-a: six measured GPU jobs, plus rows the line must not read."""
    for peak, method in ((9.3, "process"), (8.2, "process"), (8.9, "process"), (9.1, "card")):
        _finish(client, "project-a", {"peak_vram_gb": peak, "peak_vram_method": method})
    # A GPU job is one that asked for GPU memory or held some: asked 8, held none;
    # asked none, held 2.
    _finish(client, "project-a", {"peak_vram_gb": 0.0, "peak_vram_method": "process"})
    _finish(client, "project-a", {"peak_vram_gb": 2.0, "peak_vram_method": "process"}, gpu=False)
    # A CPU job that held nothing is not a GPU job; an unmeasured one has no peak;
    # another project's job is another project's.
    _finish(client, "project-a", {"peak_vram_gb": 0.0, "peak_vram_method": "process"}, gpu=False)
    _finish(client, "project-a", {})
    _finish(client, "project-b", {"peak_vram_gb": 20.0, "peak_vram_method": "process"})


LINE = (
    "project project-a: last 6 GPU jobs peaked at 9.3 GB (p90 9.2), "
    "1 of 6 whole-card upper bounds; you asked 7 GB"
)
ASK = {
    "cmd": ["python", "train.py"],
    "cwd": "/tmp",
    "project": "project-a",
    "requires": {"gpu": True},
    "vram_gb": 7,
}


def _routing(j: dict) -> tuple:
    return (j["state"], j["vram_gb"], j["requires"], j["priority"], j["host_pin"], j["warning"])


def test_submit_shows_the_projects_recent_peaks_beside_the_request(client):
    before = client.post("/submit", json=ASK).json()  # the same submit, no history yet
    assert before["vram_history"] is None
    assert client.post(f"/jobs/{before['id']}/cancel").status_code == 200
    _history(client)

    single = client.post("/submit", json=ASK).json()
    array = client.post("/submit", json={**ASK, "count": 2}).json()
    plan = client.post("/submit", json={**ASK, "dry_run": True}).json()

    assert single["vram_history"] == LINE
    assert array["vram_history"] == LINE
    assert plan["vram_history"] == LINE
    # Informational only: stored, queued and routed exactly as without history,
    # not a warning, and not kept on the row.
    assert _routing(single) == _routing(before)
    assert array["warnings"] == [] and plan["validation"]["warnings"] == []
    assert client.get(f"/jobs/{single['id']}").json()["vram_history"] is None
    # "You asked" is the request the matcher will hold the job to.
    cpu = {k: v for k, v in ASK.items() if k not in ("requires", "vram_gb")}
    floor = {**cpu, "requires": {"gpu": True}}
    head = LINE.split("; ")[0]
    assert (
        client.post("/submit", json=cpu).json()["vram_history"]
        == f"{head}; you asked no GPU memory"
    )
    assert client.post("/submit", json=floor).json()["vram_history"] == f"{head}; you asked 2 GB"
    other = client.post("/submit", json={**ASK, "project": "project-b"}).json()
    assert other["vram_history"] == (
        "project project-b: last 1 GPU job peaked at 20.0 GB (p90 20.0); you asked 7 GB"
    )


def test_the_line_reads_only_the_latest_twenty_gpu_jobs(client):
    from datetime import timedelta

    t0 = jw_now() - timedelta(days=1)
    with client.app.state.SessionLocal() as s:
        for i in range(25):
            # The five oldest peaked far higher; the line must not reach them.
            peak = 30.0 if i < 5 else 5.0 + i / 100
            s.add(
                Job(
                    project="project-a",
                    priority=50,
                    state="completed",
                    cmd_json='["python", "t.py"]',
                    cwd="/tmp",
                    vram_gb=6.0,
                    submitted_at=t0,
                    finished_at=t0 + timedelta(minutes=i),
                    peak_vram_gb=peak,
                    peak_vram_method="process",
                )
            )
        s.commit()
    line = client.post("/submit", json=ASK).json()["vram_history"]
    assert line == "project project-a: last 20 GPU jobs peaked at 5.2 GB (p90 5.2); you asked 7 GB"


def test_the_line_reaches_past_many_newer_jobs_that_used_no_gpu(client):
    """Every job on an NVML worker records a peak, 0.0 for a CPU job. Those
    must not crowd the project's real GPU jobs out of the line."""
    from datetime import timedelta

    t0 = jw_now() - timedelta(days=1)
    with client.app.state.SessionLocal() as s:
        for i in range(120):
            gpu_job = i < 20  # the 20 oldest are the GPU jobs
            s.add(
                Job(
                    project="project-a",
                    priority=50,
                    state="completed",
                    cmd_json='["python", "t.py"]',
                    cwd="/tmp",
                    vram_gb=6.0 if gpu_job else 0.0,
                    submitted_at=t0,
                    finished_at=t0 + timedelta(minutes=i),
                    peak_vram_gb=5.0 if gpu_job else 0.0,
                    peak_vram_method="process",
                )
            )
        s.commit()
    line = client.post("/submit", json=ASK).json()["vram_history"]
    assert line == "project project-a: last 20 GPU jobs peaked at 5.0 GB (p90 5.0); you asked 7 GB"


def test_the_history_query_walks_an_index_and_needs_no_sort(client):
    """Every submit runs this query, so it must read the project's newest rows
    off an index, not sort the project's whole history first."""
    from jobd.broker.vram_peaks import _history_stmt

    with client.app.state.SessionLocal() as s:
        sql = _history_stmt("project-a").compile(
            dialect=s.bind.dialect, compile_kwargs={"literal_binds": True}
        )
        plan = " | ".join(r[-1] for r in s.execute(text(f"EXPLAIN QUERY PLAN {sql}")))
    assert "ix_jobs_project_finished_at" in plan, plan
    assert "TEMP B-TREE" not in plan, plan


def test_the_history_scan_has_a_hard_bound(client, monkeypatch):
    """The scan stops after HISTORY_SCAN_MAX rows however few GPU jobs it found,
    so a project that never ran a GPU job costs a bounded read per submit."""
    from datetime import timedelta

    import jobd.broker.vram_peaks as vp

    t0 = jw_now() - timedelta(days=1)
    with client.app.state.SessionLocal() as s:
        for i in range(45):
            gpu_job = i < 5  # 5 GPU jobs behind 40 newer CPU jobs
            s.add(
                Job(
                    project="project-a",
                    priority=50,
                    state="completed",
                    cmd_json='["python", "t.py"]',
                    cwd="/tmp",
                    vram_gb=6.0 if gpu_job else 0.0,
                    submitted_at=t0,
                    finished_at=t0 + timedelta(minutes=i),
                    peak_vram_gb=5.0 if gpu_job else 0.0,
                    peak_vram_method="process",
                )
            )
        s.commit()
    monkeypatch.setattr(vp, "HISTORY_SCAN_MAX", 45)
    line = client.post("/submit", json=ASK).json()["vram_history"]
    assert line == "project project-a: last 5 GPU jobs peaked at 5.0 GB (p90 5.0); you asked 7 GB"
    monkeypatch.setattr(vp, "HISTORY_SCAN_MAX", 40)
    assert client.post("/submit", json=ASK).json()["vram_history"] is None


def test_the_cli_and_the_mcp_tool_show_the_line(client, monkeypatch):
    import job_cli.cli as cli_mod

    _history(client)

    class _Ctx:
        def __enter__(self):
            return client

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(cli_mod, "_client", lambda: _Ctx())
    args = ["submit", "--project", "project-a", "--cwd", "/tmp", "--gpu", "--no-eta"]
    r = CliRunner().invoke(cli_mod.app, [*args, "--vram-required", "7", "--", "python", "t.py"])
    assert r.exit_code == 0, r.output
    assert LINE in r.stderr
    assert json.loads(r.stdout)["vram_history"] == LINE  # stdout stays the JSON alone
    r = CliRunner().invoke(
        cli_mod.app, [*args, "--count", "2", "--vram-required", "7", "--", "python", "t.py"]
    )
    assert r.exit_code == 0, r.output
    assert f"  {LINE}" in r.stderr.splitlines()
    # Positive control for the `in`: a project without history prints no line.
    r = CliRunner().invoke(
        cli_mod.app,
        ["submit", "--project", "fresh", "--cwd", "/tmp", "--no-eta", "--", "true"],
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["id"] and "peaked" not in r.stderr

    measured = _finish(client, "project-b", {"peak_vram_gb": 9.31, "peak_vram_method": "process"})
    bound = _finish(client, "project-b", {"peak_vram_gb": 10.5, "peak_vram_method": "card"})
    unmeasured = _finish(client, "project-b", {})
    r = CliRunner().invoke(cli_mod.app, ["status", str(measured)])
    assert r.exit_code == 0, r.output
    assert "  peak_vram=9.31 GB (per process)" in r.stdout.splitlines()
    r = CliRunner().invoke(cli_mod.app, ["status", str(bound)])
    assert "  peak_vram=10.5 GB (whole card, upper bound)" in r.stdout.splitlines()
    r = CliRunner().invoke(cli_mod.app, ["status", str(unmeasured)])
    assert r.exit_code == 0 and "state=completed" in r.stdout and "peak_vram" not in r.stdout

    mcp = JobdClient(base_url="http://testserver")
    mcp._client = client
    out = jobd_submit(
        mcp,
        {
            "command": "python t.py",
            "project": "project-a",
            "cwd": "/tmp",
            "gpu": True,
            "extra": {"vram_gb": 7},
        },
    )
    assert out["vram_history"] == LINE
    gpu_ask = {"command": "python t.py {i}", "project": "project-a", "cwd": "/tmp", "gpu": True}
    for wait in (False, True):
        extra = {"vram_gb": 7, "count": 2}
        args = {**gpu_ask, "extra": extra, "wait": wait, "wait_timeout_s": 0}
        assert jobd_submit(mcp, args)["vram_history"] == LINE
    out = jobd_submit(mcp, {"command": "true", "project": "fresh", "cwd": "/tmp"})
    assert out["job_id"] and "vram_history" not in out
