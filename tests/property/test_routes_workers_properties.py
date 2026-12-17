"""Property tests for jobd.broker.routes.workers, through the real app on SQLite.

Invariants:

1. GET /workers reports, for each host, exactly what that host's LAST
   heartbeat said: one row per host however many beats, no field from an
   earlier beat surviving a later one (host strings of any Unicode included).
2. DELETE /workers/{host} removes a row if and only if it exists and is not
   online, and the status code says which case it was (200 / 404 / 409).
3. /next-job hands each queued job to at most one claim, and every claim of
   an all-eligible queue takes jobs in (priority desc, submission asc) order.
4. /gpu-holders attributes a probed pid only to a job that an online worker's
   inventory lists it under (one of them, on a cross-host pid collision), and
   with ?host= only to that worker's inventory.

Each example gets a fresh broker: the properties are about one broker's state,
and a shared one would let one example's rows answer for the next.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from jobd.app import build_app
from jobd.db import Worker
from jobd.models import INT64_MAX, INT64_MIN

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=40,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

# A host is any non-empty text a path segment can carry: DELETE /workers/{host}
# cannot address a name with "/" in it, and NUL is not a hostname character.
HOSTS = st.text(
    alphabet=st.characters(blacklist_categories=["Cs"], blacklist_characters="/\x00"),
    min_size=1,
    max_size=20,
)
WORDS = st.lists(st.text(max_size=8), max_size=3)
FLOATS = st.floats(allow_nan=False, allow_infinity=False, width=64)
INT64 = st.integers(INT64_MIN, INT64_MAX)


@contextmanager
def _broker(projects: Path, profiles: Path, classifier: Path) -> Iterator[TestClient]:
    with tempfile.TemporaryDirectory() as d:
        app = build_app(
            db_url=f"sqlite:///{d}/jobd.db",
            projects_path=projects,
            profiles_path=profiles,
            classifier_path=classifier,
            logs_path=Path(d) / "logs",
        )
        client = TestClient(app)
        try:
            yield client
        finally:
            client.close()
            app.state.engine.dispose()


def _rig(sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml):
    return lambda: _broker(sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml)


HEARTBEATS = st.fixed_dictionaries(
    {
        "free_vram_gb": FLOATS,
        "unregistered_vram_gb": FLOATS,
        "free_ram_gb": FLOATS,
        "idle_cpus": INT64,
    },
    optional={
        "host_aliases": WORDS,
        "arch": st.text(max_size=10),
        "os": st.text(max_size=10),
        "gpu": st.booleans(),
        "tags": WORDS,
        "mount_roots": WORDS,
        "max_concurrent": INT64,
        "running": INT64,
        "version": st.none() | st.text(max_size=12),
    },
)
DEFAULTS = {
    "host_aliases": [],
    "arch": "unknown",
    "os": "unknown",
    "gpu": False,
    "tags": [],
    "mount_roots": [],
    "max_concurrent": 1,
    "running": 0,
    "version": None,
}


@PROPS
@given(beats=st.lists(st.tuples(st.sampled_from([0, 1, 2]), HEARTBEATS), min_size=1, max_size=6),
       hosts=st.lists(HOSTS, min_size=3, max_size=3, unique=True))  # fmt: skip
def test_workers_lists_each_hosts_last_heartbeat(
    sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml, beats, hosts
):
    last: dict[str, dict] = {}
    with _rig(sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml)() as client:
        for i, body in beats:
            hb = {"host": hosts[i], **body}
            r = client.post("/heartbeat", json=hb)
            assert r.status_code == 200, r.text
            assert r.json()["ok"] is True
            last[hosts[i]] = {**DEFAULTS, **hb}
        rows = client.get("/workers").json()
    assert sorted(r["host"] for r in rows) == sorted(last)
    for row in rows:
        want = last[row["host"]]
        assert row["state"] == "online"
        for k, v in want.items():
            assert row[k] == v, (k, row[k], v)


@PROPS
@given(host=HOSTS,
       ops=st.lists(st.sampled_from(["beat", "offline", "stale", "delete"]), min_size=1,
                    max_size=8))  # fmt: skip
def test_delete_removes_exactly_the_rows_that_are_not_online(
    sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml, host, ops
):
    path = f"/workers/{quote(host, safe='')}"
    with _rig(sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml)() as client:
        model: str | None = None  # the state the row should have, None = no row
        for op in ops:
            if op == "beat":
                hb = {"host": host, "free_vram_gb": 0, "unregistered_vram_gb": 0,
                      "free_ram_gb": 1, "idle_cpus": 1}  # fmt: skip
                assert client.post("/heartbeat", json=hb).status_code == 200
                model = "online"
            elif op in ("offline", "stale"):
                with client.app.state.SessionLocal() as s:
                    s.execute(Worker.__table__.update().where(Worker.host == host).values(state=op))
                    s.commit()
                model = op if model is not None else None
            else:
                r = client.delete(path)
                if model is None:
                    assert r.status_code == 404, r.text
                elif model == "online":
                    assert r.status_code == 409, r.text
                else:
                    assert r.status_code == 200, r.text
                    assert r.json() == {"ok": True, "deleted": host}
                    model = None
            listed = [w["host"] for w in client.get("/workers").json()]
            assert listed == ([] if model is None else [host])


@settings(PROPS, max_examples=15)
@given(priorities=st.lists(st.integers(-5, 5), min_size=1, max_size=5),
       claims=st.lists(st.sampled_from(["a", "b", "c"]), min_size=1, max_size=6))  # fmt: skip
def test_claims_take_each_job_once_in_priority_then_submission_order(
    sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml, priorities, claims
):
    hb = {"free_vram_gb": 0, "unregistered_vram_gb": 0, "free_ram_gb": 64, "idle_cpus": 64}
    with _rig(sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml)() as client:
        ids = []
        for p in priorities:
            r = client.post(
                "/submit",
                json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a", "priority_delta": p},
            )
            assert r.status_code == 200, r.text
            ids.append(r.json()["id"])
        got: list[tuple[int, str]] = []
        for host in claims:
            r = client.post("/next-job", json={"host": host, **hb})
            assert r.status_code == 200, r.text
            if r.json() is not None:
                got.append((r.json()["id"], host))
        jobs = {j["id"]: j for j in client.get("/jobs", params={"limit": 100}).json()}
    # Submission order is id order; the queue is (priority desc, submission
    # asc), and every job here has the same base priority plus its delta.
    expected = sorted(ids, key=lambda i: (-priorities[ids.index(i)], i))
    assert [jid for jid, _ in got] == expected[: len(claims)]
    for jid, host in got:
        assert jobs[jid]["state"] == "assigned" and jobs[jid]["worker"] == host
    for jid in set(ids) - {j for j, _ in got}:
        assert jobs[jid]["state"] == "queued"


@PROPS
@given(inventories=st.dictionaries(st.sampled_from(["w1", "w2", "w3"]),
                                   st.dictionaries(st.integers(1, 9),
                                                   st.lists(st.integers(1, 30), max_size=3),
                                                   max_size=3),
                                   min_size=1),
       offline=st.sets(st.sampled_from(["w1", "w2", "w3"])),
       probed=st.lists(st.integers(1, 40), unique=True, max_size=8),
       scope=st.none() | st.sampled_from(["w1", "w2", "w3", "nobody"]))  # fmt: skip
def test_gpu_holders_attributes_a_pid_only_to_an_inventory_that_lists_it(
    sample_projects_yaml,
    sample_profiles_yaml,
    sample_classifier_yaml,
    monkeypatch,
    inventories,
    offline,
    probed,
    scope,
):
    from jobd import gpu_holder_probe
    from jobd.gpu_holder_probe import GpuHolder

    passed: list[set[int]] = []

    def probe(known_pids: set[int]):
        passed.append(set(known_pids))
        return [
            GpuHolder(pid=p, gpu_id=0, mem_mb=1, source="nvml", known=p in known_pids)
            for p in probed
        ]

    monkeypatch.setattr(gpu_holder_probe, "probe_gpu_holders", probe)
    with _rig(sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml)() as client:
        for host, inv in inventories.items():
            hb = {"host": host, "free_vram_gb": 0, "unregistered_vram_gb": 0,
                  "free_ram_gb": 1, "idle_cpus": 1,
                  "in_flight_pids": {str(k): v for k, v in inv.items()}}  # fmt: skip
            assert client.post("/heartbeat", json=hb).status_code == 200
        with client.app.state.SessionLocal() as s:
            s.execute(
                Worker.__table__.update().where(Worker.host.in_(offline)).values(state="offline")
            )
            s.commit()
        params = {} if scope is None else {"host": scope}
        r = client.get("/gpu-holders", params=params)
    assert r.status_code == 200, r.text
    consulted = {
        h: inv
        for h, inv in inventories.items()
        if h not in offline and (scope is None or h == scope)
    }
    claims = {
        (pid, jid, h) for h, inv in consulted.items() for jid, ps in inv.items() for pid in ps
    }
    assert passed == [{pid for pid, _, _ in claims}]
    rows = r.json()
    assert [row["pid"] for row in rows] == probed
    for row in rows:
        owners = {(jid, h) for pid, jid, h in claims if pid == row["pid"]}
        if owners:
            assert (row["job_id"], row["worker"]) in owners
            assert row["known"] is True
        else:
            assert (row["job_id"], row["worker"], row["known"]) == (None, None, False)
