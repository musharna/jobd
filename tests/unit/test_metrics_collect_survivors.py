"""`jobd.metrics._JobdCollector.collect`: the /metrics exposition text (#189).

A whole-module mutation sweep left twelve `collect` mutants alive. The tests
looked for sample lines with `in`, so the four `# HELP` texts could be
rewritten or re-cased (11-13, 39-41, 67-68, 85-87), and the seeded fleet had
no stale worker, so a missing worker state defaulting to 1 instead of 0 (57)
read the same. Here the collector reads a real SQLite database and the whole
exposition text is compared, both as prometheus_client renders it and as the
real /metrics route serves it.
"""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry, generate_latest

from jobd import __version__
from jobd.db import Job, Worker
from jobd.metrics import _JobdCollector

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def _seed(session_local) -> None:
    with session_local() as s:
        for state, n in {"queued": 3, "running": 1, "failed": 2, "weird": 1}.items():
            s.add_all(
                Job(
                    project="p",
                    priority=50,
                    state=state,
                    cmd_json="[]",
                    cwd="/tmp",
                    submitted_at=NOW,
                )
                for _ in range(n)
            )
        s.add_all(
            [
                Worker(host="zeta", state="online", last_heartbeat=NOW, version="0.5.70"),
                Worker(host="alpha", state="online", last_heartbeat=NOW, version=None),
                Worker(host="mid", state="offline", last_heartbeat=NOW, version="0.5.69"),
                Worker(host="nu", state="draining", last_heartbeat=NOW, version="0.5.70"),
            ]
        )
        s.commit()


EXPECTED = f"""\
# HELP jobd_jobs Number of jobs in the broker database, by state.
# TYPE jobd_jobs gauge
jobd_jobs{{state="queued"}} 3.0
jobd_jobs{{state="assigned"}} 0.0
jobd_jobs{{state="running"}} 1.0
jobd_jobs{{state="completed"}} 0.0
jobd_jobs{{state="failed"}} 2.0
jobd_jobs{{state="cancelled"}} 0.0
jobd_jobs{{state="preempted"}} 0.0
jobd_jobs{{state="orphaned"}} 0.0
jobd_jobs{{state="scheduling_timeout"}} 0.0
jobd_jobs{{state="weird"}} 1.0
# HELP jobd_workers Number of registered workers, by state.
# TYPE jobd_workers gauge
jobd_workers{{state="online"}} 2.0
jobd_workers{{state="stale"}} 0.0
jobd_workers{{state="offline"}} 1.0
jobd_workers{{state="draining"}} 1.0
# HELP jobd_build_info jobd broker build info; the series value is always 1.
# TYPE jobd_build_info gauge
jobd_build_info{{version="{__version__}"}} 1.0
# HELP jobd_worker_version_info Registered worker build info; the series value is always 1.
# TYPE jobd_worker_version_info gauge
jobd_worker_version_info{{host="alpha",version="unknown"}} 1.0
jobd_worker_version_info{{host="mid",version="0.5.69"}} 1.0
jobd_worker_version_info{{host="nu",version="0.5.70"}} 1.0
jobd_worker_version_info{{host="zeta",version="0.5.70"}} 1.0
"""


def test_the_whole_exposition_text_from_a_real_database(app):
    _seed(app.state.SessionLocal)
    registry = CollectorRegistry()
    registry.register(_JobdCollector(app.state.SessionLocal, cache_ttl_s=0.0))

    assert generate_latest(registry).decode() == EXPECTED


def test_an_empty_database_emits_every_known_state_at_zero(app):
    registry = CollectorRegistry()
    registry.register(_JobdCollector(app.state.SessionLocal, cache_ttl_s=0.0))

    text = generate_latest(registry).decode()
    samples = [line for line in text.splitlines() if not line.startswith("#")]
    assert samples == [
        'jobd_jobs{state="queued"} 0.0',
        'jobd_jobs{state="assigned"} 0.0',
        'jobd_jobs{state="running"} 0.0',
        'jobd_jobs{state="completed"} 0.0',
        'jobd_jobs{state="failed"} 0.0',
        'jobd_jobs{state="cancelled"} 0.0',
        'jobd_jobs{state="preempted"} 0.0',
        'jobd_jobs{state="orphaned"} 0.0',
        'jobd_jobs{state="scheduling_timeout"} 0.0',
        'jobd_workers{state="online"} 0.0',
        'jobd_workers{state="stale"} 0.0',
        'jobd_workers{state="offline"} 0.0',
        f'jobd_build_info{{version="{__version__}"}} 1.0',
    ]


def test_the_real_metrics_route_serves_the_same_gauges(app):
    _seed(app.state.SessionLocal)

    response = TestClient(app).get("/metrics")

    assert response.status_code == 200
    # The route also serves the process-global jobd_events counter, whose
    # value depends on what other tests emitted; the gauges come first and
    # are served exactly as the collector renders them.
    assert response.text.startswith(EXPECTED)
    assert "# TYPE jobd_events_total counter" in response.text[len(EXPECTED) :]
