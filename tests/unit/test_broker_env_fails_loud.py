"""A broker sweep knob that is not a number stops the broker, naming it.

The 2026-12-14 fail-loud audit found the sweep's six numeric knobs each parsed
with `except ValueError: <default>`, so `JOBD_JOB_RETENTION_DAYS=30d` kept
every job forever, `JOBD_LOG_RETENTION_DAYS=2w` kept logs 60 days and
`JOBD_STALE_WORKER_THRESHOLD_S=90.5` read as 60, with nothing logged. Each
reader now raises naming the variable and its value, and `build_app` runs them
all before it opens the database.

Each test builds the real app on a real SQLite file, and ends with the
control: the same knob as a number, read and used.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from jobd.app import build_app
from jobd.broker import state as broker_state
from jobd.broker import sweeper
from jobd.db import Job

KNOBS = [
    ("JOBD_JOB_RETENTION_DAYS", "30d", "a whole number", "30", sweeper.job_retention_days, 30),
    ("JOBD_LOG_RETENTION_DAYS", "2w", "a whole number", "14", sweeper.log_retention_days, 14),
    ("JOBD_ENV_SCRUB_HOURS", "1h", "a number", "0.5", sweeper.env_scrub_hours, 0.5),
    (
        "JOBD_VERSION_DRIFT_WARN_HOURS",
        "one day",
        "a number",
        "24",
        sweeper.version_drift_warn_hours,
        24.0,
    ),
    (
        "JOBD_STALE_WORKER_THRESHOLD_S",
        "90.5",
        "a whole number",
        "90",
        sweeper.stale_worker_threshold_s,
        90,
    ),
    ("JOBD_ORPHAN_SETTLE_S", "30m", "a number", "1800", broker_state.orphan_settle_s, 1800.0),
]
IDS = [k[0] for k in KNOBS]


@pytest.fixture(autouse=True)
def _no_knobs(monkeypatch):
    for name, *_ in KNOBS:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def config(sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml):
    return {
        "projects_path": str(sample_projects_yaml),
        "profiles_path": str(sample_profiles_yaml),
        "classifier_path": str(sample_classifier_yaml),
    }


@pytest.mark.parametrize(("name", "bad", "kind", "good", "read", "value"), KNOBS, ids=IDS)
def test_build_app_refuses_a_knob_that_is_not_a_number_before_opening_the_db(
    tmp_path, config, monkeypatch, name, bad, kind, good, read, value
):
    db = tmp_path / "jobd.db"
    monkeypatch.setenv(name, bad)
    with pytest.raises(ValueError) as info:
        build_app(db_url=f"sqlite:///{db}", logs_path=tmp_path / "logs", **config)
    assert str(info.value).startswith(f"{name}={bad!r} is not {kind}: "), info.value
    assert not db.exists(), "the refusal came after the database was opened"

    monkeypatch.setenv(name, good)
    app = build_app(db_url=f"sqlite:///{db}", logs_path=tmp_path / "logs", **config)
    assert app.state.engine is not None
    assert read() == value


def _submit_old_completed(client: TestClient, days_ago: int) -> int:
    r = client.post("/submit", json={"project": "project-b", "cmd": ["true"], "cwd": "/tmp"})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    finished = datetime.now(UTC).replace(tzinfo=None) - timedelta(days=days_ago)
    with client.app.state.engine.begin() as conn:
        conn.execute(
            update(Job).where(Job.id == jid).values(state="completed", finished_at=finished)
        )
    return jid


def test_a_retention_set_with_a_unit_fails_the_prune_instead_of_keeping_history(
    client, monkeypatch
):
    """Read per pass too: a value that changes under a running broker (tests do
    this) fails the pass, which the sweep loop logs, rather than reading 0."""
    jid = _submit_old_completed(client, days_ago=100)
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "30d")
    with pytest.raises(ValueError, match=r"^JOBD_JOB_RETENTION_DAYS='30d' is not a whole number"):
        client.app.state.prune_old_jobs()

    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "30")
    assert client.app.state.prune_old_jobs() == 1
    with client.app.state.engine.begin() as conn:
        assert conn.execute(select(Job.id).where(Job.id == jid)).first() is None


class _Served(BaseException):
    """Raised instead of serving: the broker got past its start-up checks."""


def test_the_jobd_entry_point_stops_before_serving(tmp_path, monkeypatch):
    """`jobd` itself (main.run), in this process, with uvicorn.run replaced so
    nothing is served whatever happens."""
    import jobd.main as main_mod

    def serve(app, **kw):
        raise _Served

    monkeypatch.setattr(main_mod.uvicorn, "run", serve)
    monkeypatch.setattr("sys.argv", ["jobd"])
    monkeypatch.setenv("JOBD_ALLOW_NO_AUTH", "1")
    monkeypatch.setenv("JOBD_CONFIG_DIR", str(tmp_path / "no-config"))
    monkeypatch.setenv("JOBD_DB_URL", f"sqlite:///{tmp_path}/jobd.db")
    monkeypatch.setenv("JOBD_LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "30d")
    with pytest.raises(ValueError, match="^JOBD_JOB_RETENTION_DAYS='30d' is not a whole"):
        main_mod.run()

    monkeypatch.setenv("JOBD_JOB_RETENTION_DAYS", "30")  # the control: it serves
    with pytest.raises(_Served):
        main_mod.run()
