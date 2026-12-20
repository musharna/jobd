"""Shutdown waits for an in-flight sweep pass before disposing the engine.

The sweep runs each pass in a worker thread (`asyncio.to_thread`). Cancelling
the sweep task at shutdown does not stop that thread, so `lifespan` disposed the
engine while the pass still held a pooled connection: dispose closes only the
connections checked in, and the one the pass returned afterwards stayed open
until the garbage collector found it (`ResourceWarning: unclosed database` from
Python 3.13; tests/test_audit_warnings.py saw it on CI when a shutdown landed
mid-pass). Here the pass is held open on purpose, so the race is not a matter
of timing.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import text

import jobd.app as app_mod
from jobd.app import build_app


def _fds_to(target: Path) -> int:
    n = 0
    for fd in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{fd}") == str(target):
                n += 1
        except OSError:
            continue
    return n


def _app(tmp_path: Path):
    (tmp_path / "projects.yaml").write_text("projects:\n  _default: {priority: 40}\n")
    (tmp_path / "profiles.yaml").write_text("profiles: {}\n")
    (tmp_path / "classifier.yaml").write_text("rules: []\n")
    return build_app(
        db_url=f"sqlite:///{tmp_path}/jobd.db",
        projects_path=tmp_path / "projects.yaml",
        profiles_path=tmp_path / "profiles.yaml",
        classifier_path=tmp_path / "classifier.yaml",
        logs_path=tmp_path / "logs",
    )


def test_shutdown_mid_sweep_pass_waits_for_it_then_closes_every_connection(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBD_ALLOW_NO_AUTH", "1")
    monkeypatch.setenv("JOBD_DISABLE_TAILNET_ACL", "1")
    started, finished = threading.Event(), threading.Event()
    passes: list[int] = []

    def held_pass(session_factory, logs_dir, wake) -> None:
        passes.append(1)
        with session_factory() as s:
            s.execute(text("SELECT 1"))  # checks a pooled connection out
            started.set()
            threading.Event().wait(0.5)  # the pass's work, still holding it
        finished.set()

    monkeypatch.setattr(app_mod, "sweep_once", held_pass)
    app = _app(tmp_path)
    db = tmp_path / "jobd.db"

    with TestClient(app) as tc:
        # Positive control: the broker serves while the pass runs.
        assert tc.get("/jobs").json() == []
        assert started.wait(30)
        assert not finished.is_set()
    # The lifespan has ended: the pass it found running has finished, its
    # connection went back to the pool, and dispose closed it with the rest.
    assert finished.is_set()
    assert (app.state.engine.pool.checkedout(), _fds_to(db)) == (0, 0)
    # And the sweep stopped: no pass began after the one it waited for.
    assert passes == [1]
