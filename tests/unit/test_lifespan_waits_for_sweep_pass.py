"""Shutdown waits for an in-flight sweep pass before disposing the engine.

The sweep runs each pass in a worker thread (`asyncio.to_thread`). Cancelling
the sweep task at shutdown does not stop that thread, so `lifespan` disposed the
engine while the pass still held a pooled connection: dispose closes only the
connections checked in, and the one the pass returned afterwards stayed open
until the garbage collector found it (`ResourceWarning: unclosed database` from
Python 3.13; tests/test_audit_warnings.py saw it on CI when a shutdown landed
mid-pass).

No step here depends on time. The fake pass holds its connection until the test
sets `release`, so the pass is provably in flight when shutdown starts. The test
drives the lifespan on its own event loop, so it can start shutdown as a task
and let the loop run while the pass is still held: the old shutdown reached
`dispose()` in a few loop turns of its own, with no thread involved, and a
shutdown that waits for the pass has nothing to run until it is released. Only
then is the pass released.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
from pathlib import Path

import httpx
import pytest
from sqlalchemy import text

import jobd.app as app_mod
from jobd.app import build_app

# Loop turns given to shutdown before the pass is released. The old shutdown
# (cancel, then dispose) took 4; turns are counted, not timed, so a slow runner
# cannot change how many it gets.
_SHUTDOWN_TURNS = 100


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


@pytest.mark.parametrize("outcome", ["returns", "raises"])
def test_shutdown_mid_sweep_pass_waits_for_it_then_closes_every_connection(
    tmp_path, monkeypatch, caplog, outcome
):
    monkeypatch.setenv("JOBD_ALLOW_NO_AUTH", "1")
    monkeypatch.setenv("JOBD_DISABLE_TAILNET_ACL", "1")
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    passes: list[int] = []

    def held_pass(session_factory, logs_dir, wake) -> None:
        passes.append(1)
        try:
            with session_factory() as s:
                s.execute(text("SELECT 1"))  # checks a pooled connection out
                started.set()
                release.wait()  # the pass's work, held until the test says
        finally:
            finished.set()
        if outcome == "raises":
            raise RuntimeError("the last pass failed")

    monkeypatch.setattr(app_mod, "sweep_once", held_pass)
    app = _app(tmp_path)
    db = tmp_path / "jobd.db"
    engine = app.state.engine
    # Whether the pass had finished each time the engine was disposed.
    disposed_after_pass: list[bool] = []
    dispose = engine.dispose
    monkeypatch.setattr(
        engine, "dispose", lambda: (disposed_after_pass.append(finished.is_set()), dispose())[1]
    )

    async def serve_and_shut_down() -> None:
        lifespan = app.router.lifespan_context(app)
        await lifespan.__aenter__()
        try:
            # Positive control: the broker serves while the pass runs.
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                assert (await c.get("/jobs")).json() == []
            await asyncio.to_thread(started.wait)
            shutdown = asyncio.ensure_future(lifespan.__aexit__(None, None, None))
            for _ in range(_SHUTDOWN_TURNS):
                await asyncio.sleep(0)
            # Shutdown has begun with the pass held: it must not have disposed
            # the engine under it, nor finished without it.
            assert not finished.is_set()
            assert disposed_after_pass == []
            assert not shutdown.done()
        finally:
            release.set()
        await asyncio.wait_for(shutdown, 30)

    with caplog.at_level(logging.WARNING, logger="jobd"):
        asyncio.run(serve_and_shut_down())

    # The engine was disposed once, after the pass it found running finished;
    # that pass's connection went back to the pool and was closed with the rest.
    assert disposed_after_pass == [True]
    assert (engine.pool.checkedout(), _fds_to(db)) == (0, 0)
    # The sweep stopped: no pass began after the one shutdown waited for.
    assert passes == [1]
    # A last pass that failed is reported as any failed pass is, not dropped.
    errors = [r.getMessage() for r in caplog.records if r.getMessage().startswith("sweeper error")]
    assert errors == (["sweeper error: the last pass failed"] if outcome == "raises" else [])
