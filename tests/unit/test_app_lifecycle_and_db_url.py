"""Defects found by a correctness review of `jobd.app` (2026-12-15).

Each test was seen failing on the code before its fix, for the reason its
docstring states, and carries a positive control on the legitimate path:

- a second lifespan of the same app answered every `/next-job` long-poll with
  a 500, because the wake event a waiter parked on in the first lifespan stayed
  bound to that lifespan's (closed) event loop;
- a serve that failed while running left the sweep loop running on the event
  loop for good: the lifespan's cancel sat after a bare `yield`, so an
  exception thrown in at the `yield` skipped it;
- SQLite URI spellings that give each connection a database of its own
  (`file::memory:`, an empty path, a `memdb` name without a leading `/`)
  passed the in-memory
  refusal, and the broker then failed with "no such table" whenever two
  connections were open at once (a sweep beside a request);
- `JOBD_DB_POOL_SIZE` / `JOBD_DB_MAX_OVERFLOW` set to something not a number
  stopped the broker with `invalid literal for int()`, naming neither the
  variable nor the fix, and a blank one did the same instead of meaning the
  default as every other numeric `JOBD_*` knob does (`jobd.envnum`).

Unit tests only: the broker runs in-process on a file database under tmp_path,
and no worker, systemd scope or GPU process is started.
"""

from __future__ import annotations

import asyncio
import threading

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import inspect
from sqlalchemy.dialects import registry
from sqlalchemy.dialects.sqlite.pysqlite import SQLiteDialect_pysqlite
from sqlalchemy.pool import NullPool

import jobd.app as app_mod
from jobd.app import build_app

# Long enough for a thread hop on a loaded host; reaching it means the event
# never happened, not that the host was slow.
HANG_GUARD_S = 30

NEXT_JOB = {
    "host": "w1",
    "free_vram_gb": 0,
    "unregistered_vram_gb": 0,
    "free_ram_gb": 8,
    "idle_cpus": 4,
}


@pytest.fixture(autouse=True)
def _no_broker_env(monkeypatch):
    for var in ("JOBD_DB_POOL_SIZE", "JOBD_DB_MAX_OVERFLOW", "JOBD_LOGS_DIR", "JOBD_STATE_DIR"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def config(sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml):
    return {
        "projects_path": str(sample_projects_yaml),
        "profiles_path": str(sample_profiles_yaml),
        "classifier_path": str(sample_classifier_yaml),
    }


@pytest.fixture
def quiet_sweep(monkeypatch):
    """The sweep is not under test here: a no-op keeps its DB work out of the way."""
    monkeypatch.setattr(app_mod, "sweep_once", lambda *_a: None)


def _submit(client: TestClient) -> int:
    r = client.post("/submit", json={"project": "project-b", "cmd": ["true"], "cwd": "/tmp"})
    assert r.status_code == 200, r.text
    return r.json()["id"]


# -- a second lifespan of the same app ---------------------------------------


def test_a_second_lifespan_of_the_same_app_serves_long_polls(tmp_path, config, quiet_sweep):
    """Before the fix the second lifespan's long-poll was a 500:
    `RuntimeError: <asyncio.locks.Event ...> is bound to a different event loop`.
    """
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)
    poll = {**NEXT_JOB, "wait_s": 0.05}

    with TestClient(app) as client:
        # Nothing queued: the poll parks on the wake event until wait_s, which
        # binds that event to this lifespan's loop.
        r = client.post("/next-job", json=poll)
        assert (r.status_code, r.json()) == (200, None)

    with TestClient(app, raise_server_exceptions=False) as client:
        r = client.post("/next-job", json=poll)
        assert r.status_code == 200, r.text
        assert r.json() is None
        # Positive control: the second lifespan dispatches a queued job.
        job_id = _submit(client)
        r = client.post("/next-job", json=poll)
        assert r.status_code == 200, r.text
        assert r.json()["id"] == job_id


def test_a_wake_in_a_second_lifespan_reaches_a_parked_long_poll(
    tmp_path, config, quiet_sweep, monkeypatch
):
    """The wake path itself, not just the absence of a 500: with the recheck
    backstop pushed past the poll's own deadline, a parked poll gets the job only
    if the submit's wake reaches it.
    """
    import jobd.broker.routes.workers as workers_routes

    monkeypatch.setattr(workers_routes, "_LONGPOLL_RECHECK_S", 10 * HANG_GUARD_S)
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)

    with TestClient(app) as client:
        assert client.post("/next-job", json={**NEXT_JOB, "wait_s": 0.05}).json() is None

    with TestClient(app, raise_server_exceptions=False) as client:
        got: dict = {}

        def poll() -> None:
            r = client.post("/next-job", json={**NEXT_JOB, "wait_s": HANG_GUARD_S})
            got["status"], got["text"] = r.status_code, r.text
            got["body"] = r.json() if r.status_code == 200 else None

        poller = threading.Thread(target=poll)
        poller.start()
        job_id = _submit(client)
        poller.join(HANG_GUARD_S + 10)
        assert not poller.is_alive()
        # Either the poll's first attempt found the job, or the wake woke it:
        # a lost wake would return null at the deadline instead.
        assert got["status"] == 200, got
        assert got["body"] is not None and got["body"]["id"] == job_id


# -- the sweep loop ends with the serve, however the serve ends ----------------


def _sweep_tasks() -> list[asyncio.Task]:
    return [
        t
        for t in asyncio.all_tasks()
        if getattr(t.get_coro(), "__qualname__", "").endswith("._sweep_loop")
    ]


def test_a_serve_that_fails_stops_the_sweep_loop(tmp_path, config, quiet_sweep):
    """Before the fix the sweep task was still pending, uncancelled, after the
    lifespan context exited with the serve's exception.
    """
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)

    async def serve(fail: bool) -> tuple[list[asyncio.Task], list[str]]:
        try:
            async with app.router.lifespan_context(app):
                await asyncio.sleep(0)
                running = [t for t in _sweep_tasks() if not t.done()]
                if fail:
                    raise RuntimeError("serve failed")
        except RuntimeError as e:
            assert str(e) == "serve failed"
        # No yield to the loop between the exit and this read; repr now, since
        # asyncio.run cancels whatever is left once this returns.
        return running, [repr(t) for t in running if not t.cancelled()]

    running, left = asyncio.run(serve(fail=True))
    assert len(running) == 1, "the lifespan started no sweep loop"
    assert left == [], "a failed serve left the sweep loop running"

    # Positive control: a clean shutdown ends it too, by the time it returns.
    running, left = asyncio.run(serve(fail=False))
    assert len(running) == 1
    assert left == []


# -- every connection must see the one database --------------------------------


@pytest.mark.parametrize(
    "db_url",
    [
        "sqlite:///file::memory:?uri=true",
        "sqlite:///file:?uri=true",  # an empty URI path: a private temporary database
        # memdb shares a database in-process only under a name that starts with
        # "/" (SQLite's memdb VFS docs); this one does not, so it is private.
        "sqlite:///file:jobd.db?vfs=memdb&uri=true",
    ],
)
def test_a_database_each_connection_has_its_own_copy_of_is_refused(
    tmp_path, config, quiet_sweep, db_url
):
    """Before the fix these built a broker; a second open connection (a request
    beside a sweep) then failed with `no such table: jobs`.
    """
    with pytest.raises(ValueError) as refused:
        build_app(db_url=db_url, logs_path=tmp_path / "logs", **config)
    assert str(refused.value) == (
        f"{db_url!r} gives each connection a database of its own (an in-memory or "
        "temporary SQLite database), which jobd cannot keep its jobs in. "
        "Point JOBD_DB_URL at a file, e.g. sqlite:///$HOME/.local/share/jobd/jobd.db, "
        "or unset it for the default."
    )


def test_a_file_uri_database_serves_from_every_connection(tmp_path, config, quiet_sweep):
    """Positive control for the refusal above: a URI naming a file is shared by
    every connection, and the broker built on it serves.
    """
    db_url = f"sqlite:///file:{tmp_path}/jobd.db?uri=true"
    app = build_app(db_url=db_url, logs_path=tmp_path / "logs", **config)

    engine = app.state.engine
    with engine.connect() as first, engine.connect() as second:
        assert inspect(first).has_table("jobs") and inspect(second).has_table("jobs")
    assert (tmp_path / "jobd.db").is_file()
    job_id = _submit(TestClient(app))
    assert TestClient(app).get(f"/jobs/{job_id}").json()["state"] == "queued"


def test_a_memdb_database_under_a_slash_name_is_shared_and_serves(tmp_path, config, quiet_sweep):
    """Positive control for the memdb case above: under a name starting with "/",
    SQLite's memdb VFS gives every connection in the process the same in-memory
    database, so the check must let it through (review of #316 asked for this
    oracle to be the real VFS, not a belief about it).
    """
    import sqlite3

    name = f"/jobd-{tmp_path.name}"  # unique per test: memdb names are process-wide
    # The oracle, straight from SQLite: a second raw connection sees the first's table.
    a = sqlite3.connect(f"file:{name}?vfs=memdb", uri=True)
    try:
        a.execute("CREATE TABLE probe (x)")
        b = sqlite3.connect(f"file:{name}?vfs=memdb", uri=True)
        assert b.execute("SELECT name FROM sqlite_master").fetchall() == [("probe",)]
        b.close()
        a.execute("DROP TABLE probe")
    finally:
        a.close()

    app = build_app(
        db_url=f"sqlite:///file:{name}?vfs=memdb&uri=true", logs_path=tmp_path / "logs", **config
    )
    try:
        engine = app.state.engine
        with engine.connect() as first, engine.connect() as second:
            assert inspect(first).has_table("jobs") and inspect(second).has_table("jobs")
        job_id = _submit(TestClient(app))
        assert TestClient(app).get(f"/jobs/{job_id}").json()["state"] == "queued"
    finally:
        engine.dispose()


class _NotSqliteDialect(SQLiteDialect_pysqlite):
    """A backend that is not SQLite by name, kept on a real SQLite file.

    No client-server database runs in this harness, so the dialect is renamed
    instead: build_app's SQLite-only branches key on the name, and every query
    still runs on a real database.
    """

    name = "jobdnotsqlite"
    supports_statement_cache = True


registry.register("jobdnotsqlite", __name__, "_NotSqliteDialect")


def test_the_shared_database_check_runs_on_sqlite_only(tmp_path, config, quiet_sweep, monkeypatch):
    """Review of #316: on a client-server backend every connection sees the one
    server-side database, so the check can never refuse there; it only opened a
    second, unpooled engine on every start. It now runs only on SQLite.

    Seen failing before the gate: the renamed backend made a second, NullPool
    `create_engine` call.
    """
    real = app_mod.create_engine
    calls: list[dict] = []

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(app_mod, "create_engine", spy)

    app = build_app(
        db_url=f"jobdnotsqlite:///{tmp_path}/other.db", logs_path=tmp_path / "l1", **config
    )
    assert app.state.engine.dialect.name == "jobdnotsqlite"
    assert [kw.get("poolclass") for kw in calls] == [None], "a probe engine was opened"
    # ...and the broker on that backend serves.
    job_id = _submit(TestClient(app))
    assert TestClient(app).get(f"/jobs/{job_id}").json()["state"] == "queued"
    app.state.engine.dispose()

    # Positive control: on SQLite the probe engine is opened, and still refuses.
    calls.clear()
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "l2", **config)
    assert [kw.get("poolclass") for kw in calls] == [None, NullPool]
    app.state.engine.dispose()
    with pytest.raises(ValueError, match="gives each connection a database of its own"):
        build_app(db_url="sqlite:///file::memory:?uri=true", logs_path=tmp_path / "l3", **config)


def test_the_shared_database_check_fits_in_a_pool_of_one(tmp_path, config, monkeypatch):
    """A pool of one connection and no overflow is a valid (if slow) setting.

    A check that held one pooled connection while opening a second would wait
    out the pool timeout and stop the broker with sqlalchemy's TimeoutError
    (seen failing that way on a draft of the fix; the timeout is cut to 2s here
    so a regression fails fast instead of after the default 30s).
    """
    real = app_mod.create_engine
    monkeypatch.setattr(
        app_mod,
        "create_engine",
        lambda *a, **kw: real(*a, **({"pool_timeout": 2} if "pool_size" in kw else {}), **kw),
    )
    monkeypatch.setenv("JOBD_DB_POOL_SIZE", "1")
    monkeypatch.setenv("JOBD_DB_MAX_OVERFLOW", "0")
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)

    assert (app.state.engine.pool.size(), app.state.engine.pool._max_overflow) == (1, 0)
    job_id = _submit(TestClient(app))
    assert TestClient(app).get(f"/jobs/{job_id}").json()["state"] == "queued"
    # The refusal still holds under the same pool.
    with pytest.raises(ValueError, match="gives each connection a database of its own"):
        build_app(db_url="sqlite:///file::memory:?uri=true", logs_path=tmp_path / "l2", **config)


# -- the pool knobs --------------------------------------------------------------


@pytest.mark.parametrize("var", ["JOBD_DB_POOL_SIZE", "JOBD_DB_MAX_OVERFLOW"])
@pytest.mark.parametrize("value", ["abc", "20.0", "4k"])
def test_a_pool_knob_that_is_not_a_whole_number_is_refused_by_name(
    tmp_path, config, monkeypatch, var, value
):
    """Before the fix: `invalid literal for int() with base 10: 'abc'`."""
    monkeypatch.setenv(var, value)
    with pytest.raises(ValueError) as refused:
        build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)
    assert str(refused.value).startswith(f"{var}={value!r} is not a whole number")
    # Refused before the database is touched.
    assert not (tmp_path / "jobd.db").exists()

    # Positive control: a whole number, with the spaces an env file leaves, sizes the pool.
    monkeypatch.setenv(var, " 9 ")
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)
    pool = app.state.engine.pool
    assert (pool.size(), pool._max_overflow) == ((9, 60) if var == "JOBD_DB_POOL_SIZE" else (20, 9))


@pytest.mark.parametrize("blank", ["", "  "])
def test_a_blank_pool_knob_means_its_default(tmp_path, config, monkeypatch, blank):
    """Before the fix: `invalid literal for int() with base 10: ''`."""
    monkeypatch.setenv("JOBD_DB_POOL_SIZE", blank)
    monkeypatch.setenv("JOBD_DB_MAX_OVERFLOW", blank)
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)
    pool = app.state.engine.pool
    assert (pool.size(), pool._max_overflow) == (20, 60)
