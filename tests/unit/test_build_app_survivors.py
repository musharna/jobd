"""What `build_app` wires: the app's own settings, the engine and its pool,
the SQLite pragmas, the logs and overrides locations, the shared state, the
test seams, the sweep loop its lifespan runs, and the long-poll wake.

Every other test reaches `build_app` through the routes, with the same kind
of arguments (an explicit `logs_path`, a file database, no pool variables, no
overrides path), and none watches the sweep loop its lifespan starts. So the
nightly mutation run (#189) left 57 of its mutants alive: the background sweep
could stop looping, sleep a different interval or log a different line; the
pool sizes could ignore their environment variables; the `JOBD_LOGS_DIR` and
`./logs` fallbacks, the overrides file's name and the WAL pragmas could all
change, and no test noticed. Here each one is compared exactly.

Unit tests only: the broker runs in-process, `sweep_once` and the other sweeper
entry points are recorders where a test is about what `build_app` hands them,
and no worker, systemd scope or GPU process is started.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.pool import NullPool, QueuePool

import jobd.app as app_mod
from jobd import __version__
from jobd.app import build_app
from jobd.broker.constants import SWEEP_INTERVAL_SECONDS
from jobd.config import load_classifier_rules, load_profiles
from jobd.db import Job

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
    """The variables `build_app` reads, unset unless a test sets them."""
    for var in ("JOBD_DB_POOL_SIZE", "JOBD_DB_MAX_OVERFLOW", "JOBD_LOGS_DIR", "JOBD_STATE_DIR"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def config(sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml):
    """The three config paths, as the strings `main.run()` passes."""
    return {
        "projects_path": str(sample_projects_yaml),
        "profiles_path": str(sample_profiles_yaml),
        "classifier_path": str(sample_classifier_yaml),
    }


def _submit(client: TestClient) -> int:
    r = client.post("/submit", json={"project": "project-b", "cmd": ["true"], "cwd": "/tmp"})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _jobd_records(caplog) -> list[tuple[str, int, str]]:
    return [(r.name, r.levelno, r.getMessage()) for r in caplog.records if r.name == "jobd"]


class _Recorder:
    """Stands in for one sweeper entry point; records each call's arguments."""

    def __init__(self, returns=None, raises: list[BaseException] | None = None):
        self.calls: list[tuple] = []
        self.returns = returns
        self.raises = list(raises or [])

    def __call__(self, *args):
        self.calls.append(args)
        if self.raises:
            raise self.raises.pop(0)
        return self.returns


class _LoopSpy:
    """The running loop, with each `call_soon_threadsafe` recorded.

    Each scheduled callback is wrapped so the test thread can wait until the
    loop has run it, instead of sleeping for a guess.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop
        self.scheduled: list = []
        self.ran: queue.Queue = queue.Queue()

    def call_soon_threadsafe(self, callback, *args):
        self.scheduled.append(callback)

        def run():
            try:
                callback(*args)
            finally:
                self.ran.put(callback)

        return self._loop.call_soon_threadsafe(run)

    def __getattr__(self, name):
        return getattr(self._loop, name)


class _AsyncioSpy:
    """The `asyncio` module as `jobd.app` alone sees it.

    Records the events it makes, the functions sent to a thread and the
    sleeps; hands out a `_LoopSpy` for the running loop; and parks the sweep
    loop on its `park_after`-th sleep until the lifespan cancels it.
    """

    def __init__(self, park_after: int = 1):
        self.events: list[asyncio.Event] = []
        self.to_thread_funcs: list = []
        self.sleeps: list = []
        self.loop_spy: _LoopSpy | None = None
        self.park_after = park_after
        self.parked = threading.Event()
        self.park_cancelled = threading.Event()

    def __getattr__(self, name):
        return getattr(asyncio, name)

    def Event(self) -> asyncio.Event:  # noqa: N802 - mirrors asyncio.Event
        ev = asyncio.Event()
        self.events.append(ev)
        return ev

    def to_thread(self, func, /, *args, **kwargs):
        self.to_thread_funcs.append(func)
        return asyncio.to_thread(func, *args, **kwargs)

    async def sleep(self, delay):
        self.sleeps.append(delay)
        if len(self.sleeps) < self.park_after:
            await asyncio.sleep(0)
            return
        self.parked.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.park_cancelled.set()
            raise

    def get_running_loop(self):
        self.loop_spy = _LoopSpy(asyncio.get_running_loop())
        return self.loop_spy


# -- the FastAPI object ------------------------------------------------------


def test_the_app_names_itself_jobd_at_this_version_and_serves_no_docs(tmp_path, config):
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)

    # The schema the app describes itself with (tests/route_table.py reads it).
    assert app.openapi()["info"] == {"title": "jobd", "version": __version__}
    # Each switch is off on its own: turning the schema back on must not
    # bring the interactive pages with it.
    assert (app.docs_url, app.redoc_url, app.openapi_url) == (None, None, None)
    client = TestClient(app)
    assert [client.get(p).status_code for p in ("/docs", "/redoc", "/openapi.json")] == [404] * 3
    assert client.get("/health").json() == {"status": "ok", "version": __version__}


# -- the engine ----------------------------------------------------------------


@pytest.fixture
def engine_calls(monkeypatch):
    """Every `create_engine` call `build_app` makes, passed through to the real one."""
    real = app_mod.create_engine
    calls: list[tuple[tuple, dict, object]] = []

    def spy(*args, **kwargs):
        engine = real(*args, **kwargs)
        calls.append((args, kwargs, engine))
        return engine

    monkeypatch.setattr(app_mod, "create_engine", spy)
    return calls


def test_a_file_database_gets_a_pool_sized_for_both_thread_pools(tmp_path, config, engine_calls):
    db_url = f"sqlite:///{tmp_path}/jobd.db"
    app = build_app(db_url=db_url, logs_path=tmp_path / "logs", **config)

    [(args, kwargs, engine), probe] = engine_calls
    assert (args, kwargs) == ((db_url,), {"future": True, "pool_size": 20, "max_overflow": 60})
    # The second is the shared-database check's own unpooled engine, on the same URL.
    assert probe[:2] == ((engine.url,), {"poolclass": NullPool})
    assert app.state.engine is engine
    assert isinstance(engine.pool, QueuePool)
    assert engine.pool.size() == 20
    assert app.state.SessionLocal.kw["bind"] is engine


def test_the_pool_size_and_overflow_follow_their_environment_variables(
    tmp_path, config, engine_calls, monkeypatch
):
    monkeypatch.setenv("JOBD_DB_POOL_SIZE", "7")
    monkeypatch.setenv("JOBD_DB_MAX_OVERFLOW", "3")
    db_url = f"sqlite:///{tmp_path}/jobd.db"
    app = build_app(db_url=db_url, logs_path=tmp_path / "logs", **config)

    [(args, kwargs, engine), _probe] = engine_calls
    assert (args, kwargs) == ((db_url,), {"future": True, "pool_size": 7, "max_overflow": 3})
    assert app.state.engine.pool.size() == 7


@pytest.mark.parametrize(
    "db_url",
    ["sqlite://", "sqlite:///", "sqlite:///:memory:", "sqlite:///file:jobd?mode=memory&uri=true"],
)
def test_an_in_memory_database_is_refused_and_a_file_database_serves(tmp_path, config, db_url):
    # SQLAlchemy gives each thread its own in-memory database, so ":memory:"
    # built a broker whose every request failed with "no such table", and the
    # other spellings died on the pool arguments with a TypeError.
    with pytest.raises(ValueError) as refused:
        build_app(db_url=db_url, logs_path=tmp_path / "logs", **config)
    assert str(refused.value) == (
        f"{db_url!r} is an in-memory SQLite database, which jobd cannot keep its jobs in. "
        "Point JOBD_DB_URL at a file, e.g. sqlite:///$HOME/.local/share/jobd/jobd.db, "
        "or unset it for the default."
    )

    # A file database, read from the request threads, holds what was sent.
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)
    client = TestClient(app)
    job_id = _submit(client)
    assert client.get(f"/jobs/{job_id}").json()["state"] == "queued"


def test_every_sqlite_connection_runs_in_wal_with_a_busy_timeout(tmp_path, config):
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)

    with app.state.engine.connect() as conn:
        pragmas = [
            conn.exec_driver_sql(f"PRAGMA {name}").scalar()
            for name in ("journal_mode", "synchronous", "busy_timeout")
        ]
    # synchronous=NORMAL reads back as 1.
    assert pragmas == ["wal", 1, 5000]


def test_objects_stay_readable_after_their_session_commits_and_closes(tmp_path, config):
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)
    job_id = _submit(TestClient(app))

    with app.state.SessionLocal() as session:
        assert session.expire_on_commit is False
        job = session.get(Job, job_id)
        job.priority = 7
        session.commit()
    # Expired on commit, this read would need the closed session and raise.
    assert (job.id, job.priority) == (job_id, 7)


# -- the logs directory ----------------------------------------------------


def test_the_logs_dir_is_made_with_its_parents_and_may_already_exist(tmp_path, config):
    logs = tmp_path / "a" / "b" / "logs"
    first = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=logs, **config)
    assert logs.is_dir()
    # A restart finds the directory in place.
    second = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=logs, **config)
    assert first.state.shared["logs_dir"] == second.state.shared["logs_dir"] == logs


def test_without_a_logs_path_the_logs_dir_is_JOBD_LOGS_DIR(tmp_path, config, monkeypatch):
    env_logs = tmp_path / "from-env" / "logs"
    monkeypatch.setenv("JOBD_LOGS_DIR", str(env_logs))
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", **config)

    assert app.state.shared["logs_dir"] == env_logs
    assert env_logs.is_dir()
    # The job events go there.
    _submit(TestClient(app))
    assert "job_submitted" in (env_logs / "events.jsonl").read_text()


def test_without_a_logs_path_or_JOBD_LOGS_DIR_the_logs_dir_is_logs_in_the_cwd(
    tmp_path, config, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", **config)

    assert app.state.shared["logs_dir"] == Path("logs")
    assert (tmp_path / "logs").is_dir()


# -- the shared state and the overrides file -------------------------------


def test_the_state_holds_each_config_and_where_it_came_from(tmp_path, config):
    # The overlay sits next to the database, where `job projects set` writes it.
    (tmp_path / "project-priorities.yaml").write_text("priorities:\n  project-b: 91\n")
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)
    state = app.state.shared

    assert list(state) == [
        "projects",
        "base_priorities",
        "profiles",
        "classifier",
        "paths",
        "logs_dir",
        "dispatch_skip_state",
    ]
    assert {name: p.priority for name, p in state["projects"].items()} == {
        "project-b": 91,
        "project-a": 55,
        "_default": 40,
    }
    assert state["base_priorities"] == {"project-b": 80, "project-a": 55, "_default": 40}
    assert sorted(state["profiles"]) == ["gpu-heavy", "small"]
    assert state["profiles"] == load_profiles(config["profiles_path"])
    assert [rule.id for rule in state["classifier"]] == ["sdxl-lora-train"]
    assert state["classifier"] == load_classifier_rules(config["classifier_path"])
    assert state["paths"] == {
        "projects": Path(config["projects_path"]),
        "profiles": Path(config["profiles_path"]),
        "classifier": Path(config["classifier_path"]),
        "project_overrides": tmp_path / "project-priorities.yaml",
    }
    assert state["logs_dir"] == tmp_path / "logs"
    assert state["dispatch_skip_state"] == {}
    assert TestClient(app).get("/projects").json()["project-b"]["priority"] == 91


def test_an_explicit_overrides_path_replaces_the_one_next_to_the_database(tmp_path, config):
    (tmp_path / "project-priorities.yaml").write_text("priorities:\n  project-b: 91\n")
    explicit = tmp_path / "elsewhere" / "overlay.yaml"
    explicit.parent.mkdir()
    explicit.write_text("priorities:\n  project-a: 12\n")
    app = build_app(
        db_url=f"sqlite:///{tmp_path}/jobd.db",
        logs_path=tmp_path / "logs",
        project_overrides_path=str(explicit),
        **config,
    )
    state = app.state.shared

    assert state["paths"]["project_overrides"] == explicit
    # The explicit overlay applies; the one next to the database does not.
    assert {name: p.priority for name, p in state["projects"].items()} == {
        "project-b": 80,
        "project-a": 12,
        "_default": 40,
    }


def test_a_database_in_the_working_directory_keeps_its_overrides_in_the_logs_dir(
    tmp_path, config, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "project-priorities.yaml").write_text("priorities:\n  project-b: 33\n")
    app = build_app(db_url="sqlite:///jobd.db", logs_path=logs, **config)

    assert (tmp_path / "jobd.db").is_file()
    assert app.state.shared["paths"]["project_overrides"] == logs / "project-priorities.yaml"
    assert app.state.shared["projects"]["project-b"].priority == 33


# -- the test seams ----------------------------------------------------------


@pytest.mark.parametrize(
    ("seam", "returns"),
    [("prune_old_jobs", 3), ("scrub_terminal_env", 4), ("warn_version_drift", 5)],
)
def test_each_retention_seam_hands_on_this_apps_session_logs_dir_and_clock(
    tmp_path, config, monkeypatch, seam, returns
):
    recorder = _Recorder(returns=returns)
    monkeypatch.setattr(app_mod, seam, recorder)
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)
    now = object()

    assert getattr(app.state, seam)(now) == returns
    assert getattr(app.state, seam)() == returns
    assert recorder.calls == [
        (app.state.SessionLocal, tmp_path / "logs", now),
        (app.state.SessionLocal, tmp_path / "logs", None),
    ]


def test_the_sweep_seam_hands_on_this_apps_session_logs_dir_and_wake(tmp_path, config, monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(app_mod, "sweep_once", recorder)
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)

    assert app.state.sweep_once() is None
    app.state.sweep_once()
    [(session_local, logs_dir, wake), second] = recorder.calls
    assert (session_local, logs_dir) == (app.state.SessionLocal, tmp_path / "logs")
    assert second == (session_local, logs_dir, wake)
    # The wake it hands on is a no-op until a loop exists (no waiter is parked).
    assert wake() is None


# -- the lifespan's sweep loop ------------------------------------------------


def test_the_lifespan_sweeps_every_interval_and_logs_a_failed_sweep(
    tmp_path, config, monkeypatch, caplog
):
    sweeps = _Recorder(raises=[RuntimeError("boom")])
    monkeypatch.setattr(app_mod, "sweep_once", sweeps)
    spy = _AsyncioSpy(park_after=2)
    monkeypatch.setattr(app_mod, "asyncio", spy)
    app = build_app(db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config)

    with caplog.at_level(logging.WARNING, logger="jobd"), TestClient(app):
        assert spy.parked.wait(HANG_GUARD_S), f"the sweep loop never slept twice: {spy.sleeps}"
        # The first sweep raised and the loop went on to a second.
        assert len(sweeps.calls) == 2
        assert _jobd_records(caplog) == [("jobd", logging.WARNING, "sweeper error: boom")]
        # ...with its traceback, not str(e) alone.
        [record] = [r for r in caplog.records if r.name == "jobd"]
        assert record.exc_info is not None and record.exc_info[0] is RuntimeError
    assert spy.park_cancelled.is_set(), "shutdown left the sweep loop running"

    # Each pass runs the app's own sweep seam in a thread, then sleeps the interval.
    assert spy.to_thread_funcs == [app.state.sweep_once, app.state.sweep_once]
    assert spy.sleeps == [SWEEP_INTERVAL_SECONDS, SWEEP_INTERVAL_SECONDS]
    [first, second] = sweeps.calls
    assert first == second
    assert first[:2] == (app.state.SessionLocal, tmp_path / "logs")


# -- the long-poll wake -------------------------------------------------------


def _wake_of(app_builder, monkeypatch):
    """Build an app and return it with the wake its sweep seam hands on."""
    recorder = _Recorder()
    monkeypatch.setattr(app_mod, "sweep_once", recorder)
    app = app_builder()
    app.state.sweep_once()
    return app, recorder.calls[0][2]


def test_each_wake_sets_the_event_waiters_hold_and_swaps_in_a_fresh_one(
    tmp_path, config, monkeypatch
):
    spy = _AsyncioSpy(park_after=1)
    monkeypatch.setattr(app_mod, "asyncio", spy)
    app, wake = _wake_of(
        lambda: build_app(
            db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config
        ),
        monkeypatch,
    )
    [initial] = spy.events

    # No loop yet, so no waiter can be parked: nothing is scheduled.
    assert wake() is None
    assert spy.events == [initial] and not initial.is_set()

    with TestClient(app):
        assert spy.parked.wait(HANG_GUARD_S)
        # The lifespan starts its serve on an event of its own (an earlier
        # serve's may be bound to that serve's loop).
        assert spy.events[0] is initial and len(spy.events) == 2
        loop = spy.loop_spy
        for n in (1, 2):
            assert wake() is None
            ran = loop.ran.get(timeout=HANG_GUARD_S)
            assert len(loop.scheduled) == n and loop.scheduled[-1] is ran
            # The event a waiter captured is set, and a fresh one replaced it.
            assert len(spy.events) == n + 2
            assert [ev.is_set() for ev in spy.events[1:]] == [True] * n + [False]
        assert not initial.is_set()


def test_a_wake_after_the_loop_closed_is_dropped_and_a_submit_still_succeeds(
    tmp_path, config, monkeypatch
):
    app, wake = _wake_of(
        lambda: build_app(
            db_url=f"sqlite:///{tmp_path}/jobd.db", logs_path=tmp_path / "logs", **config
        ),
        monkeypatch,
    )
    client = TestClient(app)
    # Without the lifespan, a /next-job records its own request's loop, which
    # is closed once the request returns: what a wake meets during shutdown.
    assert client.post("/next-job", json=NEXT_JOB).json() is None

    assert wake() is None
    job_id = _submit(client)
    assert client.post("/next-job", json=NEXT_JOB).json()["id"] == job_id
