"""FastAPI application factory for jobd.

Wiring only: engine/session setup, config load, auth install, the sweep
loop, the /next-job long-poll wake plumbing, and test seams. The endpoint
closures live in ``jobd.broker.routes.*`` (Stage 3 of the 2026-07-02 split,
landed 2026-07-15): each module's ``build_router(deps)`` unpacks BrokerDeps
into the same local names the closures always captured, so their bodies moved
out of here verbatim. Test seams that used to be patched on ``jobd.app``
(``_cas_state``, ``WAIT_STREAM_CHUNK_BYTES``) are patched on the routes module
that resolves them now — same precedent as the submit-service split.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from pathlib import Path

from fastapi import Depends, FastAPI
from sqlalchemy import create_engine, event, inspect
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import NullPool

from jobd import __version__
from jobd.auth import install_tailnet_acl, install_token_gate, require_token
from jobd.broker.constants import (
    AUTO_PREEMPT_MIN_RUNTIME_SECONDS,  # noqa: F401  # re-exported: tests read jobd.app.AUTO_PREEMPT_MIN_RUNTIME_SECONDS
    SWEEP_INTERVAL_SECONDS,
)
from jobd.broker.context import BrokerDeps, BrokerState
from jobd.broker.routes.config import build_router as build_config_router
from jobd.broker.routes.events import build_router as build_events_router
from jobd.broker.routes.jobs import build_router as build_jobs_router
from jobd.broker.routes.probes import build_router as build_probes_router
from jobd.broker.routes.workers import build_router as build_workers_router
from jobd.broker.sweeper import (
    check_env,
    prune_old_jobs,
    scrub_terminal_env,
    sweep_once,
    warn_version_drift,
)
from jobd.config import (
    load_classifier_rules,
    load_effective_projects,
    load_profiles,
)
from jobd.db import init_db, migrate
from jobd.envnum import env_number
from jobd.metrics import build_metrics_app

log = logging.getLogger("jobd")


def _state_dir_for(db_url: str, logs_dir: Path) -> Path:
    """Directory for MUTABLE broker state (the runtime priority overlay).

    Prefer $JOBD_STATE_DIR; else the directory of a file-backed SQLite DB (the
    ./data mount — writable by design, and already covered by the DB backup);
    else fall back to logs_dir (also writable). NEVER the config dir, which is
    git-owned and bind-mounted read-only — writing there is exactly the bug this
    split fixes (audit 2026-07-12).
    """
    env_dir = os.environ.get("JOBD_STATE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    prefix = "sqlite:///"
    if db_url.startswith(prefix) and ":memory:" not in db_url:
        parent = Path(db_url[len(prefix) :]).parent
        if str(parent) not in ("", "."):
            return parent
    return logs_dir


# The one way out of either refusal below, kept in one place so the two
# messages for one contract cannot drift apart.
_POINT_AT_A_FILE = (
    "which jobd cannot keep its jobs in. "
    "Point JOBD_DB_URL at a file, e.g. sqlite:///$HOME/.local/share/jobd/jobd.db, "
    "or unset it for the default."
)


def _refuse_a_database_per_connection(engine, db_url: str) -> None:
    """Refuse a SQLite database that a second connection of the pool does not share.

    SQLite only (build_app gates the call): a client-server backend serves
    every connection the same database.

    The URL test in build_app refuses the in-memory spellings SQLAlchemy
    itself recognises, but SQLite's URI filenames have more ways to give each
    connection a database of its own that SQLAlchemy takes for a file and
    pools (`file::memory:`, an empty path, a `memdb` VFS name without a leading
    `/`; a `memdb` name that starts with `/` IS shared in-process, and passes).
    The tables
    init_db just made are then missing from every connection after the first,
    and the broker fails with "no such table" whenever two are open at once.
    Ask the database itself: look for those tables from a connection opened
    outside the pool (NullPool), so the check needs no pool capacity — a pool
    of one with no overflow is a valid setting — while the pool keeps open the
    connection init_db used.
    """
    probe = create_engine(engine.url, poolclass=NullPool)
    try:
        with probe.connect() as fresh:
            shared = inspect(fresh).has_table("jobs")
    finally:
        probe.dispose()
    if not shared:
        engine.dispose()
        raise ValueError(
            f"{db_url!r} gives each connection a database of its own (an in-memory or "
            f"temporary SQLite database), {_POINT_AT_A_FILE}"
        )


def _ensure_logs_dir(logs_path: Path | str | None) -> Path:
    """The job-log directory, created, or a one-line exit naming where it came from.

    `logs_path` when given, else $JOBD_LOGS_DIR, else ./logs relative to the
    working directory, which under a unit with no WorkingDirectory is `/`. A
    directory that cannot be made is reported with its absolute path and the
    setting to change, as main.ensure_sqlite_parent reports the database's.
    """
    logs_dir = Path(logs_path) if logs_path else Path(os.environ.get("JOBD_LOGS_DIR", "./logs"))
    try:
        logs_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        fix = (
            "Pass build_app a writable logs_path."
            if logs_path
            else "Set JOBD_LOGS_DIR to a writable directory, e.g.\n"
            "    JOBD_LOGS_DIR=$HOME/.local/share/jobd/logs jobd"
        )
        raise SystemExit(
            f"jobd: cannot create the job-log directory {logs_dir.absolute()} "
            f"({exc.strerror or exc}).\n  {fix}"
        ) from exc
    return logs_dir


def build_app(
    db_url: str,
    projects_path: Path | str,
    profiles_path: Path | str,
    classifier_path: Path | str,
    logs_path: Path | str | None = None,
    project_overrides_path: Path | str | None = None,
) -> FastAPI:
    # A sweep knob set to something that is not a number stops the broker here,
    # naming it, instead of failing every sweep pass (or, before, silently
    # reading as its default).
    check_env()

    # Long-poll plumbing (see _wake_dispatchers below). Defined up here so both
    # lifespan and the sweep can reach the loop handle.
    _loop_holder: list[asyncio.AbstractEventLoop | None] = [None]
    _wake_holder: list[asyncio.Event] = [asyncio.Event()]

    async def _sweep_loop():
        while True:
            # Run the (blocking, SQLite-touching) sweep off the event loop so
            # it can't freeze every async endpoint for the sweep's duration —
            # incl. the up-to-5s busy_timeout stalls (M5).
            sweep_pass = asyncio.ensure_future(asyncio.to_thread(_sweep_once))
            try:
                await asyncio.shield(sweep_pass)
            except asyncio.CancelledError:
                # Cancelling cannot stop the thread. Left running, the pass
                # returned its pooled connection after lifespan's dispose, and
                # that connection stayed open: let the pass finish first.
                await asyncio.wait([sweep_pass])
                if not sweep_pass.cancelled() and (e := sweep_pass.exception()) is not None:
                    log.warning("sweeper error: %s", e, exc_info=e)
                raise
            except Exception as e:
                # One failed pass must not end the sweep for the broker's
                # lifetime (the next pass retries), but say what failed, whole.
                log.warning("sweeper error: %s", e, exc_info=True)
            await asyncio.sleep(SWEEP_INTERVAL_SECONDS)

    @asynccontextmanager
    async def lifespan(app):
        _loop_holder[0] = asyncio.get_running_loop()
        # A fresh wake event per serve: an asyncio.Event binds to the loop of
        # the first waiter that parks on it, so the one a long-poll parked on in
        # an earlier lifespan of this app (another loop, now closed) would make
        # every /next-job of this one a 500 ("bound to a different event loop").
        _wake_holder[0] = asyncio.Event()
        task = asyncio.create_task(_sweep_loop())
        try:
            yield
        finally:
            # In `finally`: a serve that fails is thrown in at the `yield`, and
            # must stop the sweep as a clean shutdown does. Waited for, so the
            # loop is not left running past the lifespan (asyncio.wait does not
            # raise the task's CancelledError; it does raise our own).
            try:
                task.cancel()
                await asyncio.wait([task])
            finally:
                # Close the pooled connections (db, -wal, -shm fds) this serve
                # opened. The engine stays usable: a later serve of this app
                # opens new ones on demand.
                engine.dispose()

    app = FastAPI(
        title="jobd",
        version=__version__,
        lifespan=lifespan,
        dependencies=[Depends(require_token)],
        # LOW-sec (audit 2026-07-10): the interactive docs + schema routes are
        # Starlette-mounted and bypass the app-level require_token dependency, so
        # a tokenless tailnet peer can enumerate the whole API surface at /docs,
        # /redoc, /openapi.json (live-proven 200 vs 401 on authed routes).
        # Disable them — jobd is a machine API, not a browsable service.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    # Order matters: the middleware added last runs first. The token gate goes in
    # first so the source-IP ACL wraps it; both answer from the headers alone, so a
    # refused caller's body is never read (FastAPI reads it before dependencies run).
    install_token_gate(app)
    install_tailnet_acl(app)

    # Connection pool (audit 2026-07-12): SQLAlchemy's QueuePool defaults to
    # pool_size=5 + max_overflow=10 = 15 connections — but TWO threadpools feed
    # this engine, and both open sessions: anyio's (40 tokens; every sync
    # endpoint) and asyncio.to_thread's executor (min(32, cpu+4); the /next-job
    # dispatch scan). Past 15 concurrent DB-touching requests the surplus threads
    # block on pool checkout for up to pool_timeout (30s) — a hard cliff reached
    # exactly when the dispatch fan-out wakes every parked worker at once. Size
    # the pool above both ceilings.
    #
    # An in-memory SQLite database cannot be served: SQLAlchemy gives each
    # thread a connection, and so a database, of its own (SingletonThreadPool,
    # which takes neither pool argument), and the tables init_db creates here
    # are missing from every request thread's. Refuse the URLs SQLAlchemy
    # gives that pool, by its own test (pysqlite's _is_url_file_db).
    url = make_url(db_url)
    if url.get_backend_name() == "sqlite" and (
        not url.database or url.database == ":memory:" or url.query.get("mode") == "memory"
    ):
        raise ValueError(f"{db_url!r} is an in-memory SQLite database, {_POINT_AT_A_FILE}")
    # Read like every other numeric JOBD_* knob: blank means the default, and a
    # value that is not a whole number is refused naming the variable, before
    # the database is touched.
    engine = create_engine(
        db_url,
        future=True,
        pool_size=env_number("JOBD_DB_POOL_SIZE", 20, int),
        max_overflow=env_number("JOBD_DB_MAX_OVERFLOW", 60, int),
    )
    # Before init_db opens the database, so a log dir that cannot be made
    # leaves no pooled connection behind.
    logs_dir = _ensure_logs_dir(logs_path)

    # SQLite tuning: WAL lets the broker's readers (CLI/MCP polls, ETA queries)
    # proceed concurrently with worker writes instead of blocking on a single
    # global lock; busy_timeout makes a contended write wait up to 5s rather
    # than raising SQLITE_BUSY immediately; synchronous=NORMAL is the safe WAL
    # companion (durable across app crashes, only at risk on OS/power loss).
    # Applied per-connection (idempotent) and only for SQLite backends.
    if engine.dialect.name == "sqlite":

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_conn, _conn_record):  # pragma: no cover - driver cb
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA busy_timeout=5000")
            cur.close()

    init_db(engine)
    migrate(engine)
    # SQLite only, as the pragmas above: on a client-server backend every
    # connection sees the one server-side database, so the check could never
    # refuse and would only open a second engine on every start.
    if engine.dialect.name == "sqlite":
        _refuse_a_database_per_connection(engine, db_url)
    SessionLocal = sessionmaker(engine, expire_on_commit=False)

    # Config ownership split (audit 2026-07-12): projects.yaml is the git-owned,
    # read-only baseline; runtime priority changes land in a writable overlay
    # next to the DB. See jobd.config.load_effective_projects.
    overrides_path = (
        Path(project_overrides_path)
        if project_overrides_path is not None
        else _state_dir_for(db_url, logs_dir) / "project-priorities.yaml"
    )
    _projects, _base_priorities = load_effective_projects(projects_path, overrides_path)

    state: BrokerState = {
        "projects": _projects,
        "base_priorities": _base_priorities,
        "profiles": load_profiles(profiles_path),
        "classifier": load_classifier_rules(classifier_path),
        "paths": {
            "projects": Path(projects_path),
            "profiles": Path(profiles_path),
            "classifier": Path(classifier_path),
            "project_overrides": overrides_path,
        },
        "logs_dir": logs_dir,
        # Per-(job_id) dedup map for dispatch_skip emission. Keyed by job_id,
        # value is the most-recently-emitted reason string. Reset on broker
        # restart (best-effort observability — see Task 4 brief).
        "dispatch_skip_state": {},
    }
    app.state.shared = state
    app.state.SessionLocal = SessionLocal

    # Prometheus metrics: mounted as a sub-app so it bypasses the global bearer
    # token (mounts don't inherit router dependencies). Its /metrics path is
    # exempted from the tailnet ACL in auth.py so an in-cluster Prometheus can
    # scrape it. Exposes only aggregate job/worker counts.
    app.mount("/metrics", build_metrics_app(SessionLocal))

    # Server-side long-poll wake. /next-job (async) with wait_s>0 suspends on an
    # asyncio.Event until a mutation that could newly satisfy a match (submit /
    # terminal transition / requeue) or a bounded recheck elapses — WITHOUT
    # holding an anyio threadpool thread, so a fleet of long-pollers can't starve
    # /heartbeat and the other sync endpoints (M4). We wake liberally; spurious
    # wakes are harmless (the waiter just re-runs the pick and re-waits), and
    # _LONGPOLL_RECHECK_S backstops any wake site we miss.
    #
    # Wakes originate on sync threadpool threads (submit/complete/cancel/…) and
    # the sweep thread, so they're marshalled onto the loop via
    # call_soon_threadsafe. The event is SWAPPED (not just set) on each wake: a
    # waiter captures the current event before its claim attempt, so a wake that
    # fires during the attempt lands on the captured (now-set) event and the
    # waiter returns immediately instead of missing it.
    def _wake_dispatchers() -> None:
        loop = _loop_holder[0]
        if loop is None:
            return  # no async waiter has run yet — nothing is parked

        def _fire() -> None:
            ev = _wake_holder[0]
            _wake_holder[0] = asyncio.Event()
            ev.set()

        with suppress(RuntimeError):  # loop closed during shutdown — nothing to wake
            loop.call_soon_threadsafe(_fire)

    deps = BrokerDeps(
        session_local=SessionLocal,
        logs_dir=logs_dir,
        state=state,
        wake_dispatchers=_wake_dispatchers,
        loop_holder=_loop_holder,
        wake_holder=_wake_holder,
    )
    # Original registration order preserved: probes, workers' /gpu-holders and
    # the jobs surface, then heartbeat/dispatch, events, and the config surface.
    app.include_router(build_probes_router(deps))
    app.include_router(build_jobs_router(deps))
    app.include_router(build_workers_router(deps))
    app.include_router(build_events_router(deps))
    app.include_router(build_config_router(deps))

    def _prune_old_jobs(now: datetime | None = None) -> int:
        return prune_old_jobs(SessionLocal, logs_dir, now)

    def _scrub_terminal_env(now: datetime | None = None) -> int:
        return scrub_terminal_env(SessionLocal, logs_dir, now)

    def _warn_version_drift(now: datetime | None = None) -> int:
        return warn_version_drift(SessionLocal, logs_dir, now)

    def _sweep_once() -> None:
        sweep_once(SessionLocal, logs_dir, _wake_dispatchers)

    # Test seams, scoped to THIS app instance. These used to be injected into
    # module globals ("last build_app() wins"), which silently bound
    # jobd.app._sweep_once to another app's engine whenever two apps existed
    # in one process, kept that engine alive via the closure, and hid the
    # names from static analysis (audit 2026-07-05, A5).
    app.state.sweep_once = _sweep_once
    app.state.prune_old_jobs = _prune_old_jobs
    app.state.scrub_terminal_env = _scrub_terminal_env
    app.state.warn_version_drift = _warn_version_drift
    app.state.engine = engine

    return app
