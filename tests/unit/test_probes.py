"""`/health`, `/livez` and `/readyz` (`jobd.broker.routes.probes`).

`/readyz` promises "the broker can actually SERVE". It used to prove that with
`SELECT 1`, which on SQLite evaluates a constant without reading the database
file: with the `jobs` table missing, or its page corrupted, `/readyz` answered
200 "ready" while every `/jobs` request was a 500. The probe now reads one row
of `jobs`, the table the broker serves, every mapped column and untyped, so a
database that cannot answer a real query is reported as `not_ready` and one
stored value the ORM cannot convert is not.

The routes are mounted on a bare FastAPI app with a real SQLite engine and
`jobd.db.init_db`; one test drives the full `build_app` wiring. Nothing starts
a broker process, a worker or the sweeper.
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine
from sqlalchemy.exc import DatabaseError, OperationalError
from sqlalchemy.orm import sessionmaker

from jobd import __version__
from jobd.broker.context import BrokerDeps
from jobd.broker.routes import probes
from jobd.db import Job, init_db

NOT_READY = {"status": "not_ready", "reason": "database_unavailable"}


def _probe_app(session_local) -> FastAPI:
    deps = BrokerDeps(
        session_local=session_local,
        logs_dir=Path("unused"),
        state={},  # type: ignore[typeddict-item]
        wake_dispatchers=lambda: None,
        loop_holder=[None],
        wake_holder=[],
    )
    app = FastAPI()
    app.include_router(probes.build_router(deps))
    return app


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "probe.db"
    engine = create_engine(f"sqlite:///{path}")
    init_db(engine)
    yield path, engine, sessionmaker(engine)
    engine.dispose()


def _add_job(session_local) -> None:
    with session_local() as s:
        s.add(
            Job(
                project="p",
                priority=50,
                state="queued",
                cmd_json='["true"]',
                cwd="/",
                submitted_at=datetime(2026, 1, 1),
            )
        )
        s.commit()


def _corrupt_jobs_root_page(path: Path) -> None:
    """Overwrite the `jobs` table's root B-tree page: a torn write, not a lost file.

    The database header (page 1) is left intact, so a new connection still opens.
    """
    con = sqlite3.connect(path)
    try:
        (root,) = con.execute("SELECT rootpage FROM sqlite_master WHERE name = 'jobs'").fetchone()
        (page_size,) = con.execute("PRAGMA page_size").fetchone()
    finally:
        con.close()
    assert root > 1, "the jobs root page must not be the header page"
    with path.open("r+b") as f:
        f.seek((root - 1) * page_size)
        f.write(b"\xff" * page_size)


def _drop_jobs(path: Path) -> None:
    con = sqlite3.connect(path)
    try:
        con.execute("DROP TABLE jobs")
        con.commit()
    finally:
        con.close()


# --- /readyz against a real SQLite database ---------------------------------------


def test_readyz_is_not_ready_when_the_jobs_table_is_corrupt(db):
    path, engine, session_local = db
    _add_job(session_local)
    client = TestClient(_probe_app(session_local))

    # Positive control: a healthy database is ready.
    r = client.get("/readyz")
    assert (r.status_code, r.json()) == (200, {"status": "ready"})

    _corrupt_jobs_root_page(path)
    engine.dispose()  # a cold connection, as the pool opens after a recycle

    # The broker cannot serve: a real read of the table fails.
    with session_local() as s, pytest.raises(DatabaseError, match="malformed"):
        s.query(Job).first()

    r = client.get("/readyz")
    assert (r.status_code, r.json()) == (503, NOT_READY)
    # /livez stays green: "the process is fine, the database is wedged".
    assert client.get("/livez").status_code == 200


def test_readyz_is_not_ready_when_the_jobs_table_is_missing_then_recovers(db):
    path, engine, session_local = db
    client = TestClient(_probe_app(session_local))
    assert client.get("/readyz").status_code == 200

    _drop_jobs(path)
    engine.dispose()
    r = client.get("/readyz")
    assert (r.status_code, r.json()) == (503, NOT_READY)

    # Not cached and not sticky: the next probe after a repair is ready again.
    init_db(engine)
    r = client.get("/readyz")
    assert (r.status_code, r.json()) == (200, {"status": "ready"})


def test_readyz_is_not_ready_when_a_mapped_column_is_missing(db):
    """The probe reads every column the broker maps, so a schema the broker cannot
    select from (a column dropped, a migration not applied) is not ready."""
    path, engine, session_local = db
    client = TestClient(_probe_app(session_local))
    assert client.get("/readyz").status_code == 200

    con = sqlite3.connect(path)
    try:
        con.execute("ALTER TABLE jobs DROP COLUMN cwd")
        con.commit()
    finally:
        con.close()
    engine.dispose()

    with session_local() as s, pytest.raises(OperationalError, match="no such column"):
        s.query(Job).first()
    r = client.get("/readyz")
    assert (r.status_code, r.json()) == (503, NOT_READY)


def test_one_row_the_orm_cannot_convert_does_not_make_the_broker_unready(db):
    """Readiness is about the database, not one record's contents. The probe reads
    the columns raw: a stored value the ORM cannot convert (here a timestamp that
    is not one) in the row the probe happens to read leaves the broker ready, and
    the probe still reaches that row (the control: the ORM read of it raises)."""
    path, engine, session_local = db
    _add_job(session_local)
    con = sqlite3.connect(path)
    try:
        con.execute("UPDATE jobs SET submitted_at = 'not-a-time'")
        con.commit()
    finally:
        con.close()
    engine.dispose()

    with session_local() as s, pytest.raises(ValueError):
        s.query(Job).first()
    r = TestClient(_probe_app(session_local)).get("/readyz")
    assert (r.status_code, r.json()) == (200, {"status": "ready"})


def test_readyz_agrees_with_the_jobs_route_in_the_full_broker(app, tmp_path):
    """Through build_app's wiring: /readyz is red exactly when /jobs cannot serve."""
    client = TestClient(app, raise_server_exceptions=False)
    assert client.get("/readyz").status_code == 200
    assert client.get("/jobs").status_code == 200

    _drop_jobs(tmp_path / "jobd.db")

    assert client.get("/jobs").status_code == 500
    r = client.get("/readyz")
    assert (r.status_code, r.json()) == (503, NOT_READY)
    assert client.get("/livez").status_code == 200


def test_readyz_on_an_empty_jobs_table_is_ready(db):
    """A fresh broker has no jobs; reading zero rows is a successful read."""
    _, _, session_local = db
    with session_local() as s:
        assert s.query(Job).count() == 0
    r = TestClient(_probe_app(session_local)).get("/readyz")
    assert (r.status_code, r.json()) == (200, {"status": "ready"})


def test_readyz_logs_the_exception_and_publishes_none_of_it(db, caplog):
    path, engine, session_local = db
    client = TestClient(_probe_app(session_local))
    _drop_jobs(path)
    engine.dispose()
    with caplog.at_level(logging.WARNING, logger="jobd"):
        r = client.get("/readyz")
    assert r.json() == NOT_READY
    assert "no such table" not in r.text
    # The operator still gets the diagnosis, broker-side.
    assert any(
        "readyz" in rec.getMessage() and "no such table: jobs" in rec.getMessage()
        for rec in caplog.records
    ), caplog.text


# --- /livez and /health -----------------------------------------------------------


class _CountingFactory:
    """A session factory that records every call and always fails."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self):
        self.calls += 1
        raise OperationalError("SELECT 1", {}, Exception("db gone"))


def test_livez_and_health_never_touch_the_database():
    factory = _CountingFactory()
    client = TestClient(_probe_app(factory))
    r = client.get("/livez")
    assert (r.status_code, r.json()) == (200, {"status": "alive"})
    r = client.get("/health")
    assert (r.status_code, r.json()) == (200, {"status": "ok", "version": __version__})
    assert factory.calls == 0
    # Control: the same factory IS reached by /readyz, so a zero above means something.
    assert client.get("/readyz").status_code == 503
    assert factory.calls == 1


# --- properties -------------------------------------------------------------------

_EXC_TYPES = st.sampled_from(
    [RuntimeError, ValueError, OSError, TimeoutError, sqlite3.DatabaseError, KeyError]
)
_RAISE_AT = st.sampled_from(["factory", "enter", "execute", "fetch", "exit", None])


class _Result:
    def __init__(self, session: _FakeSession) -> None:
        self.session = session

    def all(self):
        self.session.fetched = True
        if self.session.where == "fetch":
            raise self.session.exc
        return []


class _FakeSession:
    """Fails at one chosen step of the round trip (or nowhere, when `where` is None)."""

    def __init__(self, where: str | None, exc: BaseException) -> None:
        self.where, self.exc = where, exc
        self.statements: list = []
        self.fetched = False
        self.closed = False

    def __enter__(self):
        if self.where == "enter":
            raise self.exc
        return self

    def execute(self, stmt):
        self.statements.append(stmt)
        if self.where == "execute":
            raise self.exc
        return _Result(self)

    def __exit__(self, *_):
        self.closed = True
        if self.where == "exit":
            raise self.exc
        return False


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(exc_type=_EXC_TYPES, message=st.text(max_size=80), where=_RAISE_AT)
def test_readyz_is_503_with_the_fixed_body_exactly_when_the_round_trip_fails(
    exc_type, message, where
):
    """Wherever the round trip fails and whatever it says, the caller sees the same
    503 body: never a 500 and never a byte of the message. When no step fails
    (`where is None`, the positive control) it is 200 ready, after reading the
    result of ONE query against the jobs table, in a session that was closed."""
    exc = exc_type(message)
    sessions: list[_FakeSession] = []

    def factory():
        if where == "factory":
            raise exc
        sessions.append(_FakeSession(where, exc))
        return sessions[-1]

    r = TestClient(_probe_app(factory)).get("/readyz")
    assert r.headers["content-type"] == "application/json"
    if where is None:
        assert (r.status_code, r.json()) == (200, {"status": "ready"})
        (session,) = sessions
        (stmt,) = session.statements
        assert [t.name for t in stmt.get_final_froms()] == [Job.__tablename__]
        # Every mapped column, by name and untyped: no conversion of a stored value.
        assert [c.name for c in stmt.selected_columns] == [c.name for c in Job.__table__.columns]
        assert {type(c.type).__name__ for c in stmt.selected_columns} == {"NullType"}
        assert session.fetched
        assert session.closed
    else:
        assert (r.status_code, r.json()) == (503, NOT_READY)
        # Every session the probe opened was closed, failure or not.
        assert all(s.closed for s in sessions if s.where != "enter")


@settings(max_examples=25, deadline=None)
@given(path=st.sampled_from(["/readyz", "/livez", "/health"]), n=st.integers(1, 4))
def test_probe_answers_are_stable_across_repeats(tmp_path_factory, path, n):
    """A healthy database gives the same answer on every repeat; nothing accumulates."""
    tmp = tmp_path_factory.mktemp("rep")
    engine = create_engine(f"sqlite:///{tmp}/rep.db")
    try:
        init_db(engine)
        client = TestClient(_probe_app(sessionmaker(engine)))
        answers = {(r.status_code, r.text) for r in (client.get(path) for _ in range(n))}
        assert len(answers) == 1
        ((status, _),) = answers
        assert status == 200
    finally:
        engine.dispose()
