"""`migrate` on a database from before every additive column, read back whole.

tests/test_db.py checks that a few of the added columns appear (a subset check)
and that a second run does not raise. So which columns are added to which table,
their declared types and defaults, the indexes an in-place upgrade needs, and
what happens to a database holding only one of the two tables were never
compared. Each test here reads the schema back through SQLite itself
(`PRAGMA table_info` / `index_list`) on a real file database.
"""

from __future__ import annotations

from sqlalchemy import create_engine

from jobd.db import _JOB_ADDS, _WORKER_ADDS, Base, init_db, migrate

OLD_JOBS = (
    "CREATE TABLE jobs (id INTEGER PRIMARY KEY, project TEXT, profile TEXT, "
    "host_pin TEXT, priority INTEGER, state TEXT, cmd_json TEXT, cwd TEXT, "
    "env_json TEXT DEFAULT '{}', preemptible BOOLEAN DEFAULT 0, vram_gb REAL DEFAULT 0, "
    "ram_gb REAL DEFAULT 0, cpus INTEGER DEFAULT 1, worker TEXT, session_id TEXT, "
    "submitted_at DATETIME, started_at DATETIME, finished_at DATETIME, "
    "exit_code INTEGER, signal TEXT)"
)
OLD_WORKERS = (
    "CREATE TABLE workers (id INTEGER PRIMARY KEY, host TEXT UNIQUE, "
    "host_aliases_json TEXT DEFAULT '[]', last_heartbeat DATETIME, "
    "free_vram_gb REAL DEFAULT 0, unregistered_vram_gb REAL DEFAULT 0, "
    "free_ram_gb REAL DEFAULT 0, idle_cpus INTEGER DEFAULT 0)"
)
OLD_JOB_COLS = [
    "id", "project", "profile", "host_pin", "priority", "state", "cmd_json", "cwd",
    "env_json", "preemptible", "vram_gb", "ram_gb", "cpus", "worker", "session_id",
    "submitted_at", "started_at", "finished_at", "exit_code", "signal",
]  # fmt: skip
OLD_WORKER_COLS = [
    "id", "host", "host_aliases_json", "last_heartbeat", "free_vram_gb",
    "unregistered_vram_gb", "free_ram_gb", "idle_cpus",
]  # fmt: skip


def _engine(tmp_path, *ddl):
    engine = create_engine(f"sqlite:///{tmp_path}/jobd.db")
    with engine.begin() as conn:
        for stmt in ddl:
            conn.exec_driver_sql(stmt)
    return engine


def _columns(engine, table):
    """[(name, declared type, default)] in table order, as SQLite stores them."""
    with engine.connect() as conn:
        rows = conn.exec_driver_sql(f"PRAGMA table_info({table})").all()
    return [(r[1], r[2], r[4]) for r in rows]


def _indexes(engine, table):
    """{index name: [column, ...]} for the indexes SQLite holds on `table`."""
    with engine.connect() as conn:
        names = [r[1] for r in conn.exec_driver_sql(f"PRAGMA index_list({table})").all()]
        return {
            n: [r[2] for r in conn.exec_driver_sql(f"PRAGMA index_info({n})").all()]
            for n in names
            if not n.startswith("sqlite_autoindex")
        }


def _tables(engine):
    with engine.connect() as conn:
        rows = conn.exec_driver_sql("SELECT name FROM sqlite_master WHERE type='table'").all()
    return sorted(r[0] for r in rows)


def _added(adds):
    """What PRAGMA table_info reports for each `(column, ddl)` migrate adds."""
    out = []
    for col, ddl in adds:
        declared, _, default = ddl.partition(" DEFAULT ")
        out.append((col, declared, default or None))
    return out


def test_an_old_database_gets_every_column_with_its_type_and_default(tmp_path):
    engine = _engine(tmp_path, OLD_JOBS, OLD_WORKERS)
    migrate(engine)

    jobs = _columns(engine, "jobs")
    assert [c[0] for c in jobs] == OLD_JOB_COLS + [c for c, _ in _JOB_ADDS]
    assert jobs[len(OLD_JOB_COLS) :] == _added(_JOB_ADDS)
    workers = _columns(engine, "workers")
    assert [c[0] for c in workers] == OLD_WORKER_COLS + [c for c, _ in _WORKER_ADDS]
    assert workers[len(OLD_WORKER_COLS) :] == _added(_WORKER_ADDS)
    # Spot-check the literal SQL each table got, so the tables above are not
    # only compared with themselves.
    assert ("reconcile_misses", "INTEGER", "0") in jobs
    assert ("requires_json", "TEXT", "'{}'") in jobs
    assert ("state", "VARCHAR(20)", "'online'") in workers
    assert ("version", "VARCHAR(30)", None) in workers


def test_an_old_row_reads_each_added_default(tmp_path):
    engine = _engine(tmp_path, OLD_JOBS, OLD_WORKERS)
    with engine.begin() as conn:
        conn.exec_driver_sql("INSERT INTO jobs (id, project) VALUES (1, 'p')")
        conn.exec_driver_sql("INSERT INTO workers (id, host) VALUES (1, 'w')")
    migrate(engine)
    with engine.connect() as conn:
        job = conn.exec_driver_sql(
            "SELECT requires_json, depends_on_json, reconcile_misses, attempt, "
            "worker_acked, warning FROM jobs"
        ).one()
        worker = conn.exec_driver_sql(
            "SELECT arch, os, gpu, tags_json, state, max_concurrent, running, "
            "in_flight_pids_json, version FROM workers"
        ).one()
    assert tuple(job) == ("{}", "[]", 0, 0, 0, None)
    assert tuple(worker) == ("unknown", "unknown", 0, "[]", "online", 1, 0, "{}", None)


def test_an_old_database_gets_the_indexes_a_fresh_one_has(tmp_path):
    engine = _engine(tmp_path, OLD_JOBS, OLD_WORKERS)
    assert _indexes(engine, "jobs") == _indexes(engine, "workers") == {}
    migrate(engine)
    fresh = create_engine(f"sqlite:///{tmp_path}/fresh.db")
    init_db(fresh)
    # Control: the fresh schema indexes added columns as well as original ones,
    # so the equality below is not met by two empty sets.
    assert _indexes(fresh, "jobs")["ix_jobs_array_id"] == ["array_id"]
    assert _indexes(fresh, "jobs")["ix_jobs_project_finished_at"] == ["project", "finished_at"]
    assert _indexes(fresh, "workers")["ix_workers_state"] == ["state"]
    # Same names over the same columns, nothing missing and nothing extra.
    assert _indexes(engine, "jobs") == _indexes(fresh, "jobs")
    assert _indexes(engine, "workers") == _indexes(fresh, "workers")


def test_a_second_run_changes_nothing(tmp_path):
    engine = _engine(tmp_path, OLD_JOBS, OLD_WORKERS)
    migrate(engine)
    before = (_columns(engine, "jobs"), _columns(engine, "workers"), _indexes(engine, "jobs"))
    migrate(engine)
    assert (_columns(engine, "jobs"), _columns(engine, "workers"), _indexes(engine, "jobs")) == (
        before
    )


def test_a_partly_migrated_table_gets_only_the_columns_it_lacks(tmp_path):
    engine = _engine(
        tmp_path,
        OLD_JOBS.replace("signal TEXT)", "signal TEXT, attempt INTEGER DEFAULT 7)"),
        OLD_WORKERS.replace(
            "idle_cpus INTEGER DEFAULT 0)", "idle_cpus INTEGER DEFAULT 0, gpu INT)"
        ),
    )
    migrate(engine)
    jobs = _columns(engine, "jobs")
    assert [c[0] for c in jobs].count("attempt") == 1
    assert ("attempt", "INTEGER", "7") in jobs  # the existing column is left as it was
    workers = _columns(engine, "workers")
    assert [c[0] for c in workers].count("gpu") == 1
    assert ("gpu", "INT", None) in workers
    assert len(jobs) == len(OLD_JOB_COLS) + len(_JOB_ADDS)
    assert len(workers) == len(OLD_WORKER_COLS) + len(_WORKER_ADDS)


def test_a_database_with_one_table_migrates_that_table_and_creates_nothing(tmp_path):
    (tmp_path / "w").mkdir()
    (tmp_path / "j").mkdir()
    only_workers = _engine(tmp_path / "w", OLD_WORKERS)
    migrate(only_workers)
    assert _tables(only_workers) == ["workers"]
    assert [c[0] for c in _columns(only_workers, "workers")] == OLD_WORKER_COLS + [
        c for c, _ in _WORKER_ADDS
    ]

    only_jobs = _engine(tmp_path / "j", OLD_JOBS)
    migrate(only_jobs)
    assert _tables(only_jobs) == ["jobs"]
    assert [c[0] for c in _columns(only_jobs, "jobs")] == OLD_JOB_COLS + [c for c, _ in _JOB_ADDS]


def test_an_empty_database_stays_empty_and_a_fresh_one_already_matches_the_models(tmp_path):
    empty = _engine(tmp_path)
    migrate(empty)
    assert _tables(empty) == []

    fresh = create_engine(f"sqlite:///{tmp_path}/fresh.db")
    init_db(fresh)
    before = (_columns(fresh, "jobs"), _columns(fresh, "workers"))
    migrate(fresh)
    assert (_columns(fresh, "jobs"), _columns(fresh, "workers")) == before
    assert [c[0] for c in before[0]] == [c.name for c in Base.metadata.tables["jobs"].columns]
