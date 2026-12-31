"""SQLAlchemy models for jobd persistence."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy import (
    inspect as _inspect,
)
from sqlalchemy import (
    text as _text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.schema import CreateIndex

if TYPE_CHECKING:
    from jobd.models import JobRequires


class Base(DeclarativeBase):
    pass


class Job(Base):
    __tablename__ = "jobs"
    # The submit-time GPU history line (#271) reads a project's newest finished
    # jobs; this index serves that ORDER BY without sorting the project's rows.
    __table_args__ = (Index("ix_jobs_project_finished_at", "project", "finished_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project: Mapped[str] = mapped_column(String(100), index=True)
    # The name as the submitter typed it, when it differs from `project` above.
    # `project` is the SCHEDULING identity (which projects.yaml row prices this
    # job); this is the free-text run label a human searches for. NULL means the
    # two are the same, which is why this needed no backfill: every row that
    # predates the column is already correct under that reading.
    project_label: Mapped[str | None] = mapped_column(String(100), nullable=True, index=True)
    profile: Mapped[str | None] = mapped_column(String(100), nullable=True)
    host_pin: Mapped[str] = mapped_column(String(50), default="any")
    priority: Mapped[int] = mapped_column(Integer, index=True)
    state: Mapped[str] = mapped_column(String(30), index=True)
    cmd_json: Mapped[str] = mapped_column(Text)
    cwd: Mapped[str] = mapped_column(Text)
    env_json: Mapped[str] = mapped_column(Text, default="{}")
    preemptible: Mapped[bool] = mapped_column(Boolean, default=False)
    vram_gb: Mapped[float] = mapped_column(Float, default=0.0)
    ram_gb: Mapped[float] = mapped_column(Float, default=0.0)
    cpus: Mapped[int] = mapped_column(Integer, default=1)
    worker: Mapped[str | None] = mapped_column(String(50), nullable=True)
    session_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    submitted_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    # M-1 (audit 2026-07-10): the queue-clock for scheduling_timeout. Distinct
    # from submitted_at (which orders the queue and must NOT move on requeue,
    # else a reclaimed job is sent to the back). Reset to `now` on every requeue
    # so a job that dispatched, ran, then got reclaimed on a worker death isn't
    # killed by scheduling_timeout measured from its original submit. NULL until
    # the first requeue (and on pre-migration rows) → the sweeper falls back to
    # submitted_at, so a never-dispatched job still times out from submit.
    last_enqueued_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    # Set when log retention unlinks this job's .log (audit 2026-07-12). Two
    # jobs: (1) an already-pruned job is never re-examined, so the sweeper's
    # prune scan shrinks monotonically instead of stat'ing every historical log
    # every 30s; (2) `job logs` can say "pruned by retention" instead of "no
    # output captured" — reporting a pruned log as empty would make a job that
    # produced megabytes look like it produced nothing.
    log_pruned_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    # Set when the sweeper masked this row's env_json values (terminal job,
    # past the JOBD_ENV_SCRUB_HOURS grace). Rows are kept forever by default
    # (JOB_RETENTION_DAYS_DEFAULT=0), so without the scrub a submitted secret
    # lives plaintext in the DB file indefinitely. The stamp keeps the scan
    # monotonic: a scrubbed row is never re-examined.
    env_scrubbed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    exit_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    signal: Mapped[str | None] = mapped_column(String(30), nullable=True)
    requires_json: Mapped[str] = mapped_column(Text, default="{}")
    warning: Mapped[str | None] = mapped_column(Text, nullable=True)
    warning_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    depends_on_json: Mapped[str] = mapped_column(Text, default="[]")
    depends_on_any_exit: Mapped[bool] = mapped_column(Boolean, default=False)
    fast_path: Mapped[bool] = mapped_column(Boolean, default=False)
    max_wall_s: Mapped[int | None] = mapped_column(Integer, nullable=True)
    idle_timeout_s: Mapped[int | None] = mapped_column(Integer, nullable=True)
    checkpoint_grace_s: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # Audit 2026-05-18 (runtime-zombies S3): see JobSubmit.scheduling_timeout_s.
    scheduling_timeout_s: Mapped[int | None] = mapped_column(Integer, nullable=True)
    termination_reason: Mapped[str | None] = mapped_column(String(50), nullable=True)
    submitted_via: Mapped[str | None] = mapped_column(String(10), nullable=True)
    # Hosts that refused this job for a missing cwd (B / cwd-probe): the matcher
    # won't re-offer it to them, so a host-local cwd re-routes to a host that has
    # the path instead of hot-looping. JSON list; "[]" default, NULL-tolerant
    # (an ALTER-added column on the live DB reads NULL -> []).
    excluded_workers_json: Mapped[str] = mapped_column(Text, default="[]")
    # Phase 3 (job arrays): all NULL for a standalone job. A member is a normal
    # job plus these grouping columns; array_id is the first member's job id, so
    # `job status A<id>` / `job list --array A<id>` resolve without a new id
    # sequence. array_index is 0-based; array_size is the member count.
    array_id: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)
    array_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    array_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # SIGTERM-drain Phase 2: consecutive heartbeats whose in_flight_job_ids
    # report omitted this claimed job. Reset on every report that includes it;
    # at RECONCILE_MISS_THRESHOLD the job gets the worker-died disposition.
    reconcile_misses: Mapped[int] = mapped_column(Integer, default=0)
    # The claiming worker has listed this claim in in_flight_job_ids at least
    # once, so it received the /next-job response. Reset on every claim. Tells a
    # lost claim response (safe to requeue) from a claim the worker may have
    # launched with its /started lost (not safe for a non-idempotent job).
    worker_acked: Mapped[bool] = mapped_column(Boolean, default=False)
    # Opt-in retry (JobSubmit.max_retries). `attempt` counts retries consumed;
    # `not_before` holds a requeued attempt out of the matcher until its delay
    # has passed. NULL-tolerant: ALTER-added columns read NULL on old rows.
    max_retries: Mapped[int] = mapped_column(Integer, default=0)
    retry_delay_s: Mapped[int] = mapped_column(Integer, default=0)
    attempt: Mapped[int] = mapped_column(Integer, default=0)
    # Bumped on every claim (/next-job). The worker echoes the value it was
    # handed in X-Jobd-Dispatch, so a report from an earlier claim of this job by
    # the SAME host (requeued, then re-claimed) is told apart from the live run.
    # A resurrect is not a claim and keeps it. NULL on old rows reads as 0.
    dispatch_seq: Mapped[int] = mapped_column(Integer, default=0)
    not_before: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    # Adoption (docs/adoption.md): both NULL for every job jobd launched. Set
    # together on a job created by POST /adopt — the foreign pid being watched
    # and its /proc start time (clock ticks since boot), which is what makes the
    # pid name one process. A row carrying adopt_pid is NEVER dispatched: its
    # cmd_json is a label read from /proc, not something to run.
    adopt_pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    adopt_start_ticks: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    # Issue #271: the most GPU memory the job's own pids held, as its worker
    # sampled it, and how: 'process' (NVML per-process figures) or 'card' (the
    # whole card while the job ran alone there, an upper bound). Both NULL when
    # nothing was measured. Observed only; nothing routes on them.
    peak_vram_gb: Mapped[float | None] = mapped_column(Float, nullable=True)
    peak_vram_method: Mapped[str | None] = mapped_column(String(10), nullable=True)
    # RAM peak the worker sampled from the job's cgroup (GB); NULL = not measured.
    peak_ram_gb: Mapped[float | None] = mapped_column(Float, nullable=True)

    @property
    def requires(self) -> JobRequires | None:
        """Parse requires_json to JobRequires | None for matcher Protocol.

        Malformed JSON is treated as null so a corrupt row can't crash the
        matcher loop; callers that need validation should use JobRequires
        directly on submit.
        """
        from pydantic import ValidationError

        from jobd.models import JobRequires

        if not self.requires_json or self.requires_json == "{}":
            return None
        try:
            return JobRequires.model_validate_json(self.requires_json)
        except (ValidationError, ValueError):
            return None


class Worker(Base):
    __tablename__ = "workers"
    __table_args__ = (UniqueConstraint("host", name="uq_worker_host"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    host: Mapped[str] = mapped_column(String(50))
    host_aliases_json: Mapped[str] = mapped_column(Text, default="[]")
    last_heartbeat: Mapped[datetime] = mapped_column(DateTime, index=True)
    free_vram_gb: Mapped[float] = mapped_column(Float, default=0.0)
    unregistered_vram_gb: Mapped[float] = mapped_column(Float, default=0.0)
    free_ram_gb: Mapped[float] = mapped_column(Float, default=0.0)
    idle_cpus: Mapped[int] = mapped_column(Integer, default=0)
    arch: Mapped[str] = mapped_column(String(30), default="unknown")
    os: Mapped[str] = mapped_column(String(30), default="unknown")
    gpu: Mapped[bool] = mapped_column(Boolean, default=False)
    tags_json: Mapped[str] = mapped_column(Text, default="[]")
    state: Mapped[str] = mapped_column(String(20), default="online", index=True)
    mount_roots_json: Mapped[str] = mapped_column(Text, default="[]")
    # Concurrency/multislotting observability: max_concurrent is the worker's
    # JOBD_WORKER_MAX_CONCURRENT_JOBS; running is its live in-flight job count.
    # Surfaced as `running/max` slots in `job workers`. Default 1/0 so an old
    # worker (pre-field heartbeat) reads as single-slot, idle.
    max_concurrent: Mapped[int] = mapped_column(Integer, default=1)
    running: Mapped[int] = mapped_column(Integer, default=0)
    # Issue #7: latest reported {job_id: [pids]} inventory for this worker.
    # Refreshed every heartbeat; consumed by /gpu-holders attribution.
    in_flight_pids_json: Mapped[str] = mapped_column(Text, default="{}")
    # The worker's self-reported jobd version (improvement audit 2026-07-12).
    # NULL for a worker old enough not to send it — which is itself the signal.
    version: Mapped[str | None] = mapped_column(String(30), nullable=True)
    # Version-drift episode tracking (backlog 2026-07-15). A mismatch is
    # NORMAL for a while — the worker CD defers while a job runs — so the
    # sweeper warns only after the mismatch has persisted past the threshold:
    # `since` stamps when the current mismatch was first observed, `warned_at`
    # dedups the event to once per episode. Both clear when versions align.
    version_mismatch_since: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    version_drift_warned_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class BypassLog(Base):
    __tablename__ = "bypass_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)
    session_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    project: Mapped[str | None] = mapped_column(String(100), nullable=True)
    cmd: Mapped[str] = mapped_column(Text)
    cwd: Mapped[str | None] = mapped_column(Text, nullable=True)
    host: Mapped[str | None] = mapped_column(String(50), nullable=True)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)


def init_db(engine) -> None:
    """Create all tables if they do not exist."""
    Base.metadata.create_all(engine)


_JOB_ADDS = [
    ("requires_json", "TEXT DEFAULT '{}'"),
    ("warning", "TEXT"),
    ("warning_at", "DATETIME"),
    ("depends_on_json", "TEXT DEFAULT '[]'"),
    ("depends_on_any_exit", "BOOLEAN DEFAULT 0"),
    ("fast_path", "BOOLEAN DEFAULT 0"),
    ("max_wall_s", "INTEGER"),
    ("idle_timeout_s", "INTEGER"),
    ("checkpoint_grace_s", "INTEGER"),
    ("termination_reason", "VARCHAR(50)"),
    ("submitted_via", "VARCHAR(10)"),
    ("excluded_workers_json", "TEXT DEFAULT '[]'"),
    ("scheduling_timeout_s", "INTEGER"),
    ("last_enqueued_at", "DATETIME"),
    ("log_pruned_at", "DATETIME"),
    ("array_id", "INTEGER"),
    ("array_index", "INTEGER"),
    ("array_size", "INTEGER"),
    ("reconcile_misses", "INTEGER DEFAULT 0"),
    ("env_scrubbed_at", "DATETIME"),
    ("project_label", "VARCHAR(100)"),
    ("max_retries", "INTEGER DEFAULT 0"),
    ("retry_delay_s", "INTEGER DEFAULT 0"),
    ("attempt", "INTEGER DEFAULT 0"),
    ("dispatch_seq", "INTEGER DEFAULT 0"),
    ("not_before", "DATETIME"),
    ("adopt_pid", "INTEGER"),
    ("adopt_start_ticks", "BIGINT"),
    ("worker_acked", "BOOLEAN DEFAULT 0"),
    ("peak_vram_gb", "FLOAT"),
    ("peak_vram_method", "VARCHAR(10)"),
    ("peak_ram_gb", "FLOAT"),
]
_WORKER_ADDS = [
    ("arch", "VARCHAR(30) DEFAULT 'unknown'"),
    ("os", "VARCHAR(30) DEFAULT 'unknown'"),
    ("gpu", "BOOLEAN DEFAULT 0"),
    ("tags_json", "TEXT DEFAULT '[]'"),
    ("state", "VARCHAR(20) DEFAULT 'online'"),
    ("mount_roots_json", "TEXT DEFAULT '[]'"),
    ("max_concurrent", "INTEGER DEFAULT 1"),
    ("running", "INTEGER DEFAULT 0"),
    ("in_flight_pids_json", "TEXT DEFAULT '{}'"),
    ("version", "VARCHAR(30)"),
    ("version_mismatch_since", "DATETIME"),
    ("version_drift_warned_at", "DATETIME"),
]


def _create_model_indexes(conn, table: str) -> None:
    """Create every index the models declare on `table` that it lacks.

    `create_all` skips a table that already exists, indexes included, so an
    in-place upgrade (which only ALTERs columns on) would otherwise never get
    the indexes a fresh database has. Reading them from the models, rather
    than from a list kept beside `_JOB_ADDS`, keeps the two paths on one set
    of indexes with one set of names.
    """
    for index in Base.metadata.tables[table].indexes:
        conn.execute(CreateIndex(index, if_not_exists=True))


def migrate(engine) -> None:
    """Additive SQLite migration for Phase 2 capability columns. Idempotent."""
    insp = _inspect(engine)
    if "jobs" in insp.get_table_names():
        existing = {c["name"] for c in insp.get_columns("jobs")}
        with engine.begin() as conn:
            for col, ddl in _JOB_ADDS:
                if col not in existing:
                    conn.execute(_text(f"ALTER TABLE jobs ADD COLUMN {col} {ddl}"))
            _create_model_indexes(conn, "jobs")
    if "workers" in insp.get_table_names():
        existing = {c["name"] for c in insp.get_columns("workers")}
        with engine.begin() as conn:
            for col, ddl in _WORKER_ADDS:
                if col not in existing:
                    conn.execute(_text(f"ALTER TABLE workers ADD COLUMN {col} {ddl}"))
            _create_model_indexes(conn, "workers")
