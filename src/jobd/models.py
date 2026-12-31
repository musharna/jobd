"""Pydantic request/response models for the jobd HTTP API."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, ClassVar, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

# The range of SQLite's INTEGER, a signed 64-bit integer (and of BIGINT on the
# other backends). JSON and Python ints have no such limit, and an integer the
# broker accepted beyond it raised OverflowError where it was bound into a
# query: a 500, after any earlier writes in the request. Every integer the HTTP
# API accepts, in a body, path, query or header, is held to it;
# tests/test_api_int64_bounds.py walks the OpenAPI schema to keep it so.
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1
Int64 = Annotated[int, Field(ge=INT64_MIN, le=INT64_MAX)]

# A float the broker reads from a request. Strict JSON keeps the tokens NaN and
# Infinity out of a body (jobd.strict_json), but pydantic also reads a float
# from a string and takes "nan", "inf" and "Infinity" as what they spell: a NaN
# then failed a NOT NULL column (a 500), an infinity inserted a job whose
# response could not be written (a 500) or held /next-job's long-poll forever.
# tests/test_api_finite_floats.py checks every request float is Finite.
Finite = Annotated[float, Field(allow_inf_nan=False)]


def _as_utc_iso(v: datetime | None) -> str | None:
    """Serialize a datetime as ISO-8601 with explicit UTC offset.

    jobd stores timestamps via datetime.now(UTC) but the SQLite column is
    plain DateTime, so tzinfo is stripped on persistence and values come
    back naive. Treat naive reads as UTC (which they are) so API consumers
    get unambiguous offsets instead of a bare local-looking timestamp.
    """
    if v is None:
        return None
    if v.tzinfo is None:
        v = v.replace(tzinfo=UTC)
    return v.isoformat()


# What `subprocess.Popen` (and POSIX under it) cannot start a process with: a NUL
# byte in any argument, directory or environment string, and `=` in an environment
# NAME. Popen refuses these with ValueError before a process exists. The broker used
# to accept them, so the job queued and dispatched normally and every worker that
# claimed it failed to launch it. Refused at the door instead, with the field named.
def _refuse_nul(value: str, where: str) -> str:
    if "\x00" in value:
        raise ValueError(f"{where} contains a NUL byte, which no process can be started with")
    return value


def _refuse_nul_args(args: list[str], where: str) -> list[str]:
    for i, arg in enumerate(args):
        _refuse_nul(arg, f"{where}[{i}]")
    return args


def _refuse_unlaunchable_env(env: dict[str, str]) -> dict[str, str]:
    for name, value in env.items():
        if "=" in name or "\x00" in name:
            raise ValueError(
                f"env name {name!r} contains '=' or a NUL byte, "
                "which no process environment can hold"
            )
        _refuse_nul(value, f"env[{name!r}]")
    return env


# A JSON body can spell a lone UTF-16 surrogate as an escape ("\ud800"), and the
# standard library's json.dumps writes one for any str holding it (a file name that
# is not UTF-8, read through surrogateescape). json.loads hands it back as a str and
# pydantic's plain `str` passes it on, but it is not Unicode text: it cannot be
# encoded as UTF-8, so no response, log line or event can carry it. The broker used
# to store it anyway, and then every listing that met the row answered 500 (GET
# /jobs, /workers, /events), for every caller, until the row was gone.
def _refuse_lone_surrogates(value: Any, where: str) -> None:
    # Iterative, not recursive: an event payload is arbitrary JSON, nested as deep
    # as json.loads allowed, and a RecursionError here would be a 500.
    todo: list[tuple[Any, str]] = [(value, where)]
    while todo:
        item, at = todo.pop()
        if isinstance(item, str):
            try:
                item.encode("utf-8")
            except UnicodeEncodeError as exc:
                # repr() escapes the surrogate, so the message itself is writable.
                raise ValueError(
                    f"{at} holds a lone surrogate ({item[exc.start]!r}), which is not "
                    "Unicode text and cannot be stored or sent back"
                ) from None
        elif isinstance(item, dict):
            for key, val in item.items():
                todo.append((key, f"{at} key {key!r}"))
                todo.append((val, f"{at}[{key!r}]"))
        elif isinstance(item, list | tuple):
            for i, val in enumerate(item):
                todo.append((val, f"{at}[{i}]"))
        elif isinstance(item, BaseModel) and not isinstance(item, _RequestModel):
            # A shared model a request carries (JobRequires): checked here, by
            # the request, not by its own class, which also parses every stored
            # row on the scheduler's and the listings' hot paths.
            for name, val in item.__dict__.items():
                todo.append((val, f"{at}.{name}"))


class _RequestModel(BaseModel):
    """Base of the request models whose text the broker stores, routes on or
    writes back: each field's text, at any depth, must be Unicode. Response models
    do not inherit it, so a row that is already stored can always be listed, and
    neither does CompletePayload, whose refusal would lose the job's outcome."""

    @field_validator("*")
    @classmethod
    def _unicode_text(cls, v: Any, info: ValidationInfo) -> Any:
        # Numbers, bools and None hold no text, so they skip the walk.
        if isinstance(v, str | list | dict | tuple | BaseModel):
            _refuse_lone_surrogates(v, info.field_name or "value")
        return v


class JobState(StrEnum):
    QUEUED = "queued"
    ASSIGNED = "assigned"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PREEMPTED = "preempted"
    ORPHANED = "orphaned"
    # Audit 2026-05-18 (runtime-zombies S3): terminal state for jobs whose
    # caller-supplied scheduling_timeout_s elapsed while still queued. Pattern
    # borrowed from Hatchet's scheduling_timeout; jobs 577/578 on server motivated
    # this — capability-mismatch echoes that would never dispatch and had no
    # DLQ. Only fires when scheduling_timeout_s is explicitly set.
    SCHEDULING_TIMEOUT = "scheduling_timeout"


# Canonical set of states from which no further transition happens. Defined
# once here (JobState's home) so the broker, CLI, and MCP surfaces can't drift
# apart — a partial copy makes `job wait` / `job status --watch` / MCP
# wait=true hang forever on a preempted/orphaned/scheduling_timeout job (the
# single-job CLI/MCP copies were the narrow {completed, failed, cancelled}).
# JobState is a StrEnum, so members compare and hash equal to their string
# values: `"orphaned" in TERMINAL_STATES` works on raw status strings from the
# HTTP API just as `JobState.ORPHANED in TERMINAL_STATES` works on enum values.
TERMINAL_STATES: frozenset[JobState] = frozenset(
    {
        JobState.COMPLETED,
        JobState.FAILED,
        JobState.CANCELLED,
        JobState.PREEMPTED,
        JobState.ORPHANED,
        JobState.SCHEDULING_TIMEOUT,
    }
)

# Terminal states that are a non-success outcome (everything terminal except
# COMPLETED) — used for ✗-vs-✓ rendering and failure-cascade checks.
TERMINAL_FAIL_STATES: frozenset[JobState] = TERMINAL_STATES - {JobState.COMPLETED}


class ResourceReq(BaseModel):
    vram_gb: float = 0
    ram_gb: float = 0
    cpus: int = 1


class JobRequires(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arch: str = "any"
    os: str = "any"
    gpu: bool | None = None
    needs: list[str] = Field(default_factory=list)
    idempotent: bool = False


class SweepAxis(_RequestModel):
    """One named axis of a parameter sweep: a key and the values it ranges over.

    The broker takes the cartesian product of all axes to fan out array members;
    each member substitutes `{key}` → its value in the command and env. `{i}`
    (the flat member index) is always available alongside the named keys, so
    `i` is reserved and rejected as an axis key. See jobd.arrays.
    """

    model_config = ConfigDict(extra="forbid")

    key: str = Field(..., min_length=1)
    values: list[str] = Field(..., min_length=1)

    # Each value is substituted into the command and env after validation, so it
    # must be launchable itself.
    @field_validator("values")
    @classmethod
    def _launchable_values(cls, v: list[str]) -> list[str]:
        return _refuse_nul_args(v, "sweep value")


class JobSubmit(_RequestModel):
    cmd: list[str] = Field(..., min_length=1)
    cwd: str
    project: str
    profile: str | None = None
    host_pin: str = "any"
    priority_delta: Int64 = 0
    # `None` = caller didn't pass --preemptible, defer to project defaults /
    # profile / global. Explicit `True`/`False` overrides those.
    preemptible: bool | None = None
    env: dict[str, str] = Field(default_factory=dict)
    session_id: str | None = None
    requires: JobRequires | None = None
    depends_on: list[Int64] = Field(default_factory=list)
    depends_on_any_exit: bool = False
    fast_path: bool | None = None
    # Explicit GPU VRAM the job needs at dispatch (GB). Resolution order at
    # the broker: this field > profile_spec.vram_gb > 0. Matcher then
    # falls through to cuda-Ngb tier tags in `requires.needs` and the
    # 2 GB GPU_IMPLICIT_FLOOR_GB if still 0 with `requires.gpu==True`.
    vram_gb: Finite = Field(default=0, ge=0)
    # RAM the job needs at dispatch (GB): this field > profile_spec.ram_gb > 0.
    # A worker takes the job only with that much free above a 1 GB margin, and
    # holds the rest of it back from later jobs until the job uses it. It does
    # not raise the worker's per-job cap (JOBD_WORKER_MEM_MAX).
    ram_gb: Finite = Field(default=0, ge=0)
    max_wall_s: int | None = Field(default=None, ge=1, le=7 * 24 * 3600)
    idle_timeout_s: int | None = Field(default=None, ge=1, le=24 * 3600)
    # Audit 2026-05-18 (runtime-zombies S3): cap how long a job can sit queued
    # before the broker auto-terminates it as scheduling_timeout. `None`
    # (the default) = opt-out: a job waits indefinitely for a capable worker,
    # mirroring the `host_pin`/`preemptible` "None = defer" convention. This is
    # deliberate — a default 300s timeout silently kills legitimate jobs that
    # queue behind long-running work or wait on a momentarily-saturated GPU
    # (the sweeper keys on broker QUEUED state, which such jobs sit in). Callers
    # that genuinely want a stuck-queue guard opt in via an explicit value;
    # bounds match max_wall_s so an opted-in timeout can't exceed 1 week.
    scheduling_timeout_s: int | None = Field(default=None, ge=1, le=7 * 24 * 3600)
    # Opt-in retry. 0 (the default) keeps the broker's rule that a failed job
    # stays failed. With N > 0 a workload that exits non-zero ON ITS OWN, or that
    # the kernel kills for memory (`oom_killed`, often another job's doing), is put
    # back in the queue up to N times; anything the broker or worker decided
    # (timeout, preempt, cancel, launcher/exec fault) is never retried. The
    # policy is the caller's, stated per job -- the broker never re-runs a job
    # nobody asked it to.
    max_retries: int = Field(default=0, ge=0, le=20)
    # Seconds a retried job waits before it may be claimed again.
    retry_delay_s: int = Field(default=0, ge=0, le=24 * 3600)
    # Per-job preemption grace window (seconds). When the worker observes
    # signal=preempt, it SIGTERMs the child and waits up to this many seconds
    # for the workload to checkpoint and exit cleanly before SIGKILL. Capped
    # at 300s so a stuck checkpoint can't pin a slot.
    # None = use the worker's hard-coded 60s default.
    checkpoint_grace_s: int | None = Field(default=None, ge=1, le=300)
    # Job arrays: submit N members from one template in a single call. Each
    # member is a normal job; any `{i}` in a cmd arg or env value is replaced by
    # the member's 0-based index (0..count-1). count=1 (default) is an ordinary
    # single job and the response is a single JobInfo; count>1 returns an array
    # summary. The upper bound guards against accidental runaway fan-out. See
    # jobd.arrays.
    count: int = Field(default=1, ge=1, le=1000)
    # Job arrays via parameter sweep: instead of a bare `{i}` index, expand the
    # cartesian product of named axes (e.g. lr=[0.1,0.01] × seed=[1,2,3] → 6
    # members), substituting each `{key}` into the command/env. `{i}` (flat
    # 0-based member index) is always available too. Mutually exclusive with
    # count>1; the product is capped at 1000 to match count's bound. Empty
    # (the default) = no sweep. See jobd.arrays.sweep_member_subs.
    sweep: list[SweepAxis] = Field(default_factory=list)
    # Submission origin marker. CLI sets "cli", jobd-mcp sets "mcp". Used to
    # answer "are sessions actually using the MCP?" — observable via SQL
    # `SELECT submitted_via, COUNT(*) FROM jobs GROUP BY submitted_via`.
    # session_id is unreliable here: the MCP protocol exposes no Claude
    # session id to the tool process, so it stays None for organic chat use.
    submitted_via: Literal["cli", "mcp"] | None = None
    # Preview mode.
    # When True, /submit runs the full validation + routing-decision path
    # (profile lookup, project defaults, cwd sanity, depends_on existence,
    # preflight, gpu_contention) and returns the would-be plan WITHOUT
    # inserting a Job row or emitting `job_submitted`. Defaults to False to
    # keep the live path ergonomic — confirming every submit is unusable.
    dry_run: bool = False

    @field_validator("priority_delta")
    @classmethod
    def clamp_delta(cls, v: int) -> int:
        return max(-50, min(50, v))

    @field_validator("cmd")
    @classmethod
    def _launchable_cmd(cls, v: list[str]) -> list[str]:
        return _refuse_nul_args(v, "cmd")

    @field_validator("cwd")
    @classmethod
    def _launchable_cwd(cls, v: str) -> str:
        return _refuse_nul(v, "cwd")

    @field_validator("env")
    @classmethod
    def _launchable_env(cls, v: dict[str, str]) -> dict[str, str]:
        return _refuse_unlaunchable_env(v)

    @model_validator(mode="after")
    def _check_sweep(self) -> JobSubmit:
        if not self.sweep:
            return self
        # Sweep and --count are two surfaces for the same array machinery;
        # combining them is ambiguous (does {i} mean sweep-flat-index or
        # count-index?). Reject rather than guess.
        if self.count != 1:
            raise ValueError("sweep and count are mutually exclusive")
        keys = [ax.key for ax in self.sweep]
        if "i" in keys:
            raise ValueError("'i' is reserved for the member index; use a different sweep key")
        if len(set(keys)) != len(keys):
            raise ValueError("sweep axis keys must be unique")
        # Every axis has at least one value, so the running product never falls:
        # once it passes INT64_MAX the whole product has too, and multiplying on
        # only builds a number Python refuses to print (past 4300 digits str()
        # raises, and that error, not the cap, became the 422's message).
        total = 1
        for ax in self.sweep:
            total *= len(ax.values)
            if total > INT64_MAX:
                raise ValueError(f"sweep expands to more than {INT64_MAX} members; cap is 1000")
        if total > 1000:
            raise ValueError(f"sweep expands to {total} members; cap is 1000")
        return self


class CancelRequest(_RequestModel):
    """Optional body of POST /jobs/{id}/cancel.

    `reason` is recorded on the job_cancelled event. The body used to be
    ignored by the broker while both the client and the MCP tool accepted a
    reason — a parameter that was silently discarded (audit 2026-09-22 L7).
    """

    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=500)


class JobAdopt(_RequestModel):
    """Body of POST /adopt: register a process that is ALREADY running on `host`
    as a job (docs/adoption.md). Deliberately not a JobSubmit: nothing is
    launched, so none of the launch/queue knobs (env, retries, timeouts,
    preemption, arrays, dependencies) apply, and `extra="forbid"` says so rather
    than ignoring them."""

    model_config = ConfigDict(extra="forbid")

    pid: int = Field(..., ge=1, le=INT64_MAX)
    # /proc/<pid>/stat field 22. With `pid` it names one process; the worker
    # refuses the adoption if the pid it finds started at any other tick.
    start_ticks: int = Field(..., ge=0, le=INT64_MAX)
    # The worker host the process lives on. The job is bound to it.
    host: str = Field(..., min_length=1)
    project: str
    # Read from /proc by the CLI. A label for humans and the ETA/history views —
    # jobd never executes it.
    cmd: list[str] = Field(..., min_length=1)
    cwd: str
    gpu: bool = False
    vram_gb: Finite = Field(default=0, ge=0)
    submitted_via: Literal["cli", "mcp"] | None = None

    # No real process's argv or cwd holds a NUL, so such a request names nothing
    # adoptable. Refused here rather than by the JobSubmit that /adopt builds from
    # these fields, whose ValidationError would surface as a 500.
    @field_validator("cmd")
    @classmethod
    def _real_cmd(cls, v: list[str]) -> list[str]:
        return _refuse_nul_args(v, "cmd")

    @field_validator("cwd")
    @classmethod
    def _real_cwd(cls, v: str) -> str:
        return _refuse_nul(v, "cwd")


class JobInfo(BaseModel):
    id: int
    project: str
    # The name the submitter typed, when it differs from `project`. None when
    # they agree. Nullable rather than always-populated so the field reads as
    # "something was substituted here", which is the only case worth showing.
    project_label: str | None = None
    profile: str | None
    host_pin: str
    priority: int
    state: JobState
    cmd: list[str]
    cwd: str
    preemptible: bool
    worker: str | None
    submitted_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    exit_code: int | None
    vram_gb: float = 0
    ram_gb: float = 0
    cpus: int = 1
    # Caller-submitted environment variables, forwarded to the worker so the
    # workload subprocess actually receives them (the worker layers these over
    # its inherited env; jobd-internal JOBD_* vars take precedence). Trusted-
    # tailnet feature — see docs/security.md.
    env: dict[str, str] = Field(default_factory=dict)
    requires: JobRequires | None = None
    warning: str | None = None
    depends_on: list[int] = Field(default_factory=list)
    depends_on_any_exit: bool = False
    session_id: str | None = None
    fast_path: bool = False
    max_wall_s: int | None = None
    idle_timeout_s: int | None = None
    checkpoint_grace_s: int | None = None
    scheduling_timeout_s: int | None = None
    # Retries consumed so far / allowed; not_before is set while a retry waits
    # out its delay, and only while the job is queued.
    attempt: int = 0
    max_retries: int = 0
    retry_delay_s: int = 0
    # Claim counter; the worker echoes it as X-Jobd-Dispatch (see db.Job).
    dispatch_seq: int = 0
    not_before: datetime | None = None
    termination_reason: str | None = None
    # Issue #271: GPU memory peak the worker measured, and how ('process' or
    # 'card', an upper bound). None when not measured.
    peak_vram_gb: float | None = None
    peak_vram_method: str | None = None
    # RAM peak the worker sampled (GB). None when not measured.
    peak_ram_gb: float | None = None
    # Submit responses only: the project's recent measured peaks beside this
    # request's vram_gb / ram_gb. Informational; None elsewhere or without history.
    vram_history: str | None = None
    ram_history: str | None = None
    # A cancel/preempt the worker has not honoured yet ('cancel' | 'preempt');
    # None once it completes the job or when nothing is pending.
    signal: str | None = None
    # Set only on an adopted job (docs/adoption.md): the foreign pid the worker
    # watches and its /proc start time. The worker reads both from here.
    adopt_pid: int | None = None
    adopt_start_ticks: int | None = None
    # Job-array grouping (all None for a standalone job). array_id is the first
    # member's job id; array_index is 0-based; array_size is the member count.
    array_id: int | None = None
    array_index: int | None = None
    array_size: int | None = None
    # Time-estimation fields (None for terminal jobs and when no history bucket).
    # Always quoted in seconds; CLI formats. eta_basis identifies the source
    # so callers can distinguish "history-N=12" from "insufficient-history-N=2".
    eta_p50_s: float | None = None
    eta_p90_s: float | None = None
    eta_remaining_p50_s: float | None = None
    eta_remaining_p90_s: float | None = None
    eta_start_p50_s: float | None = None
    eta_basis: str | None = None
    eta_clipped: bool = False
    submitted_via: Literal["cli", "mcp"] | None = None

    @field_serializer("submitted_at", "started_at", "finished_at", "not_before", when_used="always")
    def _ser_dt(self, v: datetime | None) -> str | None:
        return _as_utc_iso(v)


class WorkerInfo(BaseModel):
    host: str
    host_aliases: list[str]
    last_heartbeat: datetime
    state: str
    free_vram_gb: float
    unregistered_vram_gb: float = 0.0
    free_ram_gb: float
    idle_cpus: int
    arch: str
    os: str
    gpu: bool
    tags: list[str]
    mount_roots: list[str] = Field(default_factory=list)
    # Slot usage for multislotting: `running` jobs out of `max_concurrent`.
    max_concurrent: int = 1
    running: int = 0
    # The jobd version the worker process is running. None = a worker old enough
    # not to report it (the field is additive), which is itself the answer to
    # "is this worker stale?" — see WorkerHeartbeat.version.
    version: str | None = None

    @field_serializer("last_heartbeat", when_used="always")
    def _ser_dt(self, v: datetime) -> str | None:
        return _as_utc_iso(v)


class WorkerHeartbeat(_RequestModel):
    host: str
    free_vram_gb: Finite
    unregistered_vram_gb: Finite
    free_ram_gb: Finite
    idle_cpus: Int64
    host_aliases: list[str] = Field(default_factory=list)
    arch: str = "unknown"
    os: str = "unknown"
    gpu: bool = False
    tags: list[str] = Field(default_factory=list)
    mount_roots: list[str] = Field(default_factory=list)
    # Multislotting observability: the worker's JOBD_WORKER_MAX_CONCURRENT_JOBS
    # and its live in-flight job count. Defaults (1/0) keep pre-field workers
    # reading as single-slot, idle.
    max_concurrent: Int64 = 1
    running: Int64 = 0
    # SIGTERM-drain Phase 2 (docs/runbook.md, "Drain / restart a worker"): the job ids this
    # worker currently holds in flight. None = old worker that doesn't report;
    # the broker's heartbeat reconcile skips it entirely. An empty list is a
    # real claim of "nothing in flight" and DOES reconcile.
    in_flight_job_ids: list[Int64] | None = None
    # Issue #7 (per-job PID inventory): {job_id: [pids]} — each job's
    # top-level pid plus its live scope-cgroup pids. Feeds /gpu-holders'
    # known/job_id/worker attribution. None = old worker that doesn't report.
    # JSON keys are strings; typed as the job ids they are, so one that is not
    # (a word, "²", 2**63) is refused here rather than stored and then failing
    # int() in the reconcile or in /gpu-holders.
    in_flight_pids: dict[Int64, list[Int64]] | None = None
    # Improvement audit 2026-07-12: the worker's own `jobd.__version__`. Workers
    # are upgraded host-by-host over SSH, so the fleet routinely runs mixed
    # versions — and until now the broker had no way to know: a worker running
    # code from three releases ago was indistinguishable from a current one.
    # None = a worker predating this field (which answers the question anyway).
    # Surfaced on GET /workers and as jobd_worker_version_info{host,version}, so
    # `count(count by (version) (jobd_worker_version_info)) > 1` alerts on drift.
    version: str | None = None


class NextJobQuery(_RequestModel):
    host: str
    free_vram_gb: Finite
    unregistered_vram_gb: Finite
    free_ram_gb: Finite
    idle_cpus: Int64
    arch: str = "unknown"
    os: str = "unknown"
    gpu: bool = False
    tags: list[str] = Field(default_factory=list)
    mount_roots: list[str] = Field(default_factory=list)
    # Server-side long-poll: seconds the broker may hold this request waiting for
    # a dispatchable job before returning null. 0 (default) = legacy instant
    # return, so older workers and tests that don't set it are unaffected.
    wait_s: Finite = 0.0


class AdmissionRefusal(_RequestModel):
    """Worker-side refusal payload posted to /jobs/{id}/refuse-admission.

    Fields mirror `gpu_admission_check` in the worker — `required_gb` is
    what the matcher said the job needs, `free_gb` is the live nvidia-smi
    reading at the moment of decision, `foreign_*` identifies the
    non-jobd-owned holders driving the contention.
    """

    # reason routes the broker's handling: "gpu_contention" (default, the
    # original VRAM-admission path) or "cwd_missing" (the worker found the job's
    # cwd absent on this host -> exclude this host + re-route, or fail unreachable).
    reason: str = "gpu_contention"
    cwd: str | None = None
    # Optional so a cwd_missing refusal can omit them; the GPU path still sends both.
    required_gb: Finite | None = None
    free_gb: Finite | None = None
    foreign_pids: list[Int64] = Field(default_factory=list)
    foreign_vram_gb: Finite = 0.0


class CompletePayload(BaseModel):
    """Worker's terminal report to POST /jobs/{id}/complete.

    Typed for the same reason the config-mutation endpoints are (audit
    2026-07-01 #25 / 2026-07-05): an untyped dict let a malformed worker
    payload store a non-int exit_code in an int column, and a missing body
    raised an opaque 422 with no field names. final_state still gets its
    richer terminal-set validation in the handler (400 with the allowed set)."""

    exit_code: Int64 | None = None
    final_state: str | None = None
    termination_reason: str | None = None
    # Issue #271: the job's GPU memory peak and how it was measured ('process'
    # or 'card'). Absent from an older worker's report. Not validated here: a
    # bad pair is dropped by the handler, because refusing the report would
    # lose the job's outcome (a 4xx is never retried).
    peak_vram_gb: float | None = None
    peak_vram_method: str | None = None
    # The job's RAM peak; not validated here for the same reason.
    peak_ram_gb: float | None = None


class ClassifyRequest(BaseModel):
    cmd: str


class SetPriorityRequest(BaseModel):
    """Body for POST /projects/{name}. A pydantic model (not a raw dict) so a
    missing/non-integer `priority` fails validation with 422 instead of the
    handler raising KeyError/ValueError -> 500. The [0,100] clamp stays in the
    handler (out-of-range is clamped, not rejected, preserving prior behavior)."""

    priority: Int64


class NudgePriorityRequest(BaseModel):
    """Body for POST /projects/{name}/nudge. See SetPriorityRequest re: 422."""

    delta: Int64


class ClassifyResult(BaseModel):
    heavy: bool
    rule_id: str | None = None
    suggest_profile: str | None = None
    confidence: Literal["high", "medium", "low"] | None = None
    reason: str | None = None


# The complete event vocabulary this system emits — every broker emit_event()
# name and every worker _post_event() name. ONE definition (audit 2026-07-15
# Q-1/Sec-A): the Prometheus counter buckets anything outside it to "other"
# (free-form ingest names must not mint unbounded label cardinality), and the
# MCP jobd_events schema derives its documented filter values from it instead
# of hand-listing them (the hand list was stale within a day of shipping).
# Hook/MCP-ingested events may use names beyond this set by design — they land
# in events.jsonl at full fidelity; only the metric label is bucketed.
KNOWN_EVENTS = frozenset(
    {
        # job lifecycle (broker)
        "job_submitted",
        # An already-running process was registered as a job (POST /adopt). It
        # is created RUNNING, so no job_submitted/dispatched/started precede it.
        "job_adopted",
        "job_dispatched",
        "job_started",
        "job_completed",
        "job_retry_scheduled",
        "job_cancelled",
        "job_orphaned",
        "job_resurrected",
        "job_uncancelled",
        "scheduling_timeout",
        "dispatch_skip",
        "admission_blocked",
        "auto_preempt",
        "checkpoint_complete",
        "cwd_refused",
        "submit_warning",
        # `submit_warning` fires once per job whatever warned, so it cannot say
        # WHICH of the independent causes did. These name them. Every one
        # must be listed here: an unlisted name still reaches events.jsonl but
        # its metric collapses into the "other" bucket, so an alert written
        # against it would never fire and would look healthy doing it.
        "unknown_project",
        "preflight_warning",
        "cwd_route_warning",
        "serialization_warning",
        "gpu_contention_warning",
        "vram_fit_warning",
        "ram_fit_warning",
        "sweep_warning",
        # cwd supplied a job's scheduling identity because the typed name was
        # not a registered project. Distinct from `unknown_project` (which is
        # now the strictly-worse case: nothing identified the job at all), so a
        # rising rate here reads as "roots are working" while a rising rate
        # there still reads as "someone's work is being priced at 40".
        "cwd_identity_applied",
        # The sweep declined to run its time-based terminal phases because the
        # broker had not been observing the interval it would otherwise have
        # reasoned about (fresh start, or a suspend/stall gap). Audit H-1.
        "reclaim_suppressed",
        # retention (broker)
        "jobs_pruned",
        "logs_pruned",
        "env_scrubbed",
        # worker lifecycle (broker-observed)
        "worker_registered",
        "worker_offline",
        "worker_stale",
        "version_drift",
        # worker-posted
        "worker_shutdown",
        "watchdog_fired",
        "stale_scope_sweep",
    }
)


class EventIngest(_RequestModel):
    source: Literal["worker", "hook", "mcp"]
    # Free-form BY DESIGN (hooks name their own events) but bounded: an
    # unbounded name would land verbatim in events.jsonl rows and error logs.
    event: str = Field(min_length=1, max_length=64)
    job_id: Int64 | None = None
    project: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)

    # Envelope fields _emit_event sets itself (ts server-side; the rest are
    # explicit params). A payload key shadowing one used to blow up the call
    # with "got multiple values for keyword argument" — an uncaught 500. 422
    # instead; it also closes the only route to forging envelope fields.
    _RESERVED_ENVELOPE_KEYS: ClassVar[frozenset[str]] = frozenset(
        {"ts", "source", "event", "job_id", "project"}
    )

    @field_validator("payload")
    @classmethod
    def _reject_reserved_envelope_keys(cls, v: dict[str, Any]) -> dict[str, Any]:
        collisions = cls._RESERVED_ENVELOPE_KEYS.intersection(v)
        if collisions:
            raise ValueError(
                f"payload keys collide with reserved event envelope fields: {sorted(collisions)}"
            )
        return v


class ProjectPriority(BaseModel):
    name: str
    priority: int = Field(ge=0, le=100)


class ProfileSpec(BaseModel):
    name: str
    vram_gb: float = 0
    ram_gb: float = 0
    cpus: int = 1
    expected_runtime: str = "1h"
    preemptible: bool = False
    host_hint: str = "any"
    exclusive: bool = False
    fast_path: bool = False
    requires: JobRequires | None = None


# Sources for a resolved field, in precedence order from highest (cli) to
# lowest (global). Surfaced via /resolve so callers can debug *why* a job
# wound up with a particular value.
ResolutionSource = Literal["cli", "project_default", "profile", "global"]


class FieldResolution(BaseModel):
    value: Any
    source: ResolutionSource


class ResolvedConfig(BaseModel):
    """The effective per-job config the broker would apply at submit time,
    plus the source of each field. Returned by POST /resolve. No Job row is
    created.
    """

    project: str
    project_label: str
    matched_root: str | None = None
    effective_priority: FieldResolution
    effective_host_pin: FieldResolution
    effective_max_wall_s: FieldResolution
    effective_idle_timeout_s: FieldResolution
    effective_checkpoint_grace_s: FieldResolution
    effective_preemptible: FieldResolution
    effective_requires: FieldResolution
    effective_escalate_to_arc: FieldResolution
    submit_warning: str | None = None
