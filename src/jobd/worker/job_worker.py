"""jobd worker daemon — one per host.

Responsibilities:
- Heartbeat every 5s with current resource snapshot
- Long-poll /next-job
- Execute assigned job in a transient systemd user-scope, stream logs back
- Poll /jobs/{id}/signal for cancel/preempt requests
- Report terminal status via /jobs/{id}/complete
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import logging
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import httpx
import psutil

from jobd import __version__ as _jobd_version
from jobd import cgroup_walk as _cgroup_walk
from jobd import procident as _procident
from jobd import subreaper as _subreaper
from jobd.envnum import env_number

from . import adopt as _adopt
from .capabilities import Capabilities
from .capabilities import _load_config_overrides as _load_worker_config
from .capabilities import detect as _detect_caps
from .capabilities import with_current_power as _with_current_power
from .output import OutputSender

# subreaper + cgroup_walk ship in the jobd package alongside this worker module,
# so they import directly (no sys.path juggling). _REAPER_OK stays as the flag
# the job-finalize path reads; a broken import now fails loudly at load — a
# broken install — rather than silently disabling orphan reaping.
_REAPER_OK = True

try:
    import pynvml
except Exception:
    pynvml = None

# NVML is initialized on first use, not at import: on a host whose GPU driver
# is hung, nvmlInit() blocks, and importing this module (`jobd-worker --help`,
# the test suite) must not block with it. None = not tried yet; the first
# _nvml_ok() call tries once and keeps the answer, as the import-time call did.
# The heartbeat thread and the main loop both probe on their first pass, so the
# probes (this and _caps()) share one lock: one thread probes, the rest wait for
# its answer, and the two probes never overlap, as they could not at import.
_NVML_OK: bool | None = None
_PROBE_LOCK = threading.Lock()


def _nvml_ok() -> bool:
    global _NVML_OK
    with _PROBE_LOCK:
        if _NVML_OK is None:
            try:
                pynvml.nvmlInit()
                _NVML_OK = True
            except Exception as e:
                # Logged once (the answer is kept): a GPU host whose driver and
                # library disagree otherwise reports 0 free VRAM with no reason.
                log.warning(
                    "NVML did not start, so this worker reports no GPU memory: %s",
                    "the pynvml binding is not installed" if pynvml is None else e,
                )
                _NVML_OK = False
        return _NVML_OK


HEARTBEAT_INTERVAL_S = 5.0
SIGNAL_POLL_INTERVAL_S = 2.0
# How long a failed job's scope gets to reach its final state in systemd before
# its end reason is read as it stands. It takes milliseconds.
SCOPE_SETTLE_S = 5.0
POLL_TIMEOUT_S = 30.0


def _waitable(seconds: float) -> float:
    """`seconds` as a timeout every threading wait accepts: at most
    threading.TIMEOUT_MAX (about 292 years on Linux). A longer finite timeout
    raises OverflowError from `Thread.join`, and inside a `threading.Timer`,
    where it kills the timer's thread and the action never runs."""
    return min(seconds, threading.TIMEOUT_MAX)


def _finite_seconds(name: str, default: float) -> float:
    """A number of seconds from env (`default` when unset or blank). A value
    that is not a finite number raises ValueError naming the variable: `inf`
    parses as a float, and a wait of `inf` raises OverflowError out of
    `Thread.join` and inside a `threading.Timer`, in the middle of a drain or
    in place of a SIGKILL."""
    v = env_number(name, default, float, refuse_nan=False)
    if not math.isfinite(v):
        raise ValueError(
            f"{name}={os.environ.get(name, '').strip()!r} is not a finite number: write the "
            f"bare number of seconds, or unset it for the default, {default!r}"
        )
    return v


def _watchdog_kill_grace_s() -> float:
    """JOBD_WORKER_WATCHDOG_KILL_GRACE_S, default 60; one that is not a finite
    number raises."""
    return _finite_seconds("JOBD_WORKER_WATCHDOG_KILL_GRACE_S", 60.0)


# Grace between a watchdog SIGTERM and the forced SIGKILL. Matches the broker
# cancel path's default grace so escalation is bounded the same way whether it
# comes from the kill timer or the post-loop proc.wait(). Env-tunable so ops can
# shorten it for fast-failing fleets (and the live escalation test can too).
WATCHDOG_KILL_GRACE_S = _watchdog_kill_grace_s()

# Retry for the terminal /complete POST. The endpoint is idempotent (returns
# current info if the job is already terminal), so re-POSTing is safe. It retries
# until the broker answers: a result given up on is lost for good (2026-12-02).
_COMPLETE_RETRY_BACKOFF_S = (1, 2, 4, 8)  # the first sleeps between attempts
_COMPLETE_RETRY_CAP_S = 15  # every sleep after those
# Bound the post-SIGKILL wait so a D-state / frozen-mount process can't wedge
# the worker slot forever (bare proc.wait() can block indefinitely).
_POST_KILL_WAIT_S = 30
# How long a finished job waits for output still held for the broker to go out:
# once before its result is reported, so the log is whole when the job reads as
# finished, and once after, when the broker is known to answer.
_OUTPUT_FLUSH_S = 30.0

_CAPS: Capabilities | None = None


def _caps() -> Capabilities:
    """This host's capabilities, detected once, on first use (detection probes
    NVML), with the power-supply tag read again on each call: it follows the
    plug, and the broker routes `needs: [always-on]` by every heartbeat's tags."""
    global _CAPS
    with _PROBE_LOCK:
        if _CAPS is None:
            _CAPS = _detect_caps()
        caps = _CAPS
    return _with_current_power(caps)


# `tracked_pids` is mutated by job threads (add at dispatch, discard at
# finalize) while the heartbeat thread snapshots it for NVML foreign-VRAM
# accounting. A plain set copy isn't atomic w.r.t. concurrent add/discard, so
# every read/write goes through this lock via the helpers below.
_tracked_pids_lock = threading.Lock()


log = logging.getLogger("jobd.worker")


class _JournalPriorityFormatter(logging.Formatter):
    """Prefix each line with the syslog priority systemd expects.

    Under systemd the worker's stderr is wired straight to the journal
    (`StandardError=journal`), and systemd tags every line from that stream with ONE
    priority — so before this migration a routine "starting job 2941" and a real
    "heartbeat error" were recorded identically, and `journalctl -p err` was useless.

    systemd parses a leading `<N>` kernel-style prefix and uses it as the record's
    priority, which gets us real levels with no dependency on python-systemd. We only
    emit the prefix when systemd is actually consuming the stream — it sets
    JOURNAL_STREAM for exactly this purpose — so an interactive run stays readable.
    """

    _PRIORITY = {
        logging.CRITICAL: 2,
        logging.ERROR: 3,
        logging.WARNING: 4,
        logging.INFO: 6,
        logging.DEBUG: 7,
    }

    def __init__(self, *, journal: bool) -> None:
        super().__init__("[worker] %(message)s")
        self._journal = journal

    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        if not self._journal:
            return msg
        prio = self._PRIORITY.get(record.levelno, 6)
        # A multi-line message needs the prefix on every line, or the tail lines land
        # at the default priority and get separated from their own error.
        return "\n".join(f"<{prio}>{line}" for line in msg.splitlines()) or msg


def _setup_logging() -> None:
    """Wire worker logs to stderr, with real levels. Idempotent."""
    if log.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_JournalPriorityFormatter(journal=bool(os.environ.get("JOURNAL_STREAM"))))
    log.addHandler(handler)
    # A typo'd level ("DEUBG") must not take the worker down: setLevel raises
    # ValueError on unknown names, and under Restart=on-failure that is a crash
    # LOOP, at import time, from an env var (audit 2026-07-15 L-3).
    level = os.environ.get("JOBD_LOG_LEVEL", "INFO").upper()
    if level not in logging.getLevelNamesMapping():
        log.setLevel(logging.INFO)
        log.warning("JOBD_LOG_LEVEL=%r is not a log level; using INFO", level)
    else:
        log.setLevel(level)
    log.propagate = False


def _tracked_pids_add(tracked_pids: set[int], pid: int) -> None:
    with _tracked_pids_lock:
        tracked_pids.add(pid)


def _tracked_pids_discard(tracked_pids: set[int], pid: int) -> None:
    with _tracked_pids_lock:
        tracked_pids.discard(pid)


def _tracked_pids_snapshot(tracked_pids: set[int]) -> set[int]:
    """Return a consistent copy of `tracked_pids` for the heartbeat read path.

    Hold time is minimal — copy under lock, compute (NVML/cgroup walks) outside.
    """
    with _tracked_pids_lock:
        return set(tracked_pids)


def _post_event(client, event, *, job_id=None, project=None, **payload):
    """Best-effort audit-event POST to broker /events.

    Builds the schema-v2 envelope (broker stamps `ts` server-side per spec
    §3 Q2). Network and HTTP errors are swallowed to stderr — the worker
    hot path must not fail because of an audit write.
    """
    body: dict = {"source": "worker", "event": event, "payload": payload}
    if job_id is not None:
        body["job_id"] = job_id
    if project is not None:
        body["project"] = project
    try:
        client.post("/events", json=body, timeout=2.0)
    except Exception as e:
        # The job whose history now has a hole, when the event has one.
        what = event if job_id is None else f"{event}, job {job_id}"
        log.error("/events POST failed (%s): %s", what, e)


# #42 multi-tenant per-host co-routing. Default 1 preserves single-slot
# behavior. When >1, the worker may dispatch multiple jobs concurrently;
# resource_snapshot() reports raw NVML/psutil readings minus the sum of
# in-flight ads so the broker matcher only sees true-available capacity.
# The live admission gate at /next-job (#41) remains the safety net for
# overstated ads or foreign holders.
def _max_concurrent_jobs() -> int:
    """In-flight slots: JOBD_WORKER_MAX_CONCURRENT_JOBS, at least 1. A value
    that is not a whole number raises (`main` checks it at start-up)."""
    return max(1, env_number("JOBD_WORKER_MAX_CONCURRENT_JOBS", 1, int))


# Per-job in-flight allocation. Keyed by job_id; each entry carries the ad
# the matcher used (vram_gb, ram_gb, cpus) so `resource_snapshot` can
# subtract pending claims from raw NVML/psutil readings. Mutated under
# `_in_flight_lock` to keep heartbeat reads consistent with poll-loop
# add/remove.
_in_flight: dict[int, dict[str, float]] = {}
_in_flight_lock = threading.Lock()

# A job id names a job, not one run of it: the broker can hand a requeued job
# back to the host still running its first claim (an idempotent job reclaimed
# from a worker that froze, then thawed), so two runs of one job can be live
# here at once. Each per-job registry keeps the entry of the claim that
# registered last, and a side table (`<registry>_claims`: job id -> (claim,
# entry)) records which claim made it. A run's teardown releases an entry only
# if its own claim made it, so the first run's `finally` cannot erase the live
# second run from the heartbeat. A claim is the job dict `/next-job` returned;
# `_reserve_and_dispatch` names it on the thread the run executes on.
_claim_local = threading.local()
_in_flight_claims: dict[int, tuple[object, object]] = {}


def _current_claim() -> dict | None:
    """The claim the calling thread runs, None on any other thread."""
    return getattr(_claim_local, "claim", None)


def _run_claim(job: dict, run_in_thread) -> None:
    """Thread body for one claim: name it on this thread, then run it."""
    _claim_local.claim = job
    run_in_thread(job)


def _release_claimed(registry: dict, claims: dict, job_id: int):
    """Pop and return `registry[job_id]`, unless the entry there now was made by
    a different claim than the calling thread's (it is then that run's to
    release: None). A thread that runs no claim releases any entry. The caller
    holds the registry's lock."""
    claim = _current_claim()
    made = claims.get(job_id)
    if (
        claim is not None
        and made is not None
        and made[0] is not None
        and made[0] is not claim
        and job_id in registry
        and made[1] is registry[job_id]
    ):
        return None
    claims.pop(job_id, None)
    return registry.pop(job_id, None)


def _allocations_total() -> tuple[float, float, int]:
    """Return (vram_gb, ram_gb, cpus) summed across in-flight jobs."""
    with _in_flight_lock:
        if not _in_flight:
            return 0.0, 0.0, 0
        v = sum(float(a.get("vram_gb") or 0) for a in _in_flight.values())
        r = sum(float(a.get("ram_gb") or 0) for a in _in_flight.values())
        c = sum(int(a.get("cpus") or 0) for a in _in_flight.values())
    return v, r, c


def _in_flight_entry(job: dict) -> dict[str, float]:
    return {
        "vram_gb": effective_vram_request_gb_from_job(job),
        "ram_gb": float(job.get("ram_gb") or 0),
        "cpus": int(job.get("cpus") or 0),
    }


def _register_in_flight(job: dict) -> None:
    with _in_flight_lock:
        entry = _in_flight[int(job["id"])] = _in_flight_entry(job)
        _in_flight_claims[int(job["id"])] = (job, entry)


def _unregister_in_flight(job_id: int) -> None:
    with _in_flight_lock:
        _release_claimed(_in_flight, _in_flight_claims, job_id)


# SIGTERM drain (docs/runbook.md, "Drain / restart a worker"). `_drain_event` flips once when
# shutdown begins and is never cleared in production. `_drain_hooks` maps
# job_id -> callable(reason, grace_cap_s) that routes the job through its
# preempt machinery; run_job registers its hook right after Popen and
# unregisters at finalize. The hook map and the flag together close the
# dispatch/registration gap race: drain sets the flag BEFORE invoking hooks,
# and run_job re-checks the flag right after registering (plus refuses to
# Popen at all once draining).
_drain_event = threading.Event()
_drain_hooks: dict[int, Callable[[str, float], None]] = {}
_drain_hooks_lock = threading.Lock()
_drain_hook_claims: dict[int, tuple[object, object]] = {}

DRAIN_GRACE_DEFAULT_S = 60.0
DRAIN_JOIN_MARGIN_S = 15.0


def _drain_grace_s() -> float:
    """Per-job grace budget during a drain (JOBD_WORKER_DRAIN_GRACE_S,
    default 60). Caps each job's checkpoint_grace_s so a 300s checkpoint
    window can't pin shutdown past the systemd stop budget — raising this
    requires raising TimeoutStopSec in job-worker.service in step. Zero or
    negative is the default too; a value that is not a finite number raises
    (`main` checks it at start-up)."""
    v = _finite_seconds("JOBD_WORKER_DRAIN_GRACE_S", DRAIN_GRACE_DEFAULT_S)
    return v if v > 0 else DRAIN_GRACE_DEFAULT_S


def _register_drain_hook(job_id: int, hook: Callable[[str, float], None]) -> None:
    with _drain_hooks_lock:
        _drain_hooks[job_id] = hook
        _drain_hook_claims[job_id] = (_current_claim(), hook)


def _unregister_drain_hook(job_id: int) -> None:
    with _drain_hooks_lock:
        _release_claimed(_drain_hooks, _drain_hook_claims, job_id)


def drain_in_flight(
    job_threads: list[threading.Thread],
    *,
    grace_s: float,
    join_margin_s: float = DRAIN_JOIN_MARGIN_S,
) -> dict:
    """Signal every in-flight job through its drain hook, then join the job
    threads against one shared deadline (grace + margin). Threads still alive
    at the deadline are abandoned — counted, logged by the caller, and left
    for the broker's reconcile backstop. Returns {"signaled", "aborted"}."""
    _drain_event.set()
    with _drain_hooks_lock:
        hooks = list(_drain_hooks.items())
    for jid, hook in hooks:
        try:
            hook("worker_shutdown", grace_s)
        except Exception as e:
            log.error("drain hook for job %s failed: %s", jid, e)
    deadline = time.monotonic() + grace_s + join_margin_s
    for t in job_threads:
        t.join(_waitable(max(0.0, deadline - time.monotonic())))
    aborted = sum(1 for t in job_threads if t.is_alive())
    return {"signaled": len(hooks), "aborted": aborted}


def _make_shutdown_handler(stop_event: threading.Event):
    """Flag-only SIGTERM/SIGINT handler. The handler runs in the main thread,
    which may be inside an httpx call on the shared client — re-entering the
    client here can deadlock on its pool lock, and sys.exit() kills daemon job
    threads without running their finally blocks (workload never signaled,
    /complete never posted). All real shutdown work happens after the poll
    loop observes stop_event."""

    def _handler(_signum, _frame):
        stop_event.set()

    return _handler


def _graceful_shutdown(client, job_threads: list[threading.Thread]) -> dict:
    """Drain in-flight jobs, then post the worker_shutdown audit event with
    the drain summary. Runs in the main thread after the poll loop exits."""
    summary = drain_in_flight(job_threads, grace_s=_drain_grace_s())
    _post_event(client, "worker_shutdown", host=hostname(), **summary)
    return summary


_DEFAULT_JOBD_URL = "http://127.0.0.1:8765"
_ANY_JOBD_SCOPE_RE = re.compile(r"^jobd-(?:[0-9a-f]{8}-)?\d+\.scope\Z")


def scope_namespace(jobd_url: str) -> str:
    """Eight hex characters naming the broker a scope belongs to.

    Ownership has to be readable off the unit itself: the startup sweep kills
    scopes, and a name holding only the job id cannot say whose job it is.
    """
    normalised = jobd_url.strip().rstrip("/").lower()
    return hashlib.sha256(normalised.encode()).hexdigest()[:8]


_scope_ns = scope_namespace(os.environ.get("JOBD_URL", _DEFAULT_JOBD_URL))


def set_scope_namespace(jobd_url: str) -> None:
    """Bind this worker's scope names to its broker. Called once, from main(),
    before the sweep and before any job is launched."""
    global _scope_ns
    _scope_ns = scope_namespace(jobd_url)


def scope_unit_name(job_id: int) -> str:
    return f"jobd-{_scope_ns}-{job_id}.scope"


def _sweep_stale_scopes() -> list[str]:
    """Kill leftover jobd-<ns>-<id>.scope units from a previous worker incarnation
    (SIGTERM-drain Phase 3, docs/runbook.md, "Drain / restart a worker").

    Scopes live outside the worker service's cgroup, so workloads survive an
    undrained worker death. The broker's heartbeat reconcile then requeues
    their (idempotent) jobs — and a re-dispatch would double-execute against
    the still-running old workload. Sweeping at startup, before the first
    poll, closes that window.

    Only scopes in this worker's own namespace are stale by definition. A scope
    from another broker's worker under the same uid is a job that is running
    right now, and an un-namespaced jobd-<id>.scope (made before 0.5.46) cannot
    be attributed to anyone, so both are left alone and named in a warning.
    """
    own_scope_re = re.compile(rf"^jobd-{_scope_ns}-\d+\.scope\Z")
    systemctl = shutil.which("systemctl")
    if systemctl is None:
        return []
    try:
        out = subprocess.run(
            [
                systemctl,
                "--user",
                "list-units",
                "--type=scope",
                "--all",
                "--plain",
                "--no-legend",
                "jobd-*.scope",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
    except Exception as e:
        log.error("stale-scope sweep: list-units failed: %s", e)
        return []
    swept: list[str] = []
    not_ours: list[str] = []
    for line in out.splitlines():
        fields = line.split()
        unit = fields[0] if fields else ""
        if not own_scope_re.match(unit):
            if _ANY_JOBD_SCOPE_RE.match(unit):
                not_ours.append(unit)
            continue
        try:
            scope_path = _cgroup_walk.resolve_user_scope_path(unit)
            if scope_path is not None:
                killed = _cgroup_walk.kill_scope(scope_path)
            else:
                killed = []
                subprocess.run(
                    [systemctl, "--user", "kill", "--signal=KILL", unit],
                    check=False,
                    timeout=5,
                )
        except Exception as e:
            log.error("stale-scope sweep: %s: %s", unit, e)
            continue
        swept.append(unit)
        log.info("stale-scope sweep: killed %s (%s pid(s))", unit, len(killed))
    if not_ours:
        log.warning(
            "stale-scope sweep: left %d jobd scope(s) alone that are not in this "
            "worker's namespace (%s): %s. If one is a leftover from a worker older "
            "than 0.5.46, stop it with `systemctl --user kill --signal=KILL <unit>`.",
            len(not_ours),
            _scope_ns,
            ", ".join(not_ours),
        )
    return swept


def _running_count() -> int:
    """Live count of in-flight jobs, for the heartbeat `running` slot field."""
    with _in_flight_lock:
        return len(_in_flight)


def _in_flight_ids() -> list[int]:
    """Sorted in-flight job ids for the heartbeat `in_flight_job_ids` report —
    the broker reconciles its ASSIGNED/RUNNING claims for this host against
    it, catching jobs a restarted worker no longer knows about (SIGTERM-drain
    Phase 2, docs/runbook.md, "Drain / restart a worker")."""
    with _in_flight_lock:
        return sorted(_in_flight.keys())


# Issue #7 (per-job PID inventory): job_id -> top-level Popen pid, registered
# by run_job right after Popen. The heartbeat report expands each entry with
# the job's live scope-cgroup pids — the same ownership boundary
# _effective_owned_pids uses — so the broker can tag probed GPU holders as
# jobd-owned (`/gpu-holders` known/job_id/worker fields).
_in_flight_pids: dict[int, int] = {}
_in_flight_pids_lock = threading.Lock()
_in_flight_pid_claims: dict[int, tuple[object, object]] = {}


def _register_in_flight_pid(job_id: int, pid: int) -> None:
    with _in_flight_pids_lock:
        _in_flight_pids[job_id] = pid
        _in_flight_pid_claims[job_id] = (_current_claim(), pid)


def _unregister_in_flight_pid(job_id: int) -> None:
    with _in_flight_pids_lock:
        _release_claimed(_in_flight_pids, _in_flight_pid_claims, job_id)


def _in_flight_pid_map() -> dict[str, list[int]]:
    """{job_id: [pids]} for the heartbeat `in_flight_pids` report — the
    top-level Popen pid plus the job's live scope-cgroup pids. Keys are
    strings (JSON object keys). Best-effort on the cgroup read, mirroring
    _effective_owned_pids."""
    with _in_flight_pids_lock:
        items = list(_in_flight_pids.items())
    out: dict[str, list[int]] = {}
    for jid, pid in items:
        pids = [pid]
        if _REAPER_OK:
            try:
                scope_path = _cgroup_walk.resolve_user_scope_path(scope_unit_name(jid))
                if scope_path is not None:
                    pids.extend(p for p in _cgroup_walk.list_scope_pids(scope_path) if p != pid)
            except Exception as e:
                log.error("in-flight pid map: cgroup read failed for job %s: %s", jid, e)
        out[str(jid)] = pids
    return out


def _effective_owned_pids(tracked_pids: set[int]) -> set[int]:
    """The full set of GPU pids this worker owns, for NVML foreign-VRAM exclusion.

    `tracked_pids` holds the single pid this worker Popen'd. That pid is the
    job's top-level process, but a GPU job's CUDA contexts can live in FORKED
    CHILDREN under different pids — DDP/accelerate/dataloader workers, or a
    bash -c that spawns the trainer. NVML reports whichever pid actually holds
    the VRAM, so excluding only `tracked_pids` mis-counts the worker's OWN
    children as foreign/unregistered VRAM. (Verified on an RTX 5090: a parent
    that forks a child holding the CUDA context shows NVML reporting the child
    pid, which is NOT proc.pid but IS in the scope cgroup.procs.)

    The scope cgroup is the true ownership boundary — every pid the job spawned
    lives in it (same model the cancel/reap paths use via cgroup_walk). So the
    owned set is `tracked_pids` unioned with the live pids in every in-flight
    job's scope cgroup. Fast-path / unwrapped jobs have no scope (resolve
    returns None → contributes nothing) and their real child pid is already in
    `tracked_pids`, so both cases are covered.

    Best-effort: cgroup reads race with systemd teardown; on any error we fall
    back to the tracked_pids we already have (never fewer than the old behavior).
    """
    owned = _tracked_pids_snapshot(tracked_pids)
    owned.update(_adopted_descendant_pids())
    if not _REAPER_OK:
        return owned
    with _in_flight_lock:
        job_ids = list(_in_flight.keys())
    for jid in job_ids:
        try:
            scope_path = _cgroup_walk.resolve_user_scope_path(scope_unit_name(jid))
            if scope_path is not None:
                owned.update(_cgroup_walk.list_scope_pids(scope_path))
        except Exception as e:  # best-effort; never block a heartbeat
            log.error("cgroup-walk owned-pid resolve failed for job %s: %s", jid, e)
    return owned


# Adopted jobs (docs/adoption.md): job_id -> the foreign pid being watched. An
# adopted process has no jobd scope cgroup, so its forked children — where a GPU
# job's CUDA contexts often live — are found by walking the process tree instead.
_adopted_roots: dict[int, int] = {}
# Adopted jobs this worker already reported terminal. A heartbeat response
# computed before that report landed can still list the job; without this the
# worker would start a second watcher for a job that is over.
_adopt_done: set[int] = set()


def _adopted_descendant_pids() -> set[int]:
    """Live descendants of every adopted pid (the roots themselves are already in
    `tracked_pids`). A process that exits mid-walk simply contributes nothing."""
    with _in_flight_pids_lock:
        roots = list(_adopted_roots.values())
    out: set[int] = set()
    for root in roots:
        try:
            out.update(c.pid for c in psutil.Process(root).children(recursive=True))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return out


def _watch_adopted_job(
    client: httpx.Client, job: dict, tracked_pids: set[int], stop_event: threading.Event
) -> None:
    """Thread body for one adopted job. The in-flight reservation was taken by
    `_start_adopted_watchers`; this owns releasing it. Launches nothing."""
    job_id = int(job["id"])
    pid = int(job["adopt_pid"])
    _vram_peak_begin(job_id)
    _tracked_pids_add(tracked_pids, pid)
    _register_in_flight_pid(job_id, pid)
    with _in_flight_pids_lock:
        _adopted_roots[job_id] = pid

    def _poll_signal() -> str | None:
        try:
            r = client.get(f"/jobs/{job_id}/signal", timeout=5.0)
        except httpx.HTTPError as e:
            log.error("adopted job %s: GET /signal failed: %s", job_id, e)
            return None
        if r.status_code != 200:
            return None
        # A reply that is not a JSON object (a proxy's error page, a truncated
        # body, `null`) is a poll that read nothing, as an outage is. Raising
        # here ended the watch as a watcher crash and reported the still-running
        # process `failed`.
        # Every exception, not only ValueError: a reply nested deeper than the
        # recursion limit raises RecursionError from the JSON decoder.
        try:
            body = r.json()
        except Exception as e:  # noqa: BLE001 - any unreadable reply is no signal
            log.error("adopted job %s: GET /signal reply could not be read: %r", job_id, e)
            return None
        if not isinstance(body, dict):
            # The type, never the value: `%.200r` reprs the whole value before
            # cutting it, and a reply nested past the stack (one Python 3.14
            # parses with a large `ulimit -s`) made this line raise RecursionError,
            # which logging re-raises, so the watch ended as a crash after all.
            log.error(
                "adopted job %s: GET /signal reply is a JSON %s, not an object",
                job_id,
                type(body).__name__,
            )
            return None
        return body.get("signal")

    outcome: _adopt.AdoptOutcome | None
    try:
        outcome = _adopt.watch(
            pid,
            int(job["adopt_start_ticks"]),
            poll_signal=_poll_signal,
            stop=stop_event,
            grace_s=WATCHDOG_KILL_GRACE_S,
            interval_s=SIGNAL_POLL_INTERVAL_S,
        )
    except _adopt.AdoptRefused as e:
        log.warning("adopted job %s refused: %s", job_id, e)
        outcome = _adopt.AdoptOutcome("failed", e.reason)
    except Exception:
        log.exception("adopted job %s: watcher crashed", job_id)
        outcome = _adopt.AdoptOutcome("failed", "worker_exec_error")
    finally:
        with _in_flight_pids_lock:
            _adopted_roots.pop(job_id, None)
        _unregister_in_flight_pid(job_id)
        _tracked_pids_discard(tracked_pids, pid)
    try:
        if outcome is not None:
            log.info("adopted job %s (pid %s) ended: %s", job_id, pid, outcome)
            _post_complete_with_retry(
                client,
                job_id,
                {
                    "exit_code": None,
                    "final_state": outcome.final_state,
                    "termination_reason": outcome.termination_reason,
                    **_vram_peak_end(job_id),
                },
            )
    finally:
        _vram_peak_end(job_id)
        with _in_flight_lock:
            if outcome is not None:
                _adopt_done.add(job_id)
            _in_flight.pop(job_id, None)


def _start_adopted_watchers(
    client: httpx.Client, adopted: list[dict], tracked_pids: set[int], stop_event: threading.Event
) -> list[int]:
    """Start a watcher for each adopted job the broker lists for this host that
    is not already watched. Called from the heartbeat thread with the
    `/heartbeat` response's `adopted` list — which is also how a restarted worker
    re-learns the jobs it was watching. Returns the job ids newly taken on."""
    started: list[int] = []
    for job in adopted:
        job_id = int(job["id"])
        with _in_flight_lock:
            if job_id in _in_flight or job_id in _adopt_done:
                continue
            _in_flight[job_id] = _in_flight_entry(job)
        try:
            threading.Thread(
                target=_watch_adopted_job,
                args=(client, job, tracked_pids, stop_event),
                daemon=True,
                name=f"adopt-{job_id}",
            ).start()
        except Exception as e:  # noqa: BLE001 - RuntimeError or MemoryError, per job
            # The watcher owns releasing the reservation, and there is none. Give
            # it back so the next heartbeat that lists the job tries again, and
            # go on to the rest of the list. `Thread.start` raises RuntimeError
            # when the OS refuses a thread and MemoryError when the allocation
            # before that fails; either is this one job's.
            with _in_flight_lock:
                _in_flight.pop(job_id, None)
            log.error("adopted job %s: cannot start a watcher: %s", job_id, e)
            continue
        started.append(job_id)
    return started


def _sweep_reparented_orphans_if_solo(job_id: int, tracked_pids: set[int]) -> None:
    """Run the reparented-orphan /proc sweep, but only while this job is the
    sole one in flight -- and hold `_in_flight_lock` across BOTH the check and
    the scan.

    The sweep treats any process whose ppid is this worker and which is not in
    `tracked_pids` as a leak. That is sound only when no OTHER job is running:
    a concurrent job's fresh Popen child has ppid == this worker too. The gate
    used to be a point read released before the scan, so the poll loop could
    register job B and Popen it inside the window and B's child was SIGTERMed
    (audit 2026-09-02 L-4). `_register_in_flight` takes this same lock BEFORE
    any Popen, so with the lock held here B cannot register until the scan is
    done, and if B registered first the count is two and the sweep declines.
    The scan is a /proc listdir plus a stat read per pid -- milliseconds -- so
    the poll loop's registration is delayed by at most that.
    """
    with _in_flight_lock:
        if len(_in_flight) > 1:
            return
        try:
            known = _tracked_pids_snapshot(tracked_pids)
            killed = _subreaper.sweep_and_kill_reparented_orphans(known)
        except Exception as e:
            log.error("job %s: subreaper /proc-sweep error: %s", job_id, e)
            return
    if killed:
        log.info(
            "job %s: subreaper /proc-sweep reaped %s reparented orphan PID(s): %s",
            job_id,
            len(killed),
            killed,
        )


def _reserve_and_dispatch(
    job: dict,
    *,
    job_threads: list,
    run_in_thread,
) -> None:
    """Reserve in-flight capacity for `job` synchronously, then run it.

    Registering the reservation HERE — in the calling (poll-loop) thread,
    before this function returns — is what bounds concurrency. The poll loop's
    capacity gate reads ``len(_in_flight)`` against its max_concurrent on the
    next iteration; because the reservation is already recorded, it cannot
    claim more jobs against a stale (too-low) count and oversubscribe. The
    pre-fix code registered inside the worker thread, so between ``t.start()``
    and the thread scheduling, the gate could re-poll and overcommit.

    The job ALWAYS runs in a daemon thread, even at ``max_concurrent == 1``.
    Inline execution would park the main thread inside proc.stdout.read() for
    the whole job, so a SIGTERM drain could not start until the job ended
    naturally (docs/runbook.md, "Drain / restart a worker"). Bounded shutdown comes from the
    drain deadline plus systemd's stop-timeout KILL, not thread daemonness.
    ``run_in_thread`` is the callable that executes the job and unregisters it
    when done.
    """
    _register_in_flight(job)
    t = threading.Thread(target=_run_claim, args=(job, run_in_thread), daemon=True)
    try:
        t.start()
    except BaseException:
        # No thread, so nothing will ever release the slot: every heartbeat would
        # name the job in flight and the broker would never take it back.
        _unregister_in_flight(int(job["id"]))
        raise
    job_threads.append(t)


def hostname() -> str:
    h = socket.gethostname()
    return os.environ.get("JOBD_WORKER_HOST", h)


_MIB = 1024 * 1024


@dataclass(frozen=True)
class GpuSample:
    """One NVML reading: every CUDA process on every device, as (pid, MiB).

    MiB is None where the driver reports the process's memory as unavailable
    (`[N/A]`: every process under WSL). `card_used_mib` is the used memory of
    all devices together, read only when some process is `[N/A]`. `error` names
    a device whose process query failed, so the reading is partial. `nvml` is
    False when NVML is not up and nothing was read."""

    nvml: bool = False
    procs: tuple[tuple[int, int | None], ...] = ()
    card_used_mib: int | None = None
    error: str | None = None

    def mib(self) -> list[tuple[int, int]]:
        """(pid, MiB) with an unavailable figure read as 0, as the VRAM sums take it."""
        return [(pid, used or 0) for pid, used in self.procs]

    @property
    def per_process(self) -> bool:
        """Whether every process's own figure is known."""
        return all(used is not None for _, used in self.procs)


def gpu_sample(*, card: bool = True) -> GpuSample:
    """Read every CUDA process once, plus the card total if some figure is `[N/A]`
    and `card` is set. A device whose process query fails is skipped, as it
    always was, and named in `error`."""
    if not _nvml_ok():
        return GpuSample()
    procs: list[tuple[int, int | None]] = []
    handles = []
    error: str | None = None
    for i in range(pynvml.nvmlDeviceGetCount()):
        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
        handles.append(handle)
        try:
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                used = p.usedGpuMemory
                procs.append((p.pid, None if used is None else used // _MIB))
        except pynvml.NVMLError as e:
            error = error or f"device {i} process query failed: {e}"
    card_used_mib: int | None = None
    if card and any(used is None for _, used in procs):
        try:
            card_used_mib = sum(pynvml.nvmlDeviceGetMemoryInfo(h).used for h in handles) // _MIB
        except pynvml.NVMLError as e:
            error = error or f"memory info query failed: {e}"
    return GpuSample(True, tuple(procs), card_used_mib, error)


def nvidia_processes() -> list[tuple[int, int]]:
    """Return [(pid, MiB)] for all CUDA processes; an `[N/A]` figure reads as 0."""
    return gpu_sample(card=False).mib()


def nvidia_free_vram_gb() -> float:
    if not _nvml_ok():
        return 0.0
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return round(info.free / (1024**3), 2)
    except pynvml.NVMLError:
        return 0.0


def compute_unregistered_vram(
    nvidia_procs: Iterable[tuple[int, int]], tracked_pids: set[int]
) -> float:
    """Return unregistered VRAM in GB (rounded 2dp)."""
    mib = sum(used for pid, used in nvidia_procs if pid not in tracked_pids)
    return round(mib / 1024.0, 2)


def compute_owned_vram(nvidia_procs: Iterable[tuple[int, int]], owned_pids: set[int]) -> float:
    """VRAM (GB) actually held right now by this worker's own jobd job pids —
    the mirror of compute_unregistered_vram. Used to avoid double-counting an
    in-flight job's reservation: NVML free already reflects VRAM the job has
    allocated, so only the still-unallocated part of its ad should be reserved
    on top (M6)."""
    mib = sum(used for pid, used in nvidia_procs if pid in owned_pids)
    return round(mib / 1024.0, 2)


# Issue #271 (observe only): the most GPU memory each in-flight job held, over
# the samples `resource_snapshot` already takes (every heartbeat and /next-job
# poll), reported with the job's /complete. Nothing on the worker or the broker
# routes on it. A peak is the max over samples, so a spike shorter than the
# sampling interval is missed.
#
# "process": the sum of the figures NVML gives for the job's own pids.
# "card": NVML gives no per-process figure (`[N/A]`, as under WSL), so the
#   whole card's used memory, which is an upper bound on the job's. Taken only
#   while the job is alone on the card: this worker's sole in-flight job, and
#   every process NVML lists there is the job's. One card sample taken with
#   another job in flight, or another process on the card, voids the peak,
#   since the card total then includes that memory (a `sleep` job on a WSL
#   card other sessions were using read 22.7 GB).
# A failed sample voids the peak too: a reading that missed part of the run is
# not a peak. A void or never-sampled peak is reported as nothing, not a guess.
@dataclass
class _VramPeak:
    peak_mib: int | None = None
    card: bool = False
    void: str | None = None


_vram_peaks: dict[int, _VramPeak] = {}
_vram_peaks_lock = threading.Lock()
_vram_peak_claims: dict[int, tuple[object, object]] = {}


def _vram_peak_begin(job_id: int) -> None:
    with _vram_peaks_lock:
        peak = _vram_peaks[job_id] = _VramPeak()
        _vram_peak_claims[job_id] = (_current_claim(), peak)


def _vram_peak_end(job_id: int) -> dict:
    """Stop tracking `job_id`; return the /complete fields for its peak, or {}
    (also when the peak tracked now is another claim's run of the job)."""
    with _vram_peaks_lock:
        peak = _release_claimed(_vram_peaks, _vram_peak_claims, job_id)
    if peak is None:
        return {}
    if peak.void is not None:
        log.warning("job %s: no GPU memory peak recorded: %s", job_id, peak.void)
        return {}
    if peak.peak_mib is None:
        return {}
    return {
        "peak_vram_gb": round(peak.peak_mib / 1024.0, 2),
        "peak_vram_method": "card" if peak.card else "process",
    }


def _void_vram_peaks(reason: str) -> None:
    """Void the peak of every tracked job: a sample was lost."""
    with _vram_peaks_lock:
        for job_id, peak in _vram_peaks.items():
            if peak.void is None:
                peak.void = reason
                log.error("job %s: GPU memory peak voided: %s", job_id, reason)


# RAM each in-flight job holds, read from its scope cgroup every signal poll
# (SIGNAL_POLL_INTERVAL_S). Two readers: `resource_snapshot` reserves only the
# part of a RAM request the job does not hold yet, and /complete reports the
# peak. As with the GPU peak, it is the most any sample saw, so a shorter spike
# is missed. systemd's own MemoryPeak is no substitute: for a scope killed for
# memory it logged 675.9M while the kernel listed 4.4 GB in one of its processes
# (job 11896, 2026-12-30). A job with no scope (fast_path, adopted, no
# systemd-run) has no figure.
_RAM_PEAK_MIN_RUN_S = 1.0


@dataclass
class _RamUse:
    began: float
    now_gb: float = 0.0
    peak_gb: float = 0.0
    # Seconds into the run at the latest sample; None before the first.
    sampled_at_s: float | None = None
    void: bool = False


_ram_use: dict[int, _RamUse] = {}
_ram_use_lock = threading.Lock()
_ram_use_claims: dict[int, tuple[object, object]] = {}


def _ram_use_begin(job_id: int) -> None:
    with _ram_use_lock:
        use = _ram_use[job_id] = _RamUse(began=time.monotonic())
        _ram_use_claims[job_id] = (_current_claim(), use)


def _ram_use_end(job_id: int) -> dict:
    """Stop tracking `job_id`; return the /complete field for its peak, or {}.

    A job last sampled in its first second has none: that sample saw the
    launcher, not the work."""
    with _ram_use_lock:
        use = _release_claimed(_ram_use, _ram_use_claims, job_id)
        if use is None or use.void or (use.sampled_at_s or 0.0) < _RAM_PEAK_MIN_RUN_S:
            return {}
        return {"peak_ram_gb": round(use.peak_gb, 2)}


def _sample_ram_use(job_id: int) -> None:
    """Read what `job_id` holds now and fold it into its peak. Never raises:
    it runs on the thread that also runs the job's watchdogs."""
    with _ram_use_lock:
        use = _ram_use.get(job_id)
    if use is None or not _REAPER_OK:
        return
    try:
        scope_path = _cgroup_walk.resolve_user_scope_path(scope_unit_name(job_id))
        held = None if scope_path is None else _cgroup_walk.scope_ram_bytes(scope_path)
    except Exception as e:
        # A peak that missed part of the run is not a peak, so report none.
        with _ram_use_lock:
            first, use.void = not use.void, True
        if first:
            log.error("job %s: no RAM peak recorded, its cgroup could not be read: %r", job_id, e)
        return
    if held is None:
        return
    with _ram_use_lock:
        use.now_gb = held / (1024**3)
        use.peak_gb = max(use.peak_gb, use.now_gb)
        use.sampled_at_s = time.monotonic() - use.began


def _unheld_ram_gb() -> float:
    """The part of the in-flight jobs' RAM requests they do not hold yet. Per
    job, so one that holds more than it asked for cannot cancel out another's
    reservation."""
    with _in_flight_lock:
        asked = {jid: float(a.get("ram_gb") or 0) for jid, a in _in_flight.items()}
    with _ram_use_lock:
        held = {jid: use.now_gb for jid, use in _ram_use.items()}
    return sum(max(0.0, gb - held.get(jid, 0.0)) for jid, gb in asked.items())


def _job_gpu_pids(pids: list[int]) -> set[int]:
    """A job's pids (top-level pid first, then its scope's) plus every live
    descendant of the top-level pid, which covers a job with no scope cgroup
    (fast path, adopted) whose CUDA context lives in a forked child."""
    out = set(pids)
    if pids:
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            out.update(c.pid for c in psutil.Process(pids[0]).children(recursive=True))
    return out


def _observe_vram_peaks(
    sample: GpuSample, pid_map: dict[str, list[int]], ids_before: list[int]
) -> None:
    """Fold one GPU sample into the peak of every tracked job. `pid_map` is the
    heartbeat's {job_id: [pids]}; `ids_before` is the in-flight id list read
    before the sample was taken, so a job counts as alone on the card only if
    it was alone both before and after."""
    if not sample.nvml:
        return
    with _vram_peaks_lock:
        tracked = list(_vram_peaks)
    if not tracked:
        return
    if sample.error is not None:
        _void_vram_peaks(sample.error)
        return
    ids_after = _in_flight_ids()
    held: dict[int, int] = {}
    alone: dict[int, bool] = {}
    for job_id in tracked:
        pids = _job_gpu_pids(pid_map.get(str(job_id), []))
        held[job_id] = sum(used or 0 for pid, used in sample.procs if pid in pids)
        alone[job_id] = all(pid in pids for pid, _ in sample.procs)
    with _vram_peaks_lock:
        for job_id in tracked:
            peak = _vram_peaks.get(job_id)
            if peak is None or peak.void is not None:
                continue
            if sample.per_process:
                mib, card = held[job_id], False
            elif ids_before != [job_id] or ids_after != [job_id]:
                peak.void = "per-process GPU memory unavailable and the card was shared"
                log.info("job %s: GPU memory peak voided: %s", job_id, peak.void)
                continue
            elif not alone[job_id]:
                peak.void = "per-process GPU memory unavailable and another process is on the card"
                log.info("job %s: GPU memory peak voided: %s", job_id, peak.void)
                continue
            elif sample.card_used_mib is None:
                peak.void = "per-process GPU memory unavailable and no card total read"
                log.error("job %s: GPU memory peak voided: %s", job_id, peak.void)
                continue
            else:
                mib, card = sample.card_used_mib, True
            # The method is the one that measured the maximum, so a card sample
            # that is not the peak cannot label a per-process peak an upper bound.
            # A tie goes to the per-process figure, the exact one.
            if peak.peak_mib is None or mib > peak.peak_mib or (mib == peak.peak_mib and not card):
                peak.peak_mib, peak.card = mib, card


def gpu_admission_check(required_gb: float, tracked_pids: set[int]) -> dict:
    """Live GPU contention check at the moment of decision.

    Returns:
      {
        "blocked": bool,         # free < required → would OOM if we took it
        "required_gb": float,
        "free_gb": float,
        "foreign_pids": list[int],   # CUDA holders not owned by this worker
        "foreign_vram_gb": float,    # sum of foreign holdings (rounded 2dp)
      }

    `foreign_pids` / `foreign_vram_gb` are diagnostic — they identify which
    non-broker-owned processes drove the contention, for surfacing in the
    job's warning text and in the broker's `admission_blocked` event.
    The gate decision itself is `free < required`; foreign-holder presence
    is informational, not part of the AND.

    Returns blocked=False when NVML isn't available or required_gb<=0
    (non-GPU jobs don't need this gate).
    """
    if not _nvml_ok() or required_gb <= 0:
        return {
            "blocked": False,
            "required_gb": float(required_gb),
            "free_gb": 0.0,
            "foreign_pids": [],
            "foreign_vram_gb": 0.0,
        }
    free_gb = nvidia_free_vram_gb()
    procs = nvidia_processes()
    foreign = [(pid, mib) for pid, mib in procs if pid not in tracked_pids and mib > 0]
    foreign_pids = sorted(pid for pid, _ in foreign)
    foreign_vram_gb = round(sum(mib for _, mib in foreign) / 1024.0, 2)
    return {
        "blocked": free_gb < required_gb,
        "required_gb": float(required_gb),
        "free_gb": free_gb,
        "foreign_pids": foreign_pids,
        "foreign_vram_gb": foreign_vram_gb,
    }


# Deliberate mirror of jobd.matcher.GPU_IMPLICIT_FLOOR_GB /
# effective_vram_request_gb. Kept separate on purpose: the matcher decides who
# *claims* the job, this gate decides whether to *start* it under live
# contention. If you change the resolution rules, change both.
_GPU_IMPLICIT_FLOOR_GB = 2.0

# Mirrors the `# NO_GPU` override pattern in the example PreToolUse hook
# (examples/claude-code-hooks/jobd-block-gpu.sh) — a literal token in the job
# command that opts out of the worker-side live admission gate. Use case:
# the user knows the matcher's vram_gb is overstated (e.g., a small fine-
# tune that the cuda-32gb tier-tag overshot), or knows the foreign holder
# is about to exit. Distinct from `# NO_GPU`, which tells the PreToolUse
# hook the command isn't a GPU launch at all.
_CONCURRENT_OK_RE = re.compile(r"#\s*CONCURRENT_OK\b")


def command_has_concurrent_ok(cmd: list[str] | None) -> bool:
    """True if the job command contains the literal `# CONCURRENT_OK`
    bypass marker. The token is matched on the joined command string so
    it survives both `bash -c "... # CONCURRENT_OK"` and direct argv
    forms (`["python", "train.py", "#", "CONCURRENT_OK"]`).
    """
    if not cmd:
        return False
    return _CONCURRENT_OK_RE.search(" ".join(cmd)) is not None


def effective_vram_request_gb_from_job(job: dict) -> float:
    """Worker-side mirror of `jobd.matcher.effective_vram_request_gb`.

    Resolution order:
      1. Explicit `vram_gb`
      2. Max N across `cuda-Ngb` tags in `requires.needs`
      3. `_GPU_IMPLICIT_FLOOR_GB` when `requires.gpu is True`
      4. 0 — non-GPU job, gate is a no-op
    """
    vram = float(job.get("vram_gb") or 0)
    if vram > 0:
        return vram
    requires = job.get("requires") or {}
    needs = requires.get("needs") or []
    tier_max = 0
    for tag in needs:
        if isinstance(tag, str) and tag.startswith("cuda-") and tag.endswith("gb"):
            try:
                n = int(tag[len("cuda-") : -len("gb")])
            except ValueError:
                continue
            if n > tier_max:
                tier_max = n
    if tier_max > 0:
        return float(tier_max)
    if requires.get("gpu") is True:
        return _GPU_IMPLICIT_FLOOR_GB
    return 0.0


def _configured_aliases() -> list[str]:
    base = ["any", "any-gpu"] if _nvml_ok() else ["any"]
    extra = os.environ.get("JOBD_WORKER_ALIASES", "")
    for name in (n.strip() for n in extra.split(",")):
        if name and name not in base:
            base.append(name)
    return base


_TMP_ROOT = "/tmp"  # nosec B108 - a directory name tested for existence; no file is made in it
_ROOT_CANDIDATES = ["/home", _TMP_ROOT, "/mnt/c", "/mnt/d", "/opt", "/var", "/data", "/scratch"]


def _detect_mount_roots() -> list[str]:
    """Return the subset of candidate root dirs that actually exist on this host.

    Override via JOBD_WORKER_MOUNT_ROOTS=/foo,/bar to pin the list explicitly
    (useful for test workers or hosts with non-standard mounts).
    """
    override = os.environ.get("JOBD_WORKER_MOUNT_ROOTS", "").strip()
    if override:
        return [p.strip() for p in override.split(",") if p.strip()]
    found: list[str] = []
    for r in _ROOT_CANDIDATES:
        try:
            if os.path.isdir(r):
                found.append(r)
        except OSError:
            pass
    # The worker can always run jobs under its OWN home — advertise it even
    # when it falls outside the candidate list. /home covers ordinary users,
    # but root's home is /root: a root-run worker (every "try it in docker"
    # quickstart) otherwise rejects submits from its own $HOME with a
    # mount-roots refusal. Found by the launch-prep clean-container dry-run.
    home = os.path.expanduser("~")
    if os.path.isdir(home) and not any(
        home == r or home.startswith(r.rstrip("/") + "/") for r in found
    ):
        found.append(home)
    return found


def _adopt_tags() -> list[str]:
    """Advertise adoption support, so the broker never hands an adopted job to a
    worker that would not understand it (older, or not on Linux)."""
    return [_procident.ADOPT_WORKER_TAG] if sys.platform.startswith("linux") else []


def resource_snapshot(tracked_pids: set[int]) -> dict:
    # Snapshot the tracked-pid set under its lock so a concurrent job-thread
    # add/discard can't tear the copy the NVML foreign-VRAM accounting reads.
    tracked_pids = _tracked_pids_snapshot(tracked_pids)
    vm = psutil.virtual_memory()
    # psutil.getloadavg() is cross-platform (os.getloadavg() raises OSError on
    # Windows). On Windows psutil emulates the load average over a rolling
    # window — the first reading may be 0.0 until the window fills.
    load1 = psutil.getloadavg()[0]
    cpu_count = psutil.cpu_count() or 0
    idle_cpus = max(0, int(cpu_count - load1))
    raw_free_vram = nvidia_free_vram_gb()
    raw_free_ram = round(vm.available / (1024**3), 2)
    # #42 + M6: reserve only the *unallocated* portion of in-flight jobs' VRAM
    # ads. raw_free_vram (NVML) already reflects VRAM a running job has
    # allocated, so subtracting its full ad on top double-counts and idles
    # capacity the GPU actually has (M6: a steady multi-slot worker understated
    # free VRAM by Σ(ads)). Reserve max(0, ad - already_allocated): the startup
    # window (job spawned, CUDA not yet initialized → owned_vram≈0) still gets
    # the full reservation so a second big job can't overcommit; a steady job
    # reserves ~0 because NVML already covers it. The live admission gate at
    # /next-job (#41) remains the safety net for overstated ads.
    ids_before = _in_flight_ids()
    try:
        # The card total is read only for a tracked peak that may need it.
        with _vram_peaks_lock:
            want_card = bool(_vram_peaks)
        sample = gpu_sample(card=want_card)
    except Exception as e:
        _void_vram_peaks(f"GPU sample failed: {e!r}")
        raise
    nvidia_procs = sample.mib()
    in_flight_pids = _in_flight_pid_map()
    # The same sample feeds each in-flight job's GPU memory peak (#271).
    _observe_vram_peaks(sample, in_flight_pids, ids_before)
    owned_pids = _effective_owned_pids(tracked_pids)
    alloc_vram, _, alloc_cpus = _allocations_total()
    owned_vram = compute_owned_vram(nvidia_procs, owned_pids)
    unallocated_vram = max(0.0, alloc_vram - owned_vram)
    free_vram = max(0.0, round(raw_free_vram - unallocated_vram, 2))
    # As for VRAM: raw_free_ram already excludes what the jobs hold, so only the
    # part of each request still unheld is reserved.
    free_ram = max(0.0, round(raw_free_ram - _unheld_ram_gb(), 2))
    idle_cpus = max(0, idle_cpus - alloc_cpus)
    caps = _caps()
    return {
        "host": hostname(),
        "free_vram_gb": free_vram,
        "unregistered_vram_gb": compute_unregistered_vram(nvidia_procs, owned_pids),
        "free_ram_gb": free_ram,
        "idle_cpus": idle_cpus,
        "host_aliases": _configured_aliases(),
        "arch": caps.arch,
        "os": caps.os,
        "gpu": caps.gpu,
        "tags": [*caps.tags, *_adopt_tags()],
        "mount_roots": _detect_mount_roots(),
        "max_concurrent": _max_concurrent_jobs(),
        "running": _running_count(),
        "in_flight_job_ids": _in_flight_ids(),
        "in_flight_pids": in_flight_pids,
        "version": _jobd_version,
    }


# mock kept for test imports
def pick_resource_snapshot_mock():
    return {
        "host": "test",
        "free_vram_gb": 30.0,
        "unregistered_vram_gb": 0.0,
        "free_ram_gb": 28.0,
        "idle_cpus": 10,
        "host_aliases": ["any"],
        "arch": "unknown",
        "os": "unknown",
        "gpu": False,
        "tags": [],
        "mount_roots": [],
        "max_concurrent": 1,
        "running": 0,
        "version": _jobd_version,
    }


def heartbeat_loop(client: httpx.Client, tracked_pids: set[int], stop_event: threading.Event):
    while not stop_event.is_set():
        try:
            snap = resource_snapshot(tracked_pids)
            r = client.post("/heartbeat", json=snap, timeout=10.0)
            if r.status_code == 200:
                _start_adopted_watchers(
                    client, r.json().get("adopted") or [], tracked_pids, stop_event
                )
        except Exception as e:
            # The heartbeat thread must outlive any one failed beat. A broker
            # outage is one line a beat; anything else is a bug and carries
            # its traceback.
            log.error("heartbeat error: %s", e, exc_info=not isinstance(e, httpx.TransportError))
        stop_event.wait(HEARTBEAT_INTERVAL_S)


def _env_int(name: str) -> int | None:
    """A positive whole number from env, or None (unbounded) when unset, blank,
    zero or negative. A value that is not a whole number raises: it used to read
    as None, so `JOBD_WORKER_MAX_WALL_S=4h` silently meant no wall cap at all
    (`main` checks these at start-up)."""
    v = env_number(name, 0, int)
    return v if v > 0 else None


# The numeric knobs read per job or per drain, checked once before the worker
# starts so a typo stops it at once rather than failing the first job.
_ENV_INT_KNOBS = (
    "JOBD_WORKER_IDLE_TIMEOUT_S",
    "JOBD_WORKER_MAX_WALL_S",
    "JOBD_WORKER_FIRST_OUTPUT_TIMEOUT_S",
)


def _check_startup_config() -> None:
    """Raise ValueError, with the variable or file and the value, for any
    worker setting that cannot be used: the numeric env knobs and worker.yaml
    (capabilities.WorkerConfigError).

    It reads worker.yaml without detecting capabilities: detection probes
    NVML, whose nvmlInit() has no timeout, and `main` runs this before the
    subreaper and the stale-scope sweep, which a hung GPU driver must not hold
    up (NVML is deferred to first use for the same reason; see _nvml_ok)."""
    for name in _ENV_INT_KNOBS:
        _env_int(name)
    _max_concurrent_jobs()
    _drain_grace_s()
    # JOBD_WORKER_WATCHDOG_KILL_GRACE_S is not checked here: it is read into
    # WATCHDOG_KILL_GRACE_S when this module is imported, which raises first.
    _load_worker_config()


def _missing_launcher_path(cmd: list[str], cwd: str) -> str | None:
    """If `cmd[0]` looks like a path (starts with /, ./, ../) and the
    resolved file doesn't exist or isn't executable, return the offending
    path. Otherwise return None.

    Catches the exit-127 silent-fail mode where dispatch succeeds but the
    workload dies instantly with no stdout because the launcher script
    was never committed / shipped (BACKLOG "First-byte smoke" piece 3,
    motivated by jobs 261/262 on 2026-04-30). PATH-resolved executables
    (`bash`, `python`, `ctest`) are not checked here — Popen's
    FileNotFoundError catches those in run_job's Popen block.
    """
    if not cmd:
        return None
    head = cmd[0]
    if not (head.startswith("/") or head.startswith("./") or head.startswith("../")):
        return None
    resolved = head if os.path.isabs(head) else os.path.normpath(os.path.join(cwd, head))
    if not os.path.isfile(resolved):
        return resolved
    if not os.access(resolved, os.X_OK):
        return resolved
    return None


def _post_complete_with_retry(client, job_id, payload, *, sleep=time.sleep) -> None:
    """POST the terminal /complete payload until the broker answers it.

    Done on a 2xx, or a 4xx (409: another claim owns the job; 404: gone) that no
    retry can change. A network error or a 5xx means the result was not recorded:
    sleep 1/2/4/8 s, then every _COMPLETE_RETRY_CAP_S, with no deadline.

    It used to stop after 5 attempts (~15 s) and took a 5xx as delivered; the
    caller then dropped the job from its in-flight list, so a job that finished
    during a longer partition was never reported, no heartbeat ever named it
    again, and the broker's worker_died orphan stood for good (2026-12-02). While
    this retries, the job stays in flight: the next heartbeat that gets through
    resurrects it, and the broker takes this report even on the orphan. A
    worker shutdown abandons the thread at the drain deadline. `sleep` is
    injectable so tests don't actually wait.
    """
    attempt = 0
    while True:
        attempt += 1
        # Only a transport failure or a 5xx is retried. Anything else raising
        # here is a bug, and an endless retry would hide it.
        try:
            r = client.post(f"/jobs/{job_id}/complete", json=payload, timeout=10.0)
        except httpx.TransportError as e:
            err: object = e
        else:
            if r.status_code < 500:
                if r.status_code >= 400:
                    log.warning(
                        "complete POST for job %s refused (%s): %s",
                        job_id,
                        r.status_code,
                        r.text[:200],
                    )
                return
            err = f"HTTP {r.status_code}"
        log.warning("complete POST error for job %s (attempt %s): %s", job_id, attempt, err)
        i = attempt - 1
        sleep(
            _COMPLETE_RETRY_BACKOFF_S[i]
            if i < len(_COMPLETE_RETRY_BACKOFF_S)
            else _COMPLETE_RETRY_CAP_S
        )


def _wait_after_kill(proc, job_id, *, timeout=_POST_KILL_WAIT_S) -> int:
    """proc.wait() bounded after a SIGKILL. If the kill doesn't land (D-state,
    frozen mount) the bare wait blocks forever and wedges the slot; cap it and
    fall through with rc=-9 so the normal completion path still runs."""
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        log.warning(
            "job %s: process unresponsive %ss after SIGKILL, abandoning wait (rc=-9)",
            job_id,
            timeout,
        )
        return -9


def _cancel_kill_timers(timers: list[threading.Timer], lock: threading.Lock) -> None:
    """Cancel every pending SIGKILL-escalation Timer and drain the list, so a
    job that exited on its own doesn't leave a Timer thread alive (holding the
    proc closure) for up to grace_s."""
    with lock:
        pending = list(timers)
        timers.clear()
    for t in pending:
        t.cancel()


def _drain_refuse(client: httpx.Client, job_id: int) -> bool:
    """SIGTERM drain: a job claimed just before the drain flag flipped must not
    start a workload the drain can no longer see. Complete it as
    preempted/worker_shutdown so the broker record doesn't strand in
    ASSIGNED (docs/runbook.md, "Drain / restart a worker", dispatch-side gap race)."""
    if not _drain_event.is_set():
        return False
    log.warning("job %s: refusing to start, worker is draining", job_id)
    _post_complete_with_retry(
        client,
        job_id,
        {
            "exit_code": None,
            "final_state": "preempted",
            "termination_reason": "worker_shutdown",
        },
    )
    return True


def _initial_workload_env(job: dict) -> dict[str, str]:
    env = os.environ.copy()

    # The worker's broker credential is not the workload's to have: any script,
    # framework, or crash reporter inside the job can dump its environment, and
    # the token would ride along into logs, checkpoints, and telemetry. Every
    # jobd facility a workload legitimately uses is delivered separately
    # (the JOBD_CHECKPOINT_* vars run_job sets after this). A job that genuinely
    # needs broker API access gets the token the explicit way:
    # `env: {"JOBD_API_TOKEN": ...}` at submit, which layers over this pop.
    env.pop("JOBD_API_TOKEN", None)

    # Apply caller-submitted env vars (the `env` field on the /submit payload,
    # delivered here via the /next-job claim response — the one read surface that
    # returns real env values; all others mask them, see docs/security.md) so
    # they reach the workload. These layer over the worker's inherited
    # environment; the jobd-internal JOBD_CHECKPOINT_* vars run_job sets are
    # written afterward and intentionally take precedence. Trusted-tailnet
    # feature: a caller who can reach /submit can already run arbitrary
    # commands, so env injection grants no additional privilege (see
    # docs/security.md).
    submitted_env = job.get("env") or {}
    if submitted_env:
        env.update({str(k): str(v) for k, v in submitted_env.items()})
    return env


def _settle_unstarted(client: httpx.Client, job_id: int, note: str, payload: dict) -> None:
    """Settle a job that will not start: `note` into its log, best effort, then
    its terminal `payload` through `_post_complete_with_retry`.

    The two used to be one bare POST each in one try, so a log POST that failed
    skipped the terminal report, and a report that failed or got a 5xx was
    dropped. The job then sat `assigned` until the broker's heartbeat reconcile
    requeued it, or orphaned it as `worker_restarted`, instead of recording why
    it never ran."""
    try:
        client.post(f"/jobs/{job_id}/log", content=note.encode(), timeout=10.0)
    except Exception as e:
        log.error("job %s: setup-error log POST failed: %s", job_id, e)
    _post_complete_with_retry(client, job_id, payload)


def _cwd_admission(client: httpx.Client, job_id: int, cwd: str) -> bool:
    """Pre-dispatch cwd-exists check; False = refused. A host-local cwd (e.g. a
    git worktree that lives only on another host) is absent here even though the
    broker's coarse mount_roots prefix filter (/home) passed the job to us.
    Refuse admission so the broker re-routes to a host that has the path —
    instead of cd-failing to exit 127. The broker excludes this host for this
    job, so it won't be re-offered here (no hot loop)."""
    if os.path.isdir(cwd):
        return True
    log.warning("job %s: cwd missing here (%s); refusing admission", job_id, cwd)
    try:
        client.post(
            f"/jobs/{job_id}/refuse-admission",
            json={"reason": "cwd_missing", "cwd": cwd},
            timeout=10.0,
        )
    except Exception as e:
        log.error("cwd-missing refuse post failed for job %s: %s", job_id, e)
    return False


def _launcher_admission(client: httpx.Client, job_id: int, cmd: list[str], cwd: str) -> bool:
    """Pre-dispatch launcher-exists check; False = refused. Without this, a
    missing absolute- or relative-path script silently exits 127 inside the
    systemd-run scope and the user only finds out at the next manual `job list`
    check. Fail loud at dispatch with termination_reason=launcher_missing."""
    missing = _missing_launcher_path(cmd, cwd)
    if missing is None:
        return True
    log.warning("job %s: launcher missing or non-executable: %s", job_id, missing)
    _settle_unstarted(
        client,
        job_id,
        f"[worker pre-dispatch] launcher missing or non-executable: {missing}\n",
        {"exit_code": 127, "final_state": "failed", "termination_reason": "launcher_missing"},
    )
    return False


def _ensure_checkpoint_dir(job_id: int) -> Path:
    """Per-job durable checkpoint directory. Default root puts checkpoints at
    ~/.local/share/jobd/checkpoints/<job_id>/ — persistent (not /tmp), so
    resume survives worker restart. Workloads write here; cleanup is
    workload-side.

    Owner-only (0700) whether or not it was already there: mkdir's mode applies
    only to a directory it makes, and <job_id> can exist (ids restart after a DB
    reset; another user can pre-create one under a shared root). One that cannot
    be made private raises OSError, and run_job fails the job naming it."""
    override_root = os.environ.get("JOBD_WORKER_CHECKPOINT_ROOT", "").strip()
    if override_root:
        default_root = Path(os.path.expanduser(override_root))
    else:
        default_root = (
            Path(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"))
            / "jobd"
            / "checkpoints"
        )
    ckpt_dir = default_root / str(job_id)
    try:
        ckpt_dir.mkdir(parents=True, mode=0o700)
    except FileExistsError:
        if not ckpt_dir.is_dir():
            raise
        ckpt_dir.chmod(0o700)
    return ckpt_dir


@functools.lru_cache
def _systemd_run_options(systemd_run: str) -> frozenset[str]:
    """The long options this systemd-run lists; raises if it cannot be asked."""
    shown = subprocess.run(
        [systemd_run, "--help"], check=True, timeout=5, capture_output=True, text=True
    ).stdout
    return frozenset(re.findall(r"--[a-z][a-z-]*", shown))


def _no_expansion(systemd_run: str) -> list[str]:
    """What makes systemd-run pass a command on as it was submitted.

    From 258 it replaces `${VAR}` and `$$` in a scope's command from its own
    environment unless told not to, so `for i in 1 2; do run ${i}; done` ran
    `run` with nothing. The option came in 254; before that nothing was
    replaced and the option is an error."""
    try:
        options = _systemd_run_options(systemd_run)
    except (OSError, subprocess.SubprocessError) as e:
        log.error("cannot list the options of %s: %s", systemd_run, e)
        return []
    return ["--expand-environment=no"] if "--expand-environment" in options else []


def _wrap_in_scope(cmd: list[str], job: dict, job_id: int) -> tuple[list[str], str | None]:
    """Wrap heavy work in a transient systemd user-scope; returns
    (full_cmd, scope_unit) with scope_unit None for fast_path / no systemd-run.
    An earlier shim did this implicitly via `exec systemd-run --user --scope --
    "$@"`, but that meant Popen's pid pointed at the systemd-run client, not at
    the bash inside the scope — SIGTERM-to-pid was a no-op (2026-04-26 cancel-
    latency bug). Naming the unit lets us signal the scope directly via
    `systemctl --user kill`, which targets every process in the cgroup."""
    systemd_run = shutil.which("systemd-run")
    if job.get("fast_path") or systemd_run is None:
        return cmd, None
    scope_unit = scope_unit_name(job_id)
    mem_max = os.environ.get("JOBD_WORKER_MEM_MAX", "14G")
    swap_max = os.environ.get("JOBD_WORKER_SWAP_MAX", "4G")
    full_cmd = [
        systemd_run,
        "--user",
        "--scope",
        "--quiet",
        "--same-dir",
        *_no_expansion(systemd_run),
        f"--unit={scope_unit}",
        "-p",
        f"MemoryMax={mem_max}",
        "-p",
        f"MemorySwapMax={swap_max}",
        "--",
    ] + cmd
    return full_cmd, scope_unit


def _spawn_workload(
    client: httpx.Client, job_id: int, full_cmd: list[str], cwd: str, env: dict[str, str]
) -> subprocess.Popen | None:
    """Popen the workload; on failure post the 127/failed terminal and return
    None (the job is settled)."""
    log.info("starting job %s: %s", job_id, full_cmd)
    try:
        return subprocess.Popen(
            full_cmd,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            # Unbuffered: the caller streams the pipe with explicit read(4096)
            # chunks. bufsize=1 (line buffering) is invalid in binary mode
            # (text=False) — it warns and falls back to a BufferedReader whose
            # read(4096) blocks until 4096 bytes accumulate, delaying log
            # streaming. 0 = prompt chunk reads.
            bufsize=0,
            text=False,
            # Its own process group, so a signal reaches every process the
            # workload forks, not only the top one (signal_workload).
            process_group=0,
        )
    # ValueError too: Popen raises it, before any process exists, for an argument,
    # cwd or env value holding a NUL byte or an env name holding '='. The broker
    # refuses those at submit now, but a row queued earlier (or handed out by an
    # older broker) still arrives; uncaught, it escaped run_job without a terminal
    # post and the job sat `assigned` until the reconcile requeued it.
    except (OSError, ValueError) as e:
        log.error("failed to start job %s: %s", job_id, e)
        _settle_unstarted(
            client,
            job_id,
            f"[worker setup error] {e}\n",
            {"exit_code": 127, "final_state": "failed"},
        )
        return None


def _leads_own_group(proc: subprocess.Popen) -> bool:
    """True if `proc` is this worker's child and leads its own process group,
    as `_spawn_workload` starts it: the group is then the workload and what it
    forks, and nothing else, so signalling it cannot reach another process.
    Anything else (a child left in the worker's group, a pid that is not ours)
    is False and is signalled by its pid alone."""
    try:
        pid = proc.pid
        return os.getpgid(pid) == pid and psutil.Process(pid).ppid() == os.getpid()
    except Exception:
        return False


def _systemctl_user(*args: str) -> str:
    """stdout of `systemctl --user <args>`; raises if it cannot run or fails."""
    return subprocess.run(
        ["systemctl", "--user", *args], check=True, timeout=5, capture_output=True, text=True
    ).stdout


class _WorkloadRun:
    """Everything a live workload's threads share: the signal-poll thread, the
    SIGKILL-escalation timers, the drain hook, and the stdout-stream loop all
    mutate this state; run_job orchestrates the phases. Formerly a ~350-line
    closure web inside run_job — same data, same lock discipline, one name per
    piece of state instead of one cell-variable per closure."""

    def __init__(
        self,
        client: httpx.Client,
        job: dict,
        proc: subprocess.Popen,
        scope_unit: str | None,
        *,
        checkpoint_grace_s: int | None,
        max_wall_s: int | None,
        idle_timeout_s: int | None,
    ) -> None:
        self.client = client
        self.job = job
        self.job_id: int = job["id"]
        self.proc = proc
        self.own_group = _leads_own_group(proc)
        self.scope_unit = scope_unit
        self.checkpoint_grace_s = checkpoint_grace_s
        self.max_wall_s = max_wall_s
        self.idle_timeout_s = idle_timeout_s

        self.output = OutputSender(client, self.job_id)
        self.stop_signal = threading.Event()
        self.got_signal: str | None = None
        self.termination_reason: str | None = None
        self.checkpoint_complete = False
        self.job_started = time.monotonic()
        self.last_log_lock = threading.Lock()
        self.last_log_monotonic = time.monotonic()
        # First-output watchdog: distinct from idle_timeout (which arms forever
        # and resets per chunk). This deadline is "did the workload ever produce
        # a byte?" — fires once at job-start+threshold if first_output_landed is
        # still False, then disarms permanently on the first stdout byte. Worker-
        # wide default via JOBD_WORKER_FIRST_OUTPUT_TIMEOUT_S; no per-job override
        # in this surface (BACKLOG smoke piece 2; user picked worker-only).
        self.first_output_timeout_s = _env_int("JOBD_WORKER_FIRST_OUTPUT_TIMEOUT_S")
        self.first_output_landed = False
        # Set (under last_log_lock) at stdout EOF. EOF is not exit: a workload
        # that redirects its own output (`exec >log 2>&1`) hits it at once and
        # keeps running, so poll_signals must keep polling /signal and the wall
        # clock until the process exits. Only the two OUTPUT watchdogs (idle,
        # first-output) stand down — a closed stdout can never speak again.
        self.stdout_closed = False

        # SIGKILL-escalation timers scheduled by poll_signals (one per cancel/preempt
        # signal). Cancelled once the process exits so the timer thread doesn't
        # linger for up to grace_s holding the proc alive.
        self.kill_timers: list[threading.Timer] = []
        self.kill_timers_lock = threading.Lock()
        # Set (under the lock) once the process is gone and the list drained.
        # A cancel/preempt landing in the same instant the workload exits must
        # not start a fresh timer — it would linger for up to grace_s after
        # run_job returns (harmless, proc.poll() is non-None, but a leak).
        self.kill_timers_closed = False
        self.termination_initiated = threading.Event()

    def signal_workload(self, sig_name: str) -> None:
        """SIGTERM/SIGKILL the workload. When wrapped in a systemd scope we
        must target the scope unit (the cgroup), not proc.pid — that pid is
        the systemd-run client, which exits as soon as the scope is set up.
        Signaling a dead pid is a silent no-op (2026-04-26 cancel-latency).

        Without a scope, or when systemctl cannot deliver, the workload's
        process group is signalled: `_spawn_workload` makes the child lead its
        own, so a descendant it forked (a subshell holding stdout) is reached
        too, even once the top process has exited.
        """
        if self.scope_unit is not None:
            try:
                done = subprocess.run(
                    ["systemctl", "--user", "kill", f"--signal={sig_name}", self.scope_unit],
                    check=False,
                    timeout=5,
                )
            except Exception as e:
                log.error("systemctl kill %s %s error: %s", self.scope_unit, sig_name, e)
            else:
                if done.returncode == 0:
                    return
                # No user bus, the user manager restarting: the signal went
                # nowhere. systemctl's own stderr says why, in the same log.
                log.error(
                    "systemctl kill %s %s exited %s; signalling the workload directly",
                    self.scope_unit,
                    sig_name,
                    done.returncode,
                )
        sig = signal.SIGKILL if sig_name == "KILL" else signal.SIGTERM
        if self.own_group:
            # The group id is the leader's pid, which names this workload only
            # while the leader is unreaped (running, or a zombie): once reaped,
            # the number is free for an unrelated process. So, as
            # Popen.send_signal skips a reaped child, a reaped leader's group is
            # not signalled; asked without reaping, so a leader that exited
            # while a child it forked holds stdout still has its group reached.
            if not self._leader_unreaped():
                return
            try:
                os.killpg(self.proc.pid, sig)
            except Exception as e:
                log.error("job %s: killpg %s error: %s", self.job_id, sig_name, e)
            return
        try:
            self.proc.send_signal(sig)
        except Exception as e:
            log.error("job %s: proc.send_signal %s error: %s", self.job_id, sig_name, e)

    def _leader_unreaped(self) -> bool:
        """True while the workload's top process has not been reaped, by the
        kernel's account rather than Popen's cached returncode (another thread
        may be inside wait()). WNOWAIT: asking reaps nothing."""
        try:
            os.waitid(os.P_PID, self.proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            return False
        return True

    def initiate_termination(self, kind: str, reason: str | None, grace_s: float) -> None:
        """Route the workload into the cancel/preempt kill path: record the
        signal, SIGTERM, and schedule the SIGKILL escalation. Idempotent —
        first caller wins (a broker signal and a worker drain can race).

        SIGKILL escalation: if the workload ignores SIGTERM (badly-behaved
        handler, native code in a critical section), the stdout-read loop
        blocks forever and the post-loop proc.wait(timeout=grace) never gets
        a chance to fire. The Timer force-kills so grace_s actually bounds
        the wait.

        Declines outright once the timer list is CLOSED (audit 2026-07-24 C1).
        Closing happens in cancel_kill_timers — i.e. exactly when the process
        is gone and wait_with_grace already has its exit code — so a signal
        arriving after that point has nothing left to terminate. #81 already
        refused to START A TIMER there; refusing the whole call also stops the
        late signal from rewriting `got_signal` out from under final_state():
        poll_signals can sit inside a 5s GET /signal, and run_job does not read
        final_state until after reap_stragglers and the /checkpoint-complete
        POST, so a workload that exited 0 was reported `cancelled` with
        exit_code 0."""
        with self.kill_timers_lock:
            if self.kill_timers_closed or self.termination_initiated.is_set():
                return
            self.termination_initiated.set()
            self.got_signal = kind
            if reason is not None:
                self.termination_reason = reason
        # Outside the lock: signal_workload shells out to systemctl with a 5s
        # timeout and must never hold up cancel_kill_timers.
        self.signal_workload("TERM")

        def _kill_after_grace():
            if self.proc.poll() is None:
                log.warning(
                    "job %s: %s grace %ss expired, sending SIGKILL", self.job_id, kind, grace_s
                )
                self.signal_workload("KILL")

        kill_timer = threading.Timer(_waitable(grace_s), _kill_after_grace)
        with self.kill_timers_lock:
            if self.kill_timers_closed:
                return
            self.kill_timers.append(kill_timer)
            kill_timer.start()

    def _watchdog_kill(self, reason: str, threshold_s: int) -> None:
        """Shared tail of the three poll_signals watchdogs: emit the
        observability event, then route through initiate_termination so the
        watchdog kill arms the same SIGKILL-escalation timer as broker
        cancel/preempt. A bare SIGTERM here left SIGTERM-ignoring jobs pinning
        their slot forever: poll_signals returns, the stdout-read loop blocks
        on the still-open pipe, and the post-loop proc.wait(timeout=grace)
        escalation is never reached."""
        _post_event(
            self.client,
            "watchdog_fired",
            job_id=self.job_id,
            project=self.job.get("project"),
            host=hostname(),
            reason=reason,
            threshold_s=threshold_s,
        )
        self.initiate_termination("cancel", reason, WATCHDOG_KILL_GRACE_S)

    def poll_signals(self) -> None:
        # GET /signal polls in a row that got no answer: the first is logged,
        # the rest counted until one is answered, so an outage is two lines.
        unanswered = 0
        while not self.stop_signal.is_set():
            _sample_ram_use(self.job_id)
            now = time.monotonic()
            # Wall-clock cap: total runtime exceeded. Trips even when the job
            # is producing output — useful for runaway training runs.
            if self.max_wall_s is not None and (now - self.job_started) > self.max_wall_s:
                log.warning(
                    "job %s: max_wall_s=%ss exceeded, killing", self.job_id, self.max_wall_s
                )
                self._watchdog_kill("wall_timeout", self.max_wall_s)
                return
            # First-output watchdog: fires once if the workload hasn't emitted
            # a single byte within first_output_timeout_s of job start.
            # Disarms permanently after first byte; idle_timeout takes over
            # for steady-state silence. Catches the silent-hang-from-start
            # mode that idle_timeout (typically configured for steady-state
            # cadence) is too slow to catch.
            with self.last_log_lock:
                stdout_closed = self.stdout_closed
            if (
                self.first_output_timeout_s is not None
                and not stdout_closed
                and not self.first_output_landed
                and (now - self.job_started) > self.first_output_timeout_s
            ):
                log.warning(
                    "job %s: no output within first_output_timeout_s=%ss of start, killing",
                    self.job_id,
                    self.first_output_timeout_s,
                )
                self._watchdog_kill("first_output_timeout", self.first_output_timeout_s)
                return
            # Idle watchdog: no log bytes for N seconds. Trips on hung jobs
            # whose process is alive but making no progress (the 2026-04-25
            # project-c failure mode — heartbeats green, output silent).
            if self.idle_timeout_s is not None and not stdout_closed:
                with self.last_log_lock:
                    silent_for = now - self.last_log_monotonic
                if silent_for > self.idle_timeout_s:
                    log.warning(
                        "job %s: no output for %.0fs (idle_timeout_s=%s), killing",
                        self.job_id,
                        silent_for,
                        self.idle_timeout_s,
                    )
                    self._watchdog_kill("idle_timeout", self.idle_timeout_s)
                    return
            # This loop also runs the watchdogs above, so no failure here ends
            # it: each is logged and the next poll tries again. A signal not
            # read now stays pending on the broker. Every exception from the
            # GET is caught, not only transport errors: DecodingError and
            # TooManyRedirects are httpx errors that are not, and one escaping
            # here ended this thread, and with it every watchdog, for the job.
            get_error: Exception | None = None
            try:
                r = self.client.get(f"/jobs/{self.job_id}/signal", timeout=5.0)
            except Exception as e:  # noqa: BLE001 — see above: the loop must outlive it
                get_error = e
                failure: str | None = repr(e)
            else:
                failure = None if r.status_code == 200 else f"HTTP {r.status_code}"
            if failure is not None:
                if unanswered == 0:
                    # An outage is one line; anything else carries its traceback.
                    log.warning(
                        "job %s: GET /signal got no answer (%s); polling on, and a cancel "
                        "or preempt waits until it is answered",
                        self.job_id,
                        failure,
                        exc_info=(
                            None
                            if get_error is None or isinstance(get_error, httpx.TransportError)
                            else get_error
                        ),
                    )
                unanswered += 1
            else:
                if unanswered:
                    log.info(
                        "job %s: GET /signal answered again after %d failed poll(s)",
                        self.job_id,
                        unanswered,
                    )
                    unanswered = 0
                try:
                    sig = r.json().get("signal")
                    if sig in ("cancel", "preempt"):
                        if sig == "preempt":
                            grace_s = (
                                self.checkpoint_grace_s
                                if self.checkpoint_grace_s is not None
                                else 60
                            )
                        else:
                            grace_s = 60
                        self.initiate_termination(sig, None, grace_s)
                        return
                except Exception:
                    # Not an outage: a reply outside the broker's contract, or a
                    # bug here. It used to be passed over in silence, so a cancel
                    # could go unheard with nothing in the log.
                    log.exception(
                        "job %s: GET /signal answered but its reply could not be acted on; "
                        "a pending cancel or preempt may be going unheard",
                        self.job_id,
                    )
            self.stop_signal.wait(SIGNAL_POLL_INTERVAL_S)

    def drain_hook(self, reason: str, grace_cap_s: float) -> None:
        """Drain entry point: preempt this job with the job's own grace capped
        by the drain budget, so one slow checkpoint can't pin shutdown past
        the systemd stop timeout."""
        job_grace = float(self.checkpoint_grace_s if self.checkpoint_grace_s is not None else 60)
        self.initiate_termination("preempt", reason, min(job_grace, grace_cap_s))

    def stream_output(self) -> None:
        """Pump workload stdout to the broker until EOF: stamp the idle clock,
        disarm the first-output watchdog, and scan for the checkpoint token."""
        # Sentinel the user's preemption handler prints (after their checkpoint
        # function returns) to tell the worker "checkpoint is durable, you can
        # let me exit." Detection is byte-level so it survives chunk boundaries.
        checkpoint_token = b"jobd-checkpoint-complete"
        token_tail_len = len(checkpoint_token) - 1
        token_buf = b""

        # stdout is always a pipe here (Popen passes stdout=subprocess.PIPE),
        # so this never trips at runtime; it narrows IO[bytes] | None for the reader.
        assert self.proc.stdout is not None
        try:
            while True:
                chunk = self.proc.stdout.read(4096)
                if not chunk:
                    break
                with self.last_log_lock:
                    self.last_log_monotonic = time.monotonic()
                    # Disarm the first-output watchdog permanently. Done under
                    # the last_log_lock so the watchdog thread can't observe a
                    # torn state on hosts where bool writes aren't atomic.
                    if not self.first_output_landed:
                        self.first_output_landed = True
                # Only watch for the token once we've signaled preempt — any
                # other appearance is the workload echoing it for some other
                # reason and we don't want to fire the observability event.
                if self.got_signal == "preempt" and not self.checkpoint_complete:
                    scan = token_buf + chunk
                    if checkpoint_token in scan:
                        self.checkpoint_complete = True
                    token_buf = scan[-token_tail_len:]
                self.output.send(chunk)
        finally:
            self.proc.stdout.close()
            # NOT stop_signal: the process may still be running (see stdout_closed).
            with self.last_log_lock:
                self.stdout_closed = True

    def wait_with_grace(self) -> int:
        """Wait for the workload to exit; a signaled job gets its grace window
        and is then SIGKILLed. Pending escalation timers are cancelled once the
        process is gone so their threads don't linger holding the proc."""
        if self.got_signal == "preempt":
            grace = self.checkpoint_grace_s if self.checkpoint_grace_s is not None else 60
        elif self.got_signal:
            grace = 60
        else:
            grace = None
        try:
            rc = self.proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            self.signal_workload("KILL")
            rc = _wait_after_kill(self.proc, self.job_id)
        self.cancel_kill_timers()
        return rc

    def cancel_kill_timers(self) -> None:
        # Close before draining: any timer appended before the flag flips is
        # in the list and gets cancelled; any initiate_termination that sees
        # the flag declines entirely. No window either way.
        #
        # The flag is therefore also the SIGNAL FREEZE POINT (audit 2026-07-24
        # C1): after it, `got_signal` / `termination_reason` are stable, so the
        # final_state(rc) that run_job reads several steps later describes the
        # run that actually happened.
        with self.kill_timers_lock:
            self.kill_timers_closed = True
        _cancel_kill_timers(self.kill_timers, self.kill_timers_lock)

    def note_oom_kill(self) -> None:
        """Give a job the kernel killed for memory its reason, and clear the
        record systemd keeps of it.

        The exit status cannot say it: the killed process may be a child, and
        systemd then ends the rest of the scope with SIGTERM, so such jobs
        failed with -9, -15, 137 or 143 and nothing else. systemd (253 or later)
        marks the scope `oom-kill` whether the job hit its own MemoryMax or the
        whole machine ran out. Call it after reap_stragglers: the scope settles
        once it is empty.

        The scope then stays loaded as `failed`, and a second run of the same
        job on this host (a retry) could not start: systemd-run refuses a unit
        name that is already loaded."""
        if self.scope_unit is None:
            return
        try:
            result, active = self._settled_scope()
        except Exception as e:
            log.error(
                "job %s: cannot tell whether it was killed for memory: systemctl on %s: %s",
                self.job_id,
                self.scope_unit,
                e,
            )
            return
        # A kill jobd ordered (cancel, preempt, a watchdog) keeps its own reason.
        if result == "oom-kill" and self.got_signal is None:
            self.termination_reason = "oom_killed"
            log.warning("job %s: killed because it or the machine ran out of memory", self.job_id)
        if active == "failed":
            try:
                _systemctl_user("reset-failed", self.scope_unit)
            except Exception as e:
                log.error(
                    "job %s: cannot clear %s, so a retry here will not start: %s",
                    self.job_id,
                    self.scope_unit,
                    e,
                )

    def _settled_scope(self) -> tuple[str, str]:
        """(Result, ActiveState) of the scope once systemd is done with it, or
        as they stand after SCOPE_SETTLE_S."""
        assert self.scope_unit is not None
        deadline = time.monotonic() + SCOPE_SETTLE_S
        while True:
            shown = _systemctl_user("show", self.scope_unit, "-p", "Result", "-p", "ActiveState")
            props = dict(line.split("=", 1) for line in shown.splitlines())
            result, active = props["Result"], props["ActiveState"]
            if active in ("failed", "inactive"):
                return result, active
            if time.monotonic() >= deadline:
                log.warning(
                    "job %s: %s is still %s %ss after the job exited",
                    self.job_id,
                    self.scope_unit,
                    active,
                    SCOPE_SETTLE_S,
                )
                return result, active
            time.sleep(0.1)

    def reap_stragglers(self, tracked_pids: set[int]) -> None:
        """Post-exit reaping of anything the workload left behind.

        Audit 2026-05-18 (runtime-zombies S4): cgroup-walk reap. Anything
        still alive in the per-job scope cgroup after the workload exits is
        a zombie candidate (child detached, double-forked past subreaper, or
        spawned children that outlived the parent). SIGKILL them so they
        don't accumulate as PPID=1 orphans holding GPU/RAM. The desktop
        inference_server orphan (21h51m, 16 GB VRAM held) is the canonical
        case this defends against.
        """
        if _REAPER_OK and self.scope_unit is not None:
            try:
                scope_path = _cgroup_walk.resolve_user_scope_path(self.scope_unit)
                if scope_path is not None:
                    reaped = _cgroup_walk.kill_scope(scope_path)
                    if reaped:
                        log.info(
                            "job %s: cgroup-walk reaped %s surviving PID(s) in %s: %s",
                            self.job_id,
                            len(reaped),
                            self.scope_unit,
                            reaped,
                        )
            except Exception as e:
                log.error("job %s: cgroup-walk error for %s: %s", self.job_id, self.scope_unit, e)

        # Audit 2026-05-18 spec-review (S4 missing-bullet): /proc reparented-
        # orphan sweep. Anything whose ppid is this worker but isn't in the
        # currently-tracked-PID set was reparented to us by the subreaper bit
        # and never registered as a job descendant. The cgroup-walk above
        # caught process-tree leaks inside the scope; this catches the
        # complementary case where a descendant escaped the scope before
        # reparenting (still observed via PR_SET_CHILD_SUBREAPER).
        #
        # Concurrency guard (max_concurrent > 1): this /proc sweep is GLOBAL — it
        # has no way to tell job A's leaked orphan from job B's still-running
        # fast-path descendant (which also reparents to this worker). Only sweep
        # when this is the sole in-flight job, atomically with that check (see
        # the helper); a concurrent job's orphan is reaped at the next idle
        # moment instead. cgroup-walk above is per-scope and stays
        # unconditional, so scope-wrapped jobs lose no cleanup.
        if _REAPER_OK:
            _sweep_reparented_orphans_if_solo(self.job_id, tracked_pids)

    def final_state(self, rc: int) -> str:
        if self.got_signal == "cancel":
            # Watchdog-triggered cancels surface as "failed" (not "cancelled") so
            # depends_on cascades fail children — a wall/idle timeout means the
            # job did NOT do its job, and downstream consumers should treat it
            # like any other failure. User-initiated cancels still land in
            # "cancelled" to keep the manual-abort surface clean.
            if self.termination_reason in (
                "wall_timeout",
                "idle_timeout",
                "first_output_timeout",
            ):
                return "failed"
            return "cancelled"
        if self.got_signal == "preempt":
            return "preempted"
        if rc != 0:
            return "failed"
        return "completed"


def _dispatch_headers(job: dict) -> dict[str, str]:
    """X-Jobd-Dispatch for this claim, if the broker handed one out (>= v0.5.55)."""
    seq = job.get("dispatch_seq")
    return {"X-Jobd-Dispatch": str(int(seq))} if seq else {}


class _DispatchClient:
    """The worker's client for ONE run: every POST carries that run's
    X-Jobd-Dispatch, so the broker can refuse a report from an earlier claim of
    the same job on this same host (the hostname alone cannot tell them apart)."""

    def __init__(self, client, headers: dict[str, str]) -> None:
        self._client = client
        self._headers = headers

    def post(self, *args, headers=None, **kwargs):
        return self._client.post(*args, headers={**(headers or {}), **self._headers}, **kwargs)

    def __getattr__(self, name):
        return getattr(self._client, name)


def run_job(client: httpx.Client, job: dict, tracked_pids: set[int]) -> None:
    job_id = job["id"]
    if _dispatch_headers(job):
        # A forwarding proxy, not an httpx.Client subclass: every attribute but
        # post() is the wrapped client's, so the helpers typed httpx.Client below
        # get the same object behavior with the run's header added.
        client = cast(httpx.Client, _DispatchClient(client, _dispatch_headers(job)))
    cmd = job["cmd"]
    cwd = job["cwd"]

    if _drain_refuse(client, job_id):
        return
    env = _initial_workload_env(job)
    if not _cwd_admission(client, job_id, cwd):
        return
    if not _launcher_admission(client, job_id, cmd, cwd):
        return

    # Per-job timeouts — submit-time value wins; otherwise worker-wide default
    # via env var; otherwise unbounded (None). Idle watchdog kills jobs that
    # produce zero new log bytes for N seconds; wall timeout kills jobs that
    # exceed N seconds of total runtime regardless of liveness.
    idle_timeout_s = job.get("idle_timeout_s") or _env_int("JOBD_WORKER_IDLE_TIMEOUT_S")
    max_wall_s = job.get("max_wall_s") or _env_int("JOBD_WORKER_MAX_WALL_S")
    # Per-job preemption grace window. None = use the worker default below
    # (60s); an explicit value overrides. Capped server-side at 300s so a
    # stuck checkpoint can't pin a slot.
    checkpoint_grace_s = job.get("checkpoint_grace_s")
    # Surface to the workload so jobd.client.install_preemption_handler
    # can compute time_remaining() inside the user's checkpoint_fn.
    env["JOBD_CHECKPOINT_GRACE_S"] = str(
        checkpoint_grace_s if checkpoint_grace_s is not None else 60
    )
    try:
        env["JOBD_CHECKPOINT_DIR"] = str(_ensure_checkpoint_dir(job_id))
    except OSError as e:
        # Before Popen, so outside the terminal guard below: raising here left
        # the job `assigned` with nothing posted.
        log.error("job %s: cannot make the checkpoint directory: %s", job_id, e)
        _settle_unstarted(
            client,
            job_id,
            f"[worker setup error] cannot make the checkpoint directory: {e}\n",
            {"exit_code": None, "final_state": "failed", "termination_reason": "worker_exec_error"},
        )
        return

    full_cmd, scope_unit = _wrap_in_scope(cmd, job, job_id)

    proc = _spawn_workload(client, job_id, full_cmd, cwd, env)
    if proc is None:
        return
    # `proc.pid` is the job's top-level process (for a scope-wrapped job,
    # systemd-run --scope exec-replaces into it, so this pid lives in the scope
    # cgroup — it is NOT a transient client). But a GPU job's CUDA contexts can
    # live in forked CHILDREN under other pids (DDP/dataloader workers, a
    # bash -c that spawns the trainer). NVML reports whichever pid holds the
    # VRAM, so tracking only proc.pid would mis-count the worker's OWN children
    # as foreign. GPU foreign-VRAM accounting therefore feeds
    # compute_unregistered_vram / gpu_admission_check `_effective_owned_pids()`,
    # which unions tracked_pids with the live pids in each in-flight job's scope
    # cgroup. Without it, a multi-process GPU job inflated unregistered_vram_gb
    # (spurious contention) and, at max_concurrent>1, made the worker refuse its
    # own second job. (RTX 5090 verified, 2026-06-01.)
    _vram_peak_begin(job_id)
    _ram_use_begin(job_id)
    _tracked_pids_add(tracked_pids, proc.pid)
    _register_in_flight_pid(job_id, proc.pid)
    # Tell the broker the subprocess is live: assigned -> running. Best-effort:
    # if the POST fails the job still runs and /complete will land the terminal
    # state. The broker idempotently no-ops if the state isn't ASSIGNED.
    try:
        client.post(f"/jobs/{job_id}/started", timeout=10.0)
    except Exception as e:
        log.error("/started POST error for job %s: %s", job_id, e)

    run = _WorkloadRun(
        client,
        job,
        proc,
        scope_unit,
        checkpoint_grace_s=checkpoint_grace_s,
        max_wall_s=max_wall_s,
        idle_timeout_s=idle_timeout_s,
    )

    # H-2 (audit 2026-07-10): guarantee the terminal transition. Any raise in
    # the post-Popen body below (a proc.stdout.read() pipe/closed-file race, a
    # signal-thread start failure under load, ...) must NOT leave the job
    # stranded RUNNING with a leaked tracked pid and an un-reaped scope cgroup.
    # The outer _dispatch_in_thread handler only logs; the finally here always
    # runs the terminal cleanup + /complete(failed) if the body did not reach
    # its own terminal post.
    _terminal_posted = False
    try:
        _register_drain_hook(job_id, run.drain_hook)
        # Gap race (drain flag flipped between the top-of-run_job check and the
        # registration above): the drain's hook snapshot may have missed us, so
        # self-terminate now that the flag is visible.
        if _drain_event.is_set():
            run.drain_hook("worker_shutdown", _drain_grace_s())

        sig_thread = threading.Thread(target=run.poll_signals, daemon=True)
        sig_thread.start()

        run.stream_output()
        rc = run.wait_with_grace()
        # The process has exited: now the signal poll and wall watchdog can stop.
        run.stop_signal.set()

        if run.got_signal == "preempt" and run.checkpoint_complete:
            try:
                client.post(f"/jobs/{job_id}/checkpoint-complete", timeout=10.0)
            except Exception as e:
                log.error("job %s: /checkpoint-complete POST error: %s", job_id, e)

        _unregister_drain_hook(job_id)
        _unregister_in_flight_pid(job_id)
        _tracked_pids_discard(tracked_pids, proc.pid)

        run.reap_stragglers(tracked_pids)
        if rc != 0:
            run.note_oom_kill()

        complete_payload = {"exit_code": rc, "final_state": run.final_state(rc)}
        if run.termination_reason is not None:
            complete_payload["termination_reason"] = run.termination_reason
        complete_payload.update(_vram_peak_end(job_id))
        complete_payload.update(_ram_use_end(job_id))
        run.output.wait(_OUTPUT_FLUSH_S)
        _terminal_posted = True
        _post_complete_with_retry(client, job_id, complete_payload)
    except Exception as _exc:
        log.error("job %s: run_job raised after dispatch: %r", job_id, _exc, exc_info=True)
    finally:
        # F2 (audit 2026-07-12): stop the signal-poll thread. The normal path
        # sets this once the process exits (after wait_with_grace), but a raise BEFORE that loop
        # (e.g. sig_thread.start() under thread exhaustion) would leave
        # poll_signals spinning on GET /signal forever for an already-terminal
        # job. Idempotent, so harmless on the success path.
        run.stop_signal.set()
        if not _terminal_posted:
            with contextlib.suppress(Exception):
                run.cancel_kill_timers()
            killed = False
            if _REAPER_OK and scope_unit is not None:
                with contextlib.suppress(Exception):
                    _sp = _cgroup_walk.resolve_user_scope_path(scope_unit)
                    if _sp is not None:
                        _cgroup_walk.kill_scope(_sp)
                        killed = True
            elif scope_unit is None:
                # F1 (audit 2026-07-12): a fast_path (or no-systemd-run) job has
                # no scope cgroup to reap, so the scope-reap above is skipped and
                # the child is still alive after the raise. SIGKILL it directly
                # so we never post a terminal state while leaking a live child.
                with contextlib.suppress(Exception):
                    if proc.poll() is None:
                        proc.kill()
                    killed = True
            # Reap the killed child and close its pipe, as wait_with_grace and
            # stream_output do on the normal path: un-waited, it stays a zombie,
            # and the pipe an open fd, for the rest of the worker's life. Only
            # after a kill: a child nothing told to exit is not waited on.
            if killed:
                with contextlib.suppress(Exception):
                    _wait_after_kill(proc, job_id)
            with contextlib.suppress(Exception):
                if proc.stdout is not None:
                    proc.stdout.close()
            _unregister_drain_hook(job_id)
            _unregister_in_flight_pid(job_id)
            _tracked_pids_discard(tracked_pids, proc.pid)
            run.output.wait(_OUTPUT_FLUSH_S)
            try:
                _post_complete_with_retry(
                    client,
                    job_id,
                    {
                        "exit_code": None,
                        "final_state": "failed",
                        "termination_reason": "worker_exec_error",
                        **_vram_peak_end(job_id),
                        **_ram_use_end(job_id),
                    },
                )
            except Exception as _pe:
                log.error(
                    "job %s: failed to post terminal state after run_job error: %s", job_id, _pe
                )
        run.output.close(_OUTPUT_FLUSH_S)


def main():
    _setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobd-url", default=os.environ.get("JOBD_URL", _DEFAULT_JOBD_URL))
    args = parser.parse_args()
    # Before anything with a side effect (subreaper, scope sweep, broker client):
    # a setting the worker cannot use stops it here, naming the setting.
    try:
        _check_startup_config()
    except ValueError as e:
        raise SystemExit(f"jobd-worker: {e}") from e
    set_scope_namespace(args.jobd_url)

    # Audit 2026-05-18 (runtime-zombies S4): set PR_SET_CHILD_SUBREAPER so
    # orphaned descendants whose direct parent dies get reparented to us
    # (and reaped by cgroup-walk at job-finalize). Doesn't propagate
    # across systemd-run --scope — cgroup-walk is the complementary path.
    if _REAPER_OK:
        _subreaper.set_child_subreaper()

    # Phase 3: kill workloads a previous (undrained) incarnation left behind
    # BEFORE the first poll — their jobs may have been requeued by the
    # broker's heartbeat reconcile and could otherwise re-dispatch here while
    # the old process still runs.
    swept_scopes = _sweep_stale_scopes()

    tracked_pids: set[int] = set()
    stop_event = threading.Event()

    _token = os.environ.get("JOBD_API_TOKEN", "").strip()
    _headers = {"Authorization": f"Bearer {_token}"} if _token else {}
    # Identify this worker on every request so the broker can refuse /log,
    # /started, and /complete from a stale worker whose job was reclaimed and
    # re-dispatched after a partition (M2). Must match the `host` this worker
    # sends in /next-job (also hostname()), which becomes job.worker.
    _headers["X-Jobd-Worker"] = hostname()
    client = httpx.Client(base_url=args.jobd_url, timeout=60.0, headers=_headers)
    if swept_scopes:
        _post_event(client, "stale_scope_sweep", host=hostname(), units=swept_scopes)
    hb = threading.Thread(
        target=heartbeat_loop, args=(client, tracked_pids, stop_event), daemon=True
    )
    hb.start()

    shutdown = _make_shutdown_handler(stop_event)
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    max_concurrent = _max_concurrent_jobs()
    log.info(
        "starting on %s -> %s (max_concurrent_jobs=%s)", hostname(), args.jobd_url, max_concurrent
    )

    def _dispatch_in_thread(job: dict) -> None:
        """Run one job to completion, then drop its in-flight reservation. The
        reservation is taken by `_dispatch` BEFORE this runs."""
        try:
            run_job(client, job, tracked_pids)
        except Exception as e:
            # run_job posts its own failures; one escaping it is a bug.
            log.error("run_job error: %s", e, exc_info=True)
        finally:
            _unregister_drain_hook(int(job["id"]))
            _unregister_in_flight_pid(int(job["id"]))
            _unregister_in_flight(int(job["id"]))

    job_threads: list[threading.Thread] = []

    def _dispatch(job: dict) -> None:
        """Reserve capacity for `job` synchronously, then run it. Delegates to
        the module-level `_reserve_and_dispatch` (which holds the reservation
        invariant + is unit-tested). The admission-refuse path never reaches
        here, so a refused job is never reserved."""
        _reserve_and_dispatch(
            job,
            job_threads=job_threads,
            run_in_thread=_dispatch_in_thread,
        )

    # A rejected claim must not look like an idle queue (audit 2026-07-25 V-1).
    # The no-job branch below lumps every non-200 in with "nothing to run", so a
    # worker the broker is REFUSING — most plausibly a 422 because this worker
    # predates a field the broker now requires, and mixed versions are a
    # designed state here — polled forever in total silence. Log the first one
    # and then at most once a minute, with the suppressed count, so a permanent
    # lockout is obvious in the journal without flooding it during an outage.
    # None, not 0.0: time.monotonic() counts from boot, so a worker started in
    # the first minute after boot would otherwise not report its first refusal.
    last_reject_log: float | None = None
    rejects_since_log = 0

    while not stop_event.is_set():
        try:
            # #42 capacity gate — when MAX_CONCURRENT_JOBS=1 this preserves
            # the historical single-slot behavior (poll only when idle).
            with _in_flight_lock:
                live = len(_in_flight)
            if live >= max_concurrent:
                time.sleep(1.0)
                continue
            snap = resource_snapshot(tracked_pids)
            q = {k: v for k, v in snap.items() if k != "host_aliases"}
            # Long-poll: ask the broker to hold this request until a job is
            # dispatchable or POLL_TIMEOUT_S elapses, instead of returning
            # instantly and forcing a 2s re-poll. Old brokers ignore the extra
            # field (Pydantic drops unknown keys) and return immediately — the
            # elapsed-time check on the no-job path below restores the backoff.
            q["wait_s"] = POLL_TIMEOUT_S
            t_poll = time.monotonic()
            r = client.post("/next-job", json=q, timeout=POLL_TIMEOUT_S + 5)
            if r.status_code == 200 and r.json() is not None:
                job = r.json()
                # Live VRAM gate at dispatch — broker's matcher used a
                # heartbeat snapshot up to ~5s old, but a foreign CUDA
                # process can land in that window and OOM us. Re-check
                # now and refuse the assignment if `free < required`.
                # `# CONCURRENT_OK` in the command opts out — the user
                # knows the matcher's vram_gb is overstated or that the
                # foreign holder is benign / about to exit.
                if command_has_concurrent_ok(job.get("cmd")):
                    log.warning(
                        "job %s: live admission gate bypassed via # CONCURRENT_OK marker", job["id"]
                    )
                    _dispatch(job)
                    continue
                required_gb = effective_vram_request_gb_from_job(job)
                admission = gpu_admission_check(required_gb, _effective_owned_pids(tracked_pids))
                if admission["blocked"]:
                    job_id = job["id"]
                    log.info(
                        "refusing job %s: required %.1f GB, free %.1f GB, foreign holders %s (%.1f GB)",
                        job_id,
                        admission["required_gb"],
                        admission["free_gb"],
                        admission["foreign_pids"],
                        admission["foreign_vram_gb"],
                    )
                    try:
                        client.post(
                            f"/jobs/{job_id}/refuse-admission",
                            headers=_dispatch_headers(job),
                            json={
                                "required_gb": admission["required_gb"],
                                "free_gb": admission["free_gb"],
                                "foreign_pids": admission["foreign_pids"],
                                "foreign_vram_gb": admission["foreign_vram_gb"],
                            },
                            timeout=10.0,
                        )
                    except Exception as e:
                        log.error("refuse-admission post failed for job %s: %s", job_id, e)
                    # Cool off so we don't immediately re-pull the same job
                    # while contention persists. Heartbeat updates the
                    # broker's `unregistered_vram_gb` view within ~5s.
                    time.sleep(5)
                    continue
                _dispatch(job)
            else:
                # V-1: a REFUSED claim is not an idle queue. 422 here means the
                # broker rejected this worker's payload — the mixed-version case
                # (this worker predates a field the broker now requires), which
                # otherwise leaves it polling forever while `job fleet status`
                # still shows it online and healthy at running=0/N.
                if r.status_code != 200:
                    rejects_since_log += 1
                    now_m = time.monotonic()
                    if last_reject_log is None or now_m - last_reject_log > 60:
                        log.warning(
                            "/next-job refused this worker: HTTP %s %s "
                            "(%d since last report) — this worker is registered but "
                            "CANNOT CLAIM JOBS; a 422 here usually means it is older "
                            "than the broker's request schema",
                            r.status_code,
                            r.text[:200].replace("\n", " "),
                            rejects_since_log,
                        )
                        last_reject_log = now_m
                        rejects_since_log = 0
                # No job. A long-polling broker already held us ~POLL_TIMEOUT_S,
                # so re-poll immediately; a fast null (wait_s=0 path, a non-200,
                # or an old broker ignoring wait_s) gets the 2s backoff so we
                # don't hot-loop the broker.
                if time.monotonic() - t_poll < POLL_TIMEOUT_S / 2:
                    time.sleep(2)
            job_threads = [t for t in job_threads if t.is_alive()]
        except Exception as e:
            # The poll loop must outlive any one failed poll. A broker outage
            # is one line a poll; anything else is a bug and carries its
            # traceback.
            log.error("poll error: %s", e, exc_info=not isinstance(e, httpx.TransportError))
            time.sleep(5)

    # stop_event set (SIGTERM/SIGINT): drain in-flight jobs in this thread —
    # the only place the shared client is safe to use during shutdown.
    log.info("stop requested — draining in-flight jobs")
    summary = _graceful_shutdown(client, job_threads)
    log.info("drain complete: signaled=%s aborted=%s", summary["signaled"], summary["aborted"])


if __name__ == "__main__":
    main()
