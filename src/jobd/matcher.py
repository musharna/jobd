"""Pure matching logic: does a job fit on a worker, and which job runs next."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Protocol, TypeVar

from jobd.config import _normalize_abs, _path_is_within
from jobd.models import JobRequires

SAFETY_MARGIN_VRAM_GB = 1.0
SAFETY_MARGIN_RAM_GB = 1.0
OVERSUBSCRIBE_CPU_ALLOWANCE = 2

# Implicit VRAM floor for jobs that say `requires.gpu == True` but don't
# specify vram_gb. Without this, the matcher used to skip the VRAM check
# entirely (job.vram_gb == 0) and dispatch to a GPU worker whose VRAM was
# fully held by a foreign (non-jobd) process — the 2026-04-25 SDXL/Pong
# collision. 2 GB is small enough not to gate normal CUDA workloads but
# big enough to drop a saturated GPU worker out of the matchee set.
GPU_IMPLICIT_FLOOR_GB = 2.0


@dataclass
class WorkerSnapshot:
    host: str
    host_aliases: list[str]
    free_vram_gb: float
    unregistered_vram_gb: float
    free_ram_gb: float
    idle_cpus: int
    arch: str = "unknown"
    os: str = "unknown"
    gpu: bool = False
    tags: list[str] = field(default_factory=list)
    mount_roots: list[str] = field(default_factory=list)


def _headroom_gb(free_gb: float, margin_gb: float) -> float:
    """`free_gb - margin_gb`, subtracted on the decimal readings of the two.

    Workers report free memory as decimal GB (rounded to 2 dp) and jobs ask in
    decimal GB, so the floor's boundary is a decimal one. In binary floats
    4.35 - 1.0 is 3.3499999999999996, below the double nearest 3.35, so a
    3.35 GB request was refused on 4.35 GB free while 3.5 on 4.5 fitted.
    `repr` gives each float's shortest decimal reading; their exact difference,
    rounded back to a float, is the double a request of that size reads as.
    NaN and infinities pass through as the float subtraction would give them.
    """
    return float(Decimal(repr(free_gb)) - Decimal(repr(margin_gb)))


def _effective_vram_gb(w: WorkerSnapshot) -> float:
    """VRAM a new job can use on `w`. free_vram_gb is NVML's device-wide free,
    so a foreign process's VRAM is already out of it; unregistered_vram_gb is
    those same bytes, reported for diagnosis only. Subtracting it again (#144)
    closed a card to all GPU work whenever a resident model held more than
    about half of it. A card the foreign process has filled still drops out:
    its free VRAM is ~0, below GPU_IMPLICIT_FLOOR_GB."""
    return _headroom_gb(w.free_vram_gb, SAFETY_MARGIN_VRAM_GB)


def _effective_ram_gb(w: WorkerSnapshot) -> float:
    """RAM a new job can use on `w`: free RAM minus the safety margin."""
    return _headroom_gb(w.free_ram_gb, SAFETY_MARGIN_RAM_GB)


class QueuedJob(Protocol):
    # Read-only members (declared as properties) so the protocol stays
    # covariance-friendly: a concrete row type whose fields are SQLAlchemy
    # `Mapped[...]` descriptors / a `requires` @property satisfies read-only
    # access, which a mutable (read-write) protocol attribute would reject
    # when used as a TypeVar bound or `Sequence[QueuedJob]` element.
    @property
    def id(self) -> int: ...
    @property
    def priority(self) -> int: ...
    @property
    def submitted_at(self) -> datetime: ...
    @property
    def host_pin(self) -> str: ...
    @property
    def vram_gb(self) -> float: ...
    @property
    def ram_gb(self) -> float: ...
    @property
    def cpus(self) -> int: ...
    @property
    def requires(self) -> JobRequires | None: ...


# Bound to the structural protocol so callers passing a concrete row type
# (e.g. the ORM `Job`) get that same type back from `pick_next_job` rather
# than the widened `QueuedJob`.
QueuedJobT = TypeVar("QueuedJobT", bound=QueuedJob)


def _selectors_match(req: JobRequires | None, w: WorkerSnapshot) -> bool:
    """True iff the worker satisfies every selector in `req`."""
    if req is None:
        return True
    if req.arch != "any" and req.arch != w.arch:
        return False
    if req.os != "any" and req.os != w.os:
        return False
    if req.gpu is not None and req.gpu != w.gpu:
        return False
    w_tags = set(w.tags)
    return all(t in w_tags for t in req.needs)


def effective_vram_request_gb(job: QueuedJob) -> float:
    """The VRAM (GB) the matcher should require for `job`.

    Resolution order:
      1. Explicit `job.vram_gb` (set via `--vram-required N` or
         `JobSubmit.vram_gb`)
      2. Tier-tag fallback: max N across `cuda-Ngb` tags in
         `requires.needs` (an 8 GB / 12 GB / 16 GB / 24 GB / 32 GB ladder
         maintained by `jobd/worker/capabilities.py`)
      3. `GPU_IMPLICIT_FLOOR_GB` (2 GB) when `requires.gpu is True`
      4. 0 — non-GPU jobs don't gate on VRAM
    """
    return _vram_request_gb(job.vram_gb, job.requires)


def vram_request_gb(vram_gb: float, requires: JobRequires | None) -> float:
    """The VRAM request for a submit's raw fields (no job row yet): the
    public form of `_vram_request_gb`, for the broker's submit path."""
    return _vram_request_gb(vram_gb, requires)


def _tier_gb(tag: str) -> int | None:
    """N for a `cuda-<N>gb` tier tag, or None when `tag` names no tier.

    No tier: not that shape, N not an integer, N not positive, or N too large
    for the float a VRAM request is. int() reads up to 4300 digits but float()
    holds about 1.8e308, so a 309-digit N raised OverflowError out of every
    matcher path that read the request (/submit answered 500).
    """
    if not (tag.startswith("cuda-") and tag.endswith("gb")):
        return None
    try:
        n = int(tag[len("cuda-") : -len("gb")])
        float(n)
    except (ValueError, OverflowError):
        return None
    return n if n > 0 else None


def _vram_request_gb(vram_gb: float, requires: JobRequires | None) -> float:
    """`effective_vram_request_gb` on the two fields it reads, for callers
    (eligibility, preflight) that hold a submit's fields rather than a job."""
    if vram_gb > 0:
        return float(vram_gb)
    if requires is not None:
        tier_max = 0
        for tag in requires.needs:
            n = _tier_gb(tag)
            if n is not None and n > tier_max:
                tier_max = n
        if tier_max > 0:
            return float(tier_max)
        if requires.gpu is True:
            return GPU_IMPLICIT_FLOOR_GB
    return 0.0


def _gpu_opt_out_blocks(vram_request_gb: float, host_pin: str, w: WorkerSnapshot) -> bool:
    """True iff `w` opted out of GPU work and the job asks for a GPU anyway.

    `w.gpu` is the worker's GPU opt-in, not just NVML presence: a worker set to
    `gpu: false` still reports free VRAM and the `any-gpu` alias. Asking for VRAM
    (explicitly or via a cuda-Ngb tag) or pinning to `any-gpu` is asking for a
    GPU, so neither may land on an opted-out worker -- the same reading adopt.py
    already gives `vram_gb > 0`. ONE predicate for the dispatch path
    (fits_on_worker / explain_skip) and every eligibility view (eligible_workers,
    selectors_only_match, submit_preflight): when they disagreed, a job the
    dispatcher would never place was reported as queued behind, or blocked by,
    the opted-out host.
    """
    return not w.gpu and (vram_request_gb > 0 or host_pin == "any-gpu")


def fits_on_worker(job: QueuedJob, w: WorkerSnapshot) -> bool:
    """True iff selectors + host_pin + resource floor all allow the job."""
    if not _selectors_match(job.requires, w):
        return False
    if job.host_pin not in (w.host, "any", *w.host_aliases):
        return False
    effective_request = effective_vram_request_gb(job)
    if _gpu_opt_out_blocks(effective_request, job.host_pin, w):
        return False
    if effective_request > 0:
        effective_vram = _effective_vram_gb(w)
        if effective_request > effective_vram:
            return False
    if job.ram_gb > _effective_ram_gb(w):
        return False
    if job.cpus > w.idle_cpus + OVERSUBSCRIBE_CPU_ALLOWANCE:  # noqa: SIM103 — parallel guard-clause check
        return False
    return True


def explain_skip(jobs: Sequence[QueuedJob], w: WorkerSnapshot) -> list[tuple[int, str]]:
    """For each job that would NOT be picked on `w`, return (job_id, reason).

    Reasons are stable strings — public API:
      'arch_mismatch', 'os_mismatch', 'no_gpu', 'tags',
      'host_pin', 'vram', 'ram', 'cpus'.

    Mirrors the predicate chain in `fits_on_worker`; reports the FIRST
    failing predicate (short-circuit semantics). Cheap (no side effects,
    no DB). If a new check is added to `fits_on_worker`, it MUST be
    mirrored here too — the order matters.

    Note: jobs filtered out by the caller's mount-root check never reach
    this function — `mount_root` is therefore not in the reason set.
    """
    out: list[tuple[int, str]] = []
    for j in jobs:
        reason = _first_failing_predicate(j, w)
        if reason is not None:
            out.append((j.id, reason))
    return out


def _first_failing_predicate(j: QueuedJob, w: WorkerSnapshot) -> str | None:
    """Return the first reason `j` does not fit on `w`, or None if it fits.

    Order MUST match `fits_on_worker`. `_selectors_match` is decomposed
    here into 4 sub-checks (arch / os / gpu / tags) so each maps to a
    distinct reason string.
    """
    req = j.requires
    if req is not None:
        if req.arch != "any" and req.arch != w.arch:
            return "arch_mismatch"
        if req.os != "any" and req.os != w.os:
            return "os_mismatch"
        if req.gpu is not None and req.gpu != w.gpu:
            return "no_gpu"
        w_tags = set(w.tags)
        for t in req.needs:
            if t not in w_tags:
                return "tags"
    if j.host_pin not in (w.host, "any", *w.host_aliases):
        return "host_pin"
    effective_request = effective_vram_request_gb(j)
    if _gpu_opt_out_blocks(effective_request, j.host_pin, w):
        return "no_gpu"
    if effective_request > 0:
        effective_vram = _effective_vram_gb(w)
        if effective_request > effective_vram:
            return "vram"
    if j.ram_gb > _effective_ram_gb(w):
        return "ram"
    if j.cpus > w.idle_cpus + OVERSUBSCRIBE_CPU_ALLOWANCE:
        return "cpus"
    return None


def selectors_only_match(job: QueuedJob, w: WorkerSnapshot) -> bool:
    """Capability-only check (ignores resource floor + host_pin membership).

    Used by the 'soft unmatcheable' warning: if no worker's capabilities can
    ever match regardless of current load, surface a warning instead of silently
    queuing forever. A GPU opt-out is a capability, so it counts here.
    """
    return _selectors_match(job.requires, w) and not _gpu_opt_out_blocks(
        effective_vram_request_gb(job), job.host_pin, w
    )


def eligible_workers(
    requires: JobRequires | None,
    host_pin: str,
    snapshots: list[WorkerSnapshot],
    *,
    vram_gb: float,
) -> list[WorkerSnapshot]:
    """Workers that match capability + host_pin (ignores current load).

    Used by scheduler-awareness warnings: a job whose `eligible_workers` is
    {} is unmatcheable; one with exactly one entry is single-slot serialized;
    one whose only entries all hold non-preemptible jobs is queue-blocked.

    `vram_gb` is required (no default) so no caller can silently skip the GPU
    opt-out that fits_on_worker applies.
    """
    request = _vram_request_gb(vram_gb, requires)
    out: list[WorkerSnapshot] = []
    for w in snapshots:
        if not _selectors_match(requires, w):
            continue
        if host_pin not in (w.host, "any", *w.host_aliases):
            continue
        if _gpu_opt_out_blocks(request, host_pin, w):
            continue
        out.append(w)
    return out


def submit_preflight(
    requires: JobRequires | None,
    host_pin: str,
    all_known_workers: list[WorkerSnapshot],
    *,
    vram_gb: float,
) -> str | None:
    """Submit-time unsatisfiable-placement check.

    Snapshots here cover every worker the broker has *ever* registered
    (online + offline rows), so a typo'd `host_pin` doesn't get masked by
    a worker that just happens to be offline right now. Returns a
    user-facing warning string, or None when at least one known worker
    could satisfy the submit if it came back online.

    Catches:
      1. Unknown host_pin: `--host desktop-vm` (typo for `desktop`) —
         host_pin doesn't match any known hostname or alias.
      2. Unmet `requires.needs` tag — `--needs nonexistent-tag`.
      3. Unmet `requires.gpu=True` — fleet has no GPU workers.
      4. Unmet `requires.arch` / `requires.os`.

    Solves the 2026-04-28-filed silent-queue class: under either failure
    mode today, the job sits at queued indefinitely until the sweeper's
    60s soft-unmatcheable warning fires (or never, for host_pin typos
    which the sweeper doesn't check).
    """
    known_hosts: set[str] = set()
    for w in all_known_workers:
        known_hosts.add(w.host)
        known_hosts.update(w.host_aliases)
    if host_pin != "any" and host_pin not in known_hosts:
        if known_hosts:
            return (
                f"unsatisfiable host_pin {host_pin!r}: not in known workers {sorted(known_hosts)}"
            )
        return f"unsatisfiable host_pin {host_pin!r}: no known workers"
    candidates = [
        w for w in all_known_workers if host_pin == "any" or host_pin in (w.host, *w.host_aliases)
    ]
    if not candidates:
        return None
    request = _vram_request_gb(vram_gb, requires)
    if any(
        _selectors_match(requires, w) and not _gpu_opt_out_blocks(request, host_pin, w)
        for w in candidates
    ):
        return None
    if requires is None or any(_selectors_match(requires, w) for w in candidates):
        # The selectors match somewhere (no requires matches every worker);
        # only the GPU opt-out rules them out.
        return (
            f"unsatisfiable: every known worker for "
            f"{'any worker' if host_pin == 'any' else f'host_pin={host_pin!r}'} "
            "that matches has GPU work switched off (gpu: false), and this job "
            "asks for a GPU (VRAM, a cuda-Ngb tag, or host any-gpu)"
        )
    bits: list[str] = []
    # Each missing tag once, in order, however often the job repeats it.
    for need in dict.fromkeys(requires.needs):
        if not any(need in w.tags for w in candidates):
            bits.append(f"tag {need!r}")
    if requires.gpu is True and not any(w.gpu for w in candidates):
        bits.append("gpu=True")
    if requires.arch != "any" and not any(w.arch == requires.arch for w in candidates):
        bits.append(f"arch={requires.arch!r}")
    if requires.os != "any" and not any(w.os == requires.os for w in candidates):
        bits.append(f"os={requires.os!r}")
    scope = "any worker" if host_pin == "any" else f"host_pin={host_pin!r}"
    if bits:
        return f"unsatisfiable: no known worker for {scope} provides {', '.join(bits)}"
    return f"unsatisfiable: no known worker for {scope} matches requires"


def cwd_under_mount_roots(cwd: str, mount_roots: Sequence[str]) -> bool:
    """True iff `cwd` is one of `mount_roots` or lies below one, compared by
    path component (`config._path_is_within`), not as text.

    The ONE reading of a worker's advertised roots, for submit routing
    (`_covers`), /next-job's offer filter, and the admission and
    preempt-blockers views of who /next-job would offer a job to. As text,
    root /data "covered" /data2/run and /database/x: submit queued a cwd no
    worker has, and /next-job handed it to a worker that then refused it.
    """
    return any(_path_is_within(cwd, r) for r in mount_roots)


def _covers(w: WorkerSnapshot, cwd: str) -> bool:
    """True iff the worker advertises a mount_root that cwd is under.

    Empty mount_roots = the worker doesn't advertise (old worker) = unknown;
    treated as 'can't assert', never as 'can't cover'.
    """
    return bool(w.mount_roots) and cwd_under_mount_roots(cwd, w.mount_roots)


def cwd_routability(
    cwd: str, host_pin: str, all_known_workers: list[WorkerSnapshot]
) -> tuple[bool, str] | None:
    """Submit-time mount_roots reachability check for `cwd`.

    Returns None when routable or undecidable; (True, msg) for a hard deny
    (the caller should 400); (False, msg) for a soft warning (fold into the
    submit warnings). Generalizes the /mnt/c guard: it covers any host-local
    prefix a worker fails to advertise.

    Workers with empty mount_roots are 'unknown' and excluded from the deny
    decision, so stale/old workers never cause a false reject. A cwd under a
    prefix EVERY worker advertises (e.g. /home) is considered routable here —
    the worker-side os.path.isdir check (B) is the layer that catches a
    host-local path under a shared prefix (e.g. a git worktree).

    Both the pinned and the any-pin "no worker covers this prefix" cases hard
    deny (400): if at least one worker advertises mount_roots and NONE covers
    the cwd, the job can't run anywhere, so failing fast at submit beats a
    silent QUEUED sit (the worker-side check B never fires because no worker
    ever claims it). `all_known_workers` includes offline rows (last-known
    mount_roots), so a host that ever advertised a covering root keeps the job
    routable even while it's down.
    """
    # Workers that actually advertise something (can participate in the decision).
    advertising = [w for w in all_known_workers if w.mount_roots]
    if not advertising:
        return None  # nobody advertises roots -> can't assert anything

    if host_pin != "any":
        pinned = [w for w in advertising if host_pin in (w.host, *w.host_aliases)]
        if not pinned:
            return None  # pinned host doesn't advertise roots (or unknown) -> defer
        if any(_covers(w, cwd) for w in pinned):
            return None
        roots = sorted({r for w in pinned for r in w.mount_roots})
        return (
            True,
            f"cwd {cwd!r} is under no mount_root of host_pin={host_pin!r} "
            f"(roots: {roots}). Pass --host <a-host-that-has-it>, or stage the "
            f"data under a path that host advertises.",
        )

    # host_pin == "any": hard deny if NO advertising worker covers it — the job
    # is unroutable everywhere and would otherwise sit QUEUED silently (B never
    # fires because no worker claims it).
    if any(_covers(w, cwd) for w in advertising):
        return None
    return (
        True,
        f"cwd {cwd!r} is under no known worker's mount_roots; no host can run it. "
        f"Pass --host <the-host-that-has-it>, or stage under a "
        f"shared path (e.g. /tmp).",
    )


# Below WSL's mount of a Windows drive: /mnt/<lower-case letter>/<something>.
_WINDOWS_DRIVE = re.compile(r"/mnt/([a-z])/")


def mnt_c_pin_error(cwd: str, host_pin: str, all_known_workers: list[WorkerSnapshot]) -> str | None:
    """Refusal text when a Windows-mount cwd is not pinned to a single host.

    Every WSL host has its own /mnt/c, so the path exists on several workers
    but means a different directory on each — mount_roots can't tell them
    apart (they all advertise /mnt/c). The submitter must name the machine
    whose C: drive holds it. "any" and any pin that matches more than one
    known worker (a pool alias such as "any-gpu") don't; a pin that matches no
    known worker is left to the routing checks, like cwd_routability does.
    Root cause of the 2026-04-22 storm: an unpinned /mnt/c job landed on a
    host without that directory and every process exited 127.

    /mnt/d and the other drive letters are the same trap, but not every WSL
    host has them, so there only the workers advertising the drive count: with
    one such worker the path is unambiguous and mount_roots routes it there.

    Whether `cwd` is on a drive is read by path component, as every other cwd
    check here reads it: as text, /home/../mnt/c/proj was queued unpinned.
    The mount point spelled exactly "/mnt/c" is not refused.
    """
    drive = _WINDOWS_DRIVE.match(_normalize_abs(cwd) + "/")
    if drive is None or cwd == f"/mnt/{drive[1]}":
        return None
    matching = [
        w for w in all_known_workers if host_pin == "any" or host_pin in (w.host, *w.host_aliases)
    ]
    if drive[1] != "c":
        matching = [w for w in matching if _covers(w, cwd)]
    if len(matching) <= 1 and not (drive[1] == "c" and host_pin == "any"):
        return None
    return (
        f"cwd {cwd!r} is under /mnt/{drive[1]}/ (a Windows mount: each WSL host has its own) "
        f"but host_pin={host_pin!r} can route to more than one host. Pass --host "
        f"<the machine whose {drive[1].upper()}: drive holds it>, or stage the data under a "
        f"cross-host path like /tmp or a project-scoped dir."
    )


def gpu_contention_warning(
    requires: JobRequires | None,
    host_pin: str,
    snapshots: list[WorkerSnapshot],
) -> str | None:
    """Submit-time warning when a `gpu=True` job has no eligible host with
    real GPU headroom because foreign (non-jobd) processes hold most VRAM.

    Returns None when the job doesn't need GPU, when there are no eligible
    workers (the soft-unmatcheable warning covers that), or when at least
    one eligible worker has effective_vram >= GPU_IMPLICIT_FLOOR_GB. Fires
    only when EVERY eligible host is saturated — at that point the matcher
    won't dispatch and the user deserves a heads-up rather than a silent
    queue."""
    if requires is None or requires.gpu is not True:
        return None
    # requires.gpu is True here, so the 2 GB floor already makes this a GPU
    # request; an explicit vram_gb would not change who is eligible.
    elig = eligible_workers(requires, host_pin, snapshots, vram_gb=0.0)
    if not elig:
        return None
    saturated: list[tuple[str, float]] = []
    for w in elig:
        effective_vram = _effective_vram_gb(w)
        if effective_vram < GPU_IMPLICIT_FLOOR_GB:
            saturated.append((w.host, w.unregistered_vram_gb))
    if len(saturated) < len(elig):
        return None
    parts = [f"{h} ({u:.0f} GB held by foreign processes)" for h, u in saturated]
    return f"GPU contention: all eligible workers saturated — {', '.join(parts)}"


def vram_fit_warning(
    requires: JobRequires | None,
    host_pin: str,
    snapshots: list[WorkerSnapshot],
    *,
    vram_gb: float,
) -> str | None:
    """Submit-time warning when the job's VRAM request exceeds what every
    eligible worker can give it now (free VRAM minus the safety margin), so
    `fits_on_worker` will not dispatch it until one frees up.

    `eligible_workers` (and the dry run's would_route_to) checks capability
    and host only, so without this a request no card can meet routed "fine"
    and then sat queued. The usual cause is a cuda-Ngb tag with no vram_gb:
    the tag becomes a request for N GB free, and a card of class N never has
    N GB free (the driver reserves some, and the margin takes 1 GB more).
    The implicit 2 GB floor of a bare gpu=true is left to
    gpu_contention_warning; an explicit vram_gb is checked at any size."""
    request = _vram_request_gb(vram_gb, requires)
    # The tags that are tiers, each once: a cuda-…gb tag that names no tier
    # (cuda-0gb, cuda-xgb) asked for nothing, so it must neither turn the
    # implicit floor into a tier request nor be blamed in the message.
    tiers = list(
        dict.fromkeys([t for t in (requires.needs if requires else []) if _tier_gb(t) is not None])
    )
    implicit_floor = vram_gb <= 0 and not tiers
    if request <= 0 or (implicit_floor and request <= GPU_IMPLICIT_FLOOR_GB):
        return None
    elig = eligible_workers(requires, host_pin, snapshots, vram_gb=vram_gb)
    if not elig or any(_effective_vram_gb(w) >= request for w in elig):
        return None
    usable = ", ".join(f"{w.host} {_effective_vram_gb(w):.1f} GB" for w in elig)
    msg = (
        f"VRAM request {request:g} GB exceeds the usable free VRAM (free minus "
        f"{SAFETY_MARGIN_VRAM_GB:g} GB margin) of every eligible worker: {usable}; "
        "it will queue until one frees up"
    )
    if vram_gb <= 0 and tiers:
        msg += (
            f". {', '.join(tiers)} asks for that many GB free, which a card of that "
            "size never has; pass vram_gb with the job's real need"
        )
    return msg


def ram_fit_warning(
    requires: JobRequires | None,
    host_pin: str,
    snapshots: list[WorkerSnapshot],
    *,
    vram_gb: float,
    ram_gb: float,
) -> str | None:
    """`vram_fit_warning` for RAM: the request exceeds what every eligible
    worker has free now (minus the safety margin), so `fits_on_worker` will not
    dispatch the job until one frees up."""
    if ram_gb <= 0:
        return None
    elig = eligible_workers(requires, host_pin, snapshots, vram_gb=vram_gb)
    if not elig or any(_effective_ram_gb(w) >= ram_gb for w in elig):
        return None
    usable = ", ".join(f"{w.host} {_effective_ram_gb(w):.1f} GB" for w in elig)
    return (
        f"RAM request {ram_gb:g} GB exceeds the usable free RAM (free minus "
        f"{SAFETY_MARGIN_RAM_GB:g} GB margin) of every eligible worker: {usable}; "
        "it will queue until one frees up"
    )


def pick_next_job(jobs: Sequence[QueuedJobT], w: WorkerSnapshot) -> QueuedJobT | None:
    """Highest priority first, FIFO tiebreak. Skip jobs that don't fit.

    FIFO is submitted_at, then id: every member of a job array is stored with
    the same submitted_at, and without the id their order was whatever order
    the caller passed them in."""
    ordered = sorted(jobs, key=lambda j: (-j.priority, j.submitted_at, j.id))
    for j in ordered:
        if fits_on_worker(j, w):
            return j
    return None
