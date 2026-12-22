"""Every function of `jobd.matcher`, each return value compared exactly.

The nightly mutation run (issue #189) left mutants of `jobd.matcher` alive
(33 in `submit_preflight` alone): its tests read a refusal for "not None" or
one substring, and ran each comparison away from its boundary, so a `>` that
became `>=`, a reason string, the text of a warning and the order of a
`continue` went unobserved.

The matcher is pure (no DB, no clock, no process), so every test here calls
it directly and compares the whole value it returns: the exact bool, the
exact float, the exact list, the exact message. Each comparison is made at
its boundary from both sides, and every refusal sits beside an input that
the same function accepts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from jobd import matcher
from jobd.matcher import WorkerSnapshot
from jobd.models import JobRequires

T0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)


@dataclass
class Job:
    id: int = 1
    priority: int = 50
    submitted_at: datetime = T0
    host_pin: str = "any"
    vram_gb: float = 0.0
    ram_gb: float = 0.0
    cpus: int = 1
    requires: JobRequires | None = None


def snap(
    host: str = "h",
    *,
    aliases: tuple[str, ...] = (),
    free_vram: float = 30.0,
    unreg: float = 0.0,
    free_ram: float = 28.0,
    cpus: int = 10,
    arch: str = "x86_64",
    os: str = "linux",
    gpu: bool = True,
    tags: tuple[str, ...] = (),
    roots: tuple[str, ...] = (),
) -> WorkerSnapshot:
    return WorkerSnapshot(
        host=host,
        host_aliases=list(aliases),
        free_vram_gb=free_vram,
        unregistered_vram_gb=unreg,
        free_ram_gb=free_ram,
        idle_cpus=cpus,
        arch=arch,
        os=os,
        gpu=gpu,
        tags=list(tags),
        mount_roots=list(roots),
    )


def req(**kw) -> JobRequires:
    return JobRequires(**kw)


# ---- _effective_vram_gb ---------------------------------------------------


def test_effective_vram_is_free_minus_the_one_gb_margin():
    assert matcher._effective_vram_gb(snap(free_vram=8.5, unreg=22.9)) == 7.5
    assert matcher._effective_vram_gb(snap(free_vram=0.25)) == -0.75
    assert matcher.SAFETY_MARGIN_VRAM_GB == 1.0


# ---- _selectors_match -----------------------------------------------------


def test_selectors_match_each_selector_alone_both_ways():
    w = snap(arch="x86_64", os="linux", gpu=True, tags=("R", "python3"))
    assert matcher._selectors_match(None, w) is True
    assert matcher._selectors_match(req(), w) is True
    # arch: "any" passes a worker of any arch; a named arch must equal it.
    assert matcher._selectors_match(req(arch="any"), snap(arch="arm64")) is True
    assert matcher._selectors_match(req(arch="x86_64"), w) is True
    assert matcher._selectors_match(req(arch="arm64"), w) is False
    # os, the same.
    assert matcher._selectors_match(req(os="any"), snap(os="darwin")) is True
    assert matcher._selectors_match(req(os="linux"), w) is True
    assert matcher._selectors_match(req(os="darwin"), w) is False
    # gpu: None is "either"; True and False must each equal the worker's.
    assert matcher._selectors_match(req(gpu=None), snap(gpu=False)) is True
    assert matcher._selectors_match(req(gpu=True), w) is True
    assert matcher._selectors_match(req(gpu=True), snap(gpu=False)) is False
    assert matcher._selectors_match(req(gpu=False), snap(gpu=False)) is True
    assert matcher._selectors_match(req(gpu=False), w) is False
    # needs: every tag, not some.
    assert matcher._selectors_match(req(needs=["R", "python3"]), w) is True
    assert matcher._selectors_match(req(needs=["R"]), w) is True
    assert matcher._selectors_match(req(needs=["R", "julia"]), w) is False
    assert matcher._selectors_match(req(needs=["julia"]), w) is False


# ---- _vram_request_gb -----------------------------------------------------


def test_vram_request_explicit_wins_at_any_positive_size():
    gpu_tagged = req(gpu=True, needs=["cuda-8gb"])
    assert matcher._vram_request_gb(24, gpu_tagged) == 24.0
    assert type(matcher._vram_request_gb(24, gpu_tagged)) is float
    # 0.5 GB is still an explicit request: it is not rounded away below 1.
    assert matcher._vram_request_gb(0.5, None) == 0.5
    # Zero is not a request: the tier tag, then the floor, decide.
    assert matcher._vram_request_gb(0, gpu_tagged) == 8.0
    assert matcher._vram_request_gb(0, req(gpu=True)) == 2.0


def test_vram_request_tier_tags_take_the_largest_well_formed_one():
    many = req(needs=["cuda-8gb", "cuda-16gb", "cuda-12gb"])
    assert matcher._vram_request_gb(0, many) == 16.0
    assert matcher._vram_request_gb(0, req(needs=["cuda-16gb", "cuda-8gb"])) == 16.0
    # A 1 GB tier is a tier: it is above zero.
    assert matcher._vram_request_gb(0, req(needs=["cuda-1gb"])) == 1.0
    # A malformed tier is skipped, and the tags after it still count.
    assert matcher._vram_request_gb(0, req(needs=["cuda-bigboygb", "cuda-12gb"])) == 12.0
    # Both ends of the pattern are required: no "cuda-" prefix, no "gb" suffix.
    assert matcher._vram_request_gb(0, req(needs=["foo-12gb"])) == 0.0
    assert matcher._vram_request_gb(0, req(needs=["cuda-12"])) == 0.0
    assert matcher._vram_request_gb(0, req(needs=["cuda", "python3"])) == 0.0
    # A zero tier is no tier: the floor of gpu=True decides, else nothing.
    assert matcher._vram_request_gb(0, req(gpu=True, needs=["cuda-0gb"])) == 2.0
    assert matcher._vram_request_gb(0, req(needs=["cuda-0gb"])) == 0.0


def test_vram_request_floor_only_for_gpu_true():
    assert matcher._vram_request_gb(0, req(gpu=True)) == matcher.GPU_IMPLICIT_FLOOR_GB == 2.0
    assert matcher._vram_request_gb(0, req(gpu=False)) == 0.0
    assert matcher._vram_request_gb(0, req(gpu=None)) == 0.0
    assert matcher._vram_request_gb(0, None) == 0.0
    assert matcher._vram_request_gb(-3, None) == 0.0


# ---- vram_request_gb ------------------------------------------------------


def test_vram_request_gb_passes_both_fields_through():
    tagged = req(needs=["cuda-12gb"])
    assert matcher.vram_request_gb(0, tagged) == 12.0
    assert matcher.vram_request_gb(5, tagged) == 5.0
    assert matcher.vram_request_gb(0, None) == 0.0


# ---- effective_vram_request_gb --------------------------------------------


def test_effective_vram_request_gb_reads_the_jobs_two_fields():
    tagged = req(needs=["cuda-12gb"])
    assert matcher.effective_vram_request_gb(Job(vram_gb=0, requires=tagged)) == 12.0
    assert matcher.effective_vram_request_gb(Job(vram_gb=5, requires=tagged)) == 5.0
    assert matcher.effective_vram_request_gb(Job(vram_gb=0, requires=None)) == 0.0


# ---- _gpu_opt_out_blocks --------------------------------------------------


def test_gpu_opt_out_blocks_only_a_gpu_ask_on_an_opted_out_worker():
    off = snap(gpu=False)
    on = snap(gpu=True)
    # Asking for VRAM (any amount above zero) on an opted-out worker.
    assert matcher._gpu_opt_out_blocks(8.0, "any", off) is True
    assert matcher._gpu_opt_out_blocks(0.5, "any", off) is True
    # Pinning the any-gpu pool is asking for a GPU too.
    assert matcher._gpu_opt_out_blocks(0.0, "any-gpu", off) is True
    # No GPU ask: the opted-out worker is fine.
    assert matcher._gpu_opt_out_blocks(0.0, "any", off) is False
    assert matcher._gpu_opt_out_blocks(0.0, "h", off) is False
    # A worker that opted in is never blocked by this.
    assert matcher._gpu_opt_out_blocks(8.0, "any-gpu", on) is False
    assert matcher._gpu_opt_out_blocks(8.0, "any", on) is False


# ---- fits_on_worker -------------------------------------------------------

# 10.5 GB free -> 9.5 usable; 8 GB RAM free -> 7 usable; 4 idle CPUs -> 6 allowed.
EDGE = dict(host="desk", aliases=("pool",), free_vram=10.5, free_ram=8.0, cpus=4)


def test_fits_on_worker_at_each_resource_boundary():
    w = snap(**EDGE)
    assert matcher.fits_on_worker(Job(host_pin="desk", vram_gb=9.5, ram_gb=7.0, cpus=6), w) is True
    assert matcher.fits_on_worker(Job(host_pin="desk", vram_gb=9.6, ram_gb=7.0, cpus=6), w) is False
    assert matcher.fits_on_worker(Job(host_pin="desk", vram_gb=9.5, ram_gb=7.1, cpus=6), w) is False
    assert matcher.fits_on_worker(Job(host_pin="desk", vram_gb=9.5, ram_gb=7.0, cpus=7), w) is False


def test_fits_on_worker_host_pin_is_the_host_an_alias_or_any():
    w = snap(**EDGE)  # no "any" among its aliases: "any" matches every worker anyway
    assert matcher.fits_on_worker(Job(host_pin="desk"), w) is True
    assert matcher.fits_on_worker(Job(host_pin="pool"), w) is True
    assert matcher.fits_on_worker(Job(host_pin="any"), w) is True
    assert matcher.fits_on_worker(Job(host_pin="other"), w) is False


def test_fits_on_worker_skips_the_vram_check_only_without_a_request():
    full = snap(free_vram=0.5)  # usable -0.5
    assert matcher.fits_on_worker(Job(vram_gb=0), full) is True
    assert matcher.fits_on_worker(Job(vram_gb=0, requires=req(gpu=True)), full) is False
    nearly = snap(free_vram=1.25)  # usable 0.25: a 0.5 GB request does not fit
    assert matcher.fits_on_worker(Job(vram_gb=0.5), nearly) is False
    assert matcher.fits_on_worker(Job(vram_gb=0.25), nearly) is True


def test_fits_on_worker_selectors_and_gpu_opt_out():
    w = snap(arch="x86_64")
    assert matcher.fits_on_worker(Job(requires=req(arch="x86_64")), w) is True
    assert matcher.fits_on_worker(Job(requires=req(arch="arm64")), w) is False
    off = snap(gpu=False, aliases=("any-gpu",))
    assert matcher.fits_on_worker(Job(host_pin="any"), off) is True
    assert matcher.fits_on_worker(Job(host_pin="any-gpu"), off) is False
    assert matcher.fits_on_worker(Job(vram_gb=1.0), off) is False
    # A tier tag alone is a VRAM request, so it is a GPU ask too.
    assert matcher.fits_on_worker(Job(requires=req(needs=["cuda-8gb"])), snap(gpu=False)) is False
    tagged = snap(gpu=False, tags=("cuda-8gb",))
    assert matcher.fits_on_worker(Job(requires=req(needs=["cuda-8gb"])), tagged) is False
    assert matcher.fits_on_worker(Job(requires=req(needs=["cuda-8gb"])), snap(tags=("cuda-8gb",)))


# ---- explain_skip ---------------------------------------------------------


def test_explain_skip_lists_each_job_that_does_not_fit_with_its_reason():
    w = snap(**EDGE)
    jobs = [
        Job(id=11, host_pin="desk"),
        Job(id=12, host_pin="other"),
        Job(id=13, vram_gb=20),
        Job(id=14),
        Job(id=15, cpus=7),
    ]
    assert matcher.explain_skip(jobs, w) == [(12, "host_pin"), (13, "vram"), (15, "cpus")]
    assert matcher.explain_skip([Job(id=11), Job(id=14)], w) == []
    assert matcher.explain_skip([], w) == []


# ---- _first_failing_predicate ---------------------------------------------


def test_first_failing_predicate_names_each_reason():
    w = snap(**EDGE, arch="x86_64", os="linux", gpu=True, tags=("R", "python3"))
    first = matcher._first_failing_predicate
    assert first(Job(host_pin="desk", vram_gb=9.5, ram_gb=7.0, cpus=6), w) is None
    assert first(Job(requires=req()), w) is None
    assert first(Job(requires=req(arch="x86_64", os="linux", gpu=True, needs=["R"])), w) is None
    assert first(Job(requires=req(arch="arm64")), w) == "arch_mismatch"
    assert first(Job(requires=req(os="darwin")), w) == "os_mismatch"
    assert first(Job(requires=req(gpu=False)), w) == "no_gpu"
    assert first(Job(requires=req(needs=["julia"])), w) == "tags"
    # A missing tag after a present one is still found.
    assert first(Job(requires=req(needs=["R", "python3", "julia"])), w) == "tags"
    assert first(Job(host_pin="other"), w) == "host_pin"
    assert first(Job(host_pin="pool"), w) is None
    assert first(Job(host_pin="any"), w) is None
    assert first(Job(host_pin="desk", vram_gb=9.6), w) == "vram"
    assert first(Job(host_pin="desk", ram_gb=7.1), w) == "ram"
    assert first(Job(host_pin="desk", cpus=7), w) == "cpus"


def test_first_failing_predicate_the_order_of_the_checks():
    w = snap(**EDGE, arch="x86_64", os="linux", gpu=True)
    first = matcher._first_failing_predicate
    both = req(arch="arm64", os="darwin", gpu=False, needs=["julia"])
    assert first(Job(host_pin="other", vram_gb=99, ram_gb=99, cpus=99, requires=both), w) == (
        "arch_mismatch"
    )
    no_arch = req(os="darwin", gpu=False, needs=["julia"])
    assert first(Job(host_pin="other", requires=no_arch), w) == "os_mismatch"
    assert first(Job(host_pin="other", requires=req(gpu=False, needs=["julia"])), w) == "no_gpu"
    assert first(Job(host_pin="other", requires=req(needs=["julia"])), w) == "tags"
    assert first(Job(host_pin="other", vram_gb=99, ram_gb=99, cpus=99), w) == "host_pin"
    assert first(Job(vram_gb=99, ram_gb=99, cpus=99), w) == "vram"
    assert first(Job(ram_gb=99, cpus=99), w) == "ram"


def test_first_failing_predicate_vram_and_the_gpu_opt_out():
    first = matcher._first_failing_predicate
    full = snap(free_vram=0.5)
    assert first(Job(vram_gb=0), full) is None
    assert first(Job(requires=req(gpu=True)), full) == "vram"
    nearly = snap(free_vram=1.25)
    assert first(Job(vram_gb=0.5), nearly) == "vram"
    assert first(Job(vram_gb=0.25), nearly) is None
    off = snap(gpu=False, aliases=("any-gpu",))
    assert first(Job(host_pin="any-gpu"), off) == "no_gpu"
    assert first(Job(vram_gb=1.0), off) == "no_gpu"
    assert first(Job(host_pin="any"), off) is None


# ---- selectors_only_match -------------------------------------------------


def test_selectors_only_match_ignores_load_and_pin_but_not_the_gpu_opt_out():
    w = snap(free_vram=0.0, free_ram=0.0, cpus=0)
    huge = Job(host_pin="elsewhere", vram_gb=100, ram_gb=1000, cpus=500)
    assert matcher.selectors_only_match(huge, w) is True
    assert matcher.selectors_only_match(Job(requires=req(arch="arm64")), w) is False
    off = snap(gpu=False)
    assert matcher.selectors_only_match(Job(), off) is True
    assert matcher.selectors_only_match(Job(vram_gb=1.0), off) is False
    assert matcher.selectors_only_match(Job(requires=req(needs=["cuda-8gb"])), off) is False
    assert matcher.selectors_only_match(Job(host_pin="any-gpu"), off) is False


# ---- eligible_workers -----------------------------------------------------


def test_eligible_workers_keeps_order_and_skips_each_kind_of_mismatch():
    arm = snap("arm", arch="arm64")
    pinned_away = snap("away", aliases=("other-pool",))
    off = snap("off", gpu=False, aliases=("pool",))
    ok1 = snap("ok1", aliases=("pool",))
    ok2 = snap("ok2", aliases=("pool",))
    fleet = [arm, pinned_away, off, ok1, ok2]
    got = matcher.eligible_workers(req(arch="x86_64"), "pool", fleet, vram_gb=1.0)
    assert [w.host for w in got] == ["ok1", "ok2"]
    assert got[0] is ok1
    # "any" pins every worker, with or without an "any" alias.
    got = matcher.eligible_workers(None, "any", fleet, vram_gb=0.0)
    assert [w.host for w in got] == ["arm", "away", "off", "ok1", "ok2"]
    # The request is read from the tier tag when vram_gb is 0.
    tag = req(needs=["cuda-8gb"])
    tagged = [snap("off", gpu=False, tags=("cuda-8gb",)), snap("on", tags=("cuda-8gb",))]
    assert [w.host for w in matcher.eligible_workers(tag, "any", tagged, vram_gb=0.0)] == ["on"]
    assert matcher.eligible_workers(None, "any", [], vram_gb=0.0) == []


# ---- submit_preflight -----------------------------------------------------

GPU_OFF = (
    "unsatisfiable: every known worker for {scope} that matches has GPU work "
    "switched off (gpu: false), and this job asks for a GPU (VRAM, a cuda-Ngb "
    "tag, or host any-gpu)"
)


def test_preflight_unknown_host_pin_lists_every_known_name():
    fleet = [snap("desk", aliases=("any-gpu", "box")), snap("lap", gpu=False)]
    assert matcher.submit_preflight(None, "desk-vm", fleet, vram_gb=0) == (
        "unsatisfiable host_pin 'desk-vm': not in known workers ['any-gpu', 'box', 'desk', 'lap']"
    )
    # Every known name, host or alias, is a pin the fleet can satisfy.
    for pin in ("desk", "box", "any-gpu", "lap", "any"):
        assert matcher.submit_preflight(None, pin, fleet, vram_gb=0) is None


def test_preflight_with_no_known_worker():
    assert matcher.submit_preflight(None, "desk", [], vram_gb=0) == (
        "unsatisfiable host_pin 'desk': no known workers"
    )
    # "any" on an empty fleet is a fleet not yet up, not a typo: nothing to say.
    assert matcher.submit_preflight(None, "any", [], vram_gb=0) is None
    assert matcher.submit_preflight(req(needs=["julia"]), "any", [], vram_gb=0) is None


def test_preflight_gpu_opt_out_is_named_for_its_scope():
    fleet = [snap("cpu1", gpu=False), snap("cpu2", gpu=False, aliases=("any-gpu",))]
    pre = matcher.submit_preflight
    assert pre(None, "any", fleet, vram_gb=4) == GPU_OFF.format(scope="any worker")
    assert pre(None, "cpu1", fleet, vram_gb=4) == GPU_OFF.format(scope="host_pin='cpu1'")
    assert pre(None, "any-gpu", fleet, vram_gb=0) == GPU_OFF.format(scope="host_pin='any-gpu'")
    # A tier tag is a VRAM request when vram_gb is 0.
    tagged = [snap("cpu1", gpu=False, tags=("cuda-8gb",))]
    assert pre(req(needs=["cuda-8gb"]), "any", tagged, vram_gb=0) == GPU_OFF.format(
        scope="any worker"
    )
    # Positive controls: no GPU ask, or one worker that takes GPU work.
    assert pre(None, "any", fleet, vram_gb=0) is None
    assert pre(None, "cpu1", fleet, vram_gb=0) is None
    mixed = [snap("cpu1", gpu=False), snap("gpu1", gpu=True)]
    assert pre(None, "any", mixed, vram_gb=4) is None
    # Only the pinned host is a candidate: gpu1 does not rescue a pin to cpu1.
    assert pre(None, "cpu1", mixed, vram_gb=4) == GPU_OFF.format(scope="host_pin='cpu1'")


def test_preflight_names_every_missing_capability():
    fleet = [
        snap("a", gpu=False, arch="x86_64", os="linux", tags=("R",)),
        snap("b", gpu=False, arch="arm64", os="linux", tags=("python3",)),
    ]
    pre = matcher.submit_preflight
    everything = req(arch="riscv", os="darwin", gpu=True, needs=["R", "julia", "python3", "cuda"])
    assert pre(everything, "any", fleet, vram_gb=0) == (
        "unsatisfiable: no known worker for any worker provides "
        "tag 'julia', tag 'cuda', gpu=True, arch='riscv', os='darwin'"
    )
    # One missing tag alone: arch "any", os "any" and gpu None add nothing.
    assert pre(req(needs=["julia"]), "any", fleet, vram_gb=0) == (
        "unsatisfiable: no known worker for any worker provides tag 'julia'"
    )
    assert pre(req(needs=["julia"]), "b", fleet, vram_gb=0) == (
        "unsatisfiable: no known worker for host_pin='b' provides tag 'julia'"
    )
    # Positive control: what the fleet has, it is not said to lack.
    assert pre(req(arch="arm64", os="linux", needs=["python3"]), "any", fleet, vram_gb=0) is None


def test_preflight_a_capability_every_candidate_has_is_not_listed():
    # Every candidate has R, arm64 and linux: only the tag nobody has is named.
    fleet = [
        snap("a", gpu=False, arch="arm64", os="linux", tags=("R",)),
        snap("b", gpu=False, arch="arm64", os="linux", tags=("R",)),
    ]
    want = req(arch="arm64", os="linux", needs=["R", "julia"])
    assert matcher.submit_preflight(want, "any", fleet, vram_gb=0) == (
        "unsatisfiable: no known worker for any worker provides tag 'julia'"
    )
    assert matcher.submit_preflight(req(arch="arm64", needs=["R"]), "any", fleet, vram_gb=0) is None


def test_preflight_when_each_capability_exists_but_on_no_single_worker():
    fleet = [snap("g", gpu=True, arch="arm64"), snap("x", gpu=False, arch="x86_64")]
    pre = matcher.submit_preflight
    split = req(gpu=True, arch="x86_64")
    assert pre(split, "any", fleet, vram_gb=0) == (
        "unsatisfiable: no known worker for any worker matches requires"
    )
    assert pre(split, "g", fleet, vram_gb=0) == (
        "unsatisfiable: no known worker for host_pin='g' provides arch='x86_64'"
    )
    # gpu=False is never a bit: a fleet of GPU workers lacks nothing nameable.
    assert pre(req(gpu=False), "g", fleet, vram_gb=0) == (
        "unsatisfiable: no known worker for host_pin='g' matches requires"
    )
    assert pre(req(gpu=False), "x", fleet, vram_gb=0) is None
    assert pre(req(gpu=True, arch="arm64"), "any", fleet, vram_gb=0) is None


def test_preflight_os_alone():
    fleet = [snap("m", os="darwin"), snap("n", os="darwin")]
    assert matcher.submit_preflight(req(os="linux"), "any", fleet, vram_gb=0) == (
        "unsatisfiable: no known worker for any worker provides os='linux'"
    )
    assert matcher.submit_preflight(req(os="darwin"), "any", fleet, vram_gb=0) is None
    # os is checked against every candidate, not just the first.
    mixed = [snap("m", os="darwin"), snap("l", os="linux", arch="arm64")]
    assert matcher.submit_preflight(req(os="linux", arch="x86_64"), "any", mixed, vram_gb=0) == (
        "unsatisfiable: no known worker for any worker matches requires"
    )


# ---- _covers --------------------------------------------------------------


def test_covers_needs_an_advertised_root_that_prefixes_the_cwd():
    w = snap(roots=("/data", "/home"))
    assert matcher._covers(w, "/home/u/p") is True
    assert matcher._covers(w, "/data") is True
    assert matcher._covers(w, "/scratch/run1") is False
    assert matcher._covers(snap(roots=()), "/home/u/p") is False
    assert matcher._covers(snap(roots=()), "") is False


# ---- cwd_routability ------------------------------------------------------


def _pinned_deny(cwd: str, pin: str, roots: list[str]) -> tuple[bool, str]:
    return (
        True,
        f"cwd {cwd!r} is under no mount_root of host_pin={pin!r} (roots: {roots}). "
        "Pass --host <a-host-that-has-it>, or stage the data under a path that host "
        "advertises.",
    )


def _anywhere_deny(cwd: str) -> tuple[bool, str]:
    return (
        True,
        f"cwd {cwd!r} is under no known worker's mount_roots; no host can run it. "
        "Pass --host <the-host-that-has-it>, or stage under a shared path (e.g. /tmp).",
    )


def test_cwd_routability_pinned_deny_lists_the_pinned_hosts_roots():
    desk = snap("desk", aliases=("pool",), roots=("/tmp", "/home"))
    lap = snap("lap", aliases=("pool",), roots=("/home", "/data"))
    far = snap("far", roots=("/scratch",))
    fleet = [desk, lap, far]
    route = matcher.cwd_routability
    assert route("/scratch/x", "desk", fleet) == _pinned_deny(
        "/scratch/x", "desk", ["/home", "/tmp"]
    )
    assert route("/mnt/d/x", "pool", fleet) == _pinned_deny(
        "/mnt/d/x", "pool", ["/data", "/home", "/tmp"]
    )
    # Positive controls: a root of the pinned host, by name or by alias.
    assert route("/home/u/p", "desk", fleet) is None
    assert route("/data/set", "pool", fleet) is None
    assert route("/scratch/x", "far", fleet) is None


def test_cwd_routability_defers_what_it_cannot_decide():
    legacy = snap("legacy", roots=())
    desk = snap("desk", roots=("/home",))
    route = matcher.cwd_routability
    # Nobody advertises: nothing to assert.
    assert route("/anything", "any", [legacy]) is None
    assert route("/anything", "legacy", [legacy]) is None
    # The pinned host does not advertise (or is unknown): defer, even though
    # another worker advertises a root that does not cover the cwd.
    assert route("/scratch/x", "legacy", [legacy, desk]) is None
    assert route("/scratch/x", "nobody", [legacy, desk]) is None
    # Control: the same cwd pinned to the advertising host is refused.
    assert route("/scratch/x", "desk", [legacy, desk]) == _pinned_deny(
        "/scratch/x", "desk", ["/home"]
    )


def test_cwd_routability_any_pin():
    fleet = [snap("legacy", roots=()), snap("a", roots=("/home",)), snap("b", roots=("/data",))]
    route = matcher.cwd_routability
    assert route("/scratch/run1", "any", fleet) == _anywhere_deny("/scratch/run1")
    assert route("/home/u/p", "any", fleet) is None
    assert route("/data/x", "any", fleet) is None


# ---- mnt_c_pin_error ------------------------------------------------------


def _mnt_c(cwd: str, pin: str) -> str:
    return (
        f"cwd {cwd!r} is under /mnt/c/ (a Windows mount: each WSL host has its own) "
        f"but host_pin={pin!r} can route to more than one host. Pass --host "
        "<the machine whose C: drive holds it>, or stage the data under a "
        "cross-host path like /tmp or a project-scoped dir."
    )


def test_mnt_c_pin_error_needs_a_pin_to_exactly_one_known_host():
    fleet = [
        snap("lap", aliases=("any-gpu",)),
        snap("desk", aliases=("any-gpu", "desk-wsl")),
        snap("third", aliases=("trio",)),
    ]
    cwd = "/mnt/c/Users/u/proj"
    err = matcher.mnt_c_pin_error
    assert err(cwd, "any", fleet) == _mnt_c(cwd, "any")
    assert err(cwd, "any-gpu", fleet) == _mnt_c(cwd, "any-gpu")
    # One known host, by name or alias.
    for pin in ("lap", "desk", "desk-wsl", "trio"):
        assert err(cwd, pin, fleet) is None
    # A pin no known worker has is left to routing.
    assert err(cwd, "nobody", fleet) is None
    # "any" is refused even when it matches one worker, or none.
    assert err(cwd, "any", [snap("solo")]) == _mnt_c(cwd, "any")
    assert err(cwd, "any", [snap("solo", aliases=("any",))]) == _mnt_c(cwd, "any")
    # Only paths under /mnt/c/ are in scope.
    assert err("/home/u/proj", "any", fleet) is None
    assert err("/mnt/cdrom/x", "any", fleet) is None
    assert err("/mnt/c", "any", fleet) is None
    assert err("/mnt/c/", "any", fleet) == _mnt_c("/mnt/c/", "any")


def test_mnt_c_pin_error_reads_the_directory_not_its_spelling():
    fleet = [snap("lap"), snap("desk")]
    err = matcher.mnt_c_pin_error
    for cwd in (
        "/home/../mnt/c/proj",
        "/mnt/./c/proj",
        "/mnt//c/proj",
        "//mnt/c/proj",
        "/home/../mnt/c",
        "/mnt/c/.",
    ):
        assert err(cwd, "any", fleet) == _mnt_c(cwd, "any")
        assert err(cwd, "lap", fleet) is None
    # Off the drive again, whatever the text starts with.
    for cwd in ("/mnt/c/../../opt/x", "/mnt/c/../d/x", "/mnt/c/..", "/home/mnt/c/x"):
        assert err(cwd, "any", fleet) is None


def test_another_drive_letter_is_refused_when_the_pin_reaches_two_hosts_that_have_it():
    fleet = [
        snap("lap", aliases=("pool",), roots=("/home", "/mnt/c", "/mnt/d")),
        snap("desk", aliases=("pool", "duo"), roots=("/home", "/mnt/c", "/mnt/d", "/mnt/e")),
        snap("msi", aliases=("pool", "duo"), roots=("/home", "/mnt/c")),
        snap("old", aliases=("pool", "duo")),  # advertises nothing: not known to have it
    ]
    err = matcher.mnt_c_pin_error

    def refusal(cwd: str, pin: str) -> str:
        return _mnt_c(cwd, pin).replace("/mnt/c/ ", "/mnt/d/ ").replace("C: drive", "D: drive")

    for cwd in ("/mnt/d/proj", "/home/../mnt/d/proj", "/mnt/d/"):
        for pin in ("any", "pool"):
            assert err(cwd, pin, fleet) == refusal(cwd, pin)
        for pin in ("lap", "desk", "duo", "nobody"):  # `duo` reaches one host with a D:
            assert err(cwd, pin, fleet) is None
    # One host with the drive, or none: mount_roots routes or refuses it.
    assert err("/mnt/e/proj", "any", fleet) is None
    assert err("/mnt/f/proj", "any", fleet) is None
    assert err("/mnt/d/proj", "any", fleet[1:]) is None
    # Not a drive letter, or the mount point itself.
    for cwd in ("/mnt/data/x", "/mnt/D/x", "/mnt/d", "/data/mnt/d/x"):
        assert err(cwd, "any", [snap("a", roots=("/",)), snap("b", roots=("/",))]) is None


# ---- gpu_contention_warning -----------------------------------------------


def test_gpu_contention_warning_names_every_saturated_host():
    # 3.0 GB free -> 2.0 usable: exactly the floor, not saturated.
    a = snap("a", free_vram=0.5, unreg=15.4)
    b = snap("b", free_vram=2.9, unreg=3.0)
    edge = snap("edge", free_vram=3.0, unreg=12.0)
    cpu = snap("cpu", gpu=False, free_vram=0.0)
    warn = matcher.gpu_contention_warning
    gpu = req(gpu=True)
    assert warn(gpu, "any", [a, b, cpu]) == (
        "GPU contention: all eligible workers saturated — "
        "a (15 GB held by foreign processes), b (3 GB held by foreign processes)"
    )
    assert warn(gpu, "any", [a, b, edge]) is None
    assert warn(gpu, "a", [a, edge]) == (
        "GPU contention: all eligible workers saturated — a (15 GB held by foreign processes)"
    )
    # Quiet when the job asks for no GPU, or no worker is eligible.
    assert warn(None, "any", [a, b]) is None
    assert warn(req(gpu=None), "any", [a, b]) is None
    assert warn(req(gpu=False), "any", [cpu]) is None
    assert warn(gpu, "any", [cpu]) is None
    assert warn(gpu, "any", []) is None


# ---- vram_fit_warning -----------------------------------------------------


def _vram_fit(request: str, usable: str, tiers: str | None = None) -> str:
    msg = (
        f"VRAM request {request} GB exceeds the usable free VRAM (free minus 1 GB margin) "
        f"of every eligible worker: {usable}; it will queue until one frees up"
    )
    if tiers is not None:
        msg += (
            f". {tiers} asks for that many GB free, which a card of that size never "
            "has; pass vram_gb with the job's real need"
        )
    return msg


def test_vram_fit_warning_a_tier_tag_alone_names_the_tags():
    idle32 = snap("desk", tags=("cuda", "cuda-ampere", "fastgb", "cuda-24gb", "cuda-32gb"))
    idle32.free_vram_gb = 31.5
    small = snap("small", tags=("cuda", "cuda-8gb"), free_vram=7.5)
    fit = matcher.vram_fit_warning
    one = req(gpu=True, needs=["cuda-32gb"])
    assert fit(one, "any", [idle32, small], vram_gb=0.0) == _vram_fit(
        "32", "desk 30.5 GB", "cuda-32gb"
    )
    # Only cuda-<N>gb tags are tiers: a tag with just one end of the pattern is not.
    two = req(gpu=True, needs=["cuda-ampere", "cuda-24gb", "fastgb", "cuda-32gb"])
    assert fit(two, "any", [idle32], vram_gb=0.0) == _vram_fit(
        "32", "desk 30.5 GB", "cuda-24gb, cuda-32gb"
    )
    # Positive control: the real need, given explicitly, fits that card.
    assert fit(one, "any", [idle32], vram_gb=20.0) is None
    assert fit(req(gpu=True, needs=["cuda-24gb"]), "any", [idle32], vram_gb=0.0) is None


def test_vram_fit_warning_explicit_requests_of_any_size():
    full = snap("full", free_vram=0.5)
    nearly = snap("nearly", tags=("cuda-8gb",), free_vram=1.2)
    room = snap("room", free_vram=7.5)
    fit = matcher.vram_fit_warning
    assert fit(None, "any", [full], vram_gb=1.0) == _vram_fit("1", "full -0.5 GB")
    assert fit(None, "any", [full], vram_gb=2.0) == _vram_fit("2", "full -0.5 GB")
    assert fit(None, "any", [full, nearly], vram_gb=2.5) == _vram_fit(
        "2.5", "full -0.5 GB, nearly 0.2 GB"
    )
    # An explicit request beside a tier tag: no tag advice, the request is real.
    assert fit(req(needs=["cuda-8gb"]), "any", [nearly], vram_gb=1.0) == _vram_fit(
        "1", "nearly 0.2 GB"
    )
    # One eligible worker with room is enough; usable equal to the request fits.
    assert fit(None, "any", [full, room], vram_gb=2.5) is None
    assert fit(None, "any", [room], vram_gb=6.5) is None
    assert fit(None, "any", [room], vram_gb=6.6) == _vram_fit("6.6", "room 6.5 GB")
    # Only eligible workers count: none eligible, nothing to say.
    assert fit(None, "nobody", [full], vram_gb=4.0) is None
    assert fit(None, "any", [], vram_gb=4.0) is None


def test_vram_fit_warning_leaves_the_implicit_floor_alone():
    full = snap("full", free_vram=0.5)
    fit = matcher.vram_fit_warning
    # gpu=true with no vram_gb and no tier: gpu_contention_warning's case.
    assert fit(req(gpu=True), "any", [full], vram_gb=0.0) is None
    # No request at all.
    assert fit(None, "any", [full], vram_gb=0.0) is None
    assert (
        fit(req(needs=["cuda"]), "any", [snap("full", tags=("cuda",), free_vram=0.5)], vram_gb=0)
        is None
    )
    # A zero tier is no request either, tag or not.
    zero = snap("full", tags=("cuda-0gb",), free_vram=0.5)
    assert fit(req(needs=["cuda-0gb"]), "any", [zero], vram_gb=0.0) is None
    # Control: the same full worker is warned on for an explicit 2 GB.
    assert fit(req(gpu=True), "any", [full], vram_gb=2.0) == _vram_fit("2", "full -0.5 GB")


# ---- pick_next_job --------------------------------------------------------


def test_pick_next_job_highest_priority_then_oldest_that_fits():
    w = snap(**EDGE)
    low = Job(id=1, priority=50, submitted_at=T0)
    high = Job(id=2, priority=80, submitted_at=T0.replace(second=1))
    mid = Job(id=3, priority=70, submitted_at=T0.replace(hour=11, minute=59, second=55))
    assert matcher.pick_next_job([low, high, mid], w) is high
    newer = Job(id=4, priority=80, submitted_at=T0.replace(second=5))
    older = Job(id=5, priority=80, submitted_at=T0)
    assert matcher.pick_next_job([newer, older], w) is older
    big = Job(id=6, priority=90, vram_gb=99)
    assert matcher.pick_next_job([big, low, mid], w) is mid
    assert matcher.pick_next_job([big], w) is None
    assert matcher.pick_next_job([], w) is None
