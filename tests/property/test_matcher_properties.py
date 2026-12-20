"""Property-based tests of `jobd.matcher`'s invariants.

The matcher answers one question many ways: the dispatcher asks
`fits_on_worker` / `pick_next_job`, the skip log asks `explain_skip`, and the
submit path asks `eligible_workers`, `submit_preflight` and the two VRAM
warnings. Each property below ties two of those answers together, or ties an
answer to its docstring, over generated fleets and queues drawn from small
pools so that hosts, aliases and tags actually collide.

Deterministic (`derandomize=True`, no example database) and bounded, like
tests/property/test_entrypoint_fuzz.py, so it runs in seconds on every pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from jobd import matcher
from jobd.matcher import WorkerSnapshot
from jobd.models import JobRequires

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=300,
    suppress_health_check=[HealthCheck.too_slow],
)

T0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)

HOSTS = ["desk", "lap", "nas"]
ALIASES = ["any", "any-gpu", "pool", "desk-wsl"]
PINS = ["any", *HOSTS, *ALIASES, "nobody"]
# Tier tags, tags that only look like tiers, and plain tags.
TAGS = [
    "cuda",
    "cuda-8gb",
    "cuda-24gb",
    "cuda-0gb",
    "cuda-xgb",
    "cuda-" + "9" * 309 + "gb",
    "fast",
    "ssd",
]
ARCHES = ["x86_64", "aarch64"]
OSES = ["linux", "darwin"]


@dataclass(frozen=True)
class Job:
    id: int
    priority: int
    submitted_at: datetime
    host_pin: str
    vram_gb: float
    ram_gb: float
    cpus: int
    requires: JobRequires | None


# Sizes cluster around the margins (1 GB VRAM and RAM, 2 spare CPUs) so
# boundaries are hit, not just crossed.
GB = st.sampled_from([0.0, 0.5, 1.0, 2.0, 3.0, 7.5, 8.0, 9.0, 24.0, 25.0, 40.0]) | st.floats(
    min_value=0, max_value=48, allow_nan=False
)

requires_st = st.none() | st.builds(
    JobRequires,
    arch=st.sampled_from(["any", *ARCHES]),
    os=st.sampled_from(["any", *OSES]),
    gpu=st.none() | st.booleans(),
    needs=st.lists(st.sampled_from(TAGS), max_size=3),
)

worker_st = st.builds(
    WorkerSnapshot,
    host=st.sampled_from(HOSTS),
    host_aliases=st.lists(st.sampled_from(ALIASES), max_size=3, unique=True),
    free_vram_gb=GB,
    unregistered_vram_gb=GB,
    free_ram_gb=GB,
    idle_cpus=st.integers(0, 8),
    arch=st.sampled_from(ARCHES),
    os=st.sampled_from(OSES),
    gpu=st.booleans(),
    tags=st.lists(st.sampled_from(TAGS), max_size=5, unique=True),
    mount_roots=st.lists(st.sampled_from(["/home", "/tmp", "/data"]), max_size=2, unique=True),
)


# A job's draws lean toward what most workers can take (no pin, no selectors,
# small asks) and toward equal (priority, submitted_at), so that most queues
# hold several fitting jobs and ties among them: without the lean, nine in
# ten generated queues had nothing that fit and the ordering went untested.
JOB_GB = st.sampled_from([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 2.0, 8.0, 27.0, 29.5, 40.0])


@st.composite
def job_st(draw, job_id=None):
    return Job(
        id=draw(st.integers(1, 10_000)) if job_id is None else job_id,
        priority=draw(st.integers(0, 1)),
        submitted_at=T0 + timedelta(seconds=draw(st.integers(0, 1))),
        host_pin=draw(st.sampled_from(["any"] * len(PINS) + PINS)),
        vram_gb=draw(JOB_GB),
        ram_gb=draw(JOB_GB),
        cpus=draw(st.sampled_from([0, 1, 1, 2, 4, 10, 12, 13])),
        requires=draw(st.one_of(st.none(), st.none(), requires_st)),
    )


# A worker with room for most jobs, so a queue's order decides the pick.
roomy_worker_st = st.builds(
    WorkerSnapshot,
    host=st.sampled_from(HOSTS),
    host_aliases=st.just(["any", "any-gpu"]),
    free_vram_gb=st.sampled_from([3.0, 9.0, 30.0]),
    unregistered_vram_gb=st.just(0.0),
    free_ram_gb=st.just(28.0),
    idle_cpus=st.just(8),
    arch=st.sampled_from(ARCHES),
    os=st.sampled_from(OSES),
    gpu=st.just(True),
    tags=st.lists(st.sampled_from(TAGS), max_size=5, unique=True),
)


@st.composite
def queue_st(draw):
    n = draw(st.integers(0, 6))
    ids = draw(st.lists(st.integers(1, 10_000), min_size=n, max_size=n, unique=True))
    return [draw(job_st(job_id=i)) for i in ids]


def _pin_matches(pin: str, w: WorkerSnapshot) -> bool:
    return pin in (w.host, "any", *w.host_aliases)


@PROPS
@given(job=job_st(), w=worker_st)
def test_explain_skip_gives_a_reason_exactly_when_the_job_does_not_fit(job, w):
    reason = matcher._first_failing_predicate(job, w)
    assert (reason is None) == matcher.fits_on_worker(job, w)
    assert reason in {
        None,
        "arch_mismatch",
        "os_mismatch",
        "no_gpu",
        "tags",
        "host_pin",
        "vram",
        "ram",
        "cpus",
    }
    assert matcher.explain_skip([job], w) == ([] if reason is None else [(job.id, reason)])


@PROPS
@given(jobs=queue_st(), w=roomy_worker_st | worker_st, perm=st.randoms(use_true_random=False))
def test_pick_next_job_is_the_first_fitting_job_in_queue_order(jobs, w, perm):
    fitting = [j for j in jobs if matcher.fits_on_worker(j, w)]
    picked = matcher.pick_next_job(jobs, w)
    if not fitting:
        assert picked is None
        assert sorted(i for i, _ in matcher.explain_skip(jobs, w)) == sorted(j.id for j in jobs)
        return
    assert picked is min(fitting, key=lambda j: (-j.priority, j.submitted_at, j.id))
    # The answer does not depend on the order the caller passed the queue in.
    shuffled = list(jobs)
    perm.shuffle(shuffled)
    assert matcher.pick_next_job(shuffled, w) is picked
    # explain_skip lists exactly the jobs that do not fit, in input order.
    assert [i for i, _ in matcher.explain_skip(jobs, w)] == [j.id for j in jobs if j not in fitting]


@PROPS
@given(
    vram=st.just(0.0) | st.floats(min_value=0, max_value=1e300, allow_nan=False),
    req=requires_st,
)
def test_the_vram_request_resolves_in_its_documented_order(vram, req):
    got = matcher.vram_request_gb(vram, req)
    assert isinstance(got, float) and math.isfinite(got) and got >= 0
    tiers = [
        int(t[len("cuda-") : -len("gb")])
        for t in (req.needs if req else [])
        if t.startswith("cuda-") and t.endswith("gb") and t[5:-2].isdigit() and len(t) < 300
    ]
    tiers = [n for n in tiers if n > 0]
    if vram > 0:
        assert got == vram
    elif tiers:
        assert got == float(max(tiers))
    elif req is not None and req.gpu is True:
        assert got == matcher.GPU_IMPLICIT_FLOOR_GB
    else:
        assert got == 0.0


@PROPS
@given(job=job_st(), fleet=st.lists(worker_st, max_size=4))
def test_a_job_that_fits_a_worker_is_eligible_there(job, fleet):
    eligible = matcher.eligible_workers(job.requires, job.host_pin, fleet, vram_gb=job.vram_gb)
    # eligible_workers is selectors_only_match plus the host pin, in fleet order.
    assert eligible == [
        w for w in fleet if matcher.selectors_only_match(job, w) and _pin_matches(job.host_pin, w)
    ]
    for w in fleet:
        if matcher.fits_on_worker(job, w):
            assert any(e is w for e in eligible)
            assert matcher.selectors_only_match(job, w)


@PROPS
@given(job=job_st(), fleet=st.lists(worker_st, max_size=4))
def test_preflight_is_silent_exactly_when_some_known_worker_is_eligible(job, fleet):
    eligible = matcher.eligible_workers(job.requires, job.host_pin, fleet, vram_gb=job.vram_gb)
    got = matcher.submit_preflight(job.requires, job.host_pin, fleet, vram_gb=job.vram_gb)
    silent = bool(eligible) or (job.host_pin == "any" and not fleet)
    assert (got is None) == silent
    if got is not None:
        assert got.startswith("unsatisfiable")


@PROPS
@given(job=job_st(), fleet=st.lists(worker_st, max_size=4))
# The usable VRAM is the matcher's floor (free minus margin on the decimal
# readings), not `free - 1.0` in binary: on 1.01 GB free the two differ by an
# ulp, and a request of 1.01 - 1.0 sits between them, so an oracle that
# re-derived the floor with `-` failed this case against the correct matcher.
@example(
    job=Job(
        id=1,
        priority=0,
        submitted_at=T0,
        host_pin="any",
        vram_gb=1.01 - 1.0,
        ram_gb=0.0,
        cpus=0,
        requires=None,
    ),
    fleet=[
        WorkerSnapshot(
            host="desk",
            host_aliases=[],
            free_vram_gb=1.01,
            unregistered_vram_gb=0.0,
            free_ram_gb=8.0,
            idle_cpus=2,
            gpu=True,
        )
    ],
)
def test_the_vram_warnings_fire_only_when_no_eligible_worker_has_room(job, fleet):
    req, pin = job.requires, job.host_pin
    request = matcher.vram_request_gb(job.vram_gb, req)
    eligible = matcher.eligible_workers(req, pin, fleet, vram_gb=job.vram_gb)
    usable = [matcher._effective_vram_gb(w) for w in eligible]
    fit = matcher.vram_fit_warning(req, pin, fleet, vram_gb=job.vram_gb)
    if fit is not None:
        assert request > 0 and eligible and all(u < request for u in usable)
        assert fit.startswith(f"VRAM request {request:g} GB")
    gpu = matcher.gpu_contention_warning(req, pin, fleet)
    if gpu is not None:
        assert req is not None and req.gpu is True
        floor_eligible = matcher.eligible_workers(req, pin, fleet, vram_gb=0.0)
        assert floor_eligible
        assert all(
            matcher._effective_vram_gb(w) < matcher.GPU_IMPLICIT_FLOOR_GB for w in floor_eligible
        )


@PROPS
@given(
    cwd=st.sampled_from(["/home/u/p", "/tmp/x", "/data/set", "/srv/x", "/mnt/c/Users/u", "/"]),
    pin=st.sampled_from(PINS),
    fleet=st.lists(worker_st, max_size=4),
)
def test_cwd_checks_refuse_only_what_no_relevant_worker_covers(cwd, pin, fleet):
    got = matcher.cwd_routability(cwd, pin, fleet)
    advertising = [w for w in fleet if w.mount_roots]
    scoped = advertising if pin == "any" else [w for w in advertising if _pin_matches(pin, w)]
    if not scoped or any(matcher._covers(w, cwd) for w in scoped):
        assert got is None
    else:
        assert got is not None and got[0] is True and repr(cwd) in got[1]
    err = matcher.mnt_c_pin_error(cwd, pin, fleet)
    if not cwd.startswith("/mnt/c/"):
        assert err is None
    else:
        matching = [w for w in fleet if pin in (w.host, *w.host_aliases)]
        assert (err is None) == (pin != "any" and len(matching) <= 1)
