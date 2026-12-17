"""Edge inputs to `jobd.matcher` that returned a wrong answer or raised.

Each test here was run against the matcher before its fix and failed for the
reason its docstring gives; each also holds the valid input beside the bad
one, so a fix that refuses too much fails it as well.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from jobd import matcher
from jobd.matcher import WorkerSnapshot
from jobd.models import JobRequires

T0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)

# 309 nines is the first decimal int that float() cannot hold (sys.float_info.max
# is about 1.8e308); int() itself reads up to 4300 digits before it refuses.
HUGE_TIER = "cuda-" + "9" * 309 + "gb"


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
    free_vram: float = 30.0,
    gpu: bool = True,
    tags: tuple[str, ...] = (),
) -> WorkerSnapshot:
    return WorkerSnapshot(
        host=host,
        host_aliases=[],
        free_vram_gb=free_vram,
        unregistered_vram_gb=0.0,
        free_ram_gb=28.0,
        idle_cpus=10,
        arch="x86_64",
        os="linux",
        gpu=gpu,
        tags=list(tags),
    )


# ---- a cuda-<N>gb tag whose N no float can hold ----------------------------


def test_a_tier_tag_too_large_for_a_float_is_no_tier():
    """It raised OverflowError from float(tier_max), so /submit answered 500."""
    request = matcher.vram_request_gb
    # 308 digits still fits a float: still a (huge) request.
    assert request(0.0, JobRequires(needs=["cuda-" + "9" * 308 + "gb"])) == float("9" * 308)
    assert request(0.0, JobRequires(needs=[HUGE_TIER])) == 0.0
    assert request(0.0, JobRequires(gpu=True, needs=[HUGE_TIER])) == matcher.GPU_IMPLICIT_FLOOR_GB
    # A well-formed tier beside it is still the request.
    assert request(0.0, JobRequires(needs=[HUGE_TIER, "cuda-8gb"])) == 8.0
    assert request(0.0, JobRequires(needs=["cuda-8gb", HUGE_TIER])) == 8.0
    # An explicit vram_gb never reads the tags.
    assert request(3.0, JobRequires(needs=[HUGE_TIER])) == 3.0


def test_a_huge_tier_tag_is_judged_per_job_on_every_matcher_path():
    """One job with the tag must not break the page of jobs around it."""
    bad = Job(id=1, priority=90, requires=JobRequires(needs=[HUGE_TIER]))
    good = Job(id=2, priority=50, requires=JobRequires(needs=["cuda-8gb"]))
    # The worker that advertises the tag is the only one whose selector
    # check passes, so it is the one that reaches the VRAM request.
    w = snap("tagged", tags=(HUGE_TIER, "cuda-8gb"), free_vram=12.0)
    assert matcher.effective_vram_request_gb(bad) == 0.0
    assert matcher.fits_on_worker(bad, w) is True
    assert matcher.fits_on_worker(good, w) is True
    assert matcher.pick_next_job([good, bad], w) is bad
    assert matcher.explain_skip([bad, good], w) == []
    assert matcher.selectors_only_match(bad, w) is True
    # A worker without the tag skips only the bad job, for the tag.
    plain = snap("plain", tags=("cuda-8gb",), free_vram=12.0)
    assert matcher.pick_next_job([bad, good], plain) is good
    assert matcher.explain_skip([bad, good], plain) == [(1, "tags")]
    fleet = [w, plain]
    req = JobRequires(needs=[HUGE_TIER])
    assert matcher.eligible_workers(req, "any", fleet, vram_gb=0.0) == [w]
    assert matcher.submit_preflight(req, "any", fleet, vram_gb=0.0) is None
    assert matcher.vram_fit_warning(req, "any", fleet, vram_gb=0.0) is None
    assert matcher.submit_preflight(req, "plain", fleet, vram_gb=0.0) == (
        f"unsatisfiable: no known worker for host_pin='plain' provides tag {HUGE_TIER!r}"
    )


def test_submit_with_a_huge_tier_tag_is_accepted_with_a_warning(client):
    """Through the real broker: the 400-digit tag was a 500 out of /submit."""
    body = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a"}
    ok = client.post("/submit", json=body)
    assert ok.status_code == 200, ok.text
    tag = "cuda-" + "9" * 400 + "gb"
    r = client.post("/submit", json={**body, "requires": {"needs": [tag]}})
    assert r.status_code == 200, r.text
    assert r.json()["state"] == "queued"
    dry = client.post("/submit", json={**body, "requires": {"needs": [tag]}, "dry_run": True})
    assert dry.status_code == 200, dry.text
    assert dry.json()["validation"]["effective_vram_request_gb"] == 0.0


# ---- vram_fit_warning with a cuda-…gb tag that is no tier ------------------


def test_vram_fit_warning_leaves_a_floor_behind_a_non_tier_cuda_tag_alone():
    """A tag shaped cuda-…gb that names no tier (cuda-0gb, cuda-xgb, a huge
    one) made the 2 GB implicit floor look like a tier request: the warning
    fired beside gpu_contention_warning and blamed the tag for asking for
    that many GB."""
    fit = matcher.vram_fit_warning
    for tag in ("cuda-0gb", "cuda-xgb", "cuda-gb", HUGE_TIER):
        full = snap("full", tags=(tag,), free_vram=0.5)
        req = JobRequires(gpu=True, needs=[tag])
        assert fit(req, "any", [full], vram_gb=0.0) is None, tag
        # gpu_contention_warning is the one that speaks for the floor.
        assert matcher.gpu_contention_warning(req, "any", [full]) is not None, tag
    # Positive control: a real tier on the same card still warns, and names it.
    full = snap("full", tags=("cuda-xgb", "cuda-8gb"), free_vram=0.5)
    got = fit(JobRequires(gpu=True, needs=["cuda-xgb", "cuda-8gb"]), "any", [full], vram_gb=0.0)
    assert got == (
        "VRAM request 8 GB exceeds the usable free VRAM (free minus 1 GB margin) of "
        "every eligible worker: full -0.5 GB; it will queue until one frees up. "
        "cuda-8gb asks for that many GB free, which a card of that size never has; "
        "pass vram_gb with the job's real need"
    )


def test_vram_fit_warning_names_a_repeated_tier_tag_once():
    full = snap("full", tags=("cuda-8gb",), free_vram=0.5)
    got = matcher.vram_fit_warning(
        JobRequires(needs=["cuda-8gb", "cuda-8gb"]), "any", [full], vram_gb=0.0
    )
    assert got is not None
    assert got.endswith(
        ". cuda-8gb asks for that many GB free, which a card of that size never has; "
        "pass vram_gb with the job's real need"
    )


# ---- submit_preflight with a repeated tag ---------------------------------


def test_preflight_names_a_repeated_missing_tag_once():
    fleet = [snap("a", tags=("x",))]
    got = matcher.submit_preflight(
        JobRequires(needs=["nope", "x", "nope"]), "any", fleet, vram_gb=0.0
    )
    assert got == "unsatisfiable: no known worker for any worker provides tag 'nope'"
    # Control: the repeated tag the fleet has is no refusal.
    assert (
        matcher.submit_preflight(JobRequires(needs=["x", "x"]), "any", fleet, vram_gb=0.0) is None
    )


# ---- pick_next_job FIFO among jobs submitted in the same instant ----------


def test_pick_next_job_breaks_a_timestamp_tie_by_id():
    """Every member of a job array is stored with the same submitted_at, so
    (priority, submitted_at) left their order to whatever order the caller
    passed them in; FIFO among them is submission (id) order."""
    w = snap()
    later, earlier = Job(id=7), Job(id=3)
    assert matcher.pick_next_job([later, earlier], w) is earlier
    assert matcher.pick_next_job([earlier, later], w) is earlier
    # Priority and age still come first.
    urgent = Job(id=9, priority=60)
    assert matcher.pick_next_job([later, earlier, urgent], w) is urgent
    older = Job(id=8, submitted_at=T0.replace(hour=11))
    assert matcher.pick_next_job([later, earlier, older], w) is older
    # An earlier id that does not fit gives way to the next one that does.
    assert matcher.pick_next_job([later, Job(id=3, vram_gb=99.0)], w) is later
