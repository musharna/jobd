"""Property tests for `jobd.broker.vram_peaks` (issue #271).

The example tests (tests/test_vram_peak.py, tests/unit/test_vram_peaks_survivors.py)
pin the line for hand-picked histories. These generate the histories: random
projects (one non-ASCII), missing peaks and finish times, tied finish times,
GPU and CPU jobs told apart by peak or by request, corrupt `requires_json`, and
shrunken HISTORY_WINDOW / HISTORY_SCAN_MAX so both bounds are hit. Each history
is written to a real SQLite database and read by the real query; the expected
line comes from a model written from the docstrings, not from the module.

Invariants:
  1. `peak_fields` never raises on a number or None, keeps a pair exactly when
     the method is known and the peak finite and >= 0 (returning it unchanged),
     and warns exactly when it drops a half-present or bad pair.
  2. `vram_history_line` reads only `project`'s finished, measured rows, newest
     first (ties by newest id), at most HISTORY_SCAN_MAX of them; keeps those
     that held or asked for GPU memory, at most HISTORY_WINDOW; and reports
     their count, max, linear p90 and whole-card count, or None when none.
  3. The line's "you asked" names the request when it is above zero, else says
     no GPU memory.
"""

from __future__ import annotations

import logging
import math
import re
from datetime import datetime, timedelta

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, delete
from sqlalchemy.orm import Session

from jobd.broker import vram_peaks as vp
from jobd.db import Base, Job

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=300,
    suppress_health_check=[HealthCheck.too_slow],
)

T0 = datetime(2026, 1, 1, 12, 0, 0)
PROJECT = "p"
OTHER_PROJECTS = ("q", "pé", "P")

# requires_json as stored -> the GPU memory the job asked for, per
# matcher.effective_vram_request_gb's docstring: an explicit vram_gb wins, else
# the largest cuda-Ngb tag, else 2 GB when gpu is true, else nothing. A row
# whose requires_json does not parse is read as asking for nothing (db.Job.requires).
REQUIRES = {
    "{}": 0.0,
    '{"gpu": true}': 2.0,
    '{"gpu": false}': 0.0,
    '{"needs": ["cuda-8gb"]}': 8.0,
    '{"needs": ["cuda-8gb", "cuda-24gb"], "gpu": true}': 24.0,
    "not json": 0.0,
}


# ---- peak_fields -------------------------------------------------------------


class _Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


# Python ints are bounded to what a float holds: peak_fields(…, 10**400, …)
# raises OverflowError in math.isfinite, but its only caller passes a value
# CompletePayload has already made a float (a JSON 10**400 arrives as inf).
PEAKS = (
    st.none()
    | st.floats()
    | st.integers(-(2**1000), 2**1000)
    | st.sampled_from([0.0, -0.0, 5e-324, -5e-324, 1e308, math.inf, -math.inf, math.nan])
)
METHODS = (
    st.none() | st.sampled_from(["process", "card", "Process", "card ", ""]) | st.text(max_size=12)
)


@PROPS
@given(job_id=st.integers(1, 2**63 - 1), peak=PEAKS, method=METHODS)
def test_peak_fields_keeps_exactly_the_well_formed_pairs_and_warns_on_every_drop(
    job_id, peak, method
):
    handler = _Records()
    logger = logging.getLogger("jobd")
    old_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        out = vp.peak_fields(job_id, peak, method)
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)

    well_formed = (
        method in ("process", "card") and peak is not None and math.isfinite(peak) and peak >= 0
    )
    if well_formed:
        assert out == {"peak_vram_gb": peak, "peak_vram_method": method}
        assert out["peak_vram_gb"] is peak  # kept as given, not rounded or converted
        assert handler.records == []
    else:
        assert out == {}
        absent = peak is None and method is None
        warnings = [(r.levelno, r.getMessage()) for r in handler.records]
        if absent:
            assert warnings == []
        else:
            assert len(warnings) == 1
            level, message = warnings[0]
            assert level == logging.WARNING
            assert message.startswith(f"job {job_id}: dropping ")
            assert repr(peak) in message


def test_peak_fields_property_controls():
    """The property above, on the cases it must tell apart: a kept pair, the
    absent pair, and each way a pair is dropped."""
    assert vp.peak_fields(1, 0.0, "process") == {"peak_vram_gb": 0.0, "peak_vram_method": "process"}
    assert vp.peak_fields(1, 3, "card") == {"peak_vram_gb": 3, "peak_vram_method": "card"}
    assert vp.peak_fields(1, None, None) == {}
    for peak, method in [
        (-0.5, "card"),
        (math.inf, "card"),
        (math.nan, "process"),
        (1.0, "Card"),
        (1.0, None),
        (None, "card"),
    ]:
        assert vp.peak_fields(1, peak, method) == {}


# ---- vram_history_line ---------------------------------------------------------


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    eng = create_engine(f"sqlite:///{tmp_path_factory.mktemp('vram_peaks') / 'jobs.db'}")
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


ROW = st.fixed_dictionaries(
    {
        # Half the rows are the asked project's, so its bounds are reached.
        "project": st.sampled_from((PROJECT,) * len(OTHER_PROJECTS) + OTHER_PROJECTS),
        # 0.0 is what every CPU job on an NVML worker records.
        "peak": st.none()
        | st.just(0.0)
        | st.sampled_from([1e-9, 0.05, 0.5])
        | st.floats(0, 200, allow_nan=False),
        "minute": st.none() | st.integers(0, 4),  # few minutes, so finish times tie
        "vram_gb": st.sampled_from([0.0, 0.5, 4.0]),
        "requires_json": st.sampled_from(sorted(REQUIRES)),
        # NULL beside a peak is a row no /complete writes; it is not whole-card.
        "method": st.sampled_from(["process", "card", None]),
    }
)
# Lengths drawn uniformly: hypothesis's own list sizes are mostly short.
ROWS = st.integers(0, 40).flatmap(lambda n: st.lists(ROW, min_size=n, max_size=n))
# (HISTORY_WINDOW, HISTORY_SCAN_MAX): small pairs so 40 rows hit both bounds,
# and the module's own defaults.
BOUNDS = st.tuples(st.integers(1, 6), st.integers(1, 30)) | st.just(
    (vp.HISTORY_WINDOW, vp.HISTORY_SCAN_MAX)
)
ASKED = (
    st.just(0.0) | st.floats(0, 1e4, allow_nan=False) | st.sampled_from([0.5, 1.0, 2.0, 7.0, 24.0])
)


def _p90(sorted_peaks: list[float]) -> float:
    """Linear-interpolated 0.9 quantile (the 'linear' / type-7 definition)."""
    n = len(sorted_peaks)
    if n == 1:
        return sorted_peaks[0]
    pos = (n - 1) * 0.9
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_peaks[lo] * (1 - frac) + sorted_peaks[hi] * frac


def _expected_head(rows: list[dict], ids: list[int], window: int, scan: int) -> str | None:
    measured = [
        (row["minute"], job_id, row)
        for job_id, row in zip(ids, rows, strict=True)
        if row["project"] == PROJECT and row["peak"] is not None and row["minute"] is not None
    ]
    measured.sort(key=lambda t: (t[0], t[1]), reverse=True)  # newest first, ties by newest id
    kept: list[dict] = []
    for _, _, row in measured[:scan]:
        asked = row["vram_gb"] if row["vram_gb"] > 0 else REQUIRES[row["requires_json"]]
        if row["peak"] > 0 or asked > 0:
            kept.append(row)
            if len(kept) == window:
                break
    if not kept:
        return None
    peaks = [row["peak"] for row in kept]
    n = len(peaks)
    noun = "GPU job" if n == 1 else "GPU jobs"
    head = f"project {PROJECT}: last {n} {noun} peaked at {max(peaks):.1f} GB (p90 {_p90(sorted(peaks)):.1f})"
    cards = sum(row["method"] == "card" for row in kept)
    if cards:
        head += f", {cards} of {n} whole-card upper bounds"
    return head


@PROPS
@given(rows=ROWS, bounds=BOUNDS, asked=ASKED)
def test_the_history_line_matches_a_model_of_its_docstring(engine, rows, bounds, asked):
    window, scan = bounds
    saved = (vp.HISTORY_WINDOW, vp.HISTORY_SCAN_MAX)
    vp.HISTORY_WINDOW, vp.HISTORY_SCAN_MAX = window, scan
    try:
        with Session(engine) as s:
            s.execute(delete(Job))
            ids = []
            for row in rows:
                job = Job(
                    project=row["project"],
                    priority=50,
                    state="completed",
                    cmd_json='["python", "t.py"]',
                    cwd="/tmp",
                    vram_gb=row["vram_gb"],
                    requires_json=row["requires_json"],
                    submitted_at=T0 - timedelta(hours=1),
                    finished_at=None
                    if row["minute"] is None
                    else T0 + timedelta(minutes=row["minute"]),
                    peak_vram_gb=row["peak"],
                    peak_vram_method=row["method"],
                )
                s.add(job)
                s.flush()
                ids.append(job.id)
            line = vp.vram_history_line(s, PROJECT, asked)
            s.rollback()
    finally:
        vp.HISTORY_WINDOW, vp.HISTORY_SCAN_MAX = saved

    head = _expected_head(rows, ids, window, scan)
    if head is None:
        assert line is None
        return
    assert line is not None
    got_head, sep, tail = line.partition("; you asked ")
    assert sep, line
    assert got_head == head
    if asked > 0:
        m = re.fullmatch(r"(\S+) GB", tail)
        assert m, tail
        assert math.isclose(float(m.group(1)), asked, rel_tol=1e-5)
    else:
        assert tail == "no GPU memory"


def test_the_history_line_model_control(engine):
    """The model and the module on one history the property must tell apart:
    a newer CPU job skipped, a whole-card bound counted, another project and
    an unfinished row ignored, and a project with only CPU jobs gets no line."""
    rows = [
        {
            "project": PROJECT,
            "peak": 3.0,
            "minute": 0,
            "vram_gb": 4.0,
            "requires_json": "{}",
            "method": "card",
        },
        {
            "project": PROJECT,
            "peak": 5.0,
            "minute": 1,
            "vram_gb": 0.0,
            "requires_json": '{"gpu": true}',
            "method": "process",
        },
        {
            "project": PROJECT,
            "peak": 0.0,
            "minute": 2,
            "vram_gb": 0.0,
            "requires_json": "not json",
            "method": "process",
        },
        {
            "project": PROJECT,
            "peak": 90.0,
            "minute": None,
            "vram_gb": 4.0,
            "requires_json": "{}",
            "method": "process",
        },
        {
            "project": "q",
            "peak": 80.0,
            "minute": 3,
            "vram_gb": 4.0,
            "requires_json": "{}",
            "method": "process",
        },
    ]
    with Session(engine) as s:
        s.execute(delete(Job))
        ids = []
        for row in rows:
            job = Job(
                project=row["project"],
                priority=50,
                state="completed",
                cmd_json="[]",
                cwd="/tmp",
                vram_gb=row["vram_gb"],
                requires_json=row["requires_json"],
                submitted_at=T0,
                finished_at=None
                if row["minute"] is None
                else T0 + timedelta(minutes=row["minute"]),
                peak_vram_gb=row["peak"],
                peak_vram_method=row["method"],
            )
            s.add(job)
            s.flush()
            ids.append(job.id)
        expected = (
            "project p: last 2 GPU jobs peaked at 5.0 GB (p90 4.8), 1 of 2 whole-card upper bounds"
        )
        assert _expected_head(rows, ids, vp.HISTORY_WINDOW, vp.HISTORY_SCAN_MAX) == expected
        assert vp.vram_history_line(s, PROJECT, 7) == f"{expected}; you asked 7 GB"
        assert vp.vram_history_line(s, "q", 0) == (
            "project q: last 1 GPU job peaked at 80.0 GB (p90 80.0); you asked no GPU memory"
        )
        s.execute(delete(Job).where(Job.peak_vram_gb > 0))
        assert _expected_head(rows[2:3], ids[2:3], vp.HISTORY_WINDOW, vp.HISTORY_SCAN_MAX) is None
        assert vp.vram_history_line(s, PROJECT, 7) is None
        s.rollback()
