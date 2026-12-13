"""`jobd.broker.vram_peaks`: the submit-time GPU memory history line (#271).

A whole-module mutation sweep (#189) left 11 of its 104 mutants alive. The
tests in tests/test_vram_peak.py drive the real /complete and /submit routes,
but no stored row had a peak without a finish time, no two rows finished at
the same instant, nothing read the statement's batch size or a warning's
arguments, and every peak and request was 0 or at least 2 GB, so a `> 0`
that became `> 1` read the same. Here each function runs on a real SQLite
database and every line and log record is compared whole.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from jobd.broker import vram_peaks as vp
from jobd.db import Base, Job

T0 = datetime(2026, 1, 1, 12, 0, 0)


@pytest.fixture
def session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'jobs.db'}")
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        yield s
    engine.dispose()


def _add(s, *, peak, finished=T0, project="p", vram_gb=0.0, method="process") -> int:
    job = Job(
        project=project,
        priority=50,
        state="completed",
        cmd_json='["python", "t.py"]',
        cwd="/tmp",
        vram_gb=vram_gb,
        submitted_at=T0 - timedelta(hours=1),
        finished_at=finished,
        peak_vram_gb=peak,
        peak_vram_method=method,
    )
    s.add(job)
    s.flush()
    return job.id


# ---- _history_stmt -----------------------------------------------------------


def test_the_history_stmt_streams_rows_in_batches_of_four_windows():
    """The line reads at most HISTORY_SCAN_MAX rows per submit; streaming them
    80 at a time (four windows) means a mostly-CPU project's scan is not all
    held in memory at once."""
    stmt = vp._history_stmt("p")
    assert stmt.get_execution_options()["yield_per"] == 80
    assert vp.HISTORY_WINDOW * 4 == 80


def test_the_history_stmt_breaks_a_finish_time_tie_by_the_newest_id(session):
    # SQLite's index already hands back tied rows in rowid order, so the rows
    # below come back the same without the id key; the compiled statement is
    # what holds the order on every backend.
    sql = " ".join(str(vp._history_stmt("p")).split())
    assert "ORDER BY jobs.finished_at DESC, jobs.id DESC LIMIT" in sql
    ids = [_add(session, peak=1.0) for _ in range(3)]
    later = _add(session, peak=1.0, finished=T0 + timedelta(seconds=1))
    got = [j.id for j in session.execute(vp._history_stmt("p")).scalars()]
    assert got == [later, *reversed(ids)]


def test_the_history_stmt_skips_a_row_with_a_peak_but_no_finish_time(session):
    finished = _add(session, peak=5.0)
    unfinished = _add(session, peak=30.0, finished=None)
    _add(session, peak=None)  # finished, never measured
    _add(session, peak=7.0, project="other")
    got = [j.id for j in session.execute(vp._history_stmt("p")).scalars()]
    assert got == [finished]
    assert vp.vram_history_line(session, "p", 0) == (
        "project p: last 1 GPU job peaked at 5.0 GB (p90 5.0); you asked no GPU memory"
    )
    # Positive control: the same row, once it has finished, is read (and first).
    session.get(Job, unfinished).finished_at = T0 + timedelta(minutes=1)
    session.flush()
    got = [j.id for j in session.execute(vp._history_stmt("p")).scalars()]
    assert got == [unfinished, finished]


# ---- peak_fields -------------------------------------------------------------


def _dropped(caplog) -> list[tuple[str, int, str]]:
    return [(r.name, r.levelno, r.getMessage()) for r in caplog.records]


def test_a_half_reported_peak_is_dropped_with_a_warning_naming_both_halves(caplog):
    caplog.set_level("DEBUG", logger="jobd")
    # Positive control: a whole report is kept as given, and says nothing.
    assert vp.peak_fields(7, 3.25, "process") == {
        "peak_vram_gb": 3.25,
        "peak_vram_method": "process",
    }
    assert vp.peak_fields(7, 9.5, "card") == {"peak_vram_gb": 9.5, "peak_vram_method": "card"}
    # No report at all is not malformed: nothing to keep, nothing to say.
    assert vp.peak_fields(7, None, None) == {}
    assert _dropped(caplog) == []

    assert vp.peak_fields(7, 3.25, None) == {}
    assert vp.peak_fields(8, None, "process") == {}
    assert vp.peak_fields(9, 3.25, "guess") == {}
    assert vp.peak_fields(10, float("nan"), "card") == {}
    assert _dropped(caplog) == [
        ("jobd", 30, "job 7: dropping malformed GPU memory peak 3.25 (method None)"),
        ("jobd", 30, "job 8: dropping malformed GPU memory peak None (method 'process')"),
        ("jobd", 30, "job 9: dropping malformed GPU memory peak 3.25 (method 'guess')"),
        ("jobd", 30, "job 10: dropping malformed GPU memory peak nan (method 'card')"),
    ]


def test_a_negative_peak_is_dropped_with_a_warning_naming_the_value(caplog):
    caplog.set_level("DEBUG", logger="jobd")
    # Positive control: zero is a measurement (a job that held nothing), kept.
    assert vp.peak_fields(11, 0.0, "process") == {
        "peak_vram_gb": 0.0,
        "peak_vram_method": "process",
    }
    assert _dropped(caplog) == []
    assert vp.peak_fields(12, -1.5, "card") == {}
    assert _dropped(caplog) == [("jobd", 30, "job 12: dropping negative GPU memory peak -1.5")]


# ---- vram_history_line -------------------------------------------------------


def test_any_gpu_memory_held_or_asked_makes_a_gpu_job(session):
    """A GPU job held some GPU memory or asked for some: half a GB of either counts."""
    _add(session, project="held", peak=0.5, vram_gb=0.0)
    _add(session, project="asked", peak=0.0, vram_gb=0.5)
    _add(session, project="cpu", peak=0.0, vram_gb=0.0)
    assert vp.vram_history_line(session, "held", 0) == (
        "project held: last 1 GPU job peaked at 0.5 GB (p90 0.5); you asked no GPU memory"
    )
    assert vp.vram_history_line(session, "asked", 0) == (
        "project asked: last 1 GPU job peaked at 0.0 GB (p90 0.0); you asked no GPU memory"
    )
    # A job that neither held nor asked for any is not one: no line.
    assert vp.vram_history_line(session, "cpu", 0) is None


def test_you_asked_names_any_request_above_zero(session):
    _add(session, peak=4.0, vram_gb=4.0)
    head = "project p: last 1 GPU job peaked at 4.0 GB (p90 4.0)"
    assert vp.vram_history_line(session, "p", 0.5) == f"{head}; you asked 0.5 GB"
    assert vp.vram_history_line(session, "p", 1) == f"{head}; you asked 1 GB"
    assert vp.vram_history_line(session, "p", 0) == f"{head}; you asked no GPU memory"
