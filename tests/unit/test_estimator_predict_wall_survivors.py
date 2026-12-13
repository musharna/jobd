"""`predict_wall`: p50/p90 of a (project, cmd_head) bucket's completed runs.

A local mutmut run over `jobd.estimator.predict_wall` (#189) left 18 of its
70 mutants alive. Its tests placed every run far from the clip threshold and
from MIN_SAMPLES, stored no run of zero length, no failed or cancelled run and
no row whose `cmd_json` does not parse, never asked for the empty key while
rows with an empty key existed, and never filled the query's row cap, so
neither the cap nor which rows the WHERE keeps out of it was observed. Each
case here reads the whole result (type, figures, count, clip flag) and sits
beside an input the same function counts.

Two survivors are equivalent: `clipped += 1` as `clipped = 1` or `+= 2`
(mutants 43 and 45). `clipped` is read only as `clipped > 0`.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from jobd.db import Job, init_db, migrate
from jobd.estimator import HISTORY_WINDOW, ColdStart, WallPrediction, predict_wall
from jobd.models import JobState

T0 = datetime(2026, 4, 1)  # naive, as SQLite hands DateTime columns back


@pytest.fixture
def session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/est.db", future=True)
    init_db(engine)
    migrate(engine)
    with sessionmaker(engine, future=True)() as s:
        yield s


def _job(
    job_id: int,
    *,
    project: str = "p1",
    cmd: list[str] | None = None,
    cmd_json: str | None = None,
    wall_s: float | None = 10.0,
    started: bool = True,
    state: str = JobState.COMPLETED.value,
    max_wall_s: int | None = None,
) -> Job:
    start = T0 + timedelta(seconds=job_id)
    return Job(
        id=job_id,
        project=project,
        host_pin="any",
        priority=50,
        state=state,
        cmd_json=cmd_json
        if cmd_json is not None
        else json.dumps(["python", "t.py"] if cmd is None else cmd),
        cwd="/tmp",
        env_json="{}",
        submitted_at=start,
        started_at=start if started else None,
        finished_at=None if wall_s is None else start + timedelta(seconds=wall_s),
        max_wall_s=max_wall_s,
    )


def _add(session, *jobs: Job) -> None:
    session.add_all(jobs)
    session.commit()


def test_the_empty_key_is_cold_even_when_rows_have_an_empty_key(session) -> None:
    _add(session, *(_job(i, cmd=[]) for i in range(1, 6)))
    assert predict_wall(session, "p1", "") == ColdStart(n_samples=0)
    # Positive control: the same rows under their real key would be read.
    _add(session, *(_job(i, cmd=["python", "t.py"]) for i in range(10, 13)))
    assert predict_wall(session, "p1", "python t.py") == WallPrediction(
        p50_s=10.0, p90_s=10.0, n_samples=3, clipped=False
    )


def test_a_run_of_zero_length_is_not_a_sample(session) -> None:
    _add(session, _job(1, wall_s=10.0), _job(2, wall_s=10.0), _job(3, wall_s=0.0))
    assert predict_wall(session, "p1", "python t.py") == ColdStart(n_samples=2)
    # Positive control: half a second is a run, and makes the third sample.
    _add(session, _job(4, wall_s=0.5))
    assert predict_wall(session, "p1", "python t.py") == WallPrediction(
        p50_s=10.0, p90_s=10.0, n_samples=3, clipped=False
    )


def test_a_row_whose_cmd_does_not_parse_is_passed_over_not_the_end(session) -> None:
    # Newest first: the unparseable row is read before the three good ones.
    _add(
        session,
        _job(1, wall_s=4.0),
        _job(2, wall_s=8.0),
        _job(3, wall_s=16.0),
        _job(4, cmd_json="not json"),
    )
    assert predict_wall(session, "p1", "python t.py") == WallPrediction(
        p50_s=8.0, p90_s=14.4, n_samples=3, clipped=False
    )


@pytest.mark.parametrize(
    ("wall_s", "max_wall_s", "clipped"),
    [
        # 0.95 * 100 is exactly 95.0: a run on the threshold is clipped.
        (95.0, 100, True),
        (94.5, 100, False),
        (100.0, 100, True),
        # A cap of 0 or none means no cap: nothing can have hit it.
        (95.0, 0, False),
        (95.0, None, False),
    ],
)
def test_the_clip_threshold_is_inclusive(session, wall_s, max_wall_s, clipped) -> None:
    _add(session, _job(1, wall_s=10.0), _job(2, wall_s=10.0))
    _add(session, _job(3, wall_s=wall_s, max_wall_s=max_wall_s))
    pred = predict_wall(session, "p1", "python t.py")
    assert isinstance(pred, WallPrediction)
    assert (pred.p50_s, pred.n_samples, pred.clipped) == (10.0, 3, clipped)
    assert pred.p90_s == pytest.approx(10.0 * 0.2 + wall_s * 0.8)


def test_only_completed_runs_of_this_project_and_head_are_read(session) -> None:
    _add(
        session,
        _job(1, wall_s=4.0),
        _job(2, wall_s=8.0),
        _job(3, wall_s=16.0),
        _job(4, wall_s=900.0, project="other"),
        _job(5, wall_s=900.0, state=JobState.FAILED.value),
        _job(6, wall_s=900.0, state=JobState.CANCELLED.value),
        _job(7, wall_s=900.0, cmd=["python", "other.py"]),
        _job(8, wall_s=None),
        _job(9, wall_s=900.0, started=False),
    )
    assert predict_wall(session, "p1", "python t.py") == WallPrediction(
        p50_s=8.0, p90_s=14.4, n_samples=3, clipped=False
    )
    assert predict_wall(session, "other", "python t.py") == ColdStart(n_samples=1)


def test_the_query_reads_at_most_four_windows_of_rows(session) -> None:
    cap = HISTORY_WINDOW * 4
    # Three matching runs, then exactly `cap` newer runs of another command.
    _add(session, *(_job(i, wall_s=10.0) for i in range(1, 4)))
    _add(session, *(_job(i, cmd=["python", "other.py"]) for i in range(4, 4 + cap)))
    assert predict_wall(session, "p1", "python t.py") == ColdStart(n_samples=0)
    # Positive control: one fewer newer row and the newest matching run is read.
    session.delete(session.get(Job, 3 + cap))
    session.commit()
    assert predict_wall(session, "p1", "python t.py") == ColdStart(n_samples=1)


@pytest.mark.parametrize("missing", ["started", "finished"])
def test_rows_with_no_start_or_finish_do_not_take_a_place_under_the_cap(session, missing) -> None:
    # Completed rows with no start (a lost /started) or no finish, newer than
    # the three real runs and enough to fill the row cap by themselves.
    cap = HISTORY_WINDOW * 4
    _add(session, _job(1, wall_s=4.0), _job(2, wall_s=8.0), _job(3, wall_s=16.0))
    if missing == "started":
        _add(session, *(_job(i, started=False) for i in range(4, 4 + cap)))
    else:
        _add(session, *(_job(i, wall_s=None) for i in range(4, 4 + cap)))
    assert predict_wall(session, "p1", "python t.py") == WallPrediction(
        p50_s=8.0, p90_s=14.4, n_samples=3, clipped=False
    )


def test_the_window_keeps_the_newest_runs_and_counts_clips_within_it(session) -> None:
    # The oldest run was clipped; the newest HISTORY_WINDOW were not.
    _add(session, _job(1, wall_s=99.0, max_wall_s=100))
    _add(session, *(_job(i, wall_s=float(i)) for i in range(2, 2 + HISTORY_WINDOW)))
    pred = predict_wall(session, "p1", "python t.py")
    assert isinstance(pred, WallPrediction)
    assert (pred.n_samples, pred.clipped) == (HISTORY_WINDOW, False)
    # walls 2..51 sorted: p50 at pos 24.5, p90 at pos 44.1
    assert pred.p50_s == 26.5
    assert pred.p90_s == pytest.approx(46.1)


class _RowsSession:
    """A session whose query hands back the given rows whatever its WHERE says.

    The SQL already drops rows with no start or finish; the loop checks again
    (the columns are nullable). This drives that second check, which no real
    query can reach while the WHERE stands.
    """

    def __init__(self, rows: list[Job]) -> None:
        self._rows = rows

    def execute(self, _stmt):
        rows = self._rows

        class _Result:
            def scalars(self):
                return iter(rows)

        return _Result()


@pytest.mark.parametrize("missing", ["started", "finished", "cmd"])
def test_a_row_with_no_start_finish_or_cmd_is_passed_over_not_the_end(missing) -> None:
    if missing == "cmd":
        bad = _job(1)
        bad.cmd_json = None  # json.loads(None) is a TypeError, not a ValueError
    else:
        bad = _job(1, wall_s=None) if missing == "finished" else _job(1, started=False)
    good = [_job(i, wall_s=float(2**i)) for i in range(2, 5)]
    assert predict_wall(_RowsSession([bad, *good]), "p1", "python t.py") == WallPrediction(
        p50_s=8.0, p90_s=14.4, n_samples=3, clipped=False
    )
