"""A resolved prediction must not be presented as a current warning.

Audit 2026-07-25 O-1, found in live output: job 3038 had been `completed` for
eleven hours and `GET /jobs/3038` still returned
`warning='will queue behind job 3037 on laptop'`, which `job list` rendered as
a present-tense ⚠.

`warning` is one column serving two purposes — durable explanations of a
terminal state (why CANCELLED, why PREEMPTED) and transient advisories about a
queue the job is sitting in. Once a job leaves the queue the second kind is
resolved by definition, but nothing cleared it: the sweeper's clearing pass
only visits QUEUED rows.

Suppressed in `_to_info` rather than at each terminal transition or in the CLI,
because every read surface converges there. Fixing one renderer would leave the
others wrong — which was already the symptom, since `job status` omitted the
warning while `job list` showed it.
"""

from __future__ import annotations

import pytest

from jobd.broker.constants import (
    _AUTO_PREEMPT_WARNING_PREFIX,
    _BLOCKED_WARNING_PREFIX,
    _PARENT_FAILED_WARNING_PREFIX,
    _UNMATCHEABLE_WARNING_PREFIX,
)
from jobd.broker.jobinfo import _presentable_warning
from jobd.models import JobState

_PREDICTION = "will queue behind job 3037 on laptop"
_PROJECT_ADVISORY = "project 'x' has no entry in projects.yaml; using global defaults"


class _Row:
    """Minimal stand-in: _presentable_warning reads only state and warning."""

    def __init__(self, state: str, warning: str | None):
        self.state = state
        self.warning = warning


@pytest.mark.parametrize(
    "terminal",
    [s.value for s in (JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED)],
)
@pytest.mark.parametrize("stale", [_PREDICTION, _PROJECT_ADVISORY])
def test_queue_advisories_are_not_shown_on_a_finished_job(terminal, stale):
    assert _presentable_warning(_Row(terminal, stale)) is None, (
        f"a resolved queue condition was presented as a current warning on a {terminal} job"
    )


_QUEUE_WARNINGS = [
    _PREDICTION,
    _PROJECT_ADVISORY,
    f"{_BLOCKED_WARNING_PREFIX}non-preemptible job 10010 on msi-4080 is holding the only "
    "eligible worker; preempt with `job preempt 10010`",
    f"{_UNMATCHEABLE_WARNING_PREFIX} none of ['gt76'] advertise required capabilities",
]


@pytest.mark.parametrize("advisory", _QUEUE_WARNINGS)
def test_queue_advisories_show_while_the_job_is_queued(advisory):
    """The prediction is only stale once the job has LEFT the queue. While it is
    still waiting, it is the whole point."""
    assert _presentable_warning(_Row(JobState.QUEUED.value, advisory)) == advisory


@pytest.mark.parametrize("left", [JobState.ASSIGNED.value, JobState.RUNNING.value])
@pytest.mark.parametrize("advisory", _QUEUE_WARNINGS)
def test_queue_advisories_are_hidden_once_the_job_is_dispatched(left, advisory):
    """A job leaves the queue at dispatch, not when it finishes. Job 10017 ran for
    hours under "blocked: ... holding the only eligible worker" (2026-12-03): the
    worker it was waiting for was the one running it."""
    assert _presentable_warning(_Row(left, advisory)) is None, (
        f"a {left} job still presents a queue condition: {advisory!r}"
    )
    # Positive control: the same warning on a queued row is shown.
    assert _presentable_warning(_Row(JobState.QUEUED.value, advisory)) == advisory


def test_a_preempt_explanation_shows_on_a_running_job():
    """Auto-preempt is written onto an ASSIGNED/RUNNING job as it is signalled; it
    explains what is happening to the run, so dispatch must not hide it."""
    w = f"{_AUTO_PREEMPT_WARNING_PREFIX}99"
    assert _presentable_warning(_Row(JobState.RUNNING.value, w)) == w
    assert _presentable_warning(_Row(JobState.ASSIGNED.value, w)) == w


@pytest.mark.parametrize(
    "durable",
    [
        f"{_PARENT_FAILED_WARNING_PREFIX}42 → failed",
        f"{_AUTO_PREEMPT_WARNING_PREFIX}99",
    ],
)
def test_warnings_that_explain_the_terminal_state_survive(durable):
    """These are the reason the job is in that state — dropping them would lose
    the only explanation of why a job is CANCELLED or PREEMPTED."""
    assert _presentable_warning(_Row(JobState.CANCELLED.value, durable)) == durable


@pytest.mark.parametrize(
    "queue_state_warning", [_BLOCKED_WARNING_PREFIX, _UNMATCHEABLE_WARNING_PREFIX]
)
def test_the_other_queue_warnings_are_also_suppressed_when_terminal(queue_state_warning):
    """`blocked:` and `no matching worker —` describe the queue too. The sweeper
    clears them, but only on rows that are still QUEUED — so a job that reached a
    terminal state while carrying one kept it forever."""
    row = _Row(JobState.COMPLETED.value, f"{queue_state_warning}something")
    assert _presentable_warning(row) is None


def test_no_warning_stays_no_warning():
    assert _presentable_warning(_Row(JobState.COMPLETED.value, None)) is None
    assert _presentable_warning(_Row(JobState.QUEUED.value, "")) is None


def test_the_api_stops_serving_the_stale_prediction_end_to_end(client):
    """Through the real endpoints, not just the helper — a unit test alone would
    not catch `_to_info` failing to call it. Reproduces the live shape: a
    completed job still carrying a submit-time queue prediction."""
    from datetime import datetime

    from sqlalchemy import insert, select

    from jobd.db import Job

    with client.app.state.engine.begin() as conn:
        conn.execute(
            insert(Job).values(
                project="p",
                priority=50,
                cmd_json='["echo","hi"]',
                cwd="/tmp",
                state=JobState.COMPLETED.value,
                warning=_PREDICTION,
                submitted_at=datetime(2026, 7, 24, 19, 0),
                finished_at=datetime(2026, 7, 24, 19, 21),
            )
        )
        job_id = conn.execute(select(Job.id)).scalar_one()

    body = client.get(f"/jobs/{job_id}").json()
    assert body["state"] == JobState.COMPLETED.value
    assert body["warning"] is None, (
        f"GET /jobs/{{id}} still serves the resolved prediction: {body['warning']!r}"
    )

    listed = client.get("/jobs").json()
    rows = listed if isinstance(listed, list) else listed.get("jobs", [])
    assert all(r.get("warning") is None for r in rows), rows


def test_job_list_warnings_filter_matches_what_it_shows(client):
    """`GET /jobs?warnings_only=true` filtered on the raw column, so `job list
    --warnings` listed running and finished jobs whose warning the same response
    hid. The filter and the display now apply one rule."""
    from datetime import datetime

    from sqlalchemy import insert, select

    from jobd.db import Job

    blocked = (
        f"{_BLOCKED_WARNING_PREFIX}non-preemptible job 1 on gt76 is holding the only "
        "eligible worker; preempt with `job preempt 1`"
    )
    rows = {
        "queued_blocked": (JobState.QUEUED.value, blocked),
        "running_blocked": (JobState.RUNNING.value, blocked),  # the 10017 shape
        "running_preempted": (JobState.RUNNING.value, f"{_AUTO_PREEMPT_WARNING_PREFIX}7"),
        "completed_prediction": (JobState.COMPLETED.value, _PREDICTION),
        "queued_clean": (JobState.QUEUED.value, None),
    }
    ids = {}
    with client.app.state.engine.begin() as conn:
        for name, (state, warning) in rows.items():
            conn.execute(
                insert(Job).values(
                    project="p",
                    priority=50,
                    cmd_json=f'["echo","{name}"]',
                    cwd="/tmp",
                    state=state,
                    warning=warning,
                    submitted_at=datetime(2026, 12, 3, 4, 0),
                )
            )
            ids[name] = conn.execute(select(Job.id).order_by(Job.id.desc()).limit(1)).scalar_one()

    running = client.get(f"/jobs/{ids['running_blocked']}").json()
    assert running["state"] == JobState.RUNNING.value
    assert running["warning"] is None, f"a running job presents a queue warning: {running}"

    r = client.get("/jobs", params={"warnings_only": "true"})
    listed = {j["id"]: j["warning"] for j in r.json()}
    assert set(listed) == {ids["queued_blocked"], ids["running_preempted"]}, listed
    assert all(listed.values()), f"--warnings listed a row with no warning shown: {listed}"
    assert r.headers["X-Total-Count"] == "2"
    # Positive control: without the filter every row is still listed.
    assert len(client.get("/jobs").json()) == len(rows)
