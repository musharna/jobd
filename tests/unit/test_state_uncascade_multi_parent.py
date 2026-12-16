"""`_uncascade_on_parent_resurrect` when a child has more than one failed parent.

The cascade stamps a child with the name of ONE parent: the first whose failure
reached it (`parent_failed: <pid> → <state>`). Once cancelled the child leaves
QUEUED, so a second failing parent cascades nothing and leaves no stamp. The
un-cascade used to look children up by that stamp alone, and to give up on a
child for good the first time it found another parent still failed. So a child
whose parents ALL came back stayed cancelled whenever the parent it was stamped
with came back before the others:

- two parents orphaned by one worker death and resurrected by the same
  heartbeat (the second resurrect found no child stamped with its id);
- A <- X <- B with D needing A and B: A's failure stamps D directly, B's
  cancellation arrives through X, and the walk reached D before it restored B.

A child is now found by its stamp OR by depending on the restored parent, and a
child held by a parent that this same walk restores later is looked at again.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

from jobd.broker.state import _cascade_on_parent_terminal, _uncascade_on_parent_resurrect
from jobd.db import Job, Worker

from .state_rig import FROZEN, StateDB, freeze_state_clock

_COLS = ("state", "finished_at", "warning", "warning_at", "last_enqueued_at")
RESTORED = ("queued", None, None, None, FROZEN)


@pytest.fixture
def db(tmp_path):
    rig = StateDB(tmp_path)
    yield rig
    rig.engine.dispose()


@pytest.fixture
def frozen(monkeypatch):
    yield from freeze_state_clock(monkeypatch)


def _cascade(db, parent_id):
    with db.session() as s:
        out = _cascade_on_parent_terminal(s, s.get(Job, parent_id))
        s.commit()
    return out


def _restore(db, parent_id):
    with db.session() as s:
        out = _uncascade_on_parent_resurrect(s, s.get(Job, parent_id))
        s.commit()
    return out


def _set(db, job_id, **values):
    with db.engine.begin() as conn:
        conn.execute(update(Job).where(Job.id == job_id).values(**values))


def test_a_child_is_restored_when_its_last_failed_parent_comes_back(db, frozen):
    """Both parents orphaned; the child carries only p1's stamp. Restoring p1
    must hold the child (p2 is still orphaned); restoring p2 must then find it
    even though the stamp names p1."""
    p1 = db.add_job(state="orphaned", termination_reason="worker_died")
    p2 = db.add_job(state="orphaned", termination_reason="worker_died")
    child = db.add_job(depends_on=[p1, p2], project="pc")
    assert _cascade(db, p1) == [(child, "pc")]
    assert _cascade(db, p2) == []  # already cancelled: no second stamp
    assert db.row(child, "warning") == (f"parent_failed: {p1} → orphaned",)

    _set(db, p1, state="running", termination_reason=None, finished_at=None)
    # Negative control: p2 is still orphaned, so the child stays cancelled.
    assert _restore(db, p1) == []
    assert db.row(child, "state") == ("cancelled",)

    _set(db, p2, state="running", termination_reason=None, finished_at=None)
    assert _restore(db, p2) == [(child, "pc")]
    assert db.row(child, *_COLS) == RESTORED


def test_a_child_held_by_a_parent_the_same_walk_restores_is_looked_at_again(db, frozen):
    """A <- X <- B, and D needs A and B. A's cascade stamps X and D with A, and B
    (through X) with X. Restoring A meets D while B is still cancelled; the walk
    restores B later, and D must come back with it."""
    a = db.add_job(state="orphaned", termination_reason="worker_died")
    x = db.add_job(depends_on=[a], project="px")
    b = db.add_job(depends_on=[x], project="pb")
    d = db.add_job(depends_on=[a, b], project="pd")
    _cascade(db, a)
    assert db.row(d, "warning") == (f"parent_failed: {a} → orphaned",)
    assert db.row(b, "warning") == (f"parent_failed: {x} → cancelled",)

    _set(db, a, state="running", termination_reason=None, finished_at=None)
    got = _restore(db, a)
    assert sorted(got) == sorted([(x, "px"), (b, "pb"), (d, "pd")])
    for job_id in (x, b, d):
        assert db.row(job_id, *_COLS) == RESTORED


def test_a_dependent_cancelled_by_a_user_or_held_by_a_real_failure_stays(db, frozen):
    """Finding a child by its depends_on must not widen what is restored: a row
    with no `parent_failed:` stamp is a human cancel, and a child with another
    parent that really failed can never run. The stamped sibling is the
    positive control."""
    p = db.add_job(state="running")
    q = db.add_job(state="running")  # resurrected earlier; its stamp is what remains
    failed = db.add_job(state="failed")
    user = db.add_job(state="cancelled", finished_at=FROZEN, depends_on=[p])
    held = db.add_job(
        state="cancelled",
        finished_at=FROZEN,
        warning=f"parent_failed: {failed} → failed",
        depends_on=[failed, p],
    )
    back = db.add_job(
        state="cancelled",
        finished_at=FROZEN,
        warning=f"parent_failed: {q} → orphaned",
        depends_on=[q, p],
    )
    assert _restore(db, p) == [(back, "proj")]
    assert db.row(user, "state", "warning") == ("cancelled", None)
    assert db.row(held, "state") == ("cancelled",)
    assert db.row(back, *_COLS) == RESTORED


def test_an_id_that_only_shares_digits_is_not_a_dependency(db, frozen):
    """Parent 1 must not pick up a child of parent 12 or 21 through a substring
    match on the stored JSON."""
    one = db.add_job(id=1, state="running")
    other = db.add_job(id=5, state="running")
    twelve = db.add_job(id=12, state="running")
    twenty_one = db.add_job(id=21, state="running")
    kid12 = db.add_job(
        state="cancelled", warning=f"parent_failed: {other} → orphaned", depends_on=[other, twelve]
    )
    kid21 = db.add_job(
        state="cancelled",
        warning=f"parent_failed: {other} → orphaned",
        depends_on=[twenty_one, other],
    )
    mine = db.add_job(
        state="cancelled", warning=f"parent_failed: {other} → orphaned", depends_on=[other, one]
    )
    assert _restore(db, one) == [(mine, "proj")]
    assert db.row(kid12, "state") == ("cancelled",)
    assert db.row(kid21, "state") == ("cancelled",)


# --- end to end: the real sweeper orphans, the real heartbeat resurrects ------

_SUBMIT = {"cmd": ["bash", "-c", "sleep 60"], "cwd": "/tmp", "project": "project-a"}
_CAPS = {"free_vram_gb": 48, "unregistered_vram_gb": 0, "free_ram_gb": 64, "idle_cpus": 16}


def _hb(client: TestClient, host: str, in_flight: list[int] | None = None) -> None:
    body: dict = {"host": host, **_CAPS}
    if in_flight is not None:
        body["in_flight_job_ids"] = in_flight
    r = client.post("/heartbeat", json=body)
    assert r.status_code == 200, r.text


def _claim(client: TestClient, host: str) -> int:
    job_id = client.post("/submit", json=_SUBMIT).json()["id"]
    _hb(client, host)
    claim = client.post("/next-job", json={"host": host, **_CAPS})
    assert claim.json() and claim.json()["id"] == job_id, claim.text
    assert client.post(f"/jobs/{job_id}/started").json()["state"] == "running"
    return job_id


def test_one_worker_death_and_return_leaves_a_fan_in_child_runnable(client):
    """Two parents on one worker; a child needs both. The worker freezes, the
    sweeper orphans both and cascade-cancels the child, then the worker thaws
    and reports both in flight on one heartbeat. Both parents come back, so the
    child must too."""
    p1 = _claim(client, "laptop")
    p2 = _claim(client, "laptop")
    child = client.post("/submit", json={**_SUBMIT, "depends_on": [p1, p2]}).json()["id"]

    stale = datetime.now(UTC).replace(tzinfo=None) - timedelta(hours=2)
    with client.app.state.engine.begin() as conn:
        conn.execute(update(Worker).where(Worker.host == "laptop").values(last_heartbeat=stale))
    client.app.state.sweep_once()
    assert client.get(f"/jobs/{p1}").json()["state"] == "orphaned"
    assert client.get(f"/jobs/{p2}").json()["state"] == "orphaned"
    assert client.get(f"/jobs/{child}").json()["state"] == "cancelled"

    _hb(client, "laptop", in_flight=[p1, p2])

    assert client.get(f"/jobs/{p1}").json()["state"] == "running"
    assert client.get(f"/jobs/{p2}").json()["state"] == "running"
    info = client.get(f"/jobs/{child}").json()
    assert info["state"] == "queued", (
        "both parents were resurrected but the fan-in child they cascade-cancelled "
        "stayed cancelled; it will never run"
    )
    assert not (info.get("warning") or "").startswith("parent_failed:")
