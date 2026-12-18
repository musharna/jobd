"""Exact replies and requests of `jobd_list`, the MCP tool that lists jobs.

The nightly mutation run (#189) left 33 of its mutants alive. Its tests read a
field or two of each reply against a respx mock (`counts["queued"] == 1`, the
first job's id, "every request has some limit"), so what the tool asked the
broker for (which `project`, which `limit`, the `limit=1` count requests of
the all-states pass), the order rows from several states are merged in, the
clamp of `limit` at its low edge and on a value that will not parse, the
exact text of an empty window's refusal, which instant a relative window is
resolved against, and every argument it hands the window scan could each
change unseen.

Every test here compares the whole reply and the list of requests the tool
made, on a broker that answers GET /jobs the way the real route does
(state_filter, project, limit, offset, newest first, X-Total-Count over the
filtered set). The last test drives the real broker app instead.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest
from starlette.testclient import TestClient

import jobd.mcp.tools as tools_mod
from jobd.client import JobdClient
from jobd.mcp.tools import ArgumentError, jobd_list

BROKER = "http://broker.test"
T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
TERMINAL = ("completed", "failed", "cancelled", "preempted", "orphaned", "scheduling_timeout")
# Every state, in JobState's order: the order the all-states pass counts them in.
ALL_STATES = ("queued", "assigned", "running", *TERMINAL)
EMPTY_WINDOW_HINT = "finished_after is the start (inclusive), finished_before the end (exclusive)."
UNPARSEABLE_HINT = (
    "Pass ISO-8601 (2026-10-14T06:00:00Z; no offset means UTC) or a relative window (2h, 3d, 1w)."
)


def iso(hours: int, minutes: int = 0, seconds: int = 0) -> str:
    return (T0 + timedelta(hours=hours, minutes=minutes, seconds=seconds)).isoformat()


def job(job_id: int | None, state: str, project: str = "alpha") -> dict:
    """A JobInfo row in the broker's names (`id`, `worker`, `submitted_at`).

    A terminal job finished `job_id` hours after T0 and ran `job_id` minutes;
    a running one has a worker and a start but no finish.
    """
    n = job_id or 0
    started = finished = worker = None
    if state != "queued" and state != "assigned":
        worker = "desktop"
        started = iso(n, minutes=-n)
    if state in TERMINAL:
        finished = iso(n)
    return {
        "id": job_id,
        "project": project,
        "project_label": project.upper(),
        "state": state,
        "worker": worker,
        "exit_code": 1 if state == "failed" else (0 if finished else None),
        "submitted_at": iso(n - 1),
        "started_at": started,
        "finished_at": finished,
        "cmd": ["bash", "-c", "sleep 1"],  # not a summary field: must not reach the reply
    }


def summary(row: dict) -> dict:
    """The reply's row for `row`, stated here and not derived from the tool."""
    n = row["id"] or 0
    return {
        "job_id": row["id"],
        "project": row["project"],
        "project_label": row["project_label"],
        "state": row["state"],
        "host": row["worker"],
        "exit_code": row["exit_code"],
        "queued_at": row["submitted_at"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "duration_s": float(n * 60) if row["finished_at"] else None,
    }


FLEET = [
    job(13, "queued", "beta"),
    job(12, "queued"),
    job(11, "running"),
    job(10, "failed"),
    job(9, "queued"),
    job(8, "completed"),
    job(7, "running"),
    job(6, "cancelled"),
    job(5, "queued"),
    job(4, "failed"),
    job(3, "completed"),
    job(2, "failed", "beta"),
    job(1, "completed", "beta"),
]
BY_ID = {r["id"]: r for r in FLEET}


def rows(*ids: int) -> list[dict]:
    return [summary(BY_ID[i]) for i in ids]


class Broker:
    """GET /jobs over a fixed table, answered as the real route answers it.

    Every request is recorded as (method, path, query) so a test compares the
    exact list of requests the tool made.
    """

    def __init__(self, table: list[dict]) -> None:
        self.table = sorted(table, key=lambda r: r["id"] or 0, reverse=True)
        self.requests: list[tuple[str, str, dict[str, str]]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        q = dict(request.url.params)
        self.requests.append((request.method, request.url.path, q))
        if (request.method, request.url.path) != ("GET", "/jobs"):
            raise AssertionError(f"unexpected request {request.method} {request.url}")
        match = [
            r
            for r in self.table
            if ("state_filter" not in q or r["state"] == q["state_filter"])
            and ("project" not in q or r["project"] == q["project"])
        ]
        start = int(q.get("offset", "0"))
        end = start + int(q["limit"]) if "limit" in q else None
        return httpx.Response(
            200, json=match[start:end], headers={"X-Total-Count": str(len(match))}
        )


def client_for(broker: Broker) -> JobdClient:
    c = JobdClient(base_url=BROKER)
    c._client.close()
    c._client = httpx.Client(transport=httpx.MockTransport(broker))
    return c


def get(**query: str) -> tuple[str, str, dict[str, str]]:
    return ("GET", "/jobs", query)


@pytest.fixture
def broker() -> Broker:
    return Broker(FLEET)


@pytest.fixture
def client(broker: Broker) -> JobdClient:
    return client_for(broker)


# --- the default view and an explicit list of states -------------------------


def test_no_state_asks_for_each_active_state_and_merges_them_newest_first(broker, client):
    out = jobd_list(client, {})

    # Two rounds of the same reads: the second agrees with the first, so the
    # first is a consistent view and the reads stop (review of #300).
    assert broker.requests == 2 * [
        get(state_filter="queued", limit="50"),
        get(state_filter="assigned", limit="50"),
        get(state_filter="running", limit="50"),
    ]
    # Fetched as queued [13, 12, 9, 5] then running [11, 7]; the reply is one
    # list, newest first. `assigned` is asked about and has none: it says 0.
    # Nothing was cut, so there is no `truncated` key at all.
    assert out == {
        "jobs": rows(13, 12, 11, 9, 7, 5),
        "counts": {"queued": 4, "assigned": 0, "running": 2},
    }


def test_listed_states_go_to_the_broker_with_the_project_and_limit(broker, client):
    out = jobd_list(client, {"state": ["failed", "queued"], "project": "alpha", "limit": 3})

    assert broker.requests == 2 * [
        get(state_filter="failed", project="alpha", limit="3"),
        get(state_filter="queued", project="alpha", limit="3"),
    ]
    # failed [10, 4] then queued [12, 9, 5], merged newest first, cut to 3;
    # counts are the broker's totals, and 5 - 3 were cut.
    assert out == {
        "jobs": rows(12, 10, 9),
        "counts": {"failed": 2, "queued": 3},
        "truncated": 2,
    }

    # The same call with nothing cut reports no `truncated` (5 jobs, limit 5).
    broker.requests.clear()
    out = jobd_list(client, {"state": ["failed", "queued"], "project": "alpha", "limit": 5})
    assert broker.requests == 2 * [
        get(state_filter="failed", project="alpha", limit="5"),
        get(state_filter="queued", project="alpha", limit="5"),
    ]
    assert out == {"jobs": rows(12, 10, 9, 5, 4), "counts": {"failed": 2, "queued": 3}}


def test_a_row_without_an_id_sorts_after_every_numbered_row():
    """`j.get("id") or 0`: a row the broker sent without an id is the oldest."""
    nameless = job(None, "queued")
    broker = Broker([nameless, job(1, "running")])

    out = jobd_list(client_for(broker), {"state": ["queued", "running"]})

    # Fetched [nameless] then [1]; job 1 (id 1, not 0) comes first.
    assert out == {
        "jobs": [summary(job(1, "running")), summary(nameless)],
        "counts": {"queued": 1, "running": 1},
    }


# --- state=[]: every state --------------------------------------------------


def test_all_states_takes_one_page_then_counts_every_state_with_limit_one(broker, client):
    out = jobd_list(client, {"state": [], "project": "alpha", "limit": 4})

    assert broker.requests == [
        get(project="alpha", limit="4"),
        *(get(state_filter=s, project="alpha", limit="1") for s in ALL_STATES),
    ]
    assert out == {
        "jobs": rows(12, 11, 10, 9),
        "counts": {
            "queued": 3,
            "assigned": 0,
            "running": 2,
            "completed": 2,
            "failed": 2,
            "cancelled": 1,
            "preempted": 0,
            "orphaned": 0,
            "scheduling_timeout": 0,
        },
        "truncated": 6,  # alpha has 10 jobs; 4 are shown
    }


def test_all_states_with_no_project_and_nothing_cut(broker, client):
    out = jobd_list(client, {"state": [], "limit": 13})

    assert broker.requests == [
        get(limit="13"),
        *(get(state_filter=s, limit="1") for s in ALL_STATES),
    ]
    assert out == {
        "jobs": rows(13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1),
        "counts": {
            "queued": 4,
            "assigned": 0,
            "running": 2,
            "completed": 3,
            "failed": 3,
            "cancelled": 1,
            "preempted": 0,
            "orphaned": 0,
            "scheduling_timeout": 0,
        },
    }


# --- limit ------------------------------------------------------------------

_ABSENT = object()


@pytest.mark.parametrize(
    ("given", "sent"),
    [
        (_ABSENT, 50),
        (None, 50),  # will not int(): the default
        ("many", 50),  # will not int(): the default
        ([], 50),  # will not int(): the default
        (7, 7),
        ("9", 9),
        (3.9, 3),
        (1, 1),
        (0, 1),  # clamped up to 1
        (-5, 1),
        (200, 200),
        (201, 200),  # clamped down to 200
        (10_000, 200),
    ],
)
def test_limit_is_parsed_and_clamped_to_1_through_200(given, sent):
    table = [job(i, "queued") for i in range(250, 0, -1)]
    broker = Broker(table)
    args = {"state": ["queued"]}
    if given is not _ABSENT:
        args["limit"] = given

    out = jobd_list(client_for(broker), args)

    assert broker.requests == [get(state_filter="queued", limit=str(sent))]
    assert out == {
        "jobs": [summary(r) for r in table[:sent]],
        "counts": {"queued": 250},
        "truncated": 250 - sent,
    }


# --- the finished_at window -------------------------------------------------


def test_a_window_scans_the_listed_states_of_the_project_and_cuts_to_limit(broker, client):
    args = {
        "state": ["failed", "completed"],
        "project": "alpha",
        "finished_after": iso(3),
        "finished_before": iso(10),
        "limit": 2,
    }
    out = jobd_list(client, args)

    # Two states: one unfiltered pass at the broker's page cap.
    assert broker.requests == [get(project="alpha", limit="1000")]
    # alpha's failed/completed finished in [3h, 10h): 8, 4, 3 (10 is the open end).
    assert out == {
        "jobs": rows(8, 4),
        "counts": {"failed": 1, "completed": 2},
        "window": {"finished_after": iso(3), "finished_before": iso(10)},
        "truncated": 1,
    }

    # One state: the broker filters it.
    broker.requests.clear()
    out = jobd_list(client, {**args, "state": ["failed"]})
    assert broker.requests == [get(state_filter="failed", project="alpha", limit="1000")]
    assert out == {
        "jobs": rows(4),
        "counts": {"failed": 1},
        "window": {"finished_after": iso(3), "finished_before": iso(10)},
    }


def test_a_window_with_no_state_covers_every_terminal_state(broker, client):
    out = jobd_list(client, {"finished_after": iso(2), "finished_before": iso(8)})

    assert broker.requests == [get(limit="1000")]
    # Not the active default: a window is over finished jobs, so every terminal
    # state, each counted, zeroes included. Finished in [2h, 8h): 6, 4, 3, 2.
    assert out == {
        "jobs": rows(6, 4, 3, 2),
        "counts": {
            "cancelled": 1,
            "completed": 1,
            "failed": 2,
            "orphaned": 0,
            "preempted": 0,
            "scheduling_timeout": 0,
        },
        "window": {"finished_after": iso(2), "finished_before": iso(8)},
    }


def test_a_window_open_at_either_end(broker, client):
    out = jobd_list(client, {"finished_after": iso(6), "project": "alpha"})
    assert broker.requests == [get(project="alpha", limit="1000")]
    assert out == {
        "jobs": rows(10, 8, 6),
        "counts": {
            "cancelled": 1,
            "completed": 1,
            "failed": 1,
            "orphaned": 0,
            "preempted": 0,
            "scheduling_timeout": 0,
        },
        "window": {"finished_after": iso(6), "finished_before": None},
    }

    broker.requests.clear()
    out = jobd_list(client, {"finished_before": iso(4), "state": ["completed"]})
    assert broker.requests == [get(state_filter="completed", limit="1000")]
    assert out == {
        "jobs": rows(3, 1),
        "counts": {"completed": 2},
        "window": {"finished_after": None, "finished_before": iso(4)},
    }


def _clock(monkeypatch, start: datetime) -> list:
    """Replace the tools module's `datetime` with one whose now() moves an
    hour on every call and records the zone it was asked for. A window whose
    two ends were each resolved against their own now() comes out an hour off."""
    asked: list = []
    ticks = iter(start + timedelta(hours=k) for k in range(100))

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            asked.append(tz)
            return next(ticks)

    monkeypatch.setattr(tools_mod, "datetime", Clock)
    return asked


def test_both_ends_of_a_relative_window_are_resolved_against_one_utc_now(
    broker, client, monkeypatch
):
    asked = _clock(monkeypatch, T0 + timedelta(hours=12))

    out = jobd_list(client, {"finished_after": "9h", "finished_before": "5h"})

    assert asked == [UTC]  # one now(), in UTC
    # [12h - 9h, 12h - 5h) = [3h, 7h): 6, 4, 3.
    assert out == {
        "jobs": rows(6, 4, 3),
        "counts": {
            "cancelled": 1,
            "completed": 1,
            "failed": 1,
            "orphaned": 0,
            "preempted": 0,
            "scheduling_timeout": 0,
        },
        "window": {"finished_after": iso(3), "finished_before": iso(7)},
    }


def test_an_empty_window_is_refused_with_its_bounds_and_nothing_is_fetched(broker, client):
    for after, before in [(iso(5), iso(5)), (iso(6), iso(5))]:
        with pytest.raises(ArgumentError) as e:
            jobd_list(client, {"finished_after": after, "finished_before": before})
        assert str(e.value) == (
            f"empty window: finished_after {after} is not before finished_before {before}"
        )
        assert e.value.hint == EMPTY_WINDOW_HINT
    assert broker.requests == []

    # Positive control: one second wider is a window, and it is listed.
    out = jobd_list(
        client,
        {"finished_after": iso(5, seconds=-1), "finished_before": iso(5), "state": ["failed"]},
    )
    assert broker.requests == [get(state_filter="failed", limit="1000")]
    assert out == {
        "jobs": [],
        "counts": {"failed": 0},
        "window": {"finished_after": iso(5, seconds=-1), "finished_before": iso(5)},
    }


@pytest.mark.parametrize("name", ["finished_after", "finished_before"])
def test_an_unparseable_bound_is_refused_under_its_own_name(broker, client, name):
    other = "finished_before" if name == "finished_after" else "finished_after"
    good = {"finished_after": iso(3), "finished_before": iso(7)}

    with pytest.raises(ArgumentError) as e:
        jobd_list(client, {**good, name: "last tuesday"})
    assert str(e.value).startswith(f"{name}='last tuesday' is not a timestamp: "), str(e.value)
    assert e.value.hint == UNPARSEABLE_HINT
    assert broker.requests == []

    # Positive control: the same call with that bound parseable is listed.
    out = jobd_list(client, {**good, "state": ["completed"]})
    assert broker.requests == [get(state_filter="completed", limit="1000")]
    assert out == {
        "jobs": rows(3),
        "counts": {"completed": 1},
        "window": {name: good[name], other: good[other]},
    }


# --- the real broker ----------------------------------------------------------


def test_through_the_real_broker_routes(app):
    """`app` is tests/conftest.py's real broker app (this file's `client`
    fixture shadows the TestClient one there, so it is built here)."""
    http = TestClient(app)
    jc = JobdClient(base_url="http://testserver")
    jc._client = http

    def submit(project: str) -> int:
        body = {"cmd": ["true"], "project": project, "cwd": "/tmp"}
        r = http.post("/submit", json=body)
        assert r.status_code == 200, r.text
        return r.json()["id"]

    a1, b1, a2, a3 = (submit(p) for p in ("project-a", "project-b", "project-a", "project-a"))
    assert http.post(f"/jobs/{a2}/cancel").status_code == 200

    out = jobd_list(jc, {"state": ["queued", "cancelled"], "project": "project-a", "limit": 2})
    assert [(j["job_id"], j["state"], j["project"]) for j in out["jobs"]] == [
        (a3, "queued", "project-a"),
        (a2, "cancelled", "project-a"),
    ]
    assert out["counts"] == {"queued": 2, "cancelled": 1}
    assert out["truncated"] == 1

    # No project: every project, newest first.
    out = jobd_list(jc, {"state": [], "limit": 3})
    assert [(j["job_id"], j["project"]) for j in out["jobs"]] == [
        (a3, "project-a"),
        (a2, "project-a"),
        (b1, "project-b"),
    ]
    assert out["counts"] == {
        "queued": 3,
        "assigned": 0,
        "running": 0,
        "completed": 0,
        "failed": 0,
        "cancelled": 1,
        "preempted": 0,
        "orphaned": 0,
        "scheduling_timeout": 0,
    }
    assert out["truncated"] == 1  # a1

    # The window path over the same routes: the cancel finished within the hour.
    out = jobd_list(jc, {"finished_after": "1h", "project": "project-a"})
    assert [(j["job_id"], j["state"]) for j in out["jobs"]] == [(a2, "cancelled")]
    assert out["counts"]["cancelled"] == 1
