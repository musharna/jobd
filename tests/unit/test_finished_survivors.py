"""`_finished`: a row's finished_at as an aware UTC instant, whatever its spelling.

The finished_at window of `jobd_list` compares each row's finished_at against
aware UTC bounds. Every window test fed rows spelled the way the current
broker writes them (`+00:00`), so the nightly mutation run (#189) left five
mutants of the reader alive: a `Z` suffix rewritten to garbage (14), a naive
value left naive or given no zone (15, 17, 18), and an offset other than UTC
overwritten with UTC instead of kept (16). Each test below compares the exact
instant and its offset, and the window test puts rows on both sides of a bound
in each spelling. The last test drives the in-process broker, as a positive
control that the spelling it really sends goes through the same path.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import httpx
import respx
from fastapi.testclient import TestClient

from jobd.client import JobdClient
from jobd.mcp.tools import _finished, jobd_list

URL = "http://broker.test"
NOON = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)


def test_each_spelling_reads_as_the_instant_it_names():
    z = _finished({"finished_at": "2026-10-01T12:00:00Z"})
    assert z == NOON and z.utcoffset() == timedelta(0), z

    naive = _finished({"finished_at": "2026-10-01T12:00:00"})
    assert naive == NOON, naive  # a naive value is UTC, the zone the broker writes
    assert naive.tzinfo is UTC, naive.tzinfo

    # An explicit offset is kept, not overwritten: 12:00+02:00 is 10:00 UTC.
    plus2 = _finished({"finished_at": "2026-10-01T12:00:00+02:00"})
    assert plus2 == datetime(2026, 10, 1, 10, 0, tzinfo=UTC), plus2
    assert plus2.utcoffset() == timedelta(hours=2), plus2

    # Positive control: the broker's own spelling, and the rows with no finish.
    assert _finished({"finished_at": "2026-10-01T12:00:00+00:00"}) == NOON
    assert _finished({"finished_at": None}) is None
    assert _finished({"finished_at": ""}) is None
    assert _finished({}) is None


def _row(i: int, finished_at: str) -> dict:
    return {
        "id": i,
        "project": "p",
        "state": "completed",
        "worker": "laptop",
        "exit_code": 0,
        "submitted_at": "2026-09-01T00:00:00+00:00",
        # Spelled like finished_at, as a broker writes one row: the duration
        # it shows is computed from the two.
        "started_at": finished_at,
        "finished_at": finished_at,
    }


@respx.mock
def test_the_window_compares_every_spelling_as_an_instant():
    rows = [
        _row(6, "2026-10-01T12:00:00Z"),  # exactly the start: in
        _row(5, "2026-10-01T11:59:59Z"),  # one second before: out
        _row(4, "2026-10-01T12:00:00"),  # naive, exactly the start: in
        _row(3, "2026-10-01T11:59:59"),  # naive, one second before: out
        _row(2, "2026-10-01T14:00:00+02:00"),  # 12:00 UTC: in
        _row(1, "2026-10-01T13:59:59+02:00"),  # 11:59:59 UTC: out (13:59:59 read as UTC is in)
    ]
    respx.get(f"{URL}/jobs").mock(
        return_value=httpx.Response(200, json=rows, headers={"X-Total-Count": str(len(rows))})
    )
    out = jobd_list(
        JobdClient(base_url=URL),
        {"state": ["completed"], "finished_after": "2026-10-01T12:00:00Z"},
    )
    assert [j["job_id"] for j in out["jobs"]] == [6, 4, 2], out["jobs"]
    assert out["counts"] == {"completed": 3}, out["counts"]


def test_the_real_broker_spelling_goes_through_the_window(app):
    jc = JobdClient(base_url="http://testserver")
    jc._client = TestClient(app)
    tc = jc._client
    job = tc.post("/submit", json={"cmd": ["true"], "project": "p", "cwd": "/tmp"}).json()["id"]
    assert tc.post(f"/jobs/{job}/cancel").status_code == 200
    fin = datetime.fromisoformat(tc.get(f"/jobs/{job}").json()["finished_at"])
    assert fin.utcoffset() == timedelta(0), fin  # what the broker writes today

    inside = jobd_list(jc, {"state": ["cancelled"], "finished_after": "1h"})
    assert [j["job_id"] for j in inside["jobs"]] == [job], inside
    assert inside["counts"] == {"cancelled": 1}, inside
    # Ends an hour ago: the job finished after it, so it is not counted.
    before = jobd_list(jc, {"state": ["cancelled"], "finished_before": "1h"})
    assert before["jobs"] == [] and before["counts"] == {"cancelled": 0}, before
    # The same instant written with another offset still reads as that instant.
    assert (
        _finished({"finished_at": fin.astimezone(timezone(timedelta(hours=-5))).isoformat()}) == fin
    )
