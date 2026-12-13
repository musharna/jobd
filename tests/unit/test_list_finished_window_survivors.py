"""`_list_finished_window`: where the page scan stops, what its refusal says,
and the order of the rows it returns.

The nightly mutation run (#189) left ten of its mutants alive:

- 56, `offset >= total` -> `>`: no test's history was an exact number of
  pages, so a scan that asks for one more, empty, page after the last went
  unseen. A test here counts the requests at exactly one and two full pages.
- 59, 63, 64, 65: the refusal past the page cap was matched on its message
  only; its hint (what the agent is told to do instead) could change freely.
- 78 to 81: the sort key could become a constant, because every fake broker
  returned rows already newest first. The tool's reply is newest first
  whatever order the rows arrive in, and a test here hands it rows out of
  order.

Each refusal is checked beside a call the same function accepts.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from jobd.client import JobdClient
from jobd.mcp import tools
from jobd.mcp.tools import ArgumentError, jobd_list

URL = "http://broker.test"
AFTER = "2026-10-01T00:00:00Z"


def _row(i: int, state: str = "completed") -> dict:
    fin = f"2026-10-02T00:{i % 60:02d}:00+00:00"
    return {
        "id": i,
        "project": "p",
        "state": state,
        "worker": "laptop",
        "exit_code": 0,
        "submitted_at": "2026-09-01T00:00:00+00:00",
        "started_at": fin,
        "finished_at": fin,
    }


def _broker(rows: list[dict]):
    """GET /jobs honouring limit/offset and X-Total-Count, rows in the given order."""

    def reply(request: httpx.Request) -> httpx.Response:
        p = request.url.params
        off = int(p.get("offset", 0))
        page = rows[off : off + int(p["limit"])]
        return httpx.Response(200, json=page, headers={"X-Total-Count": str(len(rows))})

    return respx.get(f"{URL}/jobs").mock(side_effect=reply)


def _offsets(route) -> list[int]:
    return [int(c.request.url.params.get("offset", 0)) for c in route.calls]


@respx.mock
@pytest.mark.parametrize("pages", [1, 2])
def test_a_history_of_whole_pages_stops_at_the_last_one(monkeypatch, pages):
    monkeypatch.setattr(tools, "_WINDOW_PAGE", 3)
    rows = [_row(i) for i in range(3 * pages, 0, -1)]
    route = _broker(rows)
    out = jobd_list(JobdClient(base_url=URL), {"state": ["completed"], "finished_after": AFTER})
    # One request per page, none past the end: offset reached the total.
    assert _offsets(route) == [3 * k for k in range(pages)], _offsets(route)
    assert [j["job_id"] for j in out["jobs"]] == list(range(3 * pages, 0, -1))
    assert out["counts"] == {"completed": 3 * pages}


@respx.mock
def test_a_part_page_at_the_end_is_read_too(monkeypatch):
    # Positive control for the stop: one row past a whole page is fetched.
    monkeypatch.setattr(tools, "_WINDOW_PAGE", 3)
    route = _broker([_row(i) for i in range(4, 0, -1)])
    out = jobd_list(JobdClient(base_url=URL), {"state": ["completed"], "finished_after": AFTER})
    assert _offsets(route) == [0, 3]
    assert out["counts"] == {"completed": 4}


@respx.mock
def test_the_cap_refusal_names_the_way_out_and_a_scan_under_the_cap_succeeds(monkeypatch):
    monkeypatch.setattr(tools, "_WINDOW_PAGE", 3)
    monkeypatch.setattr(tools, "_WINDOW_MAX_PAGES", 2)
    client = JobdClient(base_url=URL)
    args = {"state": ["completed"], "finished_after": AFTER}

    respx.routes.clear()
    _broker([_row(i) for i in range(7, 0, -1)])  # 7 rows: a third page is needed
    with pytest.raises(ArgumentError) as exc:
        jobd_list(client, args)
    assert str(exc.value) == "the finished_at window scan passed 6 jobs"
    assert exc.value.hint == "Narrow it with `project` or a single `state`."

    respx.routes.clear()
    _broker([_row(i) for i in range(6, 0, -1)])  # 6 rows: two pages are enough
    out = jobd_list(client, args)
    assert out["counts"] == {"completed": 6}, out


@respx.mock
def test_rows_come_back_newest_first_whatever_order_they_arrive_in():
    rows = [_row(2), _row(5), _row(1, "failed"), _row(4), _row(3, "failed")]
    _broker(rows)
    out = jobd_list(
        JobdClient(base_url=URL), {"state": ["completed", "failed"], "finished_after": AFTER}
    )
    assert [j["job_id"] for j in out["jobs"]] == [5, 4, 3, 2, 1], out["jobs"]
    assert out["counts"] == {"completed": 3, "failed": 2}

    # With a limit, the newest rows are the ones kept.
    out = jobd_list(
        JobdClient(base_url=URL),
        {"state": ["completed", "failed"], "finished_after": AFTER, "limit": 2},
    )
    assert [j["job_id"] for j in out["jobs"]] == [5, 4], out["jobs"]
    assert out["truncated"] == 3
