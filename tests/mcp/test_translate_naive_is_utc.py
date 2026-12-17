"""A timestamp with no UTC offset is read as UTC by `_parse_iso`, as everywhere else.

`_parse_iso` returned a NAIVE datetime for an offset-less timestamp and an
AWARE one for a timestamp with an offset. When one job row carried one of each
(a naive `started_at` beside the broker's `+00:00` `finished_at`),
`xlate_job_info` raised `TypeError: can't subtract offset-naive and
offset-aware datetimes`. `wrap_jobs` translates a whole page with it, so that
one row made `jobd_list` fail as an internal error for every row on the page.

Every other reader of a broker timestamp already treats an offset-less value as
UTC: `models._as_utc_iso` (the broker's own serializer), `tools._finished`
(which reads the very same `finished_at` of the very same rows a step earlier
in `jobd_list`'s window path) and `tools.parse_when`. The #189 fix closed the
date-only `Z` form of this crash; the offset-less forms were the rest of it.

Each refusal-shaped case runs beside the all-aware path the broker writes.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime

import pytest
import respx
from httpx import Response
from mcp.client import Client

from jobd.client import JobdClient
from jobd.mcp.server import build_server
from jobd.mcp.translate import _parse_iso, wrap_jobs, xlate_job_info

AWARE_START = "2026-04-26T00:00:00+00:00"
AWARE_END = "2026-04-26T00:00:30+00:00"


@pytest.mark.parametrize(
    ("started", "finished"),
    [
        (AWARE_START, AWARE_END),  # positive control: what the broker writes
        ("2026-04-26T00:00:00", AWARE_END),  # naive start, aware end
        (AWARE_START, "2026-04-26T00:00:30"),  # aware start, naive end
        ("2026-04-26T00:00:00", "2026-04-26T00:00:30"),  # both naive
        ("2026-04-26", AWARE_END),  # date-only, no suffix: UTC midnight
        ("2026-04-26T00:00:00", "2026-04-26T00:00:30Z"),  # naive beside a Z
    ],
)
def test_an_offsetless_timestamp_gives_the_utc_duration_not_a_typeerror(started, finished):
    out = xlate_job_info(
        {"id": 1, "state": "completed", "started_at": started, "finished_at": finished}
    )
    assert out["duration_s"] == 30.0


def test_an_offsetless_timestamp_parses_as_aware_utc():
    # Positive control: an explicit offset is kept as given.
    assert _parse_iso(AWARE_START) == datetime(2026, 4, 26, tzinfo=UTC)
    parsed = _parse_iso("2026-04-26T00:00:00")
    assert parsed == datetime(2026, 4, 26, tzinfo=UTC)
    assert parsed.tzinfo is not None
    # The UTC reading, not the local one: 02:00 naive is 02:00Z, so it sits
    # exactly two hours after midnight UTC whatever zone the host is in.
    assert _parse_iso("2026-04-26T02:00:00") - _parse_iso(AWARE_START) == (
        datetime(2026, 4, 26, 2, tzinfo=UTC) - datetime(2026, 4, 26, tzinfo=UTC)
    )


def test_one_mixed_row_does_not_break_the_page():
    rows = [
        {"id": 3, "state": "completed", "started_at": AWARE_START, "finished_at": AWARE_END},
        {"id": 2, "state": "failed", "started_at": "2026-04-26T00:00:00", "finished_at": AWARE_END},
        {"id": 1, "state": "completed", "started_at": AWARE_START, "finished_at": None},
    ]
    out = wrap_jobs(rows)
    assert [j["job_id"] for j in out["jobs"]] == [3, 2, 1]
    assert [j["duration_s"] for j in out["jobs"]] == [30.0, 30.0, None]
    assert out["counts"] == {"completed": 2, "failed": 1}


def _call_list(args: dict) -> tuple[bool, dict]:
    server = build_server(client=JobdClient(base_url="http://broker.test"))

    async def go():
        async with Client(server) as cl:
            return await cl.call_tool("jobd_list", args)

    r = asyncio.run(go())
    return r.is_error, json.loads(r.content[0].text)


@respx.mock
def test_jobd_list_over_the_protocol_lists_a_page_holding_a_mixed_row():
    """The real server, client and dispatch; only the broker's HTTP reply is canned."""
    good = {"id": 2, "state": "completed", "project": "p", "worker": "w",
            "submitted_at": AWARE_START, "started_at": AWARE_START, "finished_at": AWARE_END,
            "exit_code": 0}  # fmt: skip
    mixed = {**good, "id": 1, "started_at": "2026-04-26T00:00:00"}
    respx.get("http://broker.test/jobs").mock(
        return_value=Response(200, json=[good, mixed], headers={"X-Total-Count": "2"})
    )
    is_err, body = _call_list({"state": ["completed"]})
    assert not is_err, body
    assert [(j["job_id"], j["duration_s"]) for j in body["jobs"]] == [(2, 30.0), (1, 30.0)]
    assert body["counts"] == {"completed": 2}
