"""Correctness of `jobd.mcp.schemas`: values the schemas accepted that the tool
behind them could not handle.

Each schema is enforced by `server._validate_arguments` before a tool runs, so a
value the schema lets through is a value the tool must answer correctly. These
tests drive the real validator and, where the consequence lives elsewhere, the
real tool (against a respx-mocked broker honouring GET /jobs's contract) or the
real matcher.
"""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest
import respx

from jobd.client import JobdClient
from jobd.matcher import WorkerSnapshot, fits_on_worker
from jobd.mcp.server import InvalidArguments, _validate_arguments, build_server
from jobd.mcp.tools import _build_submit_payload
from jobd.mcp.translate import xlate_submit_payload
from jobd.models import JobRequires

BROKER = "http://broker.test"


def _queued_rows() -> list[dict]:
    return [
        {
            "id": i,
            "project": "p",
            "state": "queued" if i % 2 else "running",
            "submitted_at": "2026-10-01T00:00:00+00:00",
        }
        for i in (4, 3, 2, 1)
    ]


def _mock_jobs(rows: list[dict]) -> None:
    def responder(request: httpx.Request) -> httpx.Response:
        p = request.url.params
        out = [r for r in rows if not p.get("state_filter") or r["state"] == p["state_filter"]]
        total = len(out)
        if p.get("limit"):
            out = out[: int(p["limit"])]
        return httpx.Response(200, json=out, headers={"X-Total-Count": str(total)})

    respx.get(f"{BROKER}/jobs").mock(side_effect=responder)


@respx.mock
def test_a_repeated_state_is_refused_instead_of_listing_every_job_twice():
    # jobd_list issues one request per requested state and concatenates the
    # pages, so state=["queued","queued"] returned each queued job twice while
    # `counts` said there were half as many and no `truncated` flagged it.
    _mock_jobs(_queued_rows())
    dispatch = build_server(JobdClient(base_url=BROKER))._jobd_dispatch

    with pytest.raises(InvalidArguments, match="non-unique"):
        dispatch("jobd_list", {"state": ["queued", "queued"]})
    with pytest.raises(InvalidArguments, match="non-unique"):
        dispatch("jobd_list", {"state": ["running", "queued", "running"]})

    # Positive control: distinct states still list every job exactly once.
    out = dispatch("jobd_list", {"state": ["queued", "running"]})
    ids = [j["job_id"] for j in out["jobs"]]
    assert ids == [4, 3, 2, 1]
    assert out["counts"] == {"queued": 2, "running": 2}
    assert "truncated" not in out
    # ... and [] (every state) and the omitted default are unaffected.
    assert dispatch("jobd_list", {"state": []})["counts"]["queued"] == 2
    assert [j["job_id"] for j in dispatch("jobd_list", {})["jobs"]] == [4, 3, 2, 1]


def _worker() -> WorkerSnapshot:
    # Aliases as job_worker._configured_aliases builds them: it drops blank names.
    return WorkerSnapshot(
        host="laptop",
        host_aliases=["any", "any-gpu"],
        free_vram_gb=20.0,
        unregistered_vram_gb=0.0,
        free_ram_gb=28.0,
        idle_cpus=8,
        arch="x86_64",
        os="linux",
        gpu=True,
        tags=["python3", "cuda"],
    )


class _Job:
    def __init__(self, body: dict) -> None:
        self.id = 1
        self.priority = 50
        self.submitted_at = datetime(2026, 10, 1, tzinfo=UTC)
        self.host_pin = body["host_pin"]
        self.vram_gb = 0.0
        self.ram_gb = 0.0
        self.cpus = 1
        req = body.get("requires")
        self.requires = JobRequires(**req) if req is not None else None


def _submit(**kw) -> dict:
    return {"command": "true", "project": "p", "cwd": "/home/u", **kw}


def _broker_body(args: dict) -> dict:
    _validate_arguments("jobd_submit", args)
    return xlate_submit_payload(_build_submit_payload(args))


@pytest.mark.parametrize(
    "bad",
    # Blank, and padded: the pin is compared by exact equality with a worker's
    # host or alias, which are never padded (aliases are stripped at the worker;
    # a hostname holds no whitespace). Python's `$` also matches before a final
    # newline, so "laptop\n" is its own case.
    ["", " ", "\t", "\n", "\u00a0", " laptop", "laptop ", "laptop\n", "\tlaptop", "laptop\u3000"],
)
def test_a_blank_or_padded_host_pin_is_refused_instead_of_queueing_a_job_no_worker_can_take(bad):
    # `host` is forwarded verbatim as host_pin. A pin no worker's host or alias
    # equals matched nothing and the job sat QUEUED forever (and, being != "any",
    # it also overrode the project's default pin).
    with pytest.raises(InvalidArguments, match=r"host: .* does not match"):
        _validate_arguments("jobd_submit", _submit(host=bad))
    assert not fits_on_worker(_Job({"host_pin": bad}), _worker())

    # Positive control: a real pin, and no pin, still validate and route.
    pinned = _broker_body(_submit(host="laptop"))
    assert pinned["host_pin"] == "laptop"
    assert fits_on_worker(_Job(pinned), _worker())
    for name in ("l", "any-gpu", "my laptop"):  # one character; inner space is not padding
        assert _broker_body(_submit(host=name))["host_pin"] == name
    unpinned = _broker_body(_submit())
    assert unpinned["host_pin"] == "any"
    assert fits_on_worker(_Job(unpinned), _worker())


@pytest.mark.parametrize(
    "bad", ["", " ", "\t", "\u3000", "python3 ", " cuda", "cuda\n", "\u00a0cuda"]
)
def test_a_blank_or_padded_needs_tag_is_refused_instead_of_queueing_a_job_no_worker_can_take(bad):
    # A `needs` entry becomes requires.needs and must equal one of the worker's
    # tags; no worker advertises a blank or padded tag (JOBD_WORKER_TAGS is
    # stripped at the worker), so the job never dispatched.
    with pytest.raises(InvalidArguments, match=r"needs/1: .* does not match"):
        _validate_arguments("jobd_submit", _submit(needs=["python3", bad]))
    assert not fits_on_worker(_Job({"host_pin": "any", "requires": {"needs": [bad]}}), _worker())

    # Positive control: real tags (and an empty list) still validate and route.
    body = _broker_body(_submit(needs=["python3", "cuda"]))
    assert body["requires"]["needs"] == ["python3", "cuda"]
    assert fits_on_worker(_Job(body), _worker())
    assert "requires" not in _broker_body(_submit(needs=[]))
