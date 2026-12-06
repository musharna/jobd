"""A cuda-Ngb tag is a VRAM request, and every place a submitter reads says so.

With no vram_gb, the tag becomes a request for N GB free; the matcher keeps a
1 GB margin, so the tag equal to a card's size never fits that card. The MCP
instructions once said only "routing matches against worker tags", and four
tag-only cuda-32gb jobs (Jul-Nov 2026) queued until cancelled. If the rule
changes, this test fails until the wording does too.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime

from typer.testing import CliRunner

from job_cli.cli import app
from jobd.matcher import WorkerSnapshot, fits_on_worker
from jobd.mcp import server
from jobd.mcp.schemas import SUBMIT_INPUT
from jobd.models import JobRequires


@dataclass
class _Job:
    vram_gb: float
    requires: JobRequires
    id: int = 1
    priority: int = 50
    submitted_at: datetime = datetime(2026, 12, 6, tzinfo=UTC)
    host_pin: str = "any"
    ram_gb: float = 1.0
    cpus: int = 1


def _card32(free_vram_gb: float) -> WorkerSnapshot:
    """A worker whose card is of class 32 GB, with this much VRAM free."""
    return WorkerSnapshot(
        host="desktop", host_aliases=["any", "any-gpu"], free_vram_gb=free_vram_gb,
        unregistered_vram_gb=0.0, free_ram_gb=28.0, idle_cpus=10, arch="x86_64",
        os="linux", gpu=True,
        tags=["cuda", "cuda-8gb", "cuda-12gb", "cuda-16gb", "cuda-24gb", "cuda-32gb"],
    )  # fmt: skip


def _flat(text: str) -> str:
    return " ".join(re.sub(r"[│╭╮╰╯─]", " ", text).split())


def test_a_tier_tag_is_a_request_and_the_submit_surfaces_say_so() -> None:
    tagged = JobRequires(needs=["cuda-32gb"])
    idle = _card32(free_vram_gb=32.0)  # more than a real 32 GB card ever reports free
    assert not fits_on_worker(_Job(vram_gb=0, requires=tagged), idle)
    # Controls: the same tag fits once vram_gb is set, and fits a card with room to spare.
    assert fits_on_worker(_Job(vram_gb=20, requires=tagged), idle)
    assert fits_on_worker(_Job(vram_gb=0, requires=tagged), _card32(free_vram_gb=33.5))

    surfaces = {
        "mcp needs": SUBMIT_INPUT["properties"]["needs"]["description"],
        "mcp instructions": server._INSTRUCTIONS,
        "cli --needs": CliRunner().invoke(app, ["submit", "--help"]).output,
    }
    for name, raw in surfaces.items():
        text = _flat(raw)
        assert re.search(r"reserves N GB", text), name
        assert re.search(r"never fits", text), name
