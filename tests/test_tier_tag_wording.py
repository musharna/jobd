"""A cuda-Ngb tag is a VRAM request, and every place a submitter reads says so.

With no vram_gb, the tag becomes a request for N GB free; the matcher keeps a
1 GB margin, so the tag equal to a card's size never fits that card. The MCP
instructions once said only "routing matches against worker tags", and four
tag-only cuda-32gb jobs (Jul-Nov 2026) queued until cancelled. If the rule
changes, this test fails until the wording does too.
"""

from __future__ import annotations

import re

from typer.testing import CliRunner

from job_cli.cli import app
from jobd.matcher import SAFETY_MARGIN_VRAM_GB, vram_request_gb
from jobd.mcp import server
from jobd.mcp.schemas import SUBMIT_INPUT
from jobd.models import JobRequires


def _flat(text: str) -> str:
    return " ".join(re.sub(r"[│╭╮╰╯─]", " ", text).split())


def test_a_tier_tag_is_a_request_and_the_submit_surfaces_say_so() -> None:
    tagged = JobRequires(needs=["cuda-32gb"])
    assert vram_request_gb(0, tagged) == 32.0
    assert vram_request_gb(20, tagged) == 20.0  # control: explicit vram_gb wins
    assert vram_request_gb(0, tagged) > 32.0 - SAFETY_MARGIN_VRAM_GB  # never fits a 32 GB card

    surfaces = {
        "mcp needs": SUBMIT_INPUT["properties"]["needs"]["description"],
        "mcp instructions": server._INSTRUCTIONS,
        "cli --needs": CliRunner().invoke(app, ["submit", "--help"]).output,
    }
    for name, raw in surfaces.items():
        text = _flat(raw)
        assert re.search(r"reserves N GB", text), name
        assert re.search(r"never fits", text), name
