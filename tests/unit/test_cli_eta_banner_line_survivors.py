"""`_eta_banner_line`: the one line `job submit` prints after a submit.

The nightly mutation run (#189) left 13 of its mutants alive: its tests read a
substring of the history banner, so the cold-start and ctest wording, which
half of `basis` is the count (`split("=", 1)`), the clipped suffix, and the
None returned for each basis without the figures it needs were each observed by
nothing. Every case compares the whole line, and each None sits beside the
same basis with its figures, which renders.
"""

from __future__ import annotations

import pytest

from job_cli.cli import _eta_banner_line


@pytest.mark.parametrize(
    ("job", "line"),
    [
        (
            {"eta_basis": "history-N=7", "eta_p50_s": 125, "eta_p90_s": 4000},
            "Estimated wall p50 2m, p90 1h06m (n=7 prior runs)",
        ),
        (
            {"eta_basis": "history-N=12", "eta_p50_s": 0, "eta_p90_s": 0},
            "Estimated wall p50 0s, p90 0s (n=12 prior runs)",
        ),
        (
            {"eta_basis": "history-N=5", "eta_p50_s": 30, "eta_p90_s": 90, "eta_clipped": True},
            "Estimated wall p50 30s, p90 1m (n=5 prior runs) ⚠ history max-wall-clipped",
        ),
        (
            {"eta_basis": "history-N=5", "eta_p50_s": 30, "eta_p90_s": 90, "eta_clipped": False},
            "Estimated wall p50 30s, p90 1m (n=5 prior runs)",
        ),
        # Only the first `=` splits: what follows it is the count as sent.
        (
            {"eta_basis": "history-N=3=x", "eta_p50_s": 1, "eta_p90_s": 2},
            "Estimated wall p50 1s, p90 2s (n=3=x prior runs)",
        ),
        ({"eta_basis": "insufficient-history-N=2"}, "ColdStart: insufficient history (n=2)"),
        ({"eta_basis": "insufficient-history-N=0=1"}, "ColdStart: insufficient history (n=0=1)"),
        (
            {"eta_basis": "ctest-cost-K=41", "eta_p50_s": 7200},
            "Estimated wall ~2h00m (ctest cost-data, k=41 tests)",
        ),
        (
            {"eta_basis": "ctest-cost-K=4=2", "eta_p50_s": 0},
            "Estimated wall ~0s (ctest cost-data, k=4=2 tests)",
        ),
    ],
)
def test_each_basis_renders_its_line(job: dict, line: str) -> None:
    assert _eta_banner_line(job) == line


@pytest.mark.parametrize(
    "job",
    [
        {},
        {"eta_basis": None, "eta_p50_s": 10, "eta_p90_s": 20},
        {"eta_basis": "", "eta_p50_s": 10, "eta_p90_s": 20},
        {"eta_basis": "history-N=7", "eta_p50_s": None, "eta_p90_s": 20},
        {"eta_basis": "history-N=7", "eta_p50_s": 10, "eta_p90_s": None},
        {"eta_basis": "history-N=7"},
        {"eta_basis": "ctest-cost-K=4", "eta_p50_s": None},
        {"eta_basis": "ctest-cost-K=4"},
        # A basis this CLI does not know is not guessed at.
        {"eta_basis": "model-v2", "eta_p50_s": 10, "eta_p90_s": 20},
        # A prefix must start the basis, not appear in it.
        {"eta_basis": "x-history-N=7", "eta_p50_s": 10, "eta_p90_s": 20},
        {"eta_basis": "HISTORY-N=7", "eta_p50_s": 10, "eta_p90_s": 20},
        {"eta_basis": "x-insufficient-history-N=7"},
        {"eta_basis": "x-ctest-cost-K=4", "eta_p50_s": 10},
    ],
)
def test_no_line_without_a_known_basis_and_its_figures(job: dict) -> None:
    assert _eta_banner_line(job) is None
    # The positive control: the history basis with both figures does render.
    assert _eta_banner_line({"eta_basis": "history-N=1", "eta_p50_s": 1, "eta_p90_s": 1}) == (
        "Estimated wall p50 1s, p90 1s (n=1 prior runs)"
    )
