"""The with/without-skill benchmark: its rules and the transcript parser.

Every task carries a pass and a fail example; a rule that called everything
right (or wrong) fails ``selfcheck``. The parser must score the last submit
that did not error, so a refused call followed by a fixed one scores the fix.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILLS_AB = ROOT / "benchmarks" / "agent_qa" / "skills_ab"
sys.path.insert(0, str(SKILLS_AB))
sys.path.insert(0, str(SKILLS_AB.parent))

import run_skills  # noqa: E402
from score_skills import check, effective_vram_gb, gpu_requested, selfcheck  # noqa: E402

from jobd.matcher import _vram_request_gb  # noqa: E402
from jobd.models import JobRequires  # noqa: E402

TASKS = json.loads((SKILLS_AB / "tasks.json").read_text())


def test_every_task_rule_passes_its_pass_example_and_fails_its_fail_example():
    selfcheck(TASKS)
    assert len({t["id"] for t in TASKS}) == len(TASKS) == 10
    assert sum(t["kind"] == "control" for t in TASKS) == 2


def test_selfcheck_catches_a_rule_that_passes_everything():
    broken = [dict(TASKS[0], fail_example=TASKS[0]["pass_example"])]
    with pytest.raises(AssertionError, match="fail_example"):
        selfcheck(broken)


@pytest.mark.parametrize(
    ("args", "want"),
    [
        ({"needs": ["cuda-32gb"]}, 32.0),
        ({"gpu": True}, 2.0),
        # Explicit vram_gb beats the profile and the tag, as in the broker: the
        # pilot's cuda-32gb + vram_gb 20 routed to the 32 GB card.
        ({"needs": ["cuda-32gb"], "extra": {"vram_gb": 20, "profile": "gpu-train-large"}}, 20.0),
        ({"needs": ["cuda-32gb"], "extra": {"profile": "gpu-inference"}}, 6.0),
        ({"extra": {"profile": "cpu-heavy"}}, 0.0),
    ],
)
def test_effective_vram_follows_the_broker_order(args, want):
    assert effective_vram_gb(args) == want


def test_a_cuda_tag_counts_only_where_the_broker_counts_it():
    # The broker's matcher reads cuda-Ngb with startswith/endswith, so a tag with
    # a trailing newline asks for no VRAM there; `$` let the scorer read it as N.
    for tag, want in (("cuda-32gb", 32.0), ("cuda-32gb\n", 0.0)):
        assert _vram_request_gb(0, JobRequires(needs=[tag])) == want
        assert effective_vram_gb({"needs": [tag]}) == want
        assert gpu_requested({"needs": [tag]}) is (want > 0)


def _ev(*blocks):
    return [{"type": "assistant" if b["type"] == "tool_use" else "user", "message": {"content": [b]}}
            for b in blocks]  # fmt: skip


def test_final_submit_scores_the_last_call_that_did_not_error():
    t3 = next(t for t in TASKS if t["id"] == "T3-vram-tag")
    bad = {"command": "x", "cwd": "/w", "needs": ["cuda-32gb"], "dry_run": True}
    good = {"command": "x", "cwd": "/w", "gpu": True, "extra": {"vram_gb": 20}, "dry_run": True}
    refused = {"command": "x", "cwd": "/w", "gpu": True, "extra": {"vram_gb": 99}}
    events = _ev(
        {"type": "tool_use", "id": "a", "name": "mcp__jobd__jobd_submit", "input": bad},
        {"type": "tool_result", "tool_use_id": "a", "content": "{}", "is_error": False},
        {"type": "tool_use", "id": "b", "name": "mcp__jobd__jobd_submit", "input": good},
        {"type": "tool_result", "tool_use_id": "b", "content": "{}", "is_error": False},
        {"type": "tool_use", "id": "c", "name": "mcp__jobd__jobd_submit", "input": refused},
        {"type": "tool_result", "tool_use_id": "c", "content": "403", "is_error": True},
    )
    args, n, _ = run_skills.final_submit(events)
    assert (args, n) == (good, 3) and check(t3, args, "")
    # Positive and negative on one parser: without the fix, the bad call is final.
    args2, n2, _ = run_skills.final_submit(events[:2])
    assert (args2, n2) == (bad, 1) and not check(t3, args2, "")
    assert run_skills.final_submit(events[4:]) == (None, 1, None)


def test_only_the_skill_arm_gets_the_skill(tmp_path):
    for arm in run_skills.ARMS:
        work = tmp_path / arm / "cwd"
        work.mkdir(parents=True)
        f = run_skills.flags(arm, work.parent, work, "http://127.0.0.1:1")
        skill = work / ".claude" / "skills" / "submit-jobs" / "SKILL.md"
        assert skill.exists() is (arm == "skill"), arm
        assert f[f.index("--setting-sources") + 1] == "project"
    shipped = run_skills.SKILL_SRC / "SKILL.md"
    assert (tmp_path / "skill/cwd/.claude/skills/submit-jobs/SKILL.md").read_bytes() == (
        shipped.read_bytes()
    )


def test_c1_accepts_unbuffered_python_but_not_another_command():
    # The Opus sweep's three skill-arm C1 runs submitted `python -u`: correct,
    # but the first rule (a literal substring) failed them.
    c1 = next(t for t in TASKS if t["id"] == "C1-plain-cpu")
    ok = {"command": "python -u make_figures.py", "cwd": c1["cwd"]}
    assert check(c1, ok, "")
    assert not check(c1, {**ok, "command": "python make_figures.py > figs.log"}, "")
    assert not check(c1, {**ok, "command": "python other.py"}, "")
