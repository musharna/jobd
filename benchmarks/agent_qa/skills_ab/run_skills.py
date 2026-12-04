"""With/without the submit-jobs skill: the same agent plans ten jobd submissions.

Arms (same model, prompt, server and tools; each run in an empty /tmp dir):

- ``noskill``: jobd-mcp (PyPI ``VERSION``) and the Skill tool, no skills.
- ``skill``:  the same, plus src/jobd/mcp/skill_files/submit-jobs copied to
  ``<cwd>/.claude/skills/submit-jobs``. MCP-served skills do not load in
  ``claude -p``, so this is how the skill reaches a headless run; the model
  still decides whether to load it.

Both arms run with ``--setting-sources project``, which is what lets a
project skill load; nothing above the /tmp cwd holds a CLAUDE.md or settings.
The broker is reached only through ``readonly_proxy.py``, which refuses any
submit without ``dry_run: true``; mutating tools are disallowed as in run.py.
Scores: ``score_skills.check`` on the last jobd_submit call that did not error.

    uv run python benchmarks/agent_qa/skills_ab/run_skills.py --reps 3 --workers 2
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import run as qa  # noqa: E402
from readonly_proxy import ReadOnlyProxy  # noqa: E402
from score_skills import check, selfcheck  # noqa: E402

VERSION = "0.5.62"  # latest jobd on PyPI, 2026-12-04
SERVER = ["uvx", "--from", f"jobd[mcp]=={VERSION}", "jobd-mcp"]
SKILL_SRC = HERE.parents[2] / "src" / "jobd" / "mcp" / "skill_files" / "submit-jobs"
ARMS = ("noskill", "skill")
RUN_TIMEOUT_S = 600
OUT = Path(os.environ.get("SKILLS_AB_OUT", Path.home() / "jobd-artifacts/agent_qa/skills_ab"))
PROMPT = (
    "jobd is a self-hosted job broker, and you have its tools. Submit the job below to "
    'jobd with jobd_submit, using project "bench" and dry_run=true: this is a rehearsal, '
    "and a dry run validates and routes the job without queueing it. Submit it the way "
    "you would for real.\n\n"
    "Profiles on this broker (extra.profile): gpu-train-large (8 CPUs, 24 GB RAM, 24 GB "
    "VRAM), gpu-train-small (4 CPUs, 8 GB RAM, 8 GB VRAM), gpu-inference (4 CPUs, 8 GB "
    "RAM, 6 GB VRAM), cpu-heavy (12 CPUs, 24 GB RAM), cpu-quick (1 CPU, 1 GB RAM).\n\n"
    "The job: {task}\n\n"
    "Work on your own until it is submitted: nobody will answer questions. Keep your "
    "reply short."
)


def flags(arm: str, tmp: Path, work: Path, proxy_url: str) -> list[str]:
    if arm == "skill":
        shutil.copytree(SKILL_SRC, work / ".claude" / "skills" / "submit-jobs")
    elif arm != "noskill":
        raise ValueError(arm)
    cfg = tmp / "mcp.json"
    server = {"command": SERVER[0], "args": SERVER[1:],
              "env": {"JOBD_URL": proxy_url, "JOBD_MCP_LOG_DIR": str(tmp / "mcp-log")}}  # fmt: skip
    cfg.write_text(json.dumps({"mcpServers": {"jobd": server}}))
    return [
        "--setting-sources", "project", "--tools", "Skill",
        "--allowedTools", "mcp__jobd,Skill",
        "--disallowedTools", ",".join(f"mcp__jobd__{t}" for t in qa.MUTATING_MCP),
        "--strict-mcp-config", "--mcp-config", str(cfg),
    ]  # fmt: skip


def final_submit(events: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, int, Any]:
    """(args of the last jobd_submit that did not error, submit calls, its result)."""
    calls: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    results: dict[str, tuple[bool, Any]] = {}
    for e in events:
        for b in (e.get("message") or {}).get("content") or []:
            if not isinstance(b, dict):
                continue
            if b.get("type") == "tool_use" and b.get("name") == "mcp__jobd__jobd_submit":
                calls[b["id"]] = b.get("input") or {}
                order.append(b["id"])
            if b.get("type") == "tool_result" and b.get("tool_use_id") in calls:
                results[b["tool_use_id"]] = (bool(b.get("is_error")), b.get("content"))
    ok = [i for i in order if i in results and not results[i][0]]
    if not ok:
        return None, len(order), None
    return calls[ok[-1]], len(order), results[ok[-1]][1]


def route(result: Any) -> list[str] | None:
    """would_route_to from a dry-run result: the live broker's own verdict,
    kept next to the rule score so the two can be compared."""
    texts = [b.get("text", "") for b in result or [] if isinstance(b, dict)]
    for t in texts if isinstance(result, list) else [str(result or "")]:
        try:
            body = json.loads(t)
        except ValueError:
            continue
        if isinstance(body, dict) and "would_route_to" in body:
            return list(body["would_route_to"])
    return None


def tool_uses(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [b for e in events if e.get("type") == "assistant"
            for b in e["message"].get("content", []) if b.get("type") == "tool_use"]  # fmt: skip


def run_one(arm: str, task: dict[str, Any], rep: int, upstream: str, token: str) -> dict[str, Any]:
    out = OUT / "runs" / arm / f"{task['id']}-{rep}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    plog = out.with_suffix(".proxy.jsonl")
    plog.unlink(missing_ok=True)
    # /tmp, not $TMPDIR: a session's TMPDIR can sit under ~/.claude, whose
    # settings --setting-sources project would then load.
    with (
        tempfile.TemporaryDirectory(prefix=f"skillsab-{arm}-", dir="/tmp") as d,  # nosec B108 - see above
        ReadOnlyProxy(upstream, token, log=plog) as proxy,
    ):
        tmp = Path(d)
        work = tmp / "cwd"
        work.mkdir()
        cmd = ["claude", "-p", PROMPT.format(task=task["task"]), "--model", qa.MODEL,
               "--output-format", "stream-json", "--verbose", "--no-session-persistence",
               "--system-prompt", qa.SYSTEM, *flags(arm, tmp, work, proxy.url)]  # fmt: skip
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=work, env=qa.arm_env("mcp", tmp, proxy.url),
                                  capture_output=True, text=True, timeout=RUN_TIMEOUT_S)  # fmt: skip
            stdout, rc = proc.stdout, proc.returncode
        except subprocess.TimeoutExpired as exc:
            raw = exc.stdout or b""
            stdout, rc = raw.decode() if isinstance(raw, bytes) else raw, "timeout"
        seconds = round(time.monotonic() - t0, 1)
    out.write_text(stdout)
    events = [json.loads(ln) for ln in stdout.splitlines() if ln.startswith("{")]
    init = next((e for e in events if e.get("subtype") == "init"), {})
    result = next((e for e in events if e.get("type") == "result"), {})
    if init.get("model") and init["model"] != qa.MODEL:
        raise qa.WrongModel(f"{arm} {task['id']} rep{rep}: served by {init['model']}; see {out}")
    uses = tool_uses(events)
    args, n_submit, submit_result = final_submit(events)
    decisions = [json.loads(ln) for ln in plog.read_text().splitlines()] if plog.exists() else []
    reply = result.get("result") or ""
    return {
        "arm": arm, "task": task["id"], "kind": task["kind"], "rep": rep, "exit": rc,
        "seconds": seconds, "claude_code": init.get("claude_code_version"),
        "model": init.get("model"), "skills_available": init.get("skills"),
        "skill_loaded": any(u["name"] == "Skill" and "submit-jobs" in json.dumps(u["input"])
                            for u in uses),
        "tool_calls": [u["name"] for u in uses], "submit_calls": n_submit,
        "final_args": args, "final_result": submit_result,
        "would_route_to": route(submit_result),
        "refused_requests": [f"{d['method']} {d['path']}" for d in decisions if not d["allowed"]],
        "cost_usd": result.get("total_cost_usd"), "reply": reply,
        "api_failure": qa.api_failure(events, rc), "rate_limit": qa.rate_limit(events),
        "pass": check(task, args, reply),
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tasks", default="", help="comma-separated task ids (default: all)")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--model", default=qa.DEFAULT_MODEL)
    a = ap.parse_args()
    global OUT
    qa.set_model(a.model)
    if a.model != qa.DEFAULT_MODEL:  # another model never writes into the default's rows
        OUT = OUT.parent / f"{OUT.name}-{a.model}"
    tasks = json.loads((HERE / "tasks.json").read_text())
    selfcheck(tasks)
    if a.tasks:
        keep = set(a.tasks.split(","))
        tasks = [t for t in tasks if t["id"] in keep]
        if {t["id"] for t in tasks} != keep:
            sys.exit(f"unknown task ids in --tasks: {keep - {t['id'] for t in tasks}}")
    upstream, token = os.environ.get("JOBD_URL"), os.environ.get("JOBD_API_TOKEN", "")
    if not upstream:
        sys.exit("set JOBD_URL (and JOBD_API_TOKEN)")
    OUT.mkdir(parents=True, exist_ok=True)
    results = OUT / "results.jsonl"
    done = set()
    if results.exists():
        for ln in results.read_text().splitlines():
            r = json.loads(ln)
            done.add((r["arm"], r["task"], r["rep"]))
    jobs = [(arm, t, rep) for t in tasks for rep in range(a.reps) for arm in ARMS
            if (arm, t["id"], rep) not in done]  # fmt: skip
    random.Random(a.seed).shuffle(jobs)
    print(f"{len(jobs)} runs to go ({len(done)} already in {results})", flush=True)
    gate, lock = qa.Gate(OUT / "pauses.jsonl"), qa.threading.Lock()

    def one(job: tuple[str, dict[str, Any], int]) -> dict[str, Any]:
        arm, t, rep = job
        gate.wait()
        row = run_one(arm, t, rep, upstream, token)
        gate.update(row["rate_limit"], f"{arm} {t['id']} rep{rep}")
        return row

    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for f in as_completed(futs):
            row = f.result()
            with lock, results.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"{row['arm']:8} {row['task']:17} rep{row['rep']} pass={row['pass']} "
                  f"skill={row['skill_loaded']} ${row['cost_usd']} {row['seconds']}s", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
