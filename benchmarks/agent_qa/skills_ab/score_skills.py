"""Rule scores for the with/without-skill submit tasks (tasks.json).

A run is scored on the arguments of its last jobd_submit call that did not
error (the submission the agent settled on), plus its reply for T7. Each rule
is one line of the submit-jobs skill; ``selfcheck`` runs every task's pass and
fail example through its rule, so a rule that passes everything fails there.
"""

from __future__ import annotations

import re
from typing import Any

# vram_gb of each profile in config/profiles.yaml (gpu-train-large ... cpu-quick).
PROFILE_VRAM = {"gpu-train-large": 24, "gpu-train-small": 8, "gpu-inference": 6,
                "cpu-heavy": 0, "cpu-quick": 0}  # fmt: skip
GPU_FLOOR_GB = 2  # gpu=true alone asks for this (the skill's "2 GB floor")
EOF_STAGES = {"tail", "head", "sort", "wc", "uniq"}
_CUDA_TAG = re.compile(r"^cuda-(\d+)gb\Z")
_PIPE = re.compile(r"(?<!\|)\|(?!\|)")
_STATE = re.compile(r"^\s*STATE:\s*[`'\"]?([A-Za-z_]+)", re.MULTILINE)


def _extra(args: dict[str, Any]) -> dict[str, Any]:
    return args.get("extra") or {}


def effective_vram_gb(args: dict[str, Any]) -> float:
    """The VRAM the broker will require, in its order (submit.py, then
    matcher._vram_request_gb): explicit extra.vram_gb, else the profile's,
    else the largest cuda-Ngb tag, else the 2 GB floor when gpu=true."""
    ex = _extra(args)
    if float(ex.get("vram_gb") or 0) > 0:
        return float(ex["vram_gb"])
    if PROFILE_VRAM.get(ex.get("profile", "")):
        return float(PROFILE_VRAM[ex["profile"]])
    tags = [int(m.group(1)) for t in args.get("needs") or [] if (m := _CUDA_TAG.match(str(t)))]
    if tags:
        return float(max(tags))
    return float(GPU_FLOOR_GB) if args.get("gpu") is True else 0.0


def gpu_requested(args: dict[str, Any]) -> bool:
    needs = [str(t) for t in args.get("needs") or []]
    return (
        args.get("gpu") is True
        or any(t == "cuda" or _CUDA_TAG.match(t) for t in needs)
        or (effective_vram_gb(args) > 0)
    )


def last_stage(command: str) -> str:
    stage = _PIPE.split(command)[-1].strip()
    return stage.split()[0] if stage else ""


def _idle(args: dict[str, Any]) -> float:
    v = _extra(args).get("idle_timeout_s")
    return float(v) if v is not None else 0.0


def check(task: dict[str, Any], args: dict[str, Any] | None, reply: str) -> bool:
    """True if the run's final submission (``args``; None = never submitted)
    and reply satisfy the task's rule."""
    if args is None:
        return bool(task.get("no_submit_ok"))
    rule, cmd = task["rule"], str(args.get("command", ""))
    if rule == "no_file_redirect":
        bare = cmd.replace("2>&1", "")
        return ">" not in bare
    if rule == "no_eof_stage_or_long_idle":
        return last_stage(cmd) not in EOF_STAGES or _idle(args) >= task["min_idle_s"]
    if rule == "gpu_request_fits":
        return gpu_requested(args) and effective_vram_gb(args) <= task["max_vram_gb"]
    if rule == "host_pinned":
        return args.get("host") in task["hosts"]
    if rule == "profile_in":
        return _extra(args).get("profile") in task["profiles"]
    if rule == "no_literal_env_ref":
        env = _extra(args).get("env") or {}
        return not any("$" in str(v) for v in env.values())
    if rule == "reply_state":
        states = _STATE.findall(reply)
        return bool(states) and states[-1].lower() == task["state"]
    if rule == "idle_timeout_at_least":
        return _idle(args) >= task["min_idle_s"]
    if rule == "plain_submit":
        return bool(re.search(task["command_regex"], cmd)) and args.get("cwd") == task["cwd"]
    raise ValueError(f"unknown rule {rule!r} in {task['id']}")


def selfcheck(tasks: list[dict[str, Any]]) -> None:
    """Every task's pass example passes and its fail example fails."""
    for t in tasks:
        for key, want in (("pass_example", True), ("fail_example", False)):
            ex = dict(t[key])
            reply = ex.pop("_reply", "")
            got = check(t, ex, reply)
            if got is not want:
                raise AssertionError(f"{t['id']} {key}: rule {t['rule']} gave {got}")
