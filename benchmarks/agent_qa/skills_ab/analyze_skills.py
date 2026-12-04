"""PREREG_2026-12-04 endpoints from results.jsonl: per-task pass counts, the
incident-task difference with a task-resampling bootstrap CI, the ceiling and
control rules, and the skill-load mechanism."""

from __future__ import annotations

import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_skills import check  # noqa: E402

TASKS = {
    t["id"]: t for t in json.loads((Path(__file__).resolve().parent / "tasks.json").read_text())
}
OUT = Path(os.environ.get("SKILLS_AB_OUT", Path.home() / "jobd-artifacts/agent_qa/skills_ab"))


def main() -> None:
    rows = [json.loads(ln) for ln in (OUT / "results.jsonl").read_text().splitlines()]
    # Rescore from the saved submission, so a corrected rule never leaves a stale score.
    for r in rows:
        r["pass"] = check(TASKS[r["task"]], r["final_args"], r["reply"])
    cells: dict[tuple[str, str], list[bool]] = defaultdict(list)
    kind = {}
    for r in rows:
        cells[(r["task"], r["arm"])].append(bool(r["pass"]))
        kind[r["task"]] = r["kind"]
    tasks = sorted(kind)
    print(f"{'task':18} noskill  skill")
    for t in tasks:
        n, s = cells[(t, "noskill")], cells[(t, "skill")]
        print(f"{t:18} {sum(n)}/{len(n)}      {sum(s)}/{len(s)}")
    inc = [t for t in tasks if kind[t] == "incident"]

    def rate(ts: list[str], arm: str) -> float:
        v = [p for t in ts for p in cells[(t, arm)]]
        return sum(v) / len(v)

    diff = rate(inc, "skill") - rate(inc, "noskill")
    rng = random.Random(20261204)
    boots = sorted(
        rate(b, "skill") - rate(b, "noskill")
        for b in ([rng.choice(inc) for _ in inc] for _ in range(10000))
    )
    lo, hi = boots[249], boots[9749]
    higher = sum(sum(cells[(t, "skill")]) > sum(cells[(t, "noskill")]) for t in inc)
    lower = sum(sum(cells[(t, "skill")]) < sum(cells[(t, "noskill")]) for t in inc)
    ns = sum(p for t in inc for p in cells[(t, "noskill")])
    nn = sum(len(cells[(t, "noskill")]) for t in inc)
    print(f"\nincident pass: noskill {rate(inc, 'noskill'):.2f}, skill {rate(inc, 'skill'):.2f}; "
          f"diff {diff:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}); skill higher on {higher}, lower on {lower}")  # fmt: skip
    if ns >= 22 and nn == 24:
        verdict = "CEILING: no room to measure on these tasks"
    elif lo > 0 and higher > lower:
        verdict = "SKILL HELPS"
    else:
        verdict = "NOT SEPARATED"
    ctl = [t for t in tasks if kind[t] == "control"]
    cn = sum(p for t in ctl for p in cells[(t, "noskill")])
    cs = sum(p for t in ctl for p in cells[(t, "skill")])
    print(f"primary: {verdict}")
    print(f"controls: noskill {cn}, skill {cs} -> {'HARM' if cs < cn - 1 else 'ok'}")
    sk = [r for r in rows if r["arm"] == "skill"]
    loaded = [r for r in sk if r["skill_loaded"]]
    unloaded = [r for r in sk if not r["skill_loaded"]]
    print(f"mechanism: skill loaded in {len(loaded)}/{len(sk)} skill-arm runs; pass "
          f"{sum(r['pass'] for r in loaded)}/{len(loaded)} loaded, "
          f"{sum(r['pass'] for r in unloaded)}/{len(unloaded)} not")  # fmt: skip
    bad = [r for r in rows if r["exit"] != 0 or r["api_failure"] or r["submit_calls"] == 0]
    print(
        f"invalid or no-submit runs: {len(bad)} " + " ".join(f"{r['arm']}:{r['task']}" for r in bad)
    )
    cost = sum(r["cost_usd"] or 0 for r in rows)
    print(f"runs {len(rows)}, cost ${cost:.2f}")
    sys.exit(0)


if __name__ == "__main__":
    main()
