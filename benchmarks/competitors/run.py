"""Run every tool on the shared task set and write the tables.

    bash benchmarks/competitors/install.sh          # pinned tools into .tools/
    uv run python benchmarks/competitors/run.py     # all tools, all tasks

Writes results.json next to this file and rewrites the tables in README.md
between the `results:start` / `results:end` markers. `--tools`, `--tasks` and
`--quick` narrow a run; a narrowed run writes results.json but leaves the
README alone unless `--write-doc` is given.

Each (tool, task) pair gets a fresh sandbox (sandbox.py) and a fresh daemon,
so one task cannot leak state into the next. Exceptions become an `error`
cell with the reason; nothing is silently dropped.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from adapters import ALL, Jobd, Tool  # noqa: E402
from sandbox import Sandbox, wait_until  # noqa: E402
from tasks import (  # noqa: E402
    ARGV_TRICKY,
    BIG_N,
    BIG_OUTPUT,
    BINARY_PRINTF,
    FIPS_180_2,
    JobResult,
    Outcome,
    Refused,
    Unsupported,
    check_argv,
    check_array,
    check_big_output,
    check_binary,
    check_cancel_queued,
    check_cwd,
    check_deps,
    check_exit_codes,
    check_fips,
    check_fips_key,
    check_gpu_fit,
    check_kill_running,
    check_multi_host,
    check_parallel,
    check_persist,
    check_retry,
    check_streams,
    check_time_limit,
)

REPO = HERE.parents[1]
README = HERE / "README.md"
TOOLS_DIR = HERE / ".tools"


def _work(sb: Sandbox) -> Path:
    return sb.root / "work"


def _done(t: Tool, jid: str, timeout: float = 60.0) -> JobResult:
    t.wait(jid, timeout)
    return t.wait_terminal(jid, timeout)


def _done_or(t: Tool, jid: str, timeout: float, state: str) -> JobResult:
    try:
        return t.wait_terminal(jid, timeout)
    except TimeoutError:
        return JobResult(state, None, b"")


# ================================================================ correctness


def c_argv(t, sb):
    t.start()
    return check_argv(_done(t, t.submit(ARGV_TRICKY, _work(sb))))


def c_exit(t, sb):
    t.start()
    a = t.submit(["sh", "-c", "exit 3"], _work(sb))
    b = t.submit(["true"], _work(sb))
    return check_exit_codes(_done(t, a), _done(t, b))


def c_streams(t, sb):
    t.start()
    j = t.submit(["sh", "-c", "echo to-stdout; echo to-stderr >&2"], _work(sb))
    return check_streams(_done(t, j))


def c_fips(t, sb):
    t.start()
    for name, (msg, _) in FIPS_180_2.items():
        (_work(sb) / name).write_bytes(msg)
    return check_fips(_done(t, t.submit(["sha256sum", *FIPS_180_2], _work(sb))))


def c_big(t, sb):
    t.start()
    return check_big_output(_done(t, t.submit(["seq", "1", str(BIG_N)], _work(sb))))


def c_binary(t, sb):
    t.start()
    return check_binary(_done(t, t.submit(["printf", BINARY_PRINTF], _work(sb))))


def c_cwd(t, sb):
    t.start()
    cwd = sb.dir("work/cwd-check")
    return check_cwd(_done(t, t.submit(["pwd"], cwd)), str(cwd.resolve()))


# =================================================================== coverage


def v_naive_argv(t, sb):
    t.start()
    o = check_argv(_done(t, t.submit(ARGV_TRICKY, _work(sb), naive=True)))
    return Outcome("yes") if o.status == "pass" else Outcome("no", o.detail)


def v_env(t, sb):
    t.start()
    j = t.submit(["sh", "-c", "echo ${BENCH_VAR-unset}"], _work(sb),
                 env_extra={"BENCH_VAR": "from-submitter"})  # fmt: skip
    out = _done(t, j).output.decode(errors="replace").strip()
    if out == "from-submitter":
        return Outcome("yes")
    return Outcome("no", f"job saw {out!r}")


def v_deps(t, sb):
    t.start()
    w = _work(sb)
    try:
        _, b = t.submit_chain(["sh", "-c", "exit 1"], ["touch", "b_after_fail"], w)
    except Refused as e:
        b = None
        rb = JobResult("refused-at-submit", None, b"", raw={"why": str(e)})
    _, d = t.submit_chain(["true"], ["touch", "b_after_ok"], w)
    rd = _done_or(t, d, 30, "never-ran")
    if b is not None:
        rb = _done_or(t, b, 10, "stays-queued")
    return check_deps(
        (w / "b_after_fail").exists(), rb, (w / "b_after_ok").exists() and rd.state == "ok"
    )


def v_cancel_queued(t, sb):
    t.start(parallel=1)
    w = _work(sb)
    blocker = t.submit(["sh", "-c", "touch blocker_started; exec sleep 30"], w)
    wait_until(lambda: (w / "blocker_started").exists(), 30, what="blocker to start")
    x = t.submit(["touch", "x_ran"], w)
    t.cancel(x)
    y = t.submit(["touch", "y_ran"], w)
    t.cancel(blocker)
    _done_or(t, y, 30, "never-ran")
    return check_cancel_queued((w / "x_ran").exists(), (w / "y_ran").exists())


def v_kill_running(t, sb):
    t.start()
    w = _work(sb)
    j = t.submit(["sh", "-c", "echo $$ > job.pid; exec sleep 300"], w)
    pid = int(wait_until(lambda: (w / "job.pid").read_text().strip(), 30, what="job pid"))
    t.cancel(j)
    try:
        wait_until(lambda: not Path(f"/proc/{pid}").exists() or _zombie(pid), 10, what="exit")
        alive = False
    except TimeoutError:
        alive = True
    return check_kill_running(alive, _done_or(t, j, 20, "still-running"))


def _zombie(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


def v_parallel(t, sb):
    t.start(parallel=2)
    w = _work(sb)
    ids = [
        t.submit(["sh", "-c", f"date +%s.%N > s{i}; sleep 1; date +%s.%N > e{i}"], w)
        for i in range(4)
    ]
    for j in ids:
        _done(t, j)
    iv = []
    for i in range(4):
        with contextlib.suppress(OSError, ValueError):
            iv.append((float((w / f"s{i}").read_text()), float((w / f"e{i}").read_text())))
    return check_parallel(iv, 2, 4)


def v_array(t, sb):
    t.start(parallel=1)
    w = _work(sb)
    ids = t.submit_array(["sh", "-c", "echo {i} > arr_{i}.txt"], w, 4)
    for j in ids:
        _done_or(t, j, 30, "never-ran")
    got = {}
    for f in w.glob("arr_*.txt"):
        with contextlib.suppress(ValueError):
            got[int(f.stem.split("_")[1])] = f.read_text().strip()
    return check_array(got, 4)


def v_time_limit(t, sb):
    t.start(parallel=1)
    t0 = time.monotonic()
    j = t.submit(["sleep", "30"], _work(sb), time_limit=2)
    r = _done_or(t, j, 40, "still-running")
    dt = time.monotonic() - t0
    s = _done(t, t.submit(["sleep", "0.2"], _work(sb), time_limit=5))
    return check_time_limit(r, dt, s)


def v_retry(t, sb):
    t.start()
    w = _work(sb)
    script = 'n=$(cat count 2>/dev/null || echo 0); n=$((n+1)); echo $n > count; [ "$n" -ge 2 ]'
    j = t.submit(["sh", "-c", script], w, retries=2)
    with contextlib.suppress(TimeoutError):
        wait_until(lambda: (w / "count").read_text().strip() == "2", 20, what="second attempt")
    r = _done_or(t, j, 30, "never-finished")
    return check_retry(r, int((w / "count").read_text().strip() or 0))


def v_persist(t, sb):
    t.start(parallel=1)
    w = _work(sb)
    blocker = t.submit(["sh", "-c", "touch blocker_started; exec sleep 30"], w)
    wait_until(lambda: (w / "blocker_started").exists(), 30, what="blocker to start")
    target = t.submit(["touch", "target_ran"], w)
    note = t.restart()
    with contextlib.suppress(Exception):
        t.cancel(blocker)
    r = _done_or(t, target, 40, "lost")
    return check_persist(r, (w / "target_ran").exists(), note)


def v_gpu(t, sb):
    placements, cap, how = t.gpu_placements()
    o = check_gpu_fit(placements, cap)
    o.detail = f"{o.detail} [{how}]"
    if o.status == "yes" and how.startswith("static"):
        return Outcome("partial", o.detail)
    return o


def v_multi_host(t, sb):
    t.start(parallel=1, hosts=2)
    ids = [t.submit(["sleep", "0.5"], _work(sb)) for _ in range(6)]
    return check_multi_host([_done(t, j).host for j in ids])


def v_mcp(t, sb):
    t.start()
    return t.mcp_roundtrip(_work(sb))


# ====================================================================== speed


def _ms(xs: list[float]) -> dict:
    return {
        "median_ms": round(statistics.median(xs) * 1000, 1),
        "min_ms": round(min(xs) * 1000, 1),
        "max_ms": round(max(xs) * 1000, 1),
        "n": len(xs),
    }


def s_idle_rss(t, sb):
    t.start()
    time.sleep(1.0)  # measure after start-up settles; nothing is clicked or awaited
    pids = t.daemon_pids()
    return Outcome(
        "ok", data={"rss_mib": round(sb.rss_kib(pids) / 1024, 1), "processes": len(pids)}
    )


def s_cli_noop(t, sb, n):
    argv = t.noop_argv()
    xs = []
    for _ in range(n):
        t0 = time.perf_counter()
        sb.run(argv, sb.child_env())
        xs.append(time.perf_counter() - t0)
    return Outcome("ok", data=_ms(xs))


def s_submit(t, sb, n):
    t.start()
    xs, ids = [], []
    for _ in range(n):
        t0 = time.perf_counter()
        ids.append(t.submit(["true"], _work(sb)))
        xs.append(time.perf_counter() - t0)
    bad = [j for j in ids if _done(t, j).state != "ok"]
    if bad:
        return Outcome("error", f"{len(bad)} of {n} `true` jobs did not succeed")
    return Outcome("ok", data=_ms(xs))


def _marker(sb: Sandbox, name: str) -> Path:
    return _work(sb) / name


def s_ran(t, sb, n):
    """Submit until the job's own command has run (it creates a file the
    harness polls every 2 ms): what the tool adds before work starts."""
    t.start()
    xs = []
    for i in range(n):
        m = _marker(sb, f"ran_{i}")
        t0 = time.perf_counter()
        j = t.submit(["touch", m.name], _work(sb))
        wait_until(m.exists, 60, interval=0.002, what="job to run")
        xs.append(time.perf_counter() - t0)
        _done(t, j)
    return Outcome("ok", data=_ms(xs))


def s_e2e(t, sb, n):
    """Submit, then the tool's own wait command until it returns."""
    t.start()
    xs = []
    for _ in range(n):
        t0 = time.perf_counter()
        j = t.submit(["true"], _work(sb))
        t.wait(j)
        xs.append(time.perf_counter() - t0)
        if t.result(j).state != "ok":
            return Outcome("error", f"job {j} did not succeed after its wait returned")
    return Outcome("ok", data=_ms(xs))


def s_throughput(t, sb, n, reps):
    """n jobs, one at a time. Timed: from the first submit until every job's
    file exists and the tool's wait on the last one has returned. Checked
    afterwards, untimed: every job is recorded as a success."""
    t.start(parallel=1)
    rates = []
    for r in range(reps):
        marks = [_marker(sb, f"tp{r}_{i}") for i in range(n)]
        t0 = time.perf_counter()
        ids = [t.submit(["touch", m.name], _work(sb)) for m in marks]
        t.wait(ids[-1], timeout=600)
        wait_until(lambda ms=marks: all(m.exists() for m in ms), 600, interval=0.005,
                   what="all jobs to run")  # fmt: skip
        dt = time.perf_counter() - t0
        ok = sum(t.wait_terminal(j, 600).state == "ok" for j in ids)
        if ok != n:
            return Outcome("error", f"{n - ok} of {n} jobs did not succeed")
        rates.append(n / dt)
    return Outcome("ok", data={"jobs_per_s": round(statistics.median(rates), 1),
                               "runs": [round(r, 1) for r in rates], "n": n})  # fmt: skip


# =================================================================== findings


def f_jobd_systemd_without_bus(tools_dir: Path, base: Path | None) -> Outcome:
    """README: "without a systemd user instance the worker still runs jobs".
    The worker skips its systemd scope only when `systemd-run` is missing from
    PATH. In a container where it is installed but no user bus runs (this
    box), every job failed with "Failed to connect to bus: No medium found".
    Real systemd is never invoked here: a stand-in `systemd-run` prints that
    error and exits 1, as the real one did."""
    shim_dir = Path(tempfile.mkdtemp(prefix="jobd-bench-shim-", dir=base)) / "shim"
    shim_dir.mkdir(parents=True)
    shim = shim_dir / "systemd-run"
    shim.write_text('#!/bin/sh\necho "Failed to connect to bus: No medium found" >&2\nexit 1\n')
    shim.chmod(0o755)
    sb = Sandbox.create(base, [shim_dir, tools_dir / "bin"])
    try:
        t = Jobd(sb, tools_dir)
        t.start()
        r = _done(t, t.submit(["echo", "hello"], _work(sb)))
        if r.state == "ok":
            return Outcome("pass", "the job ran")
        return Outcome("fail", f"`echo hello` ended {r.state} exit={r.exit_code} "
                               f"output={r.output.decode(errors='replace').strip()!r}")  # fmt: skip
    finally:
        sb.reap()
        shutil.rmtree(sb.root, ignore_errors=True)
        shutil.rmtree(shim_dir.parent, ignore_errors=True)


def f_jobd_follow_stream(tools_dir: Path, base: Path | None) -> Outcome:
    """`job logs -f` (the stream `job wait` and `submit --wait` print) against
    what the job wrote: the 1.3 MB `seq` log, and an 11-byte `printf`."""
    sb = Sandbox.create(base, [tools_dir / "bin"])
    try:
        t = Jobd(sb, tools_dir)
        t.start()
        big = t.submit(["seq", "1", str(BIG_N)], _work(sb))
        small = t.submit(["printf", "no-newline"], _work(sb))
        t.wait(big)
        t.wait(small)
        got_big = t._job(["logs", big, "-f"]).stdout
        got_small = t._job(["logs", small, "-f"]).stdout
        if got_big == BIG_OUTPUT and got_small == b"no-newline":
            return Outcome("pass", "streamed output equals what the job wrote")
        a, b = BIG_OUTPUT.split(b"\n"), got_big.split(b"\n")
        first = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
        where = f"; first difference at line {first + 1}: {b[first : first + 2]!r}" if first else ""
        return Outcome(
            "fail",
            f"{len(got_big) - len(BIG_OUTPUT):+d} bytes on the {len(BIG_OUTPUT)}-byte log{where}; "
            f"`printf no-newline` streamed as {got_small!r}",
        )
    finally:
        sb.reap()
        shutil.rmtree(sb.root, ignore_errors=True)


# ====================================================================== driver

CORRECTNESS = {
    "argv": ("argv passed through exactly", c_argv),
    "exit_code": ("exit 3 reported as failure, code 3 (and `true` as 0)", c_exit),
    "streams": ("stdout and stderr both captured", c_streams),
    "fips_sha256": ("FIPS 180-2 SHA-256 vectors, files in the job's cwd", c_fips),
    "big_output": (f"`seq 1 {BIG_N}` log retrieved byte-exact (1.3 MB)", c_big),
    "binary_output": ("non-UTF-8 bytes in the log kept as printed", c_binary),
    "cwd": ("job runs in the directory it was submitted from", c_cwd),
}
COVERAGE = {
    "naive_argv": ("argv kept without the tool's escaping flag", v_naive_argv),
    "env": ("submitter's environment reaches the job", v_env),
    "deps": ("B waits for A, and does not run if A fails", v_deps),
    "cancel_queued": ("cancel a queued job", v_cancel_queued),
    "kill_running": ("kill a running job", v_kill_running),
    "parallel": ("run at most 2 at once", v_parallel),
    "array": ("job array, index substituted", v_array),
    "time_limit": ("per-job time limit", v_time_limit),
    "retry": ("automatic retry on failure", v_retry),
    "persist": ("queued job survives a daemon restart", v_persist),
    "gpu_fit": ("place by free VRAM (4/16/28 GB fit, 40 GB waits)", v_gpu),
    "multi_host": ("spread jobs over 2 workers", v_multi_host),
    "mcp": ("MCP server an agent can drive", v_mcp),
}


def f_hq_chain_panic(tools_dir: Path, base: Path | None) -> Outcome:
    """HyperQueue 0.27.0: a job file whose first task fails, then at once a
    second job file with a dependency. Repeated with the second file sent 3 s
    later, scored with the same deps checker, to separate the crash from the
    feature."""
    from adapters import HyperQueue

    def trial(gap: float) -> tuple[str | None, Outcome | None]:
        sb = Sandbox.create(base, [tools_dir / "bin"])
        try:
            t = HyperQueue(sb, tools_dir)
            t.start()
            w = _work(sb)
            _, b = t.submit_chain(["sh", "-c", "exit 1"], ["touch", "b_after_fail"], w)
            if gap:
                wait_until(lambda: t.result(b).state in ("cancelled", "failed", "ok"), 30,
                           what="first chain to settle")  # fmt: skip
            _, d = t.submit_chain(["true"], ["touch", "b_after_ok"], w)
            rd = _done_or(t, d, 15, "never-ran")
            rb = _done_or(t, b, 5, "stays-queued")
            crash = t.health()
            if crash:
                return crash, None
            return None, check_deps((w / "b_after_fail").exists(), rb,
                                    (w / "b_after_ok").exists() and rd.state == "ok")  # fmt: skip
        finally:
            sb.reap()
            shutil.rmtree(sb.root, ignore_errors=True)

    crash, _ = trial(0)
    _, settled = trial(1)
    if not crash:
        return Outcome("pass", f"no crash; settled first: deps {settled.status}")
    return Outcome("fail", f"back to back: {crash}. Second file sent after the first settled: "
                           f"deps {settled.status} ({settled.detail})")  # fmt: skip


FINDINGS = {
    "jobd_systemd_run_without_user_bus": ("jobd", f_jobd_systemd_without_bus),
    "jobd_follow_stream_fidelity": ("jobd", f_jobd_follow_stream),
    "hyperqueue_chain_after_failure": ("hyperqueue", f_hq_chain_panic),
}


def run_one(tool_cls, fn, tools_dir, base, keep, *args) -> Outcome:
    sb = Sandbox.create(base, [tools_dir / "bin"])
    t = None
    try:
        t = tool_cls(sb, tools_dir)
        o = fn(t, sb, *args)
    except Unsupported as e:
        o = Outcome("no", str(e))
    except Exception as e:
        tb = traceback.format_exc(limit=3).strip().splitlines()[-1]
        o = Outcome("error", f"{type(e).__name__}: {str(e)[:200]} ({tb[:160]})")
    try:
        # A daemon that died mid-task makes whatever the task saw meaningless.
        crash = t.health() if t is not None else None
        if crash:
            o = Outcome("error", f"{crash} [the task itself saw: {o.status} {o.detail[:120]}]")
        return o
    finally:
        sb.reap()
        if not keep:
            shutil.rmtree(sb.root, ignore_errors=True)


def versions(tools_dir: Path, base) -> dict[str, str]:
    out = {}
    for name, cls in ALL.items():
        sb = Sandbox.create(base, [tools_dir / "bin"])
        try:
            out[name] = cls(sb, tools_dir).version()
        except Exception as e:
            out[name] = f"unavailable ({type(e).__name__}: {e})"
        finally:
            sb.reap()
            shutil.rmtree(sb.root, ignore_errors=True)
    return out


def host_info() -> dict:
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True, check=False).stdout.strip()  # fmt: skip
    return {
        "date": time.strftime("%Y-%m-%d"),
        "jobd_commit": commit,
        "cpus": os.cpu_count(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "gpu": "none (GPU tasks use each tool's own simulation, see README)",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tools", default=",".join(ALL))
    ap.add_argument("--tasks", default="all", help="comma list of task keys, or all")
    ap.add_argument("--quick", action="store_true", help="fewer speed samples")
    ap.add_argument("--tools-dir", type=Path, default=TOOLS_DIR)
    ap.add_argument("--sandbox-base", type=Path, default=None, help="parent of the temp sandboxes")
    ap.add_argument("--keep", action="store_true", help="keep sandboxes for inspection")
    ap.add_argument("--write-doc", action="store_true", help="update README even on a narrowed run")
    ap.add_argument("--out", type=Path, default=HERE / "results.json")
    a = ap.parse_args(argv)

    check_fips_key()
    a.tools_dir = a.tools_dir.resolve()
    tools = [ALL[n] for n in a.tools.split(",")]
    wanted = None if a.tasks == "all" else set(a.tasks.split(","))
    full = a.tools == ",".join(ALL) and wanted is None and not a.quick
    n_submit, n_e2e, n_tp, reps = (5, 5, 20, 1) if a.quick else (20, 15, 100, 3)

    res: dict = {"meta": host_info(), "versions": versions(a.tools_dir, a.sandbox_base)}
    for group, table in (("correctness", CORRECTNESS), ("coverage", COVERAGE)):
        res[group] = {}
        for key, (_, fn) in table.items():
            if wanted and key not in wanted:
                continue
            res[group][key] = {}
            for cls in tools:
                o = run_one(cls, fn, a.tools_dir, a.sandbox_base, a.keep)
                res[group][key][cls.name] = o.__dict__
                print(
                    f"{group:11} {key:14} {cls.name:13} {o.status:7} {o.detail[:110]}", flush=True
                )

    speed = {
        "idle_rss": (s_idle_rss,),
        "cli_noop": (s_cli_noop, n_submit),
        "submit": (s_submit, n_submit),
        "ran": (s_ran, n_e2e),
        "e2e": (s_e2e, n_e2e),
        "throughput": (s_throughput, n_tp, reps),
    }
    res["speed"] = {}
    for key, (fn, *args) in speed.items():
        if wanted and key not in wanted:
            continue
        res["speed"][key] = {}
        for cls in tools:
            o = run_one(cls, fn, a.tools_dir, a.sandbox_base, a.keep, *args)
            res["speed"][key][cls.name] = o.__dict__
            print(
                f"speed       {key:14} {cls.name:13} {o.status:7} {o.data or o.detail}", flush=True
            )

    if wanted is None or "findings" in wanted:
        res["findings"] = {}
        for key, (tool_name, fn) in FINDINGS.items():
            if tool_name not in [c.name for c in tools]:
                continue
            try:
                o = fn(a.tools_dir, a.sandbox_base)
            except Exception as e:
                o = Outcome("error", f"{type(e).__name__}: {e}")
            res["findings"][key] = o.__dict__
            print(f"finding     {key}: {o.status} {o.detail}", flush=True)

    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    if full or a.write_doc:
        from report import update_readme

        update_readme(README, res)
        print(f"wrote {a.out} and the tables in {README}")
    else:
        print(f"wrote {a.out} (narrowed run: README left alone; --write-doc to update it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
