"""The shared task set: the same inputs for every tool, each with a known answer.

Three groups, scored in this order:

1. CORRECTNESS: does the job run the command it was given and report what
   happened? Every tool is driven with its own documented idiom here (pueue
   gets ``--escape``, HyperQueue reads stdout and stderr separately), so a miss
   is the tool's, not the harness's quoting.
2. COVERAGE: can the tool do the thing at all? Every "yes" is earned by
   running it; "no" carries the reason (no flag, out of the tool's scope).
3. SPEED: measured, never asserted (a wall-clock number cannot tell a slow
   host from a broken tool).

Public inputs: the SHA-256 known answers are the three example messages of
FIPS 180-2, Appendix B (B.1 "abc", B.2 the 448-bit message, B.3 one million
"a"). The job hashes files the harness writes into its working directory, so
this checks cwd handling and output fidelity against a published answer.

The repo's own fixture: the GPU routing task uses the four-host fleet of
``benchmarks/perf/workloads.py`` (31, 7.5 and 23 GB of free VRAM, and a
CPU-only host).

Every checker here is a pure function of the job's reported result, so the
unit tests (tests/test_competitor_bench.py) feed each one a wrong answer and
the right one.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- results


@dataclass
class JobResult:
    """A tool's report on one job, normalised.

    state: ok | failed | cancelled | timeout | lost | other
    """

    state: str
    exit_code: int | None
    output: bytes
    host: str | None = None
    raw: dict = field(default_factory=dict)


@dataclass
class Outcome:
    """One cell of the table.

    status: pass | fail  (correctness: right or wrong answer)
            yes | no | partial  (coverage)
            error  (the harness could not finish the task; detail says why)
    """

    status: str
    detail: str = ""
    data: dict = field(default_factory=dict)


class Unsupported(Exception):
    """The tool has no way to do this. The message is the reason."""


class Refused(Exception):
    """The tool rejected a submission (for example, a dependency on a parent
    that already failed). The message is the tool's own."""


# ---------------------------------------------------------------- inputs

# A command whose output differs if anything along the way re-splits, expands
# or re-encodes its arguments: a space, a dollar sign, a non-ASCII letter and
# a glob character.
ARGV_TRICKY = ["printf", "%s|", "a b", "$HOME", "ü", "*"]
ARGV_TRICKY_OUT = "a b|$HOME|ü|*|".encode()

FIPS_180_2 = {
    # file name: (message, published SHA-256 from FIPS 180-2 Appendix B)
    "b1_abc.txt": (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
    "b2_448bit.txt": (
        b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
    ),
    "b3_million_a.txt": (
        b"a" * 1_000_000,
        "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
    ),
}

# Bytes that are not valid UTF-8 (a UTF-16 byte-order mark), then ASCII.
BINARY_PRINTF = r"\377\376ok\n"
BINARY_OUT = b"\xff\xfeok\n"

BIG_N = 200_000
BIG_OUTPUT = "".join(f"{i}\n" for i in range(1, BIG_N + 1)).encode()

# benchmarks/perf/workloads.py WORKERS: host -> free VRAM in GB (None = no GPU).
FLEET_GB: dict[str, float | None] = {"alpha": 31.0, "bravo": 7.5, "charlie": 23.0, "delta": None}
# VRAM each GPU job asks for; 40 GB fits nowhere and must stay unplaced.
GPU_JOBS_GB = (4, 16, 28, 40)


def check_fips_key() -> None:
    """The answer key is checked against hashlib before anything is scored."""
    for name, (msg, want) in FIPS_180_2.items():
        got = hashlib.sha256(msg).hexdigest()
        if got != want:
            raise AssertionError(f"answer key for {name} is wrong: {got} != {want}")


# ---------------------------------------------------------------- checkers


def check_argv(r: JobResult) -> Outcome:
    if r.state == "ok" and r.output == ARGV_TRICKY_OUT:
        return Outcome("pass")
    return Outcome("fail", f"state={r.state} output={r.output[:80]!r}")


def check_exit_codes(failing: JobResult, passing: JobResult) -> Outcome:
    """`exit 3` must be reported as a failure with code 3; `true` (the positive
    control in the same task) as success with code 0."""
    problems = []
    if failing.state != "failed":
        problems.append(f"`exit 3` reported state={failing.state}")
    if failing.exit_code != 3:
        problems.append(f"`exit 3` reported exit_code={failing.exit_code}")
    if passing.state != "ok" or passing.exit_code != 0:
        problems.append(f"`true` reported state={passing.state} exit={passing.exit_code}")
    return Outcome("fail", "; ".join(problems)) if problems else Outcome("pass")


def check_streams(r: JobResult) -> Outcome:
    lines = r.output.decode(errors="replace").split()
    if r.state == "ok" and "to-stdout" in lines and "to-stderr" in lines:
        return Outcome("pass")
    return Outcome("fail", f"state={r.state} output={r.output[:80]!r}")


def check_fips(r: JobResult) -> Outcome:
    """`sha256sum` output lines must carry the published digests."""
    got = {}
    for line in r.output.decode(errors="replace").splitlines():
        parts = line.split()
        if len(parts) == 2:
            got[parts[1].lstrip("*")] = parts[0]
    want = {name: digest for name, (_, digest) in FIPS_180_2.items()}
    if r.state == "ok" and got == want:
        return Outcome("pass")
    return Outcome("fail", f"state={r.state} got={got}")


def describe_stream_diff(want: bytes, got: bytes) -> str:
    """Byte-count change and the first line that differs, for a failed stream check."""
    a, b = want.split(b"\n"), got.split(b"\n")
    first = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
    where = (
        f"; first difference at line {first + 1}: {b[first : first + 2]!r}"
        if first is not None
        else ""
    )
    return f"{len(got) - len(want):+d} bytes on the {len(want)}-byte log{where}"


def check_big_output(r: JobResult) -> Outcome:
    if r.state == "ok" and r.output == BIG_OUTPUT:
        return Outcome("pass")
    want = hashlib.sha256(BIG_OUTPUT).hexdigest()[:12]
    got = hashlib.sha256(r.output).hexdigest()[:12]
    return Outcome(
        "fail",
        f"state={r.state} bytes={len(r.output)}/{len(BIG_OUTPUT)} sha256 {got} != {want}",
    )


def check_binary(r: JobResult) -> Outcome:
    if r.state == "ok" and r.output == BINARY_OUT:
        return Outcome("pass")
    return Outcome("fail", f"state={r.state} output={r.output[:40]!r}, want {BINARY_OUT!r}")


def check_cwd(r: JobResult, cwd: str) -> Outcome:
    if r.state == "ok" and r.output.decode(errors="replace").strip() == cwd:
        return Outcome("pass")
    return Outcome("fail", f"state={r.state} output={r.output[:120]!r} want {cwd}")


def check_deps(b_after_fail_ran: bool, b_after_fail: JobResult, b_after_ok_ran: bool) -> Outcome:
    """B-after-a-failed-A must not run; B-after-a-good-A (positive control) must."""
    if not b_after_ok_ran:
        return Outcome("no", "the dependent job did not run even after its parent succeeded")
    if b_after_fail_ran or b_after_fail.state == "ok":
        return Outcome("no", "orders jobs, but runs the dependent even when its parent failed")
    return Outcome("yes", f"dependent of a failed parent ends {b_after_fail.state}")


def check_cancel_queued(cancelled_ran: bool, control_ran: bool) -> Outcome:
    if not control_ran:
        return Outcome("error", "the control job queued after the cancelled one never ran")
    if cancelled_ran:
        return Outcome("no", "the cancelled job still ran")
    return Outcome("yes")


def check_kill_running(pid_alive_after: bool, r: JobResult) -> Outcome:
    if pid_alive_after:
        return Outcome("no", "the process was still alive 10 s after the kill")
    if r.state == "ok":
        return Outcome("no", "the killed job was reported as a success")
    return Outcome("yes", f"reported {r.state}")


def max_overlap(intervals: list[tuple[float, float]]) -> int:
    """Largest number of [start, end) intervals open at one instant."""
    events = sorted([(s, 1) for s, _ in intervals] + [(e, -1) for _, e in intervals])
    cur = best = 0
    for _, d in events:
        cur += d
        best = max(best, cur)
    return best


def check_parallel(intervals: list[tuple[float, float]], limit: int, n_jobs: int) -> Outcome:
    if len(intervals) != n_jobs:
        return Outcome("error", f"only {len(intervals)} of {n_jobs} jobs left start/end stamps")
    peak = max_overlap(intervals)
    if peak == limit:
        return Outcome("yes", f"peak {peak} running at once")
    return Outcome("no", f"limit {limit} asked, peak {peak} running at once")


def check_array(contents: dict[int, str], n: int) -> Outcome:
    want = {i: str(i) for i in range(n)}
    if contents == want:
        return Outcome("yes")
    return Outcome("no", f"members wrote {contents}, want {want}")


def check_time_limit(long: JobResult, ended_in_s: float, short: JobResult) -> Outcome:
    if short.state != "ok":
        return Outcome("error", f"a job well under its limit ended {short.state}")
    if long.state == "ok":
        return Outcome("no", "a job over its limit was reported as a success")
    if ended_in_s > 15:
        return Outcome("no", f"a 2 s limit took {ended_in_s:.1f} s to stop the job")
    if long.state != "timeout":
        # Stopped in time, but a user reading the state cannot tell a limit
        # from a crash (or from a cancel).
        return Outcome(
            "partial", f"stopped after {ended_in_s:.1f} s but reported {long.state}, not a time-out"
        )
    return Outcome("yes", f"stopped after {ended_in_s:.1f} s, reported timeout")


def check_retry(r: JobResult, attempts: int) -> Outcome:
    if r.state == "ok" and attempts == 2:
        return Outcome("yes", "failed once, re-run once, succeeded")
    return Outcome("no", f"state={r.state} after {attempts} attempt(s)")


def check_persist(target: JobResult, ran: bool, note: str | None = None) -> Outcome:
    """note: what the user had to do by hand after the restart, if anything."""
    if ran and target.state == "ok":
        if note:
            return Outcome("partial", note)
        return Outcome("yes", "a queued job survived the restart and ran")
    return Outcome("no", f"queued job after restart: state={target.state}, ran={ran}")


def check_gpu_fit(placements: dict[int, str | None], capacity_gb: dict[str, float]) -> Outcome:
    """placements: VRAM asked (GB) -> where it ran (a key of capacity_gb), or
    None if it was never placed. Right = every job that fits somewhere ran
    where it fits, and the one that fits nowhere was not placed."""
    wrong = []
    for need, where in placements.items():
        fits_somewhere = any(cap >= need for cap in capacity_gb.values())
        if where is None:
            if fits_somewhere:
                wrong.append(f"{need} GB never placed")
        elif capacity_gb.get(where, 0.0) < need:
            wrong.append(f"{need} GB placed on {where} ({capacity_gb.get(where, 0.0)} GB)")
    if set(placements) != set(GPU_JOBS_GB):
        wrong.append(f"placements reported for {sorted(placements)}")
    if wrong:
        return Outcome("no", "; ".join(wrong))
    return Outcome("yes", ", ".join(f"{k} GB->{v}" for k, v in sorted(placements.items())))


def check_multi_host(hosts: list[str | None]) -> Outcome:
    seen = {h for h in hosts if h}
    if len(seen) >= 2:
        return Outcome("yes", f"jobs ran on {len(seen)} workers")
    return Outcome("no", f"jobs ran on {sorted(seen) or 'no reported host'}")


# ------------------------------------------------- per-tool output parsing

_GPUSHIFT_HEAD = re.compile(r"\A(?:=== [^\n]*\n)+")
_GPUSHIFT_TAIL = re.compile(r"=== gpushift: job \d+ [^\n]*\n?\Z")


def strip_gpushift_log(text: bytes) -> bytes:
    """gpushift wraps a job's output in `=== ...` header lines and a closing
    `=== gpushift: job N done ...` line, which follows the job's last byte
    directly when the job printed no trailing newline."""
    s = text.decode("utf-8", errors="surrogateescape")
    s = _GPUSHIFT_HEAD.sub("", s, count=1)
    s = _GPUSHIFT_TAIL.sub("", s, count=1)
    return s.encode("utf-8", errors="surrogateescape")


_NQ_FOOTER = re.compile(rb"\n\[exited with status (\d+)\.\]\n?\Z")


def parse_nq_file(text: bytes) -> tuple[int | None, bytes]:
    """nq output file: `exec nq <cmd>` line, a blank line, the output, then
    `\\n[exited with status N.]` once the job ends. Returns (exit, output);
    exit is None while the job runs or if it died without the footer."""
    head, sep, body = text.partition(b"\n\n")
    if not sep or not head.startswith(b"exec "):
        return None, b""
    m = _NQ_FOOTER.search(body)
    if not m:
        return None, body
    return int(m.group(1)), body[: m.start()]


_HQ_EXIT = re.compile(r"exit code (-?\d+)")


def parse_hq_exit(error: str | None) -> int | None:
    m = _HQ_EXIT.search(error or "")
    return int(m.group(1)) if m else None
