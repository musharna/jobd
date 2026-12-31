"""job CLI — thin HTTP client against jobd."""

from __future__ import annotations

import json
import math
import os
import re
import socket
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import quote

import httpx
import typer

from jobd import __version__, procident
from jobd.client import BrokerRefusal, BrokerServerError, BrokerUnreachable, JobdClient
from jobd.config import project_key
from jobd.models import TERMINAL_FAIL_STATES, TERMINAL_STATES, JobState
from jobd.timewindow import parse_instant, relative_window, split_relative

# Default cap for `job list` (audit 2026-07-12): a long-lived broker with
# retention off holds every job ever run, and `list` used to print all of them.
_LIST_DEFAULT_LIMIT = 50

app = typer.Typer(
    help="Submit and monitor jobs on jobd.",
    # Bare `job` printed a usage error instead of help (audit 2026-07-12).
    no_args_is_help=True,
    # Typer's rich help joins the lines of an epilog paragraph into one and
    # breaks only at a blank line, so each line here is its own paragraph (an
    # empty one prints the blank line). Single newlines printed all of this on
    # one line.
    epilog="\n\n".join(
        [
            "Environment:",
            "JOBD_URL        broker base URL (default: http://127.0.0.1:8765)",
            "JOBD_API_TOKEN  bearer token; required unless the broker allows no-auth",
            "",
            "Examples:",
            "job submit --project demo -- python train.py --epochs 10",
            "job submit --project demo --gpu --host laptop -- bash run.sh",
            "job list --state running",
            "job logs 123 --tail 200",
            "job status 123 --watch",
        ]
    ),
)

BASE = os.environ.get("JOBD_URL", "http://127.0.0.1:8765")


def _finite_float(
    minimum: float | None = None, *, exclusive: bool = False
) -> Callable[[Any], float]:
    """Parser for a number option that must be finite, and at least `minimum`
    (greater than it, with `exclusive`).

    Click's own FLOAT reads `inf`, `-inf` and `nan`, which nothing downstream
    can use: a request body holding one cannot be written as JSON, and
    `time.sleep` raises on it (and on a negative interval). Each escaped as a
    traceback instead of a usage error.
    """

    def parse(value: Any) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise typer.BadParameter(f"{value!r} is not a valid float.") from None
        if not math.isfinite(number):
            raise typer.BadParameter(f"{value!r} is not a finite number.")
        if minimum is not None and exclusive and number <= minimum:
            raise typer.BadParameter(f"{value!r} is not greater than {minimum:g}.")
        if minimum is not None and number < minimum:
            raise typer.BadParameter(f"{value!r} is less than {minimum:g}.")
        return number

    return parse


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"job (jobd) {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show the jobd version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
) -> None:
    """Submit and monitor jobs on jobd."""


def _client() -> JobdClient:
    return JobdClient(base_url=BASE)


def _parse_sweep_axes(specs: list[str]) -> list[dict]:
    """Parse repeated `--sweep KEY=v1,v2,v3` strings into broker `sweep` axes.

    Each spec splits once on `=` (so values may contain `=`); the value list
    splits on `,`. Empty keys, empty value lists, or a missing `=` raise a
    Typer.Exit(2) with a pointed message rather than letting a malformed axis
    reach the broker as a confusing 422.
    """
    axes: list[dict] = []
    for spec in specs:
        if "=" not in spec:
            typer.secho(f"invalid --sweep {spec!r}; expected KEY=v1,v2,v3", fg="red", err=True)
            raise typer.Exit(2)
        key, _, raw = spec.partition("=")
        key = key.strip()
        values = [v for v in raw.split(",") if v != ""]
        if not key or not values:
            typer.secho(f"invalid --sweep {spec!r}; expected KEY=v1,v2,v3", fg="red", err=True)
            raise typer.Exit(2)
        axes.append({"key": key, "values": values})
    return axes


def _report_stdin_batch(ids: list[int], total: int, *, stopped: bool) -> None:
    """Say on stderr what a `--stdin` batch submitted and, if it stopped at a
    failing line, how many lines after that one were never sent."""
    if ids:
        # Only claim a RANGE when the ids really are contiguous — a
        # concurrent submitter interleaves and makes `a..b` a lie.
        if len(ids) > 1 and ids[-1] - ids[0] == len(ids) - 1:
            span = f"ids {ids[0]}..{ids[-1]}"
        else:
            span = f"ids {', '.join(str(i) for i in ids)}"
        typer.secho(f"Submitted {len(ids)} jobs from stdin ({span})", err=True)
    if stopped:
        remaining = total - len(ids) - 1
        typer.secho(
            f"Stopped at a failing line; {remaining} later line(s) not submitted.",
            fg="red",
            err=True,
        )


def _non_utf8_text(value: object) -> str | None:
    """The first string in a request body that UTF-8 cannot encode, or None."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return value
        return None
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list | tuple):
        for item in value:
            found = _non_utf8_text(item)
            if found is not None:
                return found
    return None


def _refuse_non_utf8(body: dict) -> None:
    """Refuse a request the broker's JSON API cannot carry.

    Python hands argv and getcwd() bytes that are not UTF-8 over as lone
    surrogates (os.fsdecode), and the JSON encoder of the request raised
    UnicodeEncodeError on one as a raw traceback. The API carries text only.
    The text may be a path, an option, a --sweep value or a --stdin line, so
    the message names the text and not where it came from: a hint to rename a
    file misdirected the reader of a refused --sweep value (review of #384).
    """
    bad = _non_utf8_text(body)
    if bad is not None:
        typer.secho(
            f"{bad!r} is not UTF-8 text, which the broker's API cannot carry; "
            "nothing was submitted",
            fg="red",
            err=True,
        )
        raise typer.Exit(2)


@app.command()
def submit(
    cmd: list[str] = typer.Argument(None, help="Command to run (omit with --stdin)"),
    project: str = typer.Option(..., "--project", "-p"),
    profile: str | None = typer.Option(None, "--profile"),
    host: str = typer.Option("any", "--host"),
    priority_delta: int = typer.Option(0, "--priority-delta"),
    preemptible: bool | None = typer.Option(
        None,
        "--preemptible/--no-preemptible",
        help="mark job preemptible (--preemptible) / non-preemptible (--no-preemptible) / "
        "fall through to project default (omit)",
    ),
    cwd: str | None = typer.Option(
        None,
        "--cwd",
        help="directory the job runs in [default: the current directory]",
    ),
    wait: bool = typer.Option(False, "--wait", "-w"),
    needs: list[str] = typer.Option(
        None,
        "--needs",
        help="required capability tag (repeatable). cuda-Ngb also reserves N GB free unless --vram-required is set, so it never fits a card of exactly N GB",
    ),
    arch: str = typer.Option("any", "--arch", help="required worker arch (any|x86_64|arm64|arm7)"),
    os_: str = typer.Option("any", "--os", help="required worker OS (any|linux|darwin|windows)"),
    gpu: bool | None = typer.Option(
        None,
        "--gpu/--no-gpu",
        help="require GPU (--gpu) / forbid GPU (--no-gpu) / don't care (default)",
    ),
    idempotent: bool = typer.Option(
        False,
        "--idempotent",
        help="safe to run twice: if its worker dies or goes silent, re-run it "
        "(after 90s) instead of marking it orphaned",
    ),
    session_id: str | None = typer.Option(
        None, "--session-id", help="tag job with a session id (defaults to $CLAUDE_SESSION_ID)"
    ),
    depends_on: list[int] = typer.Option(
        None, "--depends-on", help="parent job id that must complete first (repeatable)"
    ),
    depends_on_any_exit: bool = typer.Option(
        False,
        "--depends-on-any-exit",
        help="unblock when parent reaches any terminal state, not just completed",
    ),
    max_wall: int | None = typer.Option(
        None,
        "--max-wall",
        help="kill job after this many seconds of wall-clock (1..604800)",
    ),
    idle_timeout: int | None = typer.Option(
        None,
        "--idle-timeout",
        help="kill job after this many seconds with no stdout/stderr output (1..86400)",
    ),
    checkpoint_grace: int | None = typer.Option(
        None,
        "--checkpoint-grace",
        help="seconds the workload has to checkpoint after SIGTERM during a "
        "preempt before SIGKILL (1..300, default 60)",
    ),
    scheduling_timeout_s: int | None = typer.Option(
        None,
        "--scheduling-timeout-s",
        help="cap how long the job may sit queued before the broker auto-"
        "terminates it as scheduling_timeout (1..604800). Pattern from "
        "Hatchet; use for short capability-mismatch smokes that would "
        "otherwise queue forever.",
    ),
    retries: int = typer.Option(
        0,
        "--retries",
        min=0,
        max=20,
        help="re-run the job up to N times if it exits non-zero on its own or is killed "
        "for memory. Default 0: a failed job stays failed. Never retries a timeout, preempt, "
        "cancel, or a worker-side fault.",
    ),
    retry_delay: int = typer.Option(
        0,
        "--retry-delay",
        min=0,
        max=86400,
        help="seconds to wait before each retry (with --retries)",
    ),
    vram_required: float | None = typer.Option(
        None,
        "--vram-required",
        parser=_finite_float(),
        metavar="FLOAT",
        help="GB of GPU VRAM the job needs at dispatch. Resolution: this flag > "
        "max cuda-Ngb tier tag in --needs > 2 GB implicit floor for --gpu jobs. "
        "Append `# CONCURRENT_OK` to the command to bypass the worker-side "
        "live VRAM gate (matcher placement decision still applies).",
    ),
    ram_required: float | None = typer.Option(
        None,
        "--ram-required",
        parser=_finite_float(),
        metavar="FLOAT",
        help="GB of RAM the job needs at dispatch (default: the profile's, else none, "
        "and then a worker with 1 GB free takes the job). Does not raise the worker's "
        "per-job limit, JOBD_WORKER_MEM_MAX.",
    ),
    explain: bool = typer.Option(
        False,
        "--explain",
        help="print resolved config (project defaults / profile / globals applied) "
        "without submitting",
    ),
    eta: bool = typer.Option(
        True,
        "--eta/--no-eta",
        help="print a one-line ETA banner after submit (p50/p90 from history, "
        "or ColdStart on insufficient history). On by default; --no-eta suppresses.",
    ),
    count: int = typer.Option(
        1,
        "--count",
        "-n",
        # A count below 1 was never sent (only `count > 1` is), so `-n 0`
        # submitted one ordinary job. The broker owns the upper bound.
        min=1,
        help="submit N array members from one template (1..1000); `{i}` in the "
        "command is replaced by the 0-based member index (0..N-1). 1 (default) "
        "is an ordinary single job.",
    ),
    sweep: list[str] = typer.Option(
        None,
        "--sweep",
        help="parameter-sweep axis as KEY=v1,v2,v3 (repeatable). The broker fans "
        "out the cartesian product of all axes, substituting `{KEY}` per member; "
        "`{i}` (flat index) is also available. Mutually exclusive with --count. "
        "E.g. --sweep lr=0.1,0.01 --sweep seed=1,2,3 → 6 members.",
    ),
    stdin_mode: bool = typer.Option(
        False,
        "--stdin",
        help="read one shell command per line from stdin and submit each as an "
        "independent job (run via `bash -c`), all sharing this invocation's "
        "project/profile/resource options. Blank lines and #-comments are "
        "skipped. The batch idiom of simple_gpu_scheduler, fleet-wide.",
    ),
):
    """Submit a job. With --wait, stream logs until terminal state.

    With --count N, submits a job array: N members sharing one template, each
    with `{i}` replaced by its 0-based index. The array prints as `A<id>`;
    inspect it with `job list --array A<id>` or `job status A<id>`.
    """
    if session_id is None:
        session_id = os.environ.get("CLAUDE_SESSION_ID")
    if cwd is None:
        # Read here, not as the option's default: there, a shell sitting in a
        # deleted directory got os.getcwd()'s FileNotFoundError as a traceback.
        try:
            cwd = os.getcwd()
        except FileNotFoundError:
            typer.secho(
                "the current directory no longer exists; cd to one that does, or pass --cwd",
                fg="red",
                err=True,
            )
            raise typer.Exit(2) from None
    requires: dict | None = None
    if needs or arch != "any" or os_ != "any" or gpu is not None or idempotent:
        requires = {
            "arch": arch,
            "os": os_,
            "gpu": gpu,
            "needs": list(needs or []),
            "idempotent": idempotent,
        }
    body: dict = {
        "cmd": cmd,
        "cwd": cwd,
        "project": project,
        "profile": profile,
        "host_pin": host,
        "priority_delta": priority_delta,
        "session_id": session_id,
        "submitted_via": "cli",
    }
    # Only include preemptible if the user explicitly passed --preemptible /
    # --no-preemptible. Sending nothing lets the broker fall through to the
    # project default per docs/projects-yaml.md §3. Sending an explicit
    # bool still wins.
    if preemptible is not None:
        body["preemptible"] = preemptible
    if requires is not None:
        body["requires"] = requires
    if depends_on:
        body["depends_on"] = list(depends_on)
    if depends_on_any_exit:
        body["depends_on_any_exit"] = True
    if max_wall is not None:
        body["max_wall_s"] = max_wall
    if idle_timeout is not None:
        body["idle_timeout_s"] = idle_timeout
    if checkpoint_grace is not None:
        body["checkpoint_grace_s"] = checkpoint_grace
    if scheduling_timeout_s is not None:
        body["scheduling_timeout_s"] = scheduling_timeout_s
    if retry_delay and not retries:
        raise typer.BadParameter("--retry-delay does nothing without --retries")
    if retries:
        body["max_retries"] = retries
        body["retry_delay_s"] = retry_delay
    if vram_required is not None:
        body["vram_gb"] = vram_required
    if ram_required is not None:
        body["ram_gb"] = ram_required
    # Each body is checked by _refuse_non_utf8 once it is complete, just before
    # it is sent: checked here, a --stdin line or a --sweep value added later
    # reached the encoder unchecked (review of #384).
    if stdin_mode:
        # Line-per-job batch: distinct commands don't fit the array machinery
        # (arrays share ONE template with {key} substitution), so each line is
        # an independent job sharing this invocation's options.
        if cmd:
            typer.secho(
                "--stdin and a positional command are mutually exclusive", fg="red", err=True
            )
            raise typer.Exit(2)
        if count > 1 or sweep:
            typer.secho("--stdin is line-per-job; --count/--sweep don't apply", fg="red", err=True)
            raise typer.Exit(2)
        if wait or explain:
            typer.secho("--stdin doesn't support --wait/--explain", fg="red", err=True)
            raise typer.Exit(2)
        try:
            text = sys.stdin.read()
        except UnicodeDecodeError:
            # A strict-UTF-8 stdin (the usual locale) fails on the read itself;
            # one with surrogateescape (a C/POSIX locale) carries the bytes as
            # surrogates, which the per-line check below refuses.
            typer.secho(
                "--stdin: the input is not UTF-8 text, which the broker's API cannot "
                "carry; nothing was submitted",
                fg="red",
                err=True,
            )
            raise typer.Exit(2) from None
        lines = [
            ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")
        ]
        if not lines:
            typer.secho("--stdin: no commands on stdin", fg="red", err=True)
            raise typer.Exit(2)
        # Every line's body is checked before the first is sent, so a line the
        # API cannot carry refuses the batch whole rather than part-way.
        batch = [{**body, "cmd": ["bash", "-c", line]} for line in lines]
        for b in batch:
            _refuse_non_utf8(b)
        # A refusal mid-batch stops the batch and says so (audit 2026-07-24
        # Q2). The previous `r.json()["id"]` raised a bare KeyError on any 4xx
        # — an admission block, a bad project, a broker restart — killing the
        # remaining lines with a traceback and no account of what had landed.
        # Stopping rather than continuing: a refusal here is nearly always
        # systemic (broker down, project rejected), so pressing on would just
        # print the same error once per line.
        ids: list[int] = []
        with _client() as c:
            for line, b in zip(lines, batch, strict=True):
                try:
                    r = c.post("/submit", json=b)
                except BrokerRefusal as e:
                    # JobdClient RAISES on a 4xx; it never returns one. The
                    # broker answered, so its reason belongs on the failing
                    # line, as for a 2xx with no id below, and the batch ends
                    # here with refusal's exit status.
                    typer.secho(f"submit failed for {line!r}: {e.detail}", fg="red", err=True)
                    _report_stdin_batch(ids, len(lines), stopped=True)
                    raise typer.Exit(1) from None
                except (BrokerServerError, BrokerUnreachable):
                    # A 5xx or no answer: account for the batch, then let main()
                    # print the outage with its hint and exit status 2.
                    typer.secho(f"submit failed for {line!r}", fg="red", err=True)
                    _report_stdin_batch(ids, len(lines), stopped=True)
                    raise
                payload = (
                    r.json()
                    if r.headers.get("content-type", "").startswith("application/json")
                    else {}
                )
                if not isinstance(payload, dict) or "id" not in payload:
                    # A 2xx (or a 3xx httpx did not follow) with no job id in it.
                    detail = (
                        (payload.get("detail") if isinstance(payload, dict) else None)
                        or r.text.strip()[:300]
                        or f"HTTP {r.status_code}"
                    )
                    typer.secho(f"submit failed for {line!r}: {detail}", fg="red", err=True)
                    _report_stdin_batch(ids, len(lines), stopped=True)
                    raise typer.Exit(1)
                ids.append(payload["id"])
                typer.echo(f"{payload['id']}\t{line}")
        _report_stdin_batch(ids, len(lines), stopped=False)
        return
    if not cmd:
        typer.secho("Command required (or use --stdin)", fg="red", err=True)
        raise typer.Exit(2)
    if count > 1:
        body["count"] = count
    if sweep:
        if count > 1:
            typer.secho("--sweep and --count are mutually exclusive", fg="red", err=True)
            raise typer.Exit(2)
        axes = _parse_sweep_axes(sweep)
        body["sweep"] = axes
    _refuse_non_utf8(body)
    if explain:
        with _client() as c:
            r = c.post("/resolve", json=body)
        _print_resolved(r.json())
        return
    with _client() as c:
        r = c.post("/submit", json=body)
    resp = r.json()
    typer.echo(json.dumps(resp, default=str))
    if "job_ids" in resp:
        # Array submit: summarize, then optionally stream-wait each member.
        ids = resp["job_ids"]
        rng = f"{ids[0]}..{ids[-1]}" if ids else "-"
        typer.secho(
            f"Submitted array A{resp['array_id']}: {resp['count']} jobs (ids {rng})",
            err=True,
        )
        for w in resp.get("warnings") or []:
            typer.secho(f"  ⚠ {w}", fg="yellow", err=True)
        for history in ("vram_history", "ram_history"):
            if resp.get(history):
                typer.echo(f"  {resp[history]}", err=True)
        if wait:
            # Wait on EVERY member, then fail if any did (as `job status A<id>`
            # does). `_stream_wait` exits the process, so calling it here ended
            # the command on member 0's verdict and never waited on the rest.
            rcs = []
            for jid in ids:
                typer.echo(f"--- member {jid} ---", err=True)
                rcs.append(_wait_for_exit(jid))
            sys.exit(1 if any(rcs) else 0)
        return
    note = _project_substitution_note(resp.get("project_label"), resp.get("project"))
    if note:
        # stderr, like every other human-facing line in this function: stdout
        # carries the submit JSON alone, so `job submit ... | jq .id` parses.
        typer.secho(note, err=True)
    for history in ("vram_history", "ram_history"):
        if resp.get(history):
            typer.echo(resp[history], err=True)
    if eta:
        banner = _eta_banner_line(resp)
        if banner:
            typer.echo(banner, err=True)
    if wait:
        _stream_wait(resp["id"])


def _project_substitution_note(label: str | None, project: str | None) -> str | None:
    """One line explaining why the scheduling project is not what was typed.

    Two different mechanisms can substitute a name, and naming the wrong one
    sends an operator to the wrong file: `canonical_project_name` folds case
    and `-`/`_` onto a REGISTERED spelling (`GAMMA` -> `gamma`)
    without ever consulting cwd, so "identity from cwd" would point at
    `roots:`, which had nothing to do with it.

    So this line reports what it can OBSERVE -- that the two names fold
    together -- rather than which mechanism caused the substitution, which it
    cannot. The response carries the two names and nothing else: `matched_root`
    is not a column on the job row, and putting it on `JobInfo` would make
    every other route report `null` for a job whose identity did come from cwd.
    Nor are the two separable by inspection here: when two registered projects
    fold onto the same key `canonical_project_name` REFUSES the fold and cwd
    decides, yet the names still fold together, so a `project_key` comparison
    reads exactly as it does for a real fold. `job submit --explain` carries
    `matched_root` and answers the question exactly.
    """
    if not label or not project or label == project:
        return None
    if project_key(label) == project_key(project):
        return f"project: {label} -> {project}  (same name once case and -/_ are folded)"
    return f"project: {label} -> {project}  (identity from cwd)"


def _fmt_seconds(s: int | None) -> str:
    if s is None:
        return "null"
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{s} ({h}h{m}m{sec}s)"


def _fmt_duration_short(s: float | None) -> str | None:
    """Render seconds as '42m' / '1h05m' / '2d3h'. None → None."""
    if s is None:
        return None
    s = max(0, int(round(s)))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    if s < 86400:
        h, rem = divmod(s, 3600)
        return f"{h}h{rem // 60:02d}m"
    d, rem = divmod(s, 86400)
    return f"{d}d{rem // 3600}h"


def _eta_banner_line(j: dict) -> str | None:
    """One-line ETA banner for `job submit` default-on rendering.

    Returns:
      - 'Estimated wall p50 …, p90 … (n=N prior runs)' when history is present
        (eta_basis = history-N=k with k ≥ MIN_SAMPLES).
      - 'ColdStart: insufficient history (n=k)' when history is too thin.
      - None when the broker reported no eta_basis at all (defensive).
    """
    basis = j.get("eta_basis")
    if not basis:
        return None
    if basis.startswith("history-N="):
        p50 = j.get("eta_p50_s")
        p90 = j.get("eta_p90_s")
        if p50 is None or p90 is None:
            return None
        n = basis.split("=", 1)[1]
        line = (
            f"Estimated wall p50 {_fmt_duration_short(p50)}, "
            f"p90 {_fmt_duration_short(p90)} (n={n} prior runs)"
        )
        if j.get("eta_clipped"):
            line += " ⚠ history max-wall-clipped"
        return line
    if basis.startswith("insufficient-history-N="):
        n = basis.split("=", 1)[1]
        return f"ColdStart: insufficient history (n={n})"
    if basis.startswith("ctest-cost-K="):
        p50 = j.get("eta_p50_s")
        if p50 is None:
            return None
        k = basis.split("=", 1)[1]
        return f"Estimated wall ~{_fmt_duration_short(p50)} (ctest cost-data, k={k} tests)"
    return None


def _eta_lines(j: dict) -> list[str]:
    """ETA lines for status/list/submit display.

    Display gates per BACKLOG.md spec:
      - running: show remaining ETA only when elapsed ≥ max(60s, 10% of p50)
      - queued/assigned: show start ETA + predicted total when available
      - cold-start bucket (eta_basis = insufficient-history-*): show that
        once, so users learn why no number appeared
    """
    lines: list[str] = []
    state = j.get("state")
    p50 = j.get("eta_p50_s")
    p90 = j.get("eta_p90_s")
    basis = j.get("eta_basis")
    clipped = j.get("eta_clipped")

    if state == "running":
        rem_p50 = j.get("eta_remaining_p50_s")
        rem_p90 = j.get("eta_remaining_p90_s")
        if rem_p50 is not None and p50 is not None:
            from datetime import datetime as _dt

            try:
                started = _dt.fromisoformat(j["started_at"])
                elapsed = (_dt.now(started.tzinfo) - started).total_seconds()
            except Exception:
                elapsed = None
            gate_ok = elapsed is not None and elapsed >= max(60.0, 0.1 * p50)
            if gate_ok:
                line = f"  eta: ~{_fmt_duration_short(rem_p50)} left (p90 ~{_fmt_duration_short(rem_p90)})"
                if clipped:
                    line += "  ⚠ history max-wall-clipped"
                lines.append(line)
                lines.append(f"  eta_basis: {basis}")
        elif basis and basis.startswith("insufficient-history"):
            lines.append(f"  eta: insufficient history ({basis})")
    elif state in ("queued", "assigned"):
        start = j.get("eta_start_p50_s")
        if p50 is not None:
            seg = [f"projected wall ~{_fmt_duration_short(p50)} (p90 ~{_fmt_duration_short(p90)})"]
            if start is not None:
                seg.insert(0, f"start in ~{_fmt_duration_short(start)}")
                if start > 0:
                    seg.append(f"finish in ~{_fmt_duration_short(start + p50)}")
            line = "  eta: " + " · ".join(seg)
            if clipped:
                line += "  ⚠ history max-wall-clipped"
            lines.append(line)
            lines.append(f"  eta_basis: {basis}")
        elif basis and basis.startswith("insufficient-history"):
            lines.append(f"  eta: insufficient history ({basis})")
    return lines


def _fmt_requires(req: dict | None) -> str:
    if not req:
        return "null"
    parts = []
    if req.get("gpu") is not None:
        parts.append(f"gpu={str(req['gpu']).lower()}")
    needs = req.get("needs") or []
    if needs:
        parts.append(f"needs={list(needs)}")
    arch = req.get("arch")
    if arch and arch != "any":
        parts.append(f"arch={arch}")
    os_v = req.get("os")
    if os_v and os_v != "any":
        parts.append(f"os={os_v}")
    if req.get("idempotent"):
        parts.append("idempotent=true")
    return " ".join(parts) if parts else "null"


_SOURCE_LABEL = {
    "cli": "cli flag",
    "project_default": "project default",
    "profile": "profile",
    "global": "global",
}


def _print_resolved(resolved: dict) -> None:
    """Pretty-print a ResolvedConfig payload from POST /resolve."""
    typer.echo(f"resolved config for project {resolved['project']}:")
    rows: list[tuple[str, str, str]] = []

    def _row(label: str, fr: dict, fmt: Callable[[Any], str] = str) -> None:
        val = fr["value"]
        rendered = fmt(val) if val is not None else "null"
        raw_source = fr["source"]
        source = _SOURCE_LABEL.get(raw_source) or str(raw_source)
        rows.append((label, rendered, source))

    _row("priority", resolved["effective_priority"])
    _row("host_pin", resolved["effective_host_pin"])
    _row("max_wall_s", resolved["effective_max_wall_s"], _fmt_seconds)
    _row("idle_timeout_s", resolved["effective_idle_timeout_s"], _fmt_seconds)
    _row("checkpoint_grace_s", resolved["effective_checkpoint_grace_s"], _fmt_seconds)
    _row(
        "preemptible",
        resolved["effective_preemptible"],
        lambda v: "true" if v else "false",
    )
    _row("requires", resolved["effective_requires"], _fmt_requires)
    _row(
        "escalate_to_arc",
        resolved["effective_escalate_to_arc"],
        lambda v: "true" if v else "false",
    )
    width = max(len(label) for label, _, _ in rows)
    for label, rendered, source in rows:
        typer.echo(f"  {label:<{width}}  {rendered:<24}  [source: {source}]")
    sw = resolved.get("submit_warning")
    typer.echo(f"  submit_warning: {sw if sw else 'none'}")
    # `--explain` is the dry run an operator reads to answer "why did this get
    # that priority?". When the identity came from cwd rather than from the
    # name they typed, the answer IS the root -- printing only `project` leaves
    # the surface built for that question unable to answer it. Rendered only
    # when rule 2 fired: `matched_root` is None whenever cwd was not consulted.
    matched_root = resolved.get("matched_root")
    # Not `label`: that name is already bound to a `str` by the row loop
    # above, and rebinding it to an `Any | None` is a type error.
    submitted_as = resolved.get("project_label")
    if matched_root:
        typer.echo(f"  identity from cwd: root {matched_root} (submitted as {submitted_as})")
    elif submitted_as and submitted_as != resolved.get("project"):
        # Rule 1 alone changed the name (`PROJECT-C` -> `project-c`). Without
        # this line the dry run showed only the registered spelling and never
        # what was typed (audit 2026-09-02).
        typer.echo(f"  identity by spelling: registered name (submitted as {submitted_as})")


def exit_for(state: str, exit_code: int | None) -> int:
    """The CLI exit status for a job that ended in `state`. Every command that
    reports a job's outcome uses this one mapping: `job wait`, `job submit
    --wait`, `job logs -f`, `job status` (and --watch), and arrays.

    0 only for `completed`. Every other terminal state (failed, cancelled,
    preempted, orphaned, scheduling_timeout) is nonzero, even when its writer
    left exit_code NULL, as the sweeper's orphan, a scheduling timeout, a queued
    cancel, cwd_unreachable and a drain-refused preempt all do. A real nonzero
    exit_code passes through; otherwise it is 1. cancelled and preempted are
    deliberately nonzero: the job did not finish its work, so
    `job submit --wait ... && next` must not run `next`.

    A signal death is recorded as Popen's negative returncode (-15 for SIGTERM);
    it maps to the shell's 128+N (143), not to the low 8 bits of -15 (241).
    """
    if state not in TERMINAL_STATES:
        raise ValueError(f"exit_for: {state!r} is not a terminal state")
    status = 128 - exit_code if exit_code is not None and exit_code < 0 else exit_code
    # sys.exit keeps the low 8 bits only; a multiple of 256 would read as success.
    # That holds for the 128+N of a negative code too: -128 is 256.
    if status and status % 256:
        return status
    return 0 if state == JobState.COMPLETED and not exit_code else 1


def _stream_wait(job_id: int) -> None:
    sys.exit(_wait_for_exit(job_id))


# A broker restart (a release deploy, a host reboot) ends every open /wait
# stream with no terminal event while the job runs on. A wait reconnects for
# this long before it gives up: a deploy restarts the broker in about 15 s, and
# the 2026-12-04 host reboot took about 3 minutes.
WAIT_RECONNECT_S = 600.0
# Seconds between reconnect attempts; the last value repeats.
_WAIT_BACKOFF_S = (1.0, 2.0, 4.0, 8.0, 10.0)
# What a restarting broker, or a proxy in front of one, answers. Any other
# 4xx/5xx is a real answer and ends the wait as before.
_WAIT_TRANSIENT_STATUS = frozenset({502, 503, 504})


@dataclass
class _WaitState:
    offset: int = 0  # log bytes already shown: the last log event's SSE id
    shown: bool = False  # some log output was printed
    connected: bool = False  # a /wait request got an answer at least once
    resumed: bool = False  # the current connection replaces a dropped one
    hide_log: bool = False  # the broker ignored ?offset=, so its replay is hidden
    heard: bool = False  # the current connection delivered at least one line
    drop: str = ""  # why the last connection ended without an outcome


def _wait_for_exit(job_id: int) -> int:
    """Stream the job's log until its terminal event; return its CLI exit status.

    A dropped stream is not an outcome: the broker restarted or the network
    blinked, and the job is still running on its worker. Reconnect from the
    byte offset of the last log event shown (its SSE id), so no output repeats,
    until WAIT_RECONNECT_S pass with no connection that delivers anything.
    A broker too old to resume replays the log from the start; that replay is
    hidden rather than printed twice.
    """
    st = _WaitState()
    lost_at: float | None = None
    attempt = 0
    with _client() as c:
        while True:
            try:
                rc = _wait_once(c, job_id, st)
                why = st.drop
            except (httpx.TransportError, BrokerUnreachable) as e:
                if not st.connected:
                    # Never reached the broker: fail now, with the diagnostic
                    # main() prints for every other command (exit 2).
                    raise
                rc, why = None, f"{type(e).__name__}: {e}"
            if rc is not None:
                return rc
            now = time.monotonic()
            if lost_at is None or st.heard:
                lost_at, attempt = now, 0
                typer.secho(
                    f"job {job_id}: lost the broker ({why}); reconnecting for up to "
                    f"{WAIT_RECONNECT_S:.0f}s",
                    fg="yellow",
                    err=True,
                )
            elif now - lost_at >= WAIT_RECONNECT_S:
                typer.secho(
                    f"job {job_id}: wait ended with no terminal state (no broker for "
                    f"{now - lost_at:.0f}s); the job may still be running: "
                    f"`job status {job_id}`",
                    fg="red",
                    err=True,
                )
                return 1
            time.sleep(_WAIT_BACKOFF_S[min(attempt, len(_WAIT_BACKOFF_S) - 1)])
            attempt += 1
            st.resumed = True


# The SSE spec ends a line at CRLF, CR or LF and nowhere else.
_SSE_EOL = re.compile(rb"\r\n|\r|\n")


def _sse_lines(s: httpx.Response) -> Iterator[str]:
    """The lines of an SSE body, split where the spec splits them.

    httpx's iter_lines is str.splitlines, which also breaks at U+2028/U+2029,
    FF, VT, NEL and FS/GS/RS: the text after one of those in a log line came
    back as a line with no `data:` field and was dropped. The split is on bytes,
    so a chunk boundary inside a character cannot matter (no UTF-8 sequence
    holds a CR or LF byte); a CR at the end of a chunk waits for the next one,
    which may hold the LF of its CRLF.
    """
    pending = b""
    for chunk in s.iter_bytes():
        pending += chunk
        held = b"\r" if pending.endswith(b"\r") else b""
        *lines, rest = _SSE_EOL.split(pending[: len(pending) - len(held)])
        pending = rest + held
        for line in lines:
            yield line.decode("utf-8", "replace")
    if pending.endswith(b"\r"):
        yield pending[:-1].decode("utf-8", "replace")


def _wait_once(c: JobdClient, job_id: int, st: _WaitState) -> int | None:
    """One /wait connection: the CLI exit status once the outcome is known, or
    None if the stream dropped first. Raises BrokerUnreachable if the connection
    cannot be opened, httpx.TransportError if it drops."""
    path = f"/wait/{job_id}?offset={st.offset}" if st.offset else f"/wait/{job_id}"
    st.heard = False
    with c.stream("GET", path, timeout=None) as s:
        st.connected = True
        # A restarting broker, or a proxy in front of one, answered: the same
        # outage a reconnect rides out, on the first request as on a later
        # one. Only a broker that nothing answers for fails at once.
        if s.status_code in _WAIT_TRANSIENT_STATUS:
            st.drop = f"the broker answered {s.status_code}"
            return None
        # An unknown job id used to stream nothing and exit 0 — `job logs -f 99`
        # looked like a job with no output rather than a typo (audit
        # 2026-07-24). Reading the body is safe here: an error response is
        # small and un-streamed.
        if s.status_code >= 400:
            s.read()
            typer.secho(f"job {job_id}: {s.text.strip()[:300]}", fg="red", err=True)
            return 1
        # Fields collect until the blank line that ends an SSE event, so an
        # event cut off by a drop is never half-shown and the offset moves only
        # with output that was printed.
        event = ev_id = None
        data: list[str] = []
        for line in _sse_lines(s):
            if st.resumed and not st.heard:
                # Said only once the new connection delivers: a broker that
                # accepts and closes at once has not come back.
                typer.secho(f"job {job_id}: reconnected", fg="yellow", err=True)
            st.heard = True
            if line.startswith("event: "):
                event = line[7:].strip()
            elif line.startswith("id: "):
                ev_id = line[4:].strip()
            elif line.startswith("data: "):
                data.append(line[6:])
            elif not line:
                # The verdict comes from the `terminal` event alone. A log line
                # is never parsed: a workload that prints `{"state": ...}` used
                # to end the wait early with an exit status read out of its own
                # output.
                if event == "terminal":
                    parsed = json.loads("\n".join(data))
                    typer.echo(f"[terminal] {parsed}", err=True)
                    return exit_for(parsed["state"], parsed.get("exit_code"))
                if event == "error":
                    # The job is gone (deleted mid-wait): no reconnect brings
                    # back an outcome.
                    for d in data:
                        typer.echo(d)
                    typer.secho(
                        f"job {job_id}: wait ended with no terminal state", fg="red", err=True
                    )
                    return 1
                if data:
                    _show_log(job_id, st, ev_id, data)
                event = ev_id = None
                data = []
    st.drop = "the stream ended with no terminal state"
    return None


def _show_log(job_id: int, st: _WaitState, ev_id: str | None, data: list[str]) -> None:
    if st.resumed and ev_id is None and (st.offset or st.shown):
        # No id on a resumed stream: the broker predates ?offset= and is
        # replaying the log from byte 0, which would repeat what was shown.
        if not st.hide_log:
            st.hide_log = True
            typer.secho(
                f"job {job_id}: this broker cannot resume the log; output after the "
                f"reconnect is not shown (`job logs {job_id}` has it)",
                fg="yellow",
                err=True,
            )
        return
    # An event's data lines join with LF, as the spec says, and are printed as
    # they are: the newlines are the log's own. Echoing each line with its own
    # newline added one at every event boundary.
    typer.echo("\n".join(data), nl=False)
    st.shown = True
    if ev_id is not None:
        st.offset = int(ev_id)


def _worker_health_banner(client: JobdClient) -> None:
    """Emit a one-line banner if any worker is offline or stale. Silent when healthy.

    Reports the broker's OWN verdict (`WorkerInfo.state`) rather than
    re-deriving staleness from last_heartbeat here (audit 2026-07-24 Q1). The
    local `STALE_HEARTBEAT_SECONDS = 60` this replaces duplicated the DEFAULT
    of the broker's `JOBD_STALE_WORKER_THRESHOLD_S`, so an operator who tuned
    that threshold got one answer from `job workers` and a contradictory one
    from this banner. Identical defect to the MCP server's `STALE_AFTER_S`,
    deleted in #60 — this was the second call site.
    """
    try:
        r = client.get("/workers")
    except (BrokerUnreachable, BrokerServerError, BrokerRefusal):
        return
    workers = r.json()
    if not workers:
        typer.secho("⚠ no workers registered — nothing will dispatch", fg="yellow")
        return
    bad: list[str] = []
    for w in workers:
        state = w.get("state")
        if state and state != "online":
            bad.append(f"{w['host']} ({state})")
    if bad:
        typer.secho(f"⚠ worker health: {', '.join(bad)}", fg="yellow")


def _parse_array_token(s: str) -> int | None:
    """Parse an array id token like `A42` / `a42` → 42. Returns None if `s` is
    not in that form (so callers can distinguish a bad value from a plain int).

    `isdecimal`, not `isdigit`: `isdigit` is also true of superscripts and
    circled digits ("A²"), which int() refuses. int() also refuses more than
    4300 digits; such a token is not an array id either.
    """
    if len(s) < 2 or s[0] not in ("A", "a") or not s[1:].isdecimal():
        return None
    try:
        return int(s[1:])
    except ValueError:
        return None


@app.command(name="list")
def list_jobs(
    state: str | None = typer.Option(None),
    project: str | None = typer.Option(None),
    warnings: bool = typer.Option(
        False,
        "--warnings",
        help="Show only jobs that currently show a warning (queue warnings only while queued).",
    ),
    array: str | None = typer.Option(
        None, "--array", help="show only members of an array, e.g. --array A42"
    ),
    limit: int | None = typer.Option(
        None,
        "--limit",
        "-n",
        help=f"Max jobs to show (default: {_LIST_DEFAULT_LIMIT}). --array shows the whole array.",
    ),
    show_all: bool = typer.Option(False, "--all", help="Show every matching job (no limit)."),
):
    """List jobs, newest first.

    Bounded by default (audit 2026-07-12): a broker with retention off holds
    every job it has ever run, and this used to dump all of them. The MCP
    surface already capped its output; the human CLI did not.
    """
    array_id: int | None = None
    if array is not None:
        array_id = _parse_array_token(array)
        if array_id is None:
            typer.secho(
                f"invalid --array value {array!r}; expected A<id> like A42", fg="red", err=True
            )
            raise typer.Exit(2)

    # --array shows the complete array (a truncated array is a lie about its
    # shape); everything else is capped unless the user opts out.
    if show_all:
        effective_limit = None
    elif limit is not None:
        effective_limit = limit
    elif array_id is not None:
        effective_limit = None
    else:
        effective_limit = _LIST_DEFAULT_LIMIT

    with _client() as c:
        _worker_health_banner(c)
        params: dict[str, str | bool | int] = {}
        if state:
            params["state_filter"] = state
        if project:
            params["project"] = project
        if warnings:
            params["warnings_only"] = True
        if array_id is not None:
            params["array_id"] = array_id
        if effective_limit is not None:
            params["limit"] = effective_limit
        r = c.get("/jobs", params=params)
        jobs = r.json()
        try:
            total = int(r.headers.get("X-Total-Count", len(jobs)))
        except (TypeError, ValueError):
            total = len(jobs)
        state_by_id: dict[int, str | None] = {j["id"]: j["state"] for j in jobs}
        # A parent off this page (filtered out by --state/--project, or past the
        # limit) is read from the broker: marked from the page alone, every such
        # parent showed ⧖, a completed one included. A parent the broker no longer
        # has (retention) is marked ?: its state is unknown, not pending.
        parents = dict.fromkeys(d for j in jobs for d in j.get("depends_on") or [])
        for d in [p for p in parents if p not in state_by_id]:
            try:
                state_by_id[d] = c.get(f"/jobs/{d}").json()["state"]
            except BrokerRefusal as e:
                if e.status_code != 404:
                    raise
                state_by_id[d] = None
        for j in jobs:
            typer.echo(
                f"{j['id']:>5}  {j['state']:>10}  {j['project']:>20}  {' '.join(j['cmd'])[:80]}"
            )
            if j.get("array_id"):
                typer.echo(f"  array: A{j['array_id']} #{j['array_index']}/{j['array_size']}")
            deps = j.get("depends_on") or []
            if deps:
                parts = []
                for d in deps:
                    st = state_by_id[d]
                    if st is None:
                        mark = "?"
                    elif st == "completed":
                        mark = "✓"
                    else:
                        mark = "✗" if st in TERMINAL_FAIL_STATES else "⧖"
                    parts.append(f"{d}{mark}")
                typer.echo(f"  deps: {' '.join(parts)}")
            if j.get("warning"):
                typer.secho(f"  ⚠ {j['warning']}", fg="yellow")
            for line in _eta_lines(j):
                typer.echo(line)

        # Never truncate silently — say what was withheld and how to see it.
        if total > len(jobs):
            typer.secho(
                f"… showing {len(jobs)} of {total} — use --limit N, or --all for everything",
                fg="cyan",
            )


def _reason_text(reason: str) -> str:
    """`termination_reason` as `job status` shows it. `oom_killed` is spelled out:
    its exit code (-9, -15, 137, 143) reads like a kill someone ordered."""
    if reason == "oom_killed":
        return "oom_killed (out of memory: the job hit its limit or the machine ran out)"
    return reason


def _render_status(j: dict) -> str:
    lines = [
        f"job {j['id']}  state={j['state']}  project={j['project']}  priority={j['priority']}",
        f"  host_pin={j['host_pin']}  worker={j.get('worker') or '-'}  preemptible={j.get('preemptible', False)}",
        f"  submitted={j.get('submitted_at') or '-'}",
        f"  started  ={j.get('started_at') or '-'}",
        f"  finished ={j.get('finished_at') or '-'}",
        f"  exit_code={j.get('exit_code')}",
        f"  cmd: {' '.join(j['cmd'])[:100]}",
    ]
    if j.get("termination_reason"):
        lines.append(f"  reason   ={_reason_text(j['termination_reason'])}")
    if j.get("max_retries"):
        held = f"  next attempt not before {j['not_before']}" if j.get("not_before") else ""
        lines.append(f"  retries  ={j.get('attempt', 0)}/{j['max_retries']} used{held}")
    if j.get("peak_vram_gb") is not None:
        how = "whole card, upper bound" if j.get("peak_vram_method") == "card" else "per process"
        lines.append(f"  peak_vram={j['peak_vram_gb']:g} GB ({how})")
    if j.get("peak_ram_gb") is not None:
        lines.append(f"  peak_ram ={j['peak_ram_gb']:g} GB")
    if j.get("warning"):
        lines.append(f"  ⚠ {j['warning']}")
    lines.extend(_eta_lines(j))
    return "\n".join(lines)


# Array aggregation needs every terminal state so --watch can't hang on a
# preempted/orphaned/scheduling_timeout member. This aliases the canonical
# models.TERMINAL_STATES — the single-job TERMINAL_STATES above used to be a
# narrow {completed, failed, cancelled} copy that diverged from this set;
# unifying on models.py removed that split. The exit status goes through exit_for.
_ARRAY_TERMINAL = TERMINAL_STATES


def _render_array_status(jobs: list[dict], array_id: int) -> str:
    from collections import Counter

    tally = Counter(j["state"] for j in jobs)
    n = len(jobs)
    done = sum(v for s, v in tally.items() if s in _ARRAY_TERMINAL)
    lines = [
        f"array A{array_id}  {n} members  {done}/{n} terminal",
        "  " + "  ".join(f"{s}={tally[s]}" for s in sorted(tally)),
    ]
    for j in sorted(jobs, key=lambda x: x.get("array_index") or 0):
        lines.append(
            f"  #{j.get('array_index'):>3}  {j['id']:>6}  {j['state']:>10}  exit={j.get('exit_code')}"
        )
    return "\n".join(lines)


def _status_array(c, array_id: int, watch: bool, interval: float) -> None:
    def fetch() -> list[dict]:
        # An array with no members is one the broker does not have, with or
        # without --watch: the watch loop used to redraw "0 members" forever.
        jobs = c.get("/jobs", params={"array_id": array_id}).json()
        if not jobs:
            typer.secho(f"no such array: A{array_id}", fg="red", err=True)
            raise typer.Exit(1)
        return jobs

    def exit_code(jobs: list[dict]) -> int:
        # 1 once any member has ended without succeeding (see exit_for), even
        # while others still run: that outcome is already decided. A member
        # still running is not a failure, so a live array is 0 until then.
        ended = (j for j in jobs if j["state"] in _ARRAY_TERMINAL)
        return 1 if any(exit_for(j["state"], j.get("exit_code")) for j in ended) else 0

    if not watch:
        jobs = fetch()
        typer.echo(_render_array_status(jobs, array_id))
        sys.exit(exit_code(jobs))
    try:
        while True:
            jobs = fetch()
            sys.stdout.write("\x1b[2J\x1b[H")
            sys.stdout.write(_render_array_status(jobs, array_id) + "\n")
            sys.stdout.flush()
            if all(j["state"] in _ARRAY_TERMINAL for j in jobs):
                sys.exit(exit_code(jobs))
            time.sleep(interval)
    except KeyboardInterrupt:
        sys.exit(130)


@app.command()
def status(
    target: str = typer.Argument(..., help="job id, or an array id like A42"),
    watch: bool = typer.Option(False, "--watch", "-w", help="poll until terminal"),
    interval: float = typer.Option(
        2.0,
        "--interval",
        parser=_finite_float(minimum=0),
        metavar="FLOAT",
        help="poll interval seconds (with --watch)",
    ),
):
    """Print one job's state, or an array's aggregate state when target=A<id>.

    With --watch, redraw until the job (or every array member) is terminal.
    """
    array_id = _parse_array_token(target)
    with _client() as c:
        if array_id is not None:
            _status_array(c, array_id, watch, interval)
            return
        try:
            job_id = int(target)
        except ValueError:
            typer.secho(
                f"invalid target {target!r}; expected a job id or an array id like A42",
                fg="red",
                err=True,
            )
            raise typer.Exit(2) from None
        if not watch:
            r = c.get(f"/jobs/{job_id}")
            j = r.json()
            typer.echo(_render_status(j))
            # A live job's status is a read, not a verdict: 0.
            sys.exit(
                exit_for(j["state"], j.get("exit_code")) if j["state"] in TERMINAL_STATES else 0
            )
        try:
            while True:
                r = c.get(f"/jobs/{job_id}")
                j = r.json()
                sys.stdout.write("\x1b[2J\x1b[H")
                sys.stdout.write(_render_status(j) + "\n")
                sys.stdout.flush()
                if j["state"] in TERMINAL_STATES:
                    sys.exit(exit_for(j["state"], j.get("exit_code")))
                time.sleep(interval)
        except KeyboardInterrupt:
            sys.exit(130)


@app.command()
def cancel(
    job_id: int,
    reason: str | None = typer.Option(
        None, "--reason", help="why; recorded on the job_cancelled event (job events)"
    ),
):
    """Cancel a job. A queued job goes straight to cancelled; a running one is
    signalled, and its worker SIGTERMs the workload (SIGKILL after a grace)."""
    with _client() as c:
        job = c.cancel(job_id, reason=reason)
        typer.echo(json.dumps(job, default=str))


@app.command()
def adopt(
    pid: int = typer.Option(..., "--pid", help="PID of the already-running process, on THIS host"),
    project: str = typer.Option(..., "--project", help="project to list/price the job under"),
    gpu: bool = typer.Option(False, "--gpu", help="the process uses the GPU"),
    vram_gb: float = typer.Option(
        0.0,
        "--vram-gb",
        parser=_finite_float(),
        metavar="FLOAT",
        help="GPU memory to reserve for it (implies --gpu)",
    ),
    host: str | None = typer.Option(
        None,
        "--host",
        help="worker name of THIS host [default: $JOBD_WORKER_HOST, else the hostname]",
    ),
):
    """Register a process you already started (nohup, tmux, ...) as a jobd job.

    Run it on the host where the process lives. Nothing is launched: that host's
    worker watches the PID, and the job is `running` until the process exits.
    jobd did not fork it, so its exit code is unknowable — it ends `orphaned`
    (adopted_exit_unobserved), never `completed`; use --depends-on-any-exit to
    queue work behind it. No logs are captured. `job cancel` SIGTERMs the PID.
    See docs/adoption.md.
    """
    try:
        ident = procident.read_identity(pid)
    except (procident.AdoptUnsupported, ProcessLookupError, PermissionError, ValueError) as e:
        typer.secho(f"cannot adopt pid {pid}: {e}", fg="red", err=True)
        raise typer.Exit(code=1) from None
    body = {
        "pid": ident.pid,
        "start_ticks": ident.start_ticks,
        "host": host or os.environ.get("JOBD_WORKER_HOST") or socket.gethostname(),
        "project": project,
        "cmd": ident.cmd,
        "cwd": ident.cwd,
        "gpu": gpu,
        "vram_gb": vram_gb,
        "submitted_via": "cli",
    }
    with _client() as c:
        typer.echo(json.dumps(c.adopt(body), default=str))


@app.command()
def preempt(job_id: int):
    """Signal a running/assigned preemptible job to terminate (SIGTERM with
    grace, then SIGKILL). Final state will be 'preempted'. Refused if the job
    is not running/assigned or not preemptible."""
    with _client() as c:
        try:
            job = c.preempt(job_id)
        except BrokerRefusal as e:
            typer.secho(f"refused ({e.status_code}): {e.detail}", fg="red", err=True)
            raise typer.Exit(code=1) from None
        typer.echo(json.dumps(job, default=str))


@app.command(name="preempt-blockers")
def preempt_blockers(
    job_id: int,
    force: bool = typer.Option(
        False,
        "--force",
        help="Drop the priority guard — preempt blockers at equal-or-higher priority too.",
    ),
):
    """Manual escalation: find a preemptible blocker for queued JOB_ID on
    its eligible workers and signal it now (skips the sweeper's 5-min
    queue-age and runtime guards). Use this to fire auto-preempt
    immediately instead of waiting for the next sweep."""
    with _client() as c:
        try:
            r = c.post(f"/jobs/{job_id}/preempt-blockers", params={"force": force})
        except BrokerRefusal as e:
            typer.secho(f"refused ({e.status_code}): {e.detail}", fg="red", err=True)
            raise typer.Exit(code=1) from None
        body = r.json()
        if body.get("signaled") is None:
            typer.secho(f"no blocker signaled: {body.get('reason')}", fg="yellow")
            # 3, not 2: exit 2 means broker-unreachable/server-error (see
            # main()'s code map) and scripts must be able to tell "nothing
            # to preempt" from "broker down".
            raise typer.Exit(code=3)
        typer.echo(json.dumps(body, default=str))


@app.command()
def wait(job_id: int):
    """Block until a job reaches a terminal state, streaming its log. Exits 0
    only if it completed; otherwise its own nonzero exit code, else 1, so it
    composes in a shell pipeline."""
    _stream_wait(job_id)


@app.command()
def logs(
    job_id: int,
    tail: int = typer.Option(8192, "--tail", "-n", help="bytes to show from end of log"),
    follow: bool = typer.Option(
        False,
        "--follow",
        "-f",
        help="replay the log from the start and keep streaming until the job is "
        "terminal (then exit with the job's own exit code) — `pueue follow` / "
        "`tail -f` muscle memory. --tail is ignored in this mode.",
    ),
):
    """Print the tail of a job's captured stdout+stderr. Handy for post-mortem
    on a finished job without SSHing to the worker."""
    if follow:
        _stream_wait(job_id)
        return
    with _client() as c:
        r = c.get(f"/jobs/{job_id}/output", params={"tail": tail})
        body = r.json()
        if body["size_bytes"] == 0:
            # A pruned log and a never-written one both leave nothing on disk,
            # but they mean opposite things — don't report a job that emitted
            # megabytes as having produced no output (audit 2026-07-12).
            if body.get("pruned"):
                when = (body.get("pruned_at") or "")[:10]
                typer.secho(
                    f"[log for job {job_id} was pruned by retention"
                    f"{f' on {when}' if when else ''}; the job record is still available "
                    f"via `job status {job_id}`]",
                    fg="yellow",
                )
            else:
                typer.secho(f"[no log captured for job {job_id}]", fg="yellow")
            return
        if body["truncated"]:
            typer.secho(
                f"[truncated: showing last {body['returned_bytes']} of {body['size_bytes']} bytes]",
                fg="yellow",
                err=True,
            )
        typer.echo(body["tail"], nl=False)


@app.command()
def workers():
    """List registered workers and their health status."""
    with _client() as c:
        data = c.workers()
        typer.echo(json.dumps(data, default=str))


@app.command(name="gpu-holders")
def gpu_holders(
    only_unknown: bool = typer.Option(
        False,
        "--only-unknown",
        help="Audit 2026-05-18 spec-review (S5 fix): filter to PIDs the "
        "broker does NOT recognize as currently-running jobs (kill-or-STOP "
        "decision surface).",
    ),
):
    """Probe the broker host for GPU-holding processes (NVML ∪ fuser).

    Audit 2026-05-18 (runtime-zombies S5): NVML returns [N/A] for some
    held-GPU processes; `fuser -v /dev/nvidia*` catches what NVML
    misses. Probes the broker host, which is rarely the GPU host —
    primarily useful when the broker and a worker share a host, or for
    operators ssh'd to the GPU host running a local broker.
    """
    with _client() as c:
        r = c.get("/gpu-holders")
        rows = r.json()
        if only_unknown:
            rows = [h for h in rows if not h.get("known", False)]
        typer.echo(json.dumps(rows, default=str))


@app.command()
def ping(
    # Unchecked, `nan`, `inf`, a negative or 0 reached the socket, which refused
    # it, and the refusal was reported as an unreachable broker.
    timeout: float = typer.Option(
        5.0,
        "--timeout",
        "-t",
        parser=_finite_float(minimum=0, exclusive=True),
        metavar="FLOAT",
        help="HTTP timeout in seconds",
    ),
    json_output: bool = typer.Option(False, "--json", help="emit JSON instead of human text"),
):
    """Probe the broker /health endpoint and report reachability + latency.

    Diagnostic for connectivity questions (off-LAN, post-restart, "is it me
    or the broker?"). Exits 0 if /health returned status=ok, 2 otherwise.
    """
    start = time.monotonic()
    error: str | None = None
    payload: dict[str, Any] | None = None
    kind: str | None = None
    hint: str = ""
    # Did the broker send us bytes? A 401 is not "unreachable" — conflating the
    # two is what made this command mislead its own author on 2026-09-02.
    answered = False

    try:
        with JobdClient(base_url=BASE, timeout=(timeout, timeout)) as c:
            r = c.get("/health")
            answered = True
            body = r.json()
            if isinstance(body, dict):
                payload = body
            else:
                # JSON, but not jobd's: `(payload or {}).get` below raised
                # AttributeError on it, on the command meant to diagnose
                # exactly this (a JOBD_URL that names some other service).
                error = f"/health answered {json.dumps(body)[:200]}, not a JSON object"
                hint = "something answered, but not as a jobd broker does; check JOBD_URL"
    except BrokerUnreachable as e:
        error = str(e)
        kind = e.kind
        hint = e.hint
    except BrokerServerError as e:
        answered = True
        kind = "server_error"
        hint = (
            "the broker answered, so the network path and the process are both fine — "
            "this is a fault inside the broker; check its logs"
        )
        error = f"broker error: {e}"
    except BrokerRefusal as e:
        answered = True
        kind = "refusal"
        if e.status_code in (401, 403):
            hint = (
                "the broker answered and rejected the credential, so it is running and "
                "reachable — set JOBD_API_TOKEN to the token the broker was started with"
            )
        else:
            hint = "the broker answered and refused the request"
        error = f"broker error: {e}"
    except Exception as e:
        error = f"{type(e).__name__}: {e}"

    elapsed_ms = int((time.monotonic() - start) * 1000)
    healthy = error is None and (payload or {}).get("status") == "ok"

    if json_output:
        result = {
            "broker": BASE,
            "reachable": answered,
            "healthy": healthy,
            "latency_ms": elapsed_ms,
            "version": (payload or {}).get("version"),
            "error": error,
            "kind": kind,
            "hint": hint or None,
        }
        typer.echo(json.dumps(result))
    else:
        typer.echo(f"broker:  {BASE}")
        if healthy:
            typer.echo("health:  ok")
            typer.echo(f"version: {(payload or {}).get('version', '?')}")
            typer.echo(f"latency: {elapsed_ms}ms")
        else:
            if answered:
                typer.secho("health:  reachable, but not healthy", fg="yellow", err=True)
            else:
                typer.secho(f"health:  unreachable ({kind or 'network'})", fg="red", err=True)
            typer.echo(f"latency: {elapsed_ms}ms")
            if error:
                typer.echo(f"error:   {error}", err=True)
            if hint:
                typer.echo(f"hint:    {hint}", err=True)

    if not healthy:
        raise typer.Exit(code=2)


@app.command(name="delete-worker")
def delete_worker(host: str):
    """Remove a worker from the broker registry. The worker must be offline
    (stop the worker process first, or wait for the sweeper to mark it offline)."""
    with _client() as c:
        try:
            result = c.delete_worker(host)
        except BrokerRefusal as e:
            typer.secho(f"refused ({e.status_code}): {e.detail}", fg="red", err=True)
            raise typer.Exit(code=1) from None
        typer.echo(json.dumps(result, default=str))


@app.command()
def classify(cmd: str):
    """Show which classifier rule a command matches, and the profile it implies.
    Use it to check routing before you submit."""
    with _client() as c:
        r = c.post("/classify", json={"cmd": cmd})
        r.raise_for_status()
        typer.echo(json.dumps(r.json(), indent=2))


# no_args_is_help, as on `app` and `fleet_app`: bare `job projects` exited 2
# with "Missing command." instead of listing its subcommands.
projects_app = typer.Typer(no_args_is_help=True, help="Manage project priorities.")
app.add_typer(projects_app, name="projects")

from job_cli.fleet import fleet_app  # noqa: E402  # circular-safe: fleet imports _client lazily

app.add_typer(fleet_app, name="fleet")


def _entry_priority(v) -> int:
    """Server now returns ProjectEntry-shaped dicts {priority, defaults}.
    Handle both shapes for forward/backward compatibility."""
    if isinstance(v, dict):
        return int(v.get("priority", 0))
    return int(v)


def _echo_project_write(typed: str, body: dict) -> None:
    """Echo the project the server ACTUALLY wrote, not the one that was typed.

    The server folds a spelling onto the registered project, so `job projects
    set leaf_assay 65` re-prices `leaf-assay` and the typed name is absent
    from the returned table. This used to index that table by the typed name and
    die with KeyError after the write had already landed -- the write succeeded
    and the CLI reported a crash. Reading the resolved name the server reports
    is what makes the fold visible instead of fatal: say when the name moved,
    rather than printing the typed spelling beside another project's priority.
    """
    if "project" in body and "projects" in body:
        resolved, table = body["project"], body["projects"]
    else:
        # A broker older than 0.5.41 answers with the bare table and cannot say
        # which key it wrote. Assuming the typed name is what put this bug in
        # production, so assume it only where nothing better exists, and never
        # let the assumption crash: skew runs both ways and the CLI upgrades
        # independently of the broker.
        resolved, table = typed, body
    entry = table.get(resolved)
    if entry is None:
        typer.echo(
            f"{typed} -> written, but this broker does not report which project it "
            f"resolved to; run `job projects list` to confirm"
        )
        return
    priority = _entry_priority(entry)
    if resolved == typed:
        typer.echo(f"{typed} -> {priority}")
    else:
        typer.echo(f"{typed} -> {resolved} -> {priority}  (folded onto registered spelling)")


@projects_app.command("list")
def projects_list():
    """List projects with their effective priority and any defaults."""
    with _client() as c:
        r = c.get("/projects")
        items = r.json()
        for name, entry in sorted(items.items(), key=lambda kv: -_entry_priority(kv[1])):
            pri = _entry_priority(entry)
            defaults = entry.get("defaults") if isinstance(entry, dict) else None
            extras = ""
            if defaults:
                bits = []
                if defaults.get("host_pin"):
                    bits.append(f"host={defaults['host_pin']}")
                if defaults.get("max_wall_s") is not None:
                    bits.append(f"max_wall={defaults['max_wall_s']}s")
                if defaults.get("idle_timeout_s") is not None:
                    bits.append(f"idle={defaults['idle_timeout_s']}s")
                if defaults.get("checkpoint_grace_s") is not None:
                    bits.append(f"ckpt_grace={defaults['checkpoint_grace_s']}s")
                if defaults.get("preemptible") is not None:
                    bits.append(f"preemptible={str(defaults['preemptible']).lower()}")
                req = defaults.get("requires")
                if req:
                    if req.get("gpu"):
                        bits.append("gpu")
                    if req.get("needs"):
                        bits.append(f"needs={list(req['needs'])}")
                if bits:
                    extras = "  defaults: " + " ".join(bits)
            roots = entry.get("roots") if isinstance(entry, dict) else None
            if roots:
                extras += "  roots=" + ",".join(roots)
            typer.echo(f"{name:>30}  {pri:>3}{extras}")


@projects_app.command("set")
def projects_set(name: str, priority: int):
    """Set a project's priority (0-100). Persists as a runtime override; the
    projects.yaml baseline stays git-owned."""
    with _client() as c:
        # Percent-encoded: spliced raw, `../reload` normalised to `/reload` and
        # ran the config reload instead of a write (audit 2026-09-02).
        r = c.post(f"/projects/{quote(name, safe='')}", json={"priority": priority})
        r.raise_for_status()
        _echo_project_write(name, r.json())


# ignore_unknown_options: Click reads any dash-led token as an option, so a
# negative DELTA (`nudge NAME -5`) died as "No such option: -5". Left unknown,
# it reaches DELTA, whose int conversion still refuses a non-number (`-x`).
@projects_app.command("nudge", context_settings={"ignore_unknown_options": True})
def projects_nudge(name: str, delta: int):
    """Adjust a project's priority by DELTA (may be negative), clamped to 0-100.
    Persists as a runtime override."""
    with _client() as c:
        r = c.post(f"/projects/{quote(name, safe='')}/nudge", json={"delta": delta})
        r.raise_for_status()
        _echo_project_write(name, r.json())


# ---------------------------------------------------------------------------
# graph: cross-project DAG view
# ---------------------------------------------------------------------------

_GRAPH_GLYPHS: dict[str, str] = {
    "completed": "✓",
    "running": "→",
    "queued": "⧖",
    "blocked": "⧖",
    "assigned": "→",
    "failed": "✗",
    "cancelled": "⊘",
    "preempted": "⊘",
    "orphaned": "⊘",
    # Never dispatched and given up on: a failed-side terminal like orphaned.
    "scheduling_timeout": "⊘",
}
_GRAPH_DOT_COLORS: dict[str, str] = {
    "completed": "green",
    "running": "gold",
    "assigned": "gold",
    "queued": "gray",
    "blocked": "gray",
    "failed": "red",
    "cancelled": "magenta",
    "preempted": "magenta",
    "orphaned": "red",
    "scheduling_timeout": "red",
}


def _parse_since(s: str) -> timedelta:
    parts = split_relative(s)
    if not parts:
        raise typer.BadParameter(f"--since must look like Nh|Nd|Nw (got {s!r})")
    try:
        return relative_window(*parts)
    except ValueError as e:
        raise typer.BadParameter(f"--since {e}") from e


def _filter_recent(jobs: list[dict], since: timedelta) -> list[dict]:
    cutoff = datetime.now(UTC) - since
    out: list[dict] = []
    for j in jobs:
        ts = j.get("submitted_at")
        if not ts:
            continue
        try:
            dt = parse_instant(ts)
        except ValueError:
            continue
        if dt >= cutoff:
            out.append(j)
    return out


def _orphan_ids(jobs: list[dict]) -> set[int]:
    """Children of any failed/cancelled/preempted parent visible in `jobs`.

    A depends_on_any_exit child is never one: the broker runs it on any terminal
    parent state and never cascade-cancels it (`_cascade_on_parent_terminal`).
    """
    by_id = {j["id"]: j for j in jobs}
    orphans: set[int] = set()
    for j in jobs:
        if j.get("depends_on_any_exit"):
            continue
        for parent_id in j.get("depends_on") or []:
            parent = by_id.get(parent_id)
            if parent is None:
                continue
            if parent["state"] in TERMINAL_FAIL_STATES:
                orphans.add(j["id"])
                break
    return orphans


def _build_adjacency(
    jobs: list[dict],
) -> tuple[dict[int, list[int]], dict[int, dict], list[int]]:
    """Return (children_by_parent, jobs_by_id, root_ids).

    Roots: jobs with no `depends_on`, OR whose `depends_on` parents are all
    outside the visible window. Sorted by id ascending for stable output.
    """
    by_id = {j["id"]: j for j in jobs}
    children: dict[int, list[int]] = {jid: [] for jid in by_id}
    roots: list[int] = []
    for j in jobs:
        deps = [d for d in (j.get("depends_on") or []) if d in by_id]
        if not deps:
            roots.append(j["id"])
        for d in deps:
            children[d].append(j["id"])
    for kids in children.values():
        kids.sort()
    roots.sort()
    return children, by_id, roots


def _job_one_liner(j: dict, *, orphaned: bool) -> str:
    glyph = _GRAPH_GLYPHS.get(j["state"], "?")
    cmd = " ".join(j["cmd"])
    if len(cmd) > 60:
        cmd = cmd[:57] + "..."
    state_label = "orphaned" if orphaned else j["state"]
    return f"[{j['id']} {glyph} {state_label} {j['project']}] {cmd}"


def _render_ascii(jobs: list[dict], orphan_ids: set[int]) -> str:
    if not jobs:
        return "(no jobs in window)\n"
    children, by_id, roots = _build_adjacency(jobs)
    lines: list[str] = []
    rendered_full: set[int] = set()

    # Depth-first, preorder, children in id order -- with an explicit stack, not
    # recursion: a dependency chain deeper than the interpreter's recursion
    # limit (about 1000) died with RecursionError and drew nothing.
    for r in roots:
        stack: list[tuple[int, int]] = [(r, 0)]
        while stack:
            jid, depth = stack.pop()
            indent = "  " * depth
            if jid in rendered_full:
                lines.append(f"{indent}…{jid} (fan-in)")
                continue
            rendered_full.add(jid)
            lines.append(indent + _job_one_liner(by_id[jid], orphaned=jid in orphan_ids))
            # Reversed, so the lowest id is popped (drawn) first.
            stack.extend((child, depth + 1) for child in reversed(children.get(jid, [])))
    # Any jobs unreachable from a visible root (cycle / dangling) — render flat
    for j in jobs:
        if j["id"] not in rendered_full:
            lines.append(_job_one_liner(j, orphaned=j["id"] in orphan_ids))
    return "\n".join(lines) + "\n"


def _render_dot(jobs: list[dict], orphan_ids: set[int]) -> str:
    lines = ["digraph jobs {", '  node [shape=box, style="rounded,filled"];']
    for j in jobs:
        color = "red" if j["id"] in orphan_ids else _GRAPH_DOT_COLORS.get(j["state"], "white")
        cmd = " ".join(j["cmd"])
        if len(cmd) > 40:
            cmd = cmd[:37] + "..."
        # `\` is the escape character of a DOT string. Left single, a trailing one
        # escapes the closing quote (graphviz rejects the whole graph) and `\n`, `\l`
        # or `\N` in a command is drawn as a break or as the node's id. Doubled,
        # graphviz draws it as written. This comes after the cut, so the 40 characters
        # are the ones the user wrote, and before the `\n` between the fields is added.
        cmd = cmd.replace("\\", "\\\\")
        project = j["project"].replace("\\", "\\\\")
        state = j["state"].replace("\\", "\\\\")
        label = f"{j['id']}\\n{project}\\n{state}\\n{cmd}"
        label = label.replace('"', "'")
        lines.append(f'  {j["id"]} [label="{label}", color={color}];')
    by_id = {j["id"] for j in jobs}
    for j in jobs:
        for parent_id in j.get("depends_on") or []:
            if parent_id in by_id:
                lines.append(f"  {parent_id} -> {j['id']};")
    lines.append("}")
    return "\n".join(lines) + "\n"


@app.command()
def graph(
    project: str | None = typer.Option(None, help="Filter to a single project."),
    since: str = typer.Option(
        "24h", help="Only show jobs submitted within Nh|Nd|Nw (default 24h)."
    ),
    fmt: str = typer.Option("ascii", "--format", help="ascii (default) or dot (pipe to graphviz)."),
    state: str | None = typer.Option(None, help="Filter by job state."),
):
    """Render a cross-project dependency DAG of recent jobs."""
    if fmt not in {"ascii", "dot"}:
        raise typer.BadParameter("--format must be 'ascii' or 'dot'")
    window = _parse_since(since)
    with _client() as c:
        params: dict[str, str | bool] = {}
        if project:
            params["project"] = project
        if state:
            params["state_filter"] = state
        r = c.get("/jobs", params=params)
        r.raise_for_status()
        jobs = r.json()
    jobs = _filter_recent(jobs, window)
    orphans = _orphan_ids(jobs)
    out = _render_dot(jobs, orphans) if fmt == "dot" else _render_ascii(jobs, orphans)
    typer.echo(out, nl=False)


@app.command()
def audit(
    since: str = typer.Option("24h", help="Window: Nh|Nd|Nw or ISO timestamp."),
    project: str | None = typer.Option(None, help="Filter to a single project."),
    event: str | None = typer.Option(None, help="Filter to a single event name."),
    job_id: int | None = typer.Option(None, "--job-id", help="Filter to a single job."),
    source: str | None = typer.Option(None, help="Filter by source (broker|worker|mcp|hook)."),
    limit: int = typer.Option(1000, help="Max rows (default 1000)."),
    fmt: str = typer.Option("ascii", "--format", help="ascii (default) or json (NDJSON)."),
):
    """Query the broker's event-stream audit log."""
    if fmt not in {"ascii", "json"}:
        raise typer.BadParameter("--format must be 'ascii' or 'json'")
    params: dict[str, Any] = {"since": since, "limit": limit}
    if project:
        params["project"] = project
    if event:
        params["event"] = event
    if job_id is not None:
        params["job_id"] = job_id
    if source:
        params["source"] = source
    with _client() as c:
        r = c.get("/events", params=params)
        r.raise_for_status()
        rows = r.json()
    if fmt == "json":
        for row in rows:
            typer.echo(json.dumps(row))
        return
    for row in rows:
        ts_raw = row.get("ts", "") or ""
        ts_short = ts_raw[:19].replace("T", " ") if isinstance(ts_raw, str) else ""
        job_str = f"#{row['job_id']}" if row.get("job_id") is not None else "-"
        proj = row.get("project") or "-"
        event_name = row.get("event", "") or ""
        payload = row.get("payload") or {}
        payload_str = " ".join(f"{k}={v}" for k, v in payload.items())[:80]
        typer.echo(f"{ts_short}  {event_name:<22}  {job_str:>6}  {proj:<14}  {payload_str}")


def main() -> None:
    """Console-script entry point (`job`).

    Wraps the Typer app in a broker-error boundary so a down or erroring broker
    yields a one-line diagnostic + a clean exit code instead of a raw traceback
    (audit 2026-07-01, LOW: most CLI commands tracebacked on
    BrokerUnreachable/BrokerServerError/BrokerRefusal — only a handful handled
    them). This is a backstop: per-command handlers (e.g. preempt, ping) still
    run first and keep their tailored messages; only exceptions they don't catch
    reach here. SystemExit from normal completion or `typer.Exit` passes through
    untouched — we catch only the broker exception types.

    Exit-code map: 0 = success; 1 = broker refusal (4xx); 2 = broker
    unreachable or server error (5xx); 3 = preempt-blockers found no candidate
    to signal (benign); 130 = interrupted. Command-specific overloads:
    `job status --watch`/`job wait` deliberately exit with the terminal job's
    own status (nonzero for a failed job) so scripts can gate on it."""
    try:
        app()
    except BrokerUnreachable as e:
        typer.secho(f"broker unreachable at {BASE}: {e}", fg="red", err=True)
        # "is the broker running?" is actively wrong advice for a dropped packet,
        # which is the case where the broker is fine and the path is not.
        if e.hint:
            typer.secho(f"  {e.hint}", fg="red", err=True)
        else:
            typer.secho("  is the broker running? check with `job ping`.", fg="red", err=True)
        raise SystemExit(2) from None
    except BrokerServerError as e:
        typer.secho(f"broker error ({e.status_code}) at {BASE}: {e}", fg="red", err=True)
        raise SystemExit(2) from None
    except BrokerRefusal as e:
        typer.secho(f"broker refused ({e.status_code}): {e.detail}", fg="red", err=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
