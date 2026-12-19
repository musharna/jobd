"""Golden outputs: exact rendered text for representative inputs.

Each expected string below was derived by hand from the format strings in the
code it pins (the file:line is named beside it), not copied from a run. A test
compares the WHOLE rendered text, so a moved column, a changed glyph, a lost
line or a line that drifts to the other stream reads as a different result.

Every test carries a positive control: the contrasting input whose output
differs (a line that appears only for one of them, the no-op case beside the
rendered one), so a renderer that printed nothing, or printed the same thing for
every input, fails too.

The CLI is driven through its real Typer app and a real `JobdClient`. Where the
broker side matters, that client talks to the real broker app in process
(`tests/conftest.py::app`, a starlette TestClient: no server, worker, scope or
GPU process is started); elsewhere its transport is the scripted broker of
tests/unit/cli_rig.py, which fails on any request it was not told about.

Tests marked xfail(strict=True) reproduce a real defect: they assert the right
output and fail today for the reason named in `reason`.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

import job_cli.cli as cli_mod
import job_cli.fleet as fleet_mod
from jobd.broker.vram_peaks import vram_history_line
from jobd.client import BrokerRefusal, JobdClient
from jobd.db import Job
from jobd.matcher import (
    WorkerSnapshot,
    cwd_routability,
    gpu_contention_warning,
    mnt_c_pin_error,
    submit_preflight,
    vram_fit_warning,
)
from jobd.mcp import server as mcp_server
from jobd.mcp.errors import map_broker_refusal
from jobd.mcp.translate import wrap_jobs, xlate_job_info, xlate_submit_payload
from jobd.models import TERMINAL_FAIL_STATES, JobRequires, JobState
from tests.unit import cli_rig
from tests.unit.cli_rig import Broker, cyan, ok, yellow

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _inprocess_broker(monkeypatch, app) -> None:
    """Point the CLI's `_client()` at the real broker app, in process.

    `JobdClient` closes its httpx client on exit, so each call gets a fresh
    TestClient over the same app (and the same SQLite file).
    """

    def make() -> JobdClient:
        c = JobdClient(base_url="http://testserver")
        c._client.close()
        c._client = TestClient(app)
        return c

    monkeypatch.setattr(cli_mod, "_client", make)
    monkeypatch.setattr(cli_mod, "BASE", "http://testserver")


def _job(**kw) -> dict:
    base = {"depends_on": [], "cmd": ["true"], "project": "p"}
    base.update(kw)
    return base


def _ws(host: str, **kw) -> WorkerSnapshot:
    base = {
        "host_aliases": [],
        "free_vram_gb": 0.0,
        "unregistered_vram_gb": 0.0,
        "free_ram_gb": 16.0,
        "idle_cpus": 8,
    }
    base.update(kw)
    return WorkerSnapshot(host=host, **base)


# --------------------------------------------------------------------------
# job status (cli.py:977 _render_status)
# --------------------------------------------------------------------------


def test_render_status_full_failed_job_and_minimal_queued_job():
    failed = {
        "id": 42,
        "state": "failed",
        "project": "leaf-assay",
        "priority": 55,
        "host_pin": "any",
        "worker": "laptop",
        "preemptible": True,
        "submitted_at": "2026-12-01T10:00:00+00:00",
        "started_at": "2026-12-01T10:00:05+00:00",
        "finished_at": "2026-12-01T11:02:05+00:00",
        "exit_code": 3,
        "cmd": ["python", "train.py", "--epochs", "10"],
        "attempt": 2,
        "max_retries": 3,
        "not_before": None,
        "peak_vram_gb": 7.25,
        "peak_vram_method": "card",
        "warning": "auto-preempted in favor of job 50",
        # ETA fields on a terminal job are never rendered (_eta_lines gates on state).
        "eta_p50_s": 100,
        "eta_basis": "history-N=9",
    }
    assert cli_mod._render_status(failed) == (
        "job 42  state=failed  project=leaf-assay  priority=55\n"
        "  host_pin=any  worker=laptop  preemptible=True\n"
        "  submitted=2026-12-01T10:00:00+00:00\n"
        "  started  =2026-12-01T10:00:05+00:00\n"
        "  finished =2026-12-01T11:02:05+00:00\n"
        "  exit_code=3\n"
        "  cmd: python train.py --epochs 10\n"
        "  retries  =2/3 used\n"
        "  peak_vram=7.25 GB (whole card, upper bound)\n"
        "  ⚠ auto-preempted in favor of job 50"
    )

    queued = {
        "id": 7,
        "state": "queued",
        "project": "p",
        "priority": 40,
        "host_pin": "desktop",
        "worker": None,
        # no "preemptible" key: rendered as the default False
        "submitted_at": "2026-12-01T09:00:00+00:00",
        "started_at": None,
        "finished_at": None,
        "exit_code": None,
        "cmd": ["echo", "a" * 200],
        "attempt": 1,
        "max_retries": 2,
        "not_before": "2026-12-01T09:05:00+00:00",
        "peak_vram_gb": 0.5,
        "peak_vram_method": "process",
        "warning": None,
        "eta_p50_s": 3725,
        "eta_p90_s": 7200,
        "eta_start_p50_s": 90,
        "eta_basis": "history-N=12",
        "eta_clipped": True,
    }
    assert cli_mod._render_status(queued) == (
        "job 7  state=queued  project=p  priority=40\n"
        "  host_pin=desktop  worker=-  preemptible=False\n"
        "  submitted=2026-12-01T09:00:00+00:00\n"
        "  started  =-\n"
        "  finished =-\n"
        "  exit_code=None\n"
        "  cmd: echo " + "a" * 95 + "\n"
        "  retries  =1/2 used  next attempt not before 2026-12-01T09:05:00+00:00\n"
        "  peak_vram=0.5 GB (per process)\n"
        "  eta: start in ~1m · projected wall ~1h02m (p90 ~2h00m) · finish in ~1h03m"
        "  ⚠ history max-wall-clipped\n"
        "  eta_basis: history-N=12"
    )

    # Positive control: no retries, no peak, no warning -> exactly the 7 base lines.
    bare = dict(queued, max_retries=0, peak_vram_gb=None, eta_p50_s=None, eta_basis=None)
    assert cli_mod._render_status(bare).count("\n") == 6


# --------------------------------------------------------------------------
# ETA wording (cli.py:465 _fmt_duration_short, :481 _eta_banner_line, :518 _eta_lines)
# --------------------------------------------------------------------------


def test_eta_banner_line_every_basis():
    banner = cli_mod._eta_banner_line
    assert (
        banner({"eta_basis": "history-N=12", "eta_p50_s": 2520, "eta_p90_s": 4000})
        == "Estimated wall p50 42m, p90 1h06m (n=12 prior runs)"
    )
    assert (
        banner(
            {
                "eta_basis": "history-N=5",
                "eta_p50_s": 2 * 86400 + 3 * 3600 + 59 * 60,
                "eta_p90_s": 59.4,
                "eta_clipped": True,
            }
        )
        == "Estimated wall p50 2d3h, p90 59s (n=5 prior runs) ⚠ history max-wall-clipped"
    )
    assert banner({"eta_basis": "insufficient-history-N=2"}) == (
        "ColdStart: insufficient history (n=2)"
    )
    assert banner({"eta_basis": "ctest-cost-K=5", "eta_p50_s": 30.4}) == (
        "Estimated wall ~30s (ctest cost-data, k=5 tests)"
    )
    # Negative cases beside the positive ones above: nothing to say -> None.
    assert banner({"eta_basis": "history-N=3", "eta_p50_s": 10, "eta_p90_s": None}) is None
    assert banner({"eta_basis": "ctest-cost-K=5", "eta_p50_s": None}) is None
    assert banner({"eta_basis": "something-else"}) is None
    assert banner({"eta_basis": ""}) is None
    assert banner({}) is None


def test_duration_and_seconds_formatters_at_their_boundaries():
    short = cli_mod._fmt_duration_short
    assert [short(v) for v in (-5, 0, 59.4, 60, 3599, 3600, 86399, 86400, 90000)] == [
        "0s",
        "0s",
        "59s",
        "1m",
        "59m",
        "1h00m",
        "23h59m",
        "1d0h",
        "1d1h",
    ]
    assert short(None) is None

    secs = cli_mod._fmt_seconds
    assert secs(None) == "null"
    assert secs(0) == "0 (0h0m0s)"
    assert secs(3661) == "3661 (1h1m1s)"
    assert secs(90061) == "90061 (25h1m1s)"

    req = cli_mod._fmt_requires
    full = {"gpu": False, "needs": ["a", "b"], "arch": "arm64", "os": "darwin", "idempotent": True}
    assert req(full) == "gpu=false needs=['a', 'b'] arch=arm64 os=darwin idempotent=true"
    # Defaults render as nothing at all, which reads "null".
    defaults = {"gpu": None, "needs": [], "arch": "any", "os": "any", "idempotent": False}
    assert req(defaults) == "null"
    assert req(None) == "null"


def test_eta_lines_running_gate_and_queued_without_finish():
    long_ago = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    running = {
        "state": "running",
        "started_at": long_ago,
        "eta_p50_s": 3600,
        "eta_p90_s": 5000,
        "eta_remaining_p50_s": 1500,
        "eta_remaining_p90_s": 3000,
        "eta_basis": "history-N=8",
    }
    assert cli_mod._eta_lines(running) == [
        "  eta: ~25m left (p90 ~50m)",
        "  eta_basis: history-N=8",
    ]
    # Control: two minutes in is past 60s but under 10% of p50 (360s): no line yet.
    two_minutes = (datetime.now(UTC) - timedelta(seconds=120)).isoformat()
    assert cli_mod._eta_lines(dict(running, started_at=two_minutes)) == []
    # ... and a short job's gate is the 60s floor, not 10% of its p50.
    short = dict(running, eta_p50_s=100, started_at=two_minutes)
    assert cli_mod._eta_lines(short)[0] == "  eta: ~25m left (p90 ~50m)"

    assert cli_mod._eta_lines({"state": "running", "eta_basis": "insufficient-history-N=1"}) == [
        "  eta: insufficient history (insufficient-history-N=1)"
    ]
    # start 0: no "finish in" segment (only a positive start adds one).
    assert cli_mod._eta_lines(
        {
            "state": "assigned",
            "eta_p50_s": 300,
            "eta_p90_s": 600,
            "eta_start_p50_s": 0,
            "eta_basis": "history-N=4",
        }
    ) == ["  eta: start in ~0s · projected wall ~5m (p90 ~10m)", "  eta_basis: history-N=4"]
    assert cli_mod._eta_lines({"state": "completed", "eta_p50_s": 300}) == []


# --------------------------------------------------------------------------
# job status A<id> (cli.py:1007 _render_array_status)
# --------------------------------------------------------------------------


def test_render_array_status_sorted_by_index_with_tally():
    jobs = [
        {"id": 102, "state": "failed", "array_index": 2, "exit_code": 3},
        {"id": 100, "state": "completed", "array_index": 0, "exit_code": 0},
        {"id": 101, "state": "running", "array_index": 1, "exit_code": None},
        {"id": 103, "state": "scheduling_timeout", "array_index": 3, "exit_code": None},
    ]
    assert cli_mod._render_array_status(jobs, 9) == (
        "array A9  4 members  3/4 terminal\n"
        "  completed=1  failed=1  running=1  scheduling_timeout=1\n"
        "  #  0     100   completed  exit=0\n"
        "  #  1     101     running  exit=None\n"
        "  #  2     102      failed  exit=3\n"
        "  #  3     103  scheduling_timeout  exit=None"
    )
    # Control: nothing terminal yet.
    assert cli_mod._render_array_status(jobs[2:3], 9).splitlines()[0] == (
        "array A9  1 members  0/1 terminal"
    )


# --------------------------------------------------------------------------
# job graph (cli.py:1611 _job_one_liner, :1620 _render_ascii, :1648 _render_dot)
# --------------------------------------------------------------------------


def test_render_ascii_tree_with_fan_in_orphan_truncation_and_outside_parent():
    jobs = [
        _job(id=1, state="completed", project="alpha", cmd=["python", "prep.py"]),
        _job(id=2, state="failed", project="alpha", cmd=["python", "train.py"], depends_on=[1]),
        _job(id=3, state="queued", project="beta", cmd=["python", "eval.py"], depends_on=[2]),
        # 61 characters: one over the cut, so 57 are kept and "..." added
        _job(id=4, state="running", project="beta", cmd=["bash", "-c", "x" * 53], depends_on=[1]),
        _job(id=5, state="completed", project="gamma", cmd=["make", "report"], depends_on=[4, 1]),
        # parent 99 is outside the window, so 6 is a root of its own
        # exactly 60 characters: kept whole
        _job(id=6, state="cancelled", project="delta", cmd=["sleep", "1" * 54], depends_on=[99]),
    ]
    orphans = cli_mod._orphan_ids(jobs)
    assert orphans == {3}
    assert cli_mod._render_ascii(jobs, orphans) == (
        "[1 ✓ completed alpha] python prep.py\n"
        "  [2 ✗ failed alpha] python train.py\n"
        "    [3 ⧖ orphaned beta] python eval.py\n"
        "  [4 → running beta] bash -c " + "x" * 49 + "...\n"
        "    [5 ✓ completed gamma] make report\n"
        "  …5 (fan-in)\n"
        "[6 ⊘ cancelled delta] sleep " + "1" * 54 + "\n"
    )
    # Control: an empty window says so rather than printing nothing.
    assert cli_mod._render_ascii([], set()) == "(no jobs in window)\n"


def test_render_dot_escapes_quotes_and_backslashes_and_colours_by_state():
    jobs = [
        _job(id=1, state="completed", project='a"b', cmd=["echo", '"hi"']),
        _job(id=2, state="failed", project="p", cmd=["C:\\dir\\"], depends_on=[1]),
        # 41 characters: one over the cut; 40 would be kept whole (job 4)
        _job(id=3, state="queued", project="p", cmd=["x" * 41], depends_on=[2]),
        _job(id=4, state="running", project="p", cmd=["y" * 40], depends_on=[1, 77]),
    ]
    out = cli_mod._render_dot(jobs, cli_mod._orphan_ids(jobs))
    assert out == (
        "digraph jobs {\n"
        '  node [shape=box, style="rounded,filled"];\n'
        "  1 [label=\"1\\na'b\\ncompleted\\necho 'hi'\", color=green];\n"
        '  2 [label="2\\np\\nfailed\\nC:\\\\dir\\\\", color=red];\n'
        '  3 [label="3\\np\\nqueued\\n' + "x" * 37 + '...", color=red];\n'
        '  4 [label="4\\np\\nrunning\\n' + "y" * 40 + '", color=gold];\n'
        "  1 -> 2;\n"
        "  2 -> 3;\n"
        "  1 -> 4;\n"
        "}\n"
    )
    # Control: the queued job is red only because its parent failed.
    assert "color=gray" in cli_mod._render_dot(jobs[2:3], set())


def test_graph_renders_scheduling_timeout_as_a_failed_state():
    jobs = [
        _job(id=1, state="scheduling_timeout", project="p", cmd=["smoke"]),
        _job(id=2, state="queued", project="p", cmd=["next"], depends_on=[1]),
    ]
    orphans = cli_mod._orphan_ids(jobs)
    # Control: the graph already KNOWS scheduling_timeout is a failure — the
    # child is marked orphaned and drawn red.
    assert orphans == {2}
    dot = cli_mod._render_dot(jobs, orphans)
    assert '  2 [label="2\\np\\nqueued\\nnext", color=red];\n' in dot
    # The bug: the parent itself gets the unknown-state glyph and colour.
    ascii_first = cli_mod._render_ascii(jobs, orphans).splitlines()[0]
    assert ascii_first.startswith("[1 ")
    assert "?" not in ascii_first, ascii_first
    assert "color=white" not in dot, dot


def test_graph_has_a_glyph_and_colour_for_every_job_state():
    # Each state the broker can report: a state added to JobState without a row
    # here is drawn '?' and white, as scheduling_timeout was.
    states = {s.value for s in JobState}
    assert {"queued", "completed", "scheduling_timeout"} <= states  # control
    assert states - cli_mod._GRAPH_GLYPHS.keys() == set()
    assert states - cli_mod._GRAPH_DOT_COLORS.keys() == set()
    # A failed-side terminal is never drawn green or as success.
    for s in TERMINAL_FAIL_STATES:
        assert cli_mod._GRAPH_GLYPHS[s] in {"✗", "⊘"}, s
        assert cli_mod._GRAPH_DOT_COLORS[s] in {"red", "magenta"}, s


def test_graph_any_exit_child_of_failed_parent_is_not_orphaned():
    jobs = [
        _job(id=1, state="failed", project="p", cmd=["train"]),
        _job(
            id=2,
            state="completed",
            project="p",
            cmd=["report"],
            depends_on=[1],
            depends_on_any_exit=True,
        ),
        _job(id=3, state="cancelled", project="p", cmd=["deploy"], depends_on=[1]),
    ]
    orphans = cli_mod._orphan_ids(jobs)
    # Control: the default-policy child of the failed parent IS orphaned.
    assert 3 in orphans
    # The any-exit child ran on its parent's failure as asked and completed.
    assert cli_mod._render_ascii(jobs, orphans) == (
        "[1 ✗ failed p] train\n  [2 ✓ completed p] report\n  [3 ⊘ orphaned p] deploy\n"
    )


# --------------------------------------------------------------------------
# job list (cli.py:883 list_jobs, :838 _worker_health_banner)
# --------------------------------------------------------------------------


def test_job_list_full_rendering_with_banner_deps_array_eta_and_footer(monkeypatch):
    jobs = [
        {
            "id": 12,
            "state": "queued",
            "project": "alpha",
            "cmd": ["python", "eval.py"],
            "depends_on": [10, 11, 9],
            "warning": "will queue behind job 10 on laptop",
            "eta_basis": "insufficient-history-N=1",
        },
        {"id": 11, "state": "failed", "project": "alpha", "cmd": ["python", "train.py"]},
        {"id": 10, "state": "completed", "project": "alpha", "cmd": ["python", "prep.py"]},
        {
            "id": 13,
            "state": "running",
            "project": "b" * 25,
            "cmd": ["z" * 100],
            "array_id": 4,
            "array_index": 2,
            "array_size": 8,
        },
    ]
    broker = cli_rig.use(
        monkeypatch,
        Broker(
            {
                ("GET", "/workers"): ok(
                    [
                        {"host": "laptop", "state": "online"},
                        {"host": "desktop", "state": "stale"},
                        {"host": "pi", "state": "offline"},
                    ]
                ),
                ("GET", "/jobs"): ok(jobs, headers={"X-Total-Count": "120"}),
                # Parent 9 is off the page: its mark comes from its own state.
                ("GET", "/jobs/9"): ok({"id": 9, "state": "queued"}),
            }
        ),
    )
    r = cli_rig.run(["list"])
    assert r.exit_code == 0
    assert r.stderr == ""
    assert r.stdout == (
        yellow("⚠ worker health: desktop (stale), pi (offline)")
        + "\n"
        + "   12      queued                 alpha  python eval.py\n"
        + "  deps: 10✓ 11✗ 9⧖\n"
        + yellow("  ⚠ will queue behind job 10 on laptop")
        + "\n"
        + "  eta: insufficient history (insufficient-history-N=1)\n"
        + "   11      failed                 alpha  python train.py\n"
        + "   10   completed                 alpha  python prep.py\n"
        + "   13     running  "
        + "b" * 25
        + "  "
        + "z" * 80
        + "\n"
        + "  array: A4 #2/8\n"
        + cyan("… showing 4 of 120 — use --limit N, or --all for everything")
        + "\n"
    )
    assert [(q.path, q.query) for q in broker.requests] == [
        ("/workers", ()),
        ("/jobs", (("limit", "50"),)),
        ("/jobs/9", ()),
    ]

    # Control: a healthy fleet and an untruncated page print neither banner nor footer.
    cli_rig.use(
        monkeypatch,
        Broker(
            {
                ("GET", "/workers"): ok([{"host": "laptop", "state": "online"}]),
                ("GET", "/jobs"): ok(jobs[1:2], headers={"X-Total-Count": "1"}),
            }
        ),
    )
    assert (
        cli_rig.run(["list"]).stdout == "   11      failed                 alpha  python train.py\n"
    )


# --------------------------------------------------------------------------
# job audit (cli.py:1704)
# --------------------------------------------------------------------------


def test_job_audit_ascii_columns_and_json_lines(monkeypatch):
    rows = [
        {
            "ts": "2026-12-15T08:09:10.123456+00:00",
            "event": "job_submitted",
            "job_id": 12,
            "project": "alpha",
            "payload": {"priority": 55, "host_pin": "any"},
        },
        {"ts": "2026-12-15T08:10:00+00:00", "event": "worker_offline", "payload": {}},
        {
            "ts": None,
            "event": "job_cancelled",
            "job_id": 0,
            "project": "a-very-long-project-name",
            "payload": {"reason": "r" * 100},
        },
    ]
    broker = cli_rig.use(monkeypatch, Broker({("GET", "/events"): [ok(rows), ok(rows)]}))
    r = cli_rig.run(["audit"])
    assert r.exit_code == 0
    assert r.stdout == (
        "2026-12-15 08:09:10  job_submitted              #12  alpha           "
        "priority=55 host_pin=any\n"
        "2026-12-15 08:10:00  worker_offline               -  -               \n"
        "  job_cancelled               #0  a-very-long-project-name  reason=" + "r" * 73 + "\n"
    )
    assert broker.requests[0].query == (("since", "24h"), ("limit", "1000"))

    # Control: --format json is one compact JSON object per row, unchanged.
    j = cli_rig.run(["audit", "--format", "json", "--job-id", "12", "--event", "job_submitted"])
    assert j.stdout == "".join(json.dumps(row) + "\n" for row in rows)
    assert broker.requests[1].query == (
        ("since", "24h"),
        ("limit", "1000"),
        ("event", "job_submitted"),
        ("job_id", "12"),
    )


# --------------------------------------------------------------------------
# job logs (cli.py:1218)
# --------------------------------------------------------------------------


def test_job_logs_messages_for_pruned_missing_and_truncated_logs(monkeypatch):
    broker = cli_rig.use(
        monkeypatch,
        Broker(
            {
                ("GET", "/jobs/5/output"): [
                    ok({"size_bytes": 0, "pruned": True, "pruned_at": "2026-12-01T03:04:05+00:00"}),
                    ok({"size_bytes": 0, "pruned": True, "pruned_at": None}),
                    ok({"size_bytes": 0, "pruned": False}),
                    ok(
                        {
                            "size_bytes": 100000,
                            "returned_bytes": 8192,
                            "truncated": True,
                            "tail": "line1\nline2\n",
                        }
                    ),
                    ok(
                        {
                            "size_bytes": 12,
                            "returned_bytes": 12,
                            "truncated": False,
                            "tail": "line1\nline2\n",
                        }
                    ),
                ]
            }
        ),
    )
    pruned = cli_rig.run(["logs", "5"])
    assert (
        pruned.stdout
        == yellow(
            "[log for job 5 was pruned by retention on 2026-12-01; the job record is "
            "still available via `job status 5`]"
        )
        + "\n"
    )
    undated = cli_rig.run(["logs", "5"])
    assert (
        undated.stdout
        == yellow(
            "[log for job 5 was pruned by retention; the job record is still available "
            "via `job status 5`]"
        )
        + "\n"
    )
    assert cli_rig.run(["logs", "5"]).stdout == yellow("[no log captured for job 5]") + "\n"

    truncated = cli_rig.run(["logs", "5", "-n", "200"])
    assert truncated.stdout == "line1\nline2\n"
    assert truncated.stderr == yellow("[truncated: showing last 8192 of 100000 bytes]") + "\n"

    # Control: a whole log is printed verbatim, with no note on either stream.
    whole = cli_rig.run(["logs", "5"])
    assert (whole.stdout, whole.stderr) == ("line1\nline2\n", "")
    assert [q.query for q in broker.requests] == [
        (("tail", "8192"),),
        (("tail", "8192"),),
        (("tail", "8192"),),
        (("tail", "200"),),
        (("tail", "8192"),),
    ]


# --------------------------------------------------------------------------
# job projects (cli.py:1421 _echo_project_write, :1456 projects_list)
# --------------------------------------------------------------------------


def test_projects_list_table_with_defaults_roots_and_legacy_entries(monkeypatch):
    items = {
        "low": {"priority": 10, "defaults": None},
        "gpu-proj": {
            "priority": 90,
            "defaults": {
                "host_pin": "desktop",
                "max_wall_s": 3600,
                "idle_timeout_s": None,
                "checkpoint_grace_s": 30,
                "preemptible": False,
                "requires": {"gpu": True, "needs": ["cuda-24gb"]},
            },
            "roots": ["/srv/gpu", "/data/gpu"],
        },
        "legacy": 50,
        "bare": {"priority": 50, "defaults": {"idle_timeout_s": 0}},
    }
    cli_rig.use(monkeypatch, Broker({("GET", "/projects"): ok(items)}))
    r = cli_rig.run(["projects", "list"])
    assert r.exit_code == 0
    assert r.stdout == (
        " " * 22 + "gpu-proj   90  defaults: host=desktop max_wall=3600s ckpt_grace=30s "
        "preemptible=false gpu needs=['cuda-24gb']  roots=/srv/gpu,/data/gpu\n"
        + " " * 24
        + "legacy   50\n"
        + " " * 26
        + "bare   50  defaults: idle=0s\n"
        + " " * 27
        + "low   10\n"
    )


def test_projects_set_and_nudge_echo_the_project_actually_written(monkeypatch):
    broker = cli_rig.use(
        monkeypatch,
        Broker(
            {
                ("POST", "/projects/leaf_assay"): ok(
                    {"project": "leaf-assay", "projects": {"leaf-assay": {"priority": 65}}}
                ),
                ("POST", "/projects/leaf-assay/nudge"): [
                    ok({"project": "leaf-assay", "projects": {"leaf-assay": {"priority": 60}}}),
                    # A broker older than 0.5.41: the bare table only.
                    ok({"leaf-assay": 55}),
                ],
                ("POST", "/projects/kappa"): ok({"leaf-assay": 55}),
            }
        ),
    )
    assert cli_rig.run(["projects", "set", "leaf_assay", "65"]).stdout == (
        "leaf_assay -> leaf-assay -> 65  (folded onto registered spelling)\n"
    )
    assert cli_rig.run(["projects", "nudge", "leaf-assay", "-5"]).stdout == "leaf-assay -> 60\n"
    assert cli_rig.run(["projects", "nudge", "leaf-assay", "-5"]).stdout == "leaf-assay -> 55\n"
    # Old broker, and the typed name is not in its table: say so, don't crash.
    assert cli_rig.run(["projects", "set", "kappa", "70"]).stdout == (
        "kappa -> written, but this broker does not report which project it resolved "
        "to; run `job projects list` to confirm\n"
    )
    assert [q.body for q in broker.requests] == [
        {"priority": 65},
        {"delta": -5},
        {"delta": -5},
        {"priority": 70},
    ]


# --------------------------------------------------------------------------
# job submit --stdin summary (cli.py:337-372)
# --------------------------------------------------------------------------


def test_submit_stdin_summary_lists_or_ranges_the_ids(monkeypatch):
    replies = [ok({"id": 30}), ok({"id": 31}), ok({"id": 33})]
    broker = cli_rig.use(monkeypatch, Broker({("POST", "/submit"): replies}))
    r = cli_rig.run(
        ["submit", "-p", "p", "--cwd", "/w", "--stdin"],
        input="# a comment\necho one\n\n  echo two  \necho three\n",
    )
    assert r.exit_code == 0
    assert r.stdout == "30\techo one\n31\techo two\n33\techo three\n"
    # 30, 31, 33 are not contiguous: listed, never claimed as a range.
    # secho with no colour still closes with a reset on a colour terminal.
    assert r.stderr == "Submitted 3 jobs from stdin (ids 30, 31, 33)\x1b[0m\n"
    assert [q.body["cmd"] for q in broker.requests] == [
        ["bash", "-c", "echo one"],
        ["bash", "-c", "echo two"],
        ["bash", "-c", "echo three"],
    ]
    # Control: contiguous ids are summarised as a range.
    cli_rig.use(monkeypatch, Broker({("POST", "/submit"): [ok({"id": 7}), ok({"id": 8})]}))
    assert (
        cli_rig.run(["submit", "-p", "p", "--cwd", "/w", "--stdin"], input="a\nb\n").stderr
        == "Submitted 2 jobs from stdin (ids 7..8)\x1b[0m\n"
    )


@pytest.mark.xfail(
    strict=True,
    raises=BrokerRefusal,
    reason="job submit --stdin never reports a mid-batch refusal: JobdClient.post raises "
    "BrokerRefusal on any 4xx, so cli.py:349's status check is dead and the summary, the "
    "failing line and the unsent count are never printed",
)
def test_submit_stdin_reports_a_mid_batch_refusal(monkeypatch):
    # The scripted broker answers through a REAL JobdClient, as the broker does.
    # tests/test_cli_stdin_follow.py's fake client returns a 400 Response
    # instead, which the real client never hands back, so it cannot see this.
    cli_rig.use(
        monkeypatch,
        Broker(
            {
                ("POST", "/submit"): [
                    ok({"id": 40}),
                    ok({"id": 41}),
                    ok({"detail": "project 'p' is blocked"}, status=400),
                ]
            }
        ),
    )
    stop = cli_rig.run(["submit", "-p", "p", "--cwd", "/w", "--stdin"], input="a\nb\nc\nd\ne\n")
    assert stop.exit_code == 1
    assert stop.stdout == "40\ta\n41\tb\n"
    assert stop.stderr == (
        cli_rig.red("submit failed for 'c': project 'p' is blocked")
        + "\n"
        + "Submitted 2 jobs from stdin (ids 40..41)\x1b[0m\n"
        + cli_rig.red("Stopped at a failing line; 2 later line(s) not submitted.")
        + "\n"
    )


# --------------------------------------------------------------------------
# job ping (cli.py:1297)
# --------------------------------------------------------------------------


def test_ping_human_and_json_output_for_healthy_and_rejected_token(monkeypatch):
    clock = iter([100.0, 100.0125, 200.0, 200.250])
    monkeypatch.setattr(cli_mod, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=None))
    broker = Broker(
        {
            ("GET", "/health"): [
                ok({"status": "ok", "version": "0.5.90"}),
                ok({"detail": "bad token"}, status=401),
            ]
        }
    )
    monkeypatch.setattr(cli_mod, "JobdClient", lambda **kw: broker.client())
    monkeypatch.setattr(cli_mod, "BASE", cli_rig.BROKER)

    healthy = cli_rig.run(["ping"])
    assert healthy.exit_code == 0
    assert healthy.stdout == (
        "broker:  http://broker.test\nhealth:  ok\nversion: 0.5.90\nlatency: 12ms\n"
    )
    assert healthy.stderr == ""

    rejected = cli_rig.run(["ping", "--json"])
    assert rejected.exit_code == 2
    out = json.loads(rejected.stdout)
    assert out == {
        "broker": "http://broker.test",
        "reachable": True,
        "healthy": False,
        "latency_ms": 250,
        "version": None,
        "error": out["error"],
        "kind": "refusal",
        "hint": "the broker answered and rejected the credential, so it is running and "
        "reachable — set JOBD_API_TOKEN to the token the broker was started with",
    }
    assert out["error"].startswith("broker error: ")


# --------------------------------------------------------------------------
# job fleet (fleet.py:133 _bootstrap_script, :321 fleet_status)
# --------------------------------------------------------------------------


_FAKE_ASSETS = {
    "install-worker.sh": '#!/bin/bash\necho "install $*" > "$HOME/installed.args"\n',
    "update-worker.sh": "#!/bin/bash\necho update\n",
}


def test_bootstrap_script_without_systemd_exact_text(monkeypatch):
    monkeypatch.setattr(fleet_mod, "_asset", _FAKE_ASSETS.__getitem__)
    script = fleet_mod._bootstrap_script(
        broker_url="http://broker.ts:8765",
        token="s3cr3t",
        host_name="gpu box",
        version="0.5.90",
        tags="cuda,cuda-24gb",
        systemd=False,
    )
    assert script == (
        "set -euo pipefail\n"
        "umask 077\n"
        "mkdir -p ~/jobd-worker ~/.config/jobd ~/.config/systemd/user\n"
        "cat > ~/jobd-worker/.fleet-install.sh <<'JOBD_FLEET_EOF_7f3a'\n"
        "#!/bin/bash\n"
        'echo "install $*" > "$HOME/installed.args"\n'
        "JOBD_FLEET_EOF_7f3a\n"
        "bash ~/jobd-worker/.fleet-install.sh --broker http://broker.ts:8765 "
        "--host 'gpu box' --version 0.5.90 --tags cuda,cuda-24gb\n"
        "cat > ~/jobd-worker/update-worker.sh <<'JOBD_FLEET_EOF_7f3a'\n"
        "#!/bin/bash\n"
        "echo update\n"
        "JOBD_FLEET_EOF_7f3a\n"
        "chmod 755 ~/jobd-worker/update-worker.sh\n"
        "cat > ~/.config/jobd/worker.env <<'JOBD_FLEET_EOF_7f3a'\n"
        "JOBD_URL=http://broker.ts:8765\n"
        "JOBD_API_TOKEN=s3cr3t\n"
        "JOBD_WORKER_HOST=gpu box\n"
        "JOBD_FLEET_EOF_7f3a\n"
        "chmod 600 ~/.config/jobd/worker.env\n"
        'echo "fleet-add: bootstrap complete"\n'
    )
    # Control: with systemd, the same script gains the units and ends with the
    # enable/linger lines, in this order.
    with_units = fleet_mod._bootstrap_script(
        broker_url="http://broker.ts:8765",
        token="s3cr3t",
        host_name="gpu box",
        version="0.5.90",
        tags="",
        systemd=True,
    )
    assert "--tags" not in with_units
    assert with_units.splitlines()[-6:] == [
        "systemctl --user daemon-reload",
        "systemctl --user enable --now job-worker.service",
        "systemctl --user enable --now jobd-worker-update.timer",
        'linger=$(loginctl show-user "$USER" --property=Linger --value 2>/dev/null || echo unknown)',
        'echo "fleet-add: linger=$linger"',
        'echo "fleet-add: bootstrap complete"',
    ]


def test_bootstrap_script_runs_under_real_bash_and_writes_files_byte_exact(monkeypatch, tmp_path):
    """Real execution: the generated script, piped to `bash -s` as `fleet add`
    pipes it over ssh, in a scratch HOME. Only the stub installer runs."""
    monkeypatch.setattr(fleet_mod, "_asset", _FAKE_ASSETS.__getitem__)
    script = fleet_mod._bootstrap_script(
        broker_url="http://broker.ts:8765",
        token="tok $HOME `id`",
        host_name="gpu box",
        version="0.5.90",
        tags="",
        systemd=False,
    )
    env = {"HOME": str(tmp_path), "PATH": os.environ["PATH"]}
    proc = subprocess.run(
        ["bash", "-s"], input=script, text=True, capture_output=True, env=env, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "fleet-add: bootstrap complete\n"
    env_file = tmp_path / ".config" / "jobd" / "worker.env"
    # The quoted heredoc expands nothing: `$HOME` and the backticks survive.
    assert env_file.read_text() == (
        "JOBD_URL=http://broker.ts:8765\nJOBD_API_TOKEN=tok $HOME `id`\nJOBD_WORKER_HOST=gpu box\n"
    )
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    # The installer saw the quoted host as ONE argument.
    assert (tmp_path / "installed.args").read_text() == (
        "install --broker http://broker.ts:8765 --host gpu box --version 0.5.90\n"
    )
    updater = tmp_path / "jobd-worker" / "update-worker.sh"
    assert updater.read_text() == "#!/bin/bash\necho update\n"
    assert stat.S_IMODE(updater.stat().st_mode) == 0o755


def _fleet_broker(workers: list[dict]) -> Broker:
    return Broker(
        {
            ("GET", "/health"): ok({"status": "ok", "version": "0.5.90"}),
            ("GET", "/workers"): ok(workers),
        }
    )


def test_fleet_status_table(monkeypatch):
    cli_rig.use(
        monkeypatch,
        _fleet_broker(
            [
                {
                    "host": "zeta",
                    "version": "0.5.90",
                    "state": "online",
                    "running": 1,
                    "max_concurrent": 2,
                },
                {
                    "host": "alpha",
                    "version": None,
                    "state": "offline",
                    "running": 0,
                    "max_concurrent": 1,
                },
                {
                    "host": "mid",
                    "version": "0.5.89",
                    "state": "online",
                    "running": 0,
                    "max_concurrent": 4,
                },
            ]
        ),
    )
    r = cli_rig.run(["fleet", "status"])
    assert r.exit_code == 0
    assert r.stdout == (
        "broker: 0.5.90\n"
        "alpha: pre-0.5.22  state=offline  running=0/1  ⚠ behind broker (0.5.90)\n"
        "mid: 0.5.89  state=online  running=0/4  ⚠ behind broker (0.5.90)\n"
        "zeta: 0.5.90  state=online  running=1/2\n"
    )
    # Control: an empty fleet says so.
    cli_rig.use(monkeypatch, _fleet_broker([]))
    assert cli_rig.run(["fleet", "status"]).stdout == "broker: 0.5.90\nno workers registered\n"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="job fleet status prints '⚠ behind broker' for a worker running a NEWER "
    "version than the broker: fleet.py:338 tests only v != broker_version",
)
def test_fleet_status_does_not_call_a_newer_worker_behind(monkeypatch):
    cli_rig.use(
        monkeypatch,
        _fleet_broker(
            [
                {
                    "host": "new",
                    "version": "0.6.0",
                    "state": "online",
                    "running": 0,
                    "max_concurrent": 1,
                },  # fmt: skip
                {
                    "host": "old",
                    "version": "0.5.89",
                    "state": "online",
                    "running": 0,
                    "max_concurrent": 1,
                },  # fmt: skip
            ]
        ),
    )
    lines = cli_rig.run(["fleet", "status"]).stdout.splitlines()
    # Control: the genuinely older worker is flagged.
    assert lines[2] == "old: 0.5.89  state=online  running=0/1  ⚠ behind broker (0.5.90)"
    assert lines[1].startswith("new: 0.6.0  state=online  running=0/1")
    assert "behind broker" not in lines[1], lines[1]


# --------------------------------------------------------------------------
# broker refusal messages -> MCP error kinds (mcp/errors.py:138), driven by the
# REAL message builders (matcher.py:354/410, broker/submit.py:115-136)
# --------------------------------------------------------------------------


def _refusal(status: int, detail) -> BrokerRefusal:
    return BrokerRefusal(f"HTTP {status}", status_code=status, detail=detail)


def test_matcher_mount_messages_and_their_mcp_kinds():
    wsl = [_ws("wsl1", mount_roots=["/mnt/c"]), _ws("wsl2", mount_roots=["/mnt/c"])]
    mnt_c = mnt_c_pin_error("/mnt/c/Users/me/proj", "any", wsl)
    assert mnt_c == (
        "cwd '/mnt/c/Users/me/proj' is under /mnt/c/ (a Windows mount: each WSL host has "
        "its own) but host_pin='any' can route to more than one host. Pass --host <the "
        "machine whose C: drive holds it>, or stage the data under a cross-host path like "
        "/tmp or a project-scoped dir."
    )
    mapped = map_broker_refusal(_refusal(400, mnt_c))
    assert mapped == {
        "kind": "cwd_outside_mount_roots",
        "message": mnt_c,
        "hint": "Pass host=<the machine whose C: drive holds it> (a top-level jobd_submit "
        "argument), or move cwd off /mnt/c/.",
    }
    # Control: pinned to one WSL host, nothing to refuse.
    assert mnt_c_pin_error("/mnt/c/Users/me/proj", "wsl1", wsl) is None

    laptop = [_ws("laptop", mount_roots=["/tmp", "/home"])]
    pinned = cwd_routability("/scratch/x", "laptop", laptop)
    anypin = cwd_routability("/scratch/x", "any", laptop)
    assert pinned == (
        True,
        "cwd '/scratch/x' is under no mount_root of host_pin='laptop' (roots: ['/home', "
        "'/tmp']). Pass --host <a-host-that-has-it>, or stage the data under a path that "
        "host advertises.",
    )
    assert anypin == (
        True,
        "cwd '/scratch/x' is under no known worker's mount_roots; no host can run it. "
        "Pass --host <the-host-that-has-it>, or stage under a shared path (e.g. /tmp).",
    )
    shared_hint = (
        "No worker advertises a mount root covering this cwd. Pass host=<a host that has "
        "it> (top-level jobd_submit argument), or stage the data under a shared path."
    )
    for _, msg in (pinned, anypin):
        assert map_broker_refusal(_refusal(400, msg)) == {
            "kind": "cwd_outside_mount_roots",
            "message": msg,
            "hint": shared_hint,
        }
    assert cwd_routability("/home/me/x", "laptop", laptop) is None


def test_real_broker_dependency_refusals_map_to_their_mcp_kinds(app):
    c = JobdClient(base_url="http://testserver")
    c._client.close()
    c._client = TestClient(app)
    base = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a"}

    with pytest.raises(BrokerRefusal) as missing:
        c.submit({**base, "depends_on": [999]})
    assert (missing.value.status_code, missing.value.detail) == (
        400,
        "depends_on refers to missing job: 999",
    )
    assert map_broker_refusal(missing.value) == {
        "kind": "unknown_parent",
        "message": "depends_on refers to missing job: 999",
        "hint": "Verify the parent job_id with jobd_status before depending on it.",
    }

    parent = c.submit(base)["id"]
    c.cancel(parent)
    with pytest.raises(BrokerRefusal) as failed:
        c.submit({**base, "depends_on": [parent]})
    detail = (
        f"depends_on parent {parent} is already cancelled (a failed-side terminal); a "
        "default-policy dependent would never dispatch. Resubmit the parent, or pass "
        "depends_on_any_exit to proceed on any terminal state."
    )
    assert (failed.value.status_code, failed.value.detail) == (400, detail)
    assert map_broker_refusal(failed.value)["kind"] == "parent_failed"

    # Positive control: the any-exit child of the same parent is accepted.
    child = c.submit({**base, "depends_on": [parent], "depends_on_any_exit": True})
    assert child["state"] == "queued"
    assert child["depends_on"] == [parent]

    # A real 422 carries a list detail; it is mapped, not crashed on.
    with pytest.raises(BrokerRefusal) as bad:
        c.submit({**base, "priority_delta": "high"})
    assert bad.value.status_code == 422
    assert isinstance(bad.value.detail, list)
    m = map_broker_refusal(bad.value)
    assert m["kind"] == "invalid_arguments"
    assert m["message"] == json.dumps(bad.value.detail)
    assert '"priority_delta"' in m["message"]


def test_status_level_kinds_depend_on_the_resource():
    assert map_broker_refusal(_refusal(404, "no such job"), resource="job")["hint"] == (
        "Job id does not exist. List recent jobs with jobd_list."
    )
    assert map_broker_refusal(_refusal(404, "no such worker"), resource="worker")["hint"] == (
        "No worker is registered under that host. List them with jobd_workers."
    )
    assert map_broker_refusal(_refusal(418, "teapot")) == {
        "kind": "unknown",
        "message": "teapot",
        "hint": "Unmapped broker 418: teapot",
    }
    with pytest.raises(ValueError, match="unknown resource 'array'"):
        map_broker_refusal(_refusal(404, "x"), resource="array")


# --------------------------------------------------------------------------
# MCP argument-validation messages (mcp/server.py:171)
# --------------------------------------------------------------------------


def test_mcp_argument_errors_point_at_the_right_nesting_level():
    base = {"command": "x", "project": "p", "cwd": "/tmp"}
    cases = [
        (
            "jobd_submit",
            {**base, "depends_on": [1]},
            "<arguments>: Additional properties are not allowed ('depends_on' was unexpected)",
            "`depends_on` belongs under `extra`. Check the inputSchema for jobd_submit: "
            "allowed keys, required fields and types.",
        ),
        (
            "jobd_submit",
            {**base, "extra": {"gpu": True}},
            "extra: Additional properties are not allowed ('gpu' was unexpected)",
            "`extra.gpu` belongs at the top level. Check the inputSchema for jobd_submit: "
            "allowed keys, required fields and types.",
        ),
        (
            "jobd_status",
            {"job_id": "7"},
            "job_id: '7' is not of type 'integer'",
            "Check the inputSchema for jobd_status: allowed keys, required fields and types.",
        ),
    ]
    for name, args, message, hint in cases:
        with pytest.raises(mcp_server.InvalidArguments) as e:
            mcp_server._validate_arguments(name, args)
        assert (str(e.value), e.value.hint) == (message, hint)
    # Control: the valid call passes.
    assert mcp_server._validate_arguments("jobd_submit", base) is None


# --------------------------------------------------------------------------
# MCP translation (mcp/translate.py:85, :105, :121)
# --------------------------------------------------------------------------


def test_xlate_submit_payload_exact_broker_body():
    body = xlate_submit_payload(
        {
            "command": "python t.py",
            "cwd": "/w",
            "project": "p",
            "host": "desktop",
            "gpu": False,
            "needs": ["cuda-8gb"],
            "idempotent": True,
            "arch": "x86_64",
            "os": "",
            "priority": "5",
            "depends_on": [3],
            "max_wall_s": 600,
            "bogus": 1,
            "submitted_via": "mcp",
        }
    )
    assert body == {
        "cmd": ["bash", "-c", "python t.py"],
        "cwd": "/w",
        "project": "p",
        "host_pin": "desktop",
        "requires": {"needs": ["cuda-8gb"], "idempotent": True, "arch": "x86_64"},
        "depends_on": [3],
        "max_wall_s": 600,
        "submitted_via": "mcp",
        "priority_delta": 5,
    }
    # Control: gpu=true is forwarded; nothing else set -> no other requires keys.
    assert xlate_submit_payload({"command": "c", "cwd": "/", "project": "p", "gpu": True}) == {
        "cmd": ["bash", "-c", "c"],
        "cwd": "/",
        "project": "p",
        "host_pin": "any",
        "requires": {"gpu": True},
    }


def test_xlate_job_info_and_wrap_jobs_exact_shape():
    info = xlate_job_info(
        {
            "id": 5,
            "worker": "laptop",
            "submitted_at": "2026-12-01T09:59:00+00:00",
            "started_at": "2026-12-01T10:00:00+00:00",
            "finished_at": "2026-12-01T10:01:30.5+00:00",
            "state": "completed",
        }
    )
    assert info == {
        "job_id": 5,
        "host": "laptop",
        "queued_at": "2026-12-01T09:59:00+00:00",
        "started_at": "2026-12-01T10:00:00+00:00",
        "finished_at": "2026-12-01T10:01:30.5+00:00",
        "state": "completed",
        "duration_s": 90.5,
    }
    # Control: no finish -> no duration.
    assert (
        xlate_job_info({"id": 6, "state": "running", "started_at": "2026-12-01T10:00:00Z"})[
            "duration_s"
        ]
        is None
    )
    wrapped = wrap_jobs(
        [{"id": 1, "state": "queued"}, {"id": 2, "state": "failed"}, {"id": 3, "state": "queued"}]
    )
    assert wrapped == {
        "jobs": [
            {"job_id": 1, "state": "queued", "duration_s": None},
            {"job_id": 2, "state": "failed", "duration_s": None},
            {"job_id": 3, "state": "queued", "duration_s": None},
        ],
        "counts": {"queued": 2, "failed": 1},
    }


# --------------------------------------------------------------------------
# submit-time advisories (matcher.py:272, :435, :467; broker/vram_peaks.py:64)
# --------------------------------------------------------------------------


def test_submit_preflight_messages():
    laptop = _ws("laptop", host_aliases=["lap"], arch="x86_64", os="linux", tags=["cpu"])
    desktop = _ws(
        "desktop", arch="x86_64", os="linux", gpu=True, tags=["cuda", "cuda-24gb"], free_vram_gb=10
    )
    fleet = [laptop, desktop]
    assert submit_preflight(None, "desktp", fleet, vram_gb=0) == (
        "unsatisfiable host_pin 'desktp': not in known workers ['desktop', 'lap', 'laptop']"
    )
    assert submit_preflight(None, "desktp", [], vram_gb=0) == (
        "unsatisfiable host_pin 'desktp': no known workers"
    )
    assert submit_preflight(JobRequires(needs=["tpu"], arch="arm64"), "any", fleet, vram_gb=0) == (
        "unsatisfiable: no known worker for any worker provides tag 'tpu', arch='arm64'"
    )
    assert submit_preflight(JobRequires(gpu=True), "lap", fleet, vram_gb=0) == (
        "unsatisfiable: no known worker for host_pin='lap' provides gpu=True"
    )
    # Control: a satisfiable request says nothing.
    assert submit_preflight(JobRequires(needs=["cuda"]), "any", fleet, vram_gb=0) is None
    assert submit_preflight(None, "lap", fleet, vram_gb=0) is None


def test_vram_fit_and_gpu_contention_warnings():
    desktop = _ws("desktop", gpu=True, tags=["cuda", "cuda-24gb"], free_vram_gb=10.0)
    laptop = _ws("laptop", gpu=False, tags=["cpu"], free_vram_gb=4.0)
    req = JobRequires(needs=["cuda-24gb"])
    assert vram_fit_warning(req, "any", [desktop, laptop], vram_gb=0) == (
        "VRAM request 24 GB exceeds the usable free VRAM (free minus 1 GB margin) of every "
        "eligible worker: desktop 9.0 GB; it will queue until one frees up. cuda-24gb asks "
        "for that many GB free, which a card of that size never has; pass vram_gb with the "
        "job's real need"
    )
    # Control: the real need fits.
    assert vram_fit_warning(req, "any", [desktop, laptop], vram_gb=6) is None
    assert vram_fit_warning(JobRequires(gpu=True), "any", [desktop], vram_gb=12.5) == (
        "VRAM request 12.5 GB exceeds the usable free VRAM (free minus 1 GB margin) of every "
        "eligible worker: desktop 9.0 GB; it will queue until one frees up"
    )

    full = _ws("desktop", gpu=True, free_vram_gb=2.5, unregistered_vram_gb=21.4)
    assert gpu_contention_warning(JobRequires(gpu=True), "any", [full]) == (
        "GPU contention: all eligible workers saturated — desktop (21 GB held by foreign processes)"
    )
    assert gpu_contention_warning(JobRequires(gpu=True), "any", [full, desktop]) is None


def _peak_job(project: str, n: int, peak: float, method: str, vram_gb: float = 0.0) -> Job:
    t = datetime(2026, 12, 1, 10, 0, n)
    return Job(
        project=project,
        priority=50,
        state="completed",
        cmd_json="[]",
        cwd="/tmp",
        submitted_at=t,
        finished_at=t,
        peak_vram_gb=peak,
        peak_vram_method=method,
        vram_gb=vram_gb,
    )


def test_vram_history_line_from_a_real_database_and_the_real_submit(app):
    with app.state.SessionLocal() as s:
        s.add_all(
            [
                _peak_job("project-a", 1, 3.0, "process"),
                _peak_job("project-a", 2, 7.0, "card"),
                _peak_job("project-a", 3, 5.0, "process"),
                # asked for GPU memory and held none: still a GPU job
                _peak_job("project-a", 4, 0.0, "process", vram_gb=4.0),
                # a CPU job on an NVML worker: not a GPU job, not counted
                _peak_job("project-a", 5, 0.0, "process"),
                _peak_job("project-b", 6, 11.0, "process"),
            ]
        )
        s.commit()
        # sorted peaks [0, 3, 5, 7]: p90 at 2.7 -> 5*0.3 + 7*0.7 = 6.4
        assert vram_history_line(s, "project-a", 8.0) == (
            "project project-a: last 4 GPU jobs peaked at 7.0 GB (p90 6.4), 1 of 4 "
            "whole-card upper bounds; you asked 8 GB"
        )
        assert vram_history_line(s, "project-b", 0.0) == (
            "project project-b: last 1 GPU job peaked at 11.0 GB (p90 11.0); you asked "
            "no GPU memory"
        )
        # Control: a project with no measured GPU history gets no line.
        assert vram_history_line(s, "nobody", 8.0) is None

    # Real execution: the broker's /submit carries the same line back.
    resp = TestClient(app).post(
        "/submit",
        json={"cmd": ["python", "t.py"], "cwd": "/tmp", "project": "project-a", "vram_gb": 8},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["vram_history"] == (
        "project project-a: last 4 GPU jobs peaked at 7.0 GB (p90 6.4), 1 of 4 "
        "whole-card upper bounds; you asked 8 GB"
    )


# --------------------------------------------------------------------------
# End to end: the CLI against the real broker app, in process
# --------------------------------------------------------------------------


def test_cli_against_real_broker_submit_fold_cancel_cascade_list_and_graph(monkeypatch, app):
    _inprocess_broker(monkeypatch, app)

    first = cli_rig.run(
        ["submit", "-p", "project-a", "--cwd", "/tmp", "--no-eta", "--", "python", "a.py"]
    )
    assert first.exit_code == 0
    assert json.loads(first.stdout)["id"] == 1
    assert first.stderr == ""  # typed the registered spelling, --no-eta: nothing else

    second = cli_rig.run(
        ["submit", "-p", "Project_A", "--cwd", "/tmp", "--depends-on", "1", "--", "python", "b.py"]
    )
    assert second.exit_code == 0
    assert json.loads(second.stdout)["project"] == "project-a"
    assert second.stderr == (
        "project: Project_A -> project-a  (same name once case and -/_ are folded)\x1b[0m\n"
        "ColdStart: insufficient history (n=0)\n"
    )

    assert cli_rig.run(["cancel", "1"]).exit_code == 0

    listing = cli_rig.run(["list"])
    assert listing.stdout == (
        yellow("⚠ no workers registered — nothing will dispatch")
        + "\n"
        + "    2   cancelled             project-a  python b.py\n"
        + "  deps: 1✗\n"
        + yellow("  ⚠ parent_failed: 1 → cancelled")
        + "\n"
        + "    1   cancelled             project-a  python a.py\n"
    )

    status = cli_rig.run(["status", "2"])
    assert status.exit_code == 1  # a cancelled job is not a success
    lines = status.stdout.splitlines()
    assert lines[0] == "job 2  state=cancelled  project=project-a  priority=55"
    assert lines[1] == "  host_pin=any  worker=-  preemptible=False"
    assert lines[3:] == [
        "  started  =-",
        lines[4],
        "  exit_code=None",
        "  cmd: python b.py",
        "  ⚠ parent_failed: 1 → cancelled",
    ]
    for i in (2, 4):  # submitted, finished: real timestamps, UTC offset explicit
        assert lines[i].startswith(("  submitted=20", "  finished =20")), lines[i]
        assert lines[i].endswith("+00:00"), lines[i]

    assert cli_rig.run(["graph"]).stdout == (
        "[1 ⊘ cancelled project-a] python a.py\n  [2 ⊘ orphaned project-a] python b.py\n"
    )
    assert cli_rig.run(["graph", "--format", "dot"]).stdout == (
        "digraph jobs {\n"
        '  node [shape=box, style="rounded,filled"];\n'
        '  2 [label="2\\nproject-a\\ncancelled\\npython b.py", color=red];\n'
        '  1 [label="1\\nproject-a\\ncancelled\\npython a.py", color=magenta];\n'
        "  1 -> 2;\n"
        "}\n"
    )
    # Control: a window that excludes everything says so.
    monkeypatch.setattr(cli_mod, "_filter_recent", lambda jobs, since: [])
    assert cli_rig.run(["graph"]).stdout == "(no jobs in window)\n"


def test_cli_submit_explain_table_from_the_real_resolve_route(monkeypatch, app):
    _inprocess_broker(monkeypatch, app)
    r = cli_rig.run(
        [
            "submit",
            "-p",
            "project-b",
            "--cwd",
            "/tmp",
            "--explain",
            "--gpu",
            "--needs",
            "cuda-8gb",
            "--max-wall",
            "3661",
            "--",
            "x",
        ]
    )
    assert r.exit_code == 0
    assert r.stdout == (
        "resolved config for project project-b:\n"
        "  priority            80                        [source: project default]\n"
        "  host_pin            any                       [source: global]\n"
        "  max_wall_s          3661 (1h1m1s)             [source: cli flag]\n"
        "  idle_timeout_s      null                      [source: global]\n"
        "  checkpoint_grace_s  null                      [source: global]\n"
        "  preemptible         false                     [source: global]\n"
        "  requires            gpu=true needs=['cuda-8gb']  [source: cli flag]\n"
        "  escalate_to_arc     false                     [source: global]\n"
        "  submit_warning: none\n"
    )
    # Control: a typed spelling that folds onto the registered name adds the
    # identity line; nothing was submitted by either call.
    folded = cli_rig.run(["submit", "-p", "PROJECT_B", "--cwd", "/tmp", "--explain", "--", "x"])
    assert folded.stdout.splitlines()[0] == "resolved config for project project-b:"
    assert folded.stdout.splitlines()[-1] == (
        "  identity by spelling: registered name (submitted as PROJECT_B)"
    )
    assert TestClient(app).get("/jobs").json() == []
