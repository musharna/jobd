"""Property tests for the invariants `job_cli/cli.py` promises.

Each property states, for every input hypothesis draws, what the module's
docstrings and help text say must hold:

- `exit_for`: 0 exactly when the job completed with no failing code; every
  other terminal outcome is nonzero AFTER `sys.exit` keeps the low 8 bits.
- `_render_ascii`: the same tree as the recursive walk it replaced, every job
  drawn in full exactly once, whatever the shape (fan-in, cycles, parents
  outside the window, chains).
- `_render_dot`: every label is one well-formed DOT string, every edge joins
  two drawn nodes.
- `job submit --stdin`: stdout holds one line per job that landed, and stderr
  accounts for every line that did not.
- the small parsers and formatters: what they return reads back as what they
  were given.

Deterministic (`derandomize=True`), as tests/property/test_entrypoint_fuzz.py is.
"""

from __future__ import annotations

import re
import sys
from datetime import UTC, datetime, timedelta

import pytest
import typer
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from jobd.models import TERMINAL_STATES, JobState
from tests.unit.cli_rig import TERMINAL, Broker, ok, pinned_terminal, use

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=200,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

STATES = sorted(s.value for s in JobState)
# One drawn line per job: no line breaks or other control characters in a command.
PRINTABLE = st.characters(blacklist_categories=["Cs", "Cc", "Zl", "Zp"])
TERMINAL_LIST = sorted(TERMINAL_STATES)
EXIT_CODES = st.none() | st.integers(-(2**63), 2**63 - 1) | st.sampled_from([-128, -384, 256, 0])


# --- exit_for -----------------------------------------------------------------


@PROPS
@given(state=st.sampled_from(TERMINAL_LIST), exit_code=EXIT_CODES)
@example(state="failed", exit_code=-128)
@example(state="completed", exit_code=-128)
def test_exit_for_is_success_exactly_when_the_job_completed_cleanly(state, exit_code):
    status = cli_mod.exit_for(state, exit_code)
    # What the shell sees: sys.exit keeps the low 8 bits of an int status.
    seen = status % 256
    assert (seen == 0) == (state == JobState.COMPLETED and not exit_code), (state, exit_code)
    if exit_code is not None and 0 < -exit_code < 128:
        assert status == 128 - exit_code  # a signal death is the shell's 128+N


@PROPS
@given(state=st.sampled_from(sorted(set(STATES) - set(TERMINAL_LIST)) + ["", "COMPLETED"]))
def test_exit_for_refuses_a_state_that_is_not_terminal(state):
    with pytest.raises(ValueError, match="is not a terminal state"):
        cli_mod.exit_for(state, 0)
    assert cli_mod.exit_for("completed", 0) == 0  # positive control


# --- job graph ----------------------------------------------------------------


@st.composite
def job_graphs(draw, max_jobs: int = 25) -> list[dict]:
    """Jobs with random dependencies: fan-in, fan-out, cycles, self-loops and
    parents outside the visible window all included."""
    ids = draw(st.lists(st.integers(1, 60), min_size=0, max_size=max_jobs, unique=True))
    universe = st.integers(1, 70)  # ids beyond the drawn ones: parents out of window
    jobs = []
    for jid in ids:
        jobs.append(
            {
                "id": jid,
                "state": draw(st.sampled_from(STATES)),
                "project": draw(st.sampled_from(["p", "q\\x", 'r"s'])),
                "cmd": draw(st.lists(st.text(PRINTABLE, max_size=12), min_size=1, max_size=3)),
                "depends_on": draw(
                    st.lists(st.sampled_from(ids) | universe, max_size=3, unique=True)
                    if ids
                    else st.just([])
                ),
            }
        )
    return jobs


def _recursive_reference(jobs: list[dict], orphan_ids: set[int]) -> str:
    """The recursive walk `_render_ascii` used before it became iterative: the
    oracle for every graph shallow enough for it to finish."""
    if not jobs:
        return "(no jobs in window)\n"
    children, by_id, roots = cli_mod._build_adjacency(jobs)
    lines: list[str] = []
    rendered_full: set[int] = set()

    def visit(jid: int, depth: int) -> None:
        indent = "  " * depth
        if jid in rendered_full:
            lines.append(f"{indent}…{jid} (fan-in)")
            return
        rendered_full.add(jid)
        lines.append(indent + cli_mod._job_one_liner(by_id[jid], orphaned=jid in orphan_ids))
        for child in children.get(jid, []):
            visit(child, depth + 1)

    for r in roots:
        visit(r, 0)
    for j in jobs:
        if j["id"] not in rendered_full:
            lines.append(cli_mod._job_one_liner(j, orphaned=j["id"] in orphan_ids))
    return "\n".join(lines) + "\n"


@PROPS
@given(jobs=job_graphs())
def test_render_ascii_draws_the_tree_the_recursive_walk_drew(jobs):
    orphans = cli_mod._orphan_ids(jobs)
    out = cli_mod._render_ascii(jobs, orphans)
    assert out == _recursive_reference(jobs, orphans)
    if jobs:
        # Every job is drawn in full exactly once; the rest are fan-in stubs.
        full = [ln for ln in out.splitlines() if ln.lstrip().startswith("[")]
        drawn = [int(re.match(r"\s*\[(\d+) ", ln).group(1)) for ln in full]
        assert sorted(drawn) == sorted(j["id"] for j in jobs)


@PROPS
@given(jobs=job_graphs())
def test_orphans_are_exactly_the_jobs_with_a_visible_failed_parent(jobs):
    by_id = {j["id"]: j for j in jobs}
    expected = {
        j["id"]
        for j in jobs
        if any(
            d in by_id and by_id[d]["state"] in cli_mod.TERMINAL_FAIL_STATES
            for d in j["depends_on"]
        )
    }
    assert cli_mod._orphan_ids(jobs) == expected


DOT_NODE = re.compile(r'^  (\d+) \[label="((?:[^"\\]|\\.)*)", color=(\w+)\];\Z')
DOT_EDGE = re.compile(r"^  (\d+) -> (\d+);\Z")


@PROPS
@given(jobs=job_graphs())
@example(jobs=[{"id": 1, "state": "failed", "project": "p", "cmd": ["ls", "C:\\"]}])
def test_render_dot_writes_one_well_formed_string_per_node(jobs):
    lines = cli_mod._render_dot(jobs, cli_mod._orphan_ids(jobs)).splitlines()
    assert lines[:2] == ["digraph jobs {", '  node [shape=box, style="rounded,filled"];']
    assert lines[-1] == "}"
    nodes = [DOT_NODE.match(ln) for ln in lines[2 : 2 + len(jobs)]]
    assert all(nodes), lines
    assert [int(m.group(1)) for m in nodes] == [j["id"] for j in jobs]
    drawn = {j["id"] for j in jobs}
    for ln in lines[2 + len(jobs) : -1]:
        m = DOT_EDGE.match(ln)
        assert m, ln
        assert {int(m.group(1)), int(m.group(2))} <= drawn


# --- job submit --stdin -------------------------------------------------------

LINE = st.text(PRINTABLE, min_size=1, max_size=20).filter(
    lambda s: s.strip() and not s.strip().startswith("#")
)


@PROPS
@given(lines=st.lists(LINE, min_size=1, max_size=8), data=st.data())
def test_a_stdin_batch_accounts_for_every_line(lines, data):
    """Whatever line the broker refuses (or none), the landed ids are on stdout
    one per line, and stderr says how many lines after the refused one were
    never sent; the batch never sends a line after a refusal."""
    lines = [ln.strip() for ln in lines]
    refuse_at = data.draw(st.none() | st.integers(0, len(lines) - 1), label="refuse_at")
    replies = [ok({"id": 1000 + i}) for i in range(len(lines))]
    if refuse_at is not None:
        replies[refuse_at] = ok({"detail": "no"}, status=400)
    with pytest.MonkeyPatch.context() as mp:
        broker = use(mp, Broker({("POST", "/submit"): replies}))
        mp.setattr(sys, "argv", ["job", "submit", "-p", "p", "--cwd", "/tmp", "--stdin"])
        stdin = "".join(f"{ln}\n" for ln in lines)
        with (
            pinned_terminal(),
            CliRunner().isolation(input=stdin, env=TERMINAL) as (out, err, _),
        ):
            with pytest.raises(SystemExit) as e:
                cli_mod.main()
            stdout, stderr = out.getvalue().decode(), err.getvalue().decode()
    landed = len(lines) if refuse_at is None else refuse_at
    assert stdout == "".join(f"{1000 + i}\t{lines[i]}\n" for i in range(landed))
    assert [r.body["cmd"] for r in broker.requests] == [
        ["bash", "-c", ln] for ln in lines[: landed + (refuse_at is not None)]
    ]
    if refuse_at is None:
        assert e.value.code in (None, 0)
        assert "Stopped" not in stderr
    else:
        assert e.value.code == 1
        left = len(lines) - refuse_at - 1
        assert f"Stopped at a failing line; {left} later line(s) not submitted.\n" in stderr
        assert stderr.startswith(f"submit failed for {lines[refuse_at]!r}: no\n")
    if landed:
        assert f"Submitted {landed} jobs from stdin (ids 1000" in stderr


# --- parsers and formatters -----------------------------------------------------


@PROPS
@given(n=st.integers(0, 10**30), prefix=st.sampled_from("Aa"))
def test_an_array_token_reads_back_as_its_id(n, prefix):
    assert cli_mod._parse_array_token(f"{prefix}{n}") == n


@PROPS
@given(s=st.text(max_size=12))
@example(s="A²")
@example(s="A-1")
@example(s="A")
def test_an_array_token_is_an_id_only_in_its_own_spelling(s):
    got = cli_mod._parse_array_token(s)
    if got is not None:
        # int() reads any Unicode decimal digits (Arabic-Indic too), as Click does.
        assert s[0] in "Aa" and s[1:].isdecimal() and int(s[1:]) == got


AXIS_KEY = st.text(alphabet="abcxyz_", min_size=1, max_size=5)
AXIS_VALUE = st.text(alphabet="0123456789.=e-", min_size=1, max_size=5)


@PROPS
@given(axes=st.lists(st.tuples(AXIS_KEY, st.lists(AXIS_VALUE, min_size=1, max_size=4))))
def test_sweep_specs_read_back_as_the_axes_they_spell(axes):
    specs = [f"{k}={','.join(vs)}" for k, vs in axes]
    assert cli_mod._parse_sweep_axes(specs) == [{"key": k, "values": vs} for k, vs in axes]


@PROPS
@given(spec=st.text(max_size=15))
def test_a_sweep_spec_is_parsed_or_refused_with_exit_2(spec):
    try:
        [axis] = cli_mod._parse_sweep_axes([spec])
    except typer.Exit as e:
        assert e.exit_code == 2
        key, sep, raw = spec.partition("=")
        assert not sep or not key.strip() or not [v for v in raw.split(",") if v]
        return
    assert axis["key"] and axis["key"] == axis["key"].strip()
    assert axis["values"] and all(v and "," not in v for v in axis["values"])


SHORT = re.compile(r"^(?:(\d+)s|(\d+)m|(\d+)h(\d\d)m|(\d+)d(\d+)h)\Z")


@PROPS
@given(s=st.floats(-1e6, 1e9, allow_nan=False) | st.integers(-(10**6), 10**12))
@example(s=59.5)
@example(s=3599.6)
def test_a_short_duration_reads_back_within_its_unit(s):
    out = cli_mod._fmt_duration_short(s)
    m = SHORT.match(out)
    assert m, out
    sec, mins, h, hm, d, dh = (int(g) if g else 0 for g in m.groups())
    shown = sec + 60 * mins + 3600 * h + 60 * hm + 86400 * d + 3600 * dh
    unit = 1 if m.group(1) else 60 if m.group(2) or m.group(3) else 3600
    whole = max(0, int(round(s)))
    assert shown <= whole < shown + unit
    assert cli_mod._fmt_duration_short(None) is None


@PROPS
@given(s=st.integers(0, 10**12))
def test_fmt_seconds_spells_the_same_number_of_seconds(s):
    m = re.fullmatch(r"(\d+) \((\d+)h(\d+)m(\d+)s\)", cli_mod._fmt_seconds(s))
    assert m
    total, h, mins, sec = map(int, m.groups())
    assert total == s == 3600 * h + 60 * mins + sec and mins < 60 and sec < 60


@PROPS
@given(
    offsets=st.lists(
        st.integers(-10_000, 10_000).map(lambda x: timedelta(minutes=x)) | st.none(),
        max_size=10,
    ),
    naive=st.booleans(),
)
def test_filter_recent_keeps_exactly_the_jobs_inside_the_window(offsets, naive):
    now = datetime.now(UTC)
    window = timedelta(hours=24)
    jobs = []
    for i, off in enumerate(offsets):
        if off is None:
            jobs.append({"id": i, "submitted_at": None})
            continue
        ts = now + off
        stamp = ts.replace(tzinfo=None).isoformat() if naive else ts.isoformat()
        jobs.append({"id": i, "submitted_at": stamp, "_ts": ts})
    kept = cli_mod._filter_recent(jobs, window)
    # A minute of slack either side of the cutoff: `now` moves between the two calls.
    for j in jobs:
        if "_ts" not in j:
            assert j not in kept
        elif j["_ts"] >= now - window + timedelta(minutes=1):
            assert j in kept
        elif j["_ts"] < now - window - timedelta(minutes=1):
            assert j not in kept
    assert kept == [j for j in jobs if j in kept]  # order kept, nothing added
