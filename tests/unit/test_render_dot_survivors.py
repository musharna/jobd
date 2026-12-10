"""Exact output of `_render_dot`, the text `job graph --format dot` pipes to graphviz.

Its three tests checked that the output starts with `digraph`, contains a `}`
and an edge, and mentions `green` and `red`, so the nightly mutation run left
22 of its 66 mutants alive (#189): the `node [...]` defaults line could say
anything, an orphan's colour was never read (no test passed an orphan), a state
the colour table does not know could be any colour (the `white` fallback), the
label could lose its quote substitution, nothing observed what a long command is
cut to (`>= 40`, `> 41`, `[:38]`, another ellipsis), a command's arguments could
be joined by anything, `XX}XX` still contains `}`, and neither the separator
between lines nor the final newline was ever read. Every assertion below
compares a whole line, or the whole output.

The last test runs the real command against the in-process broker, so the job
payload `_render_dot` reads (an int `id`, a `cmd` list, `depends_on` ints, a
`state` string) is checked against what `GET /jobs` really sends.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from job_cli.cli import _render_dot
from jobd.client import JobdClient

HEADER = ["digraph jobs {", '  node [shape=box, style="rounded,filled"];']


def _job(job_id, *, state="completed", project="proj-a", cmd=("run",), depends_on=None):
    """A `/jobs` row as `_render_dot` reads it. `depends_on` is left out when None."""
    row = {"id": job_id, "state": state, "project": project, "cmd": list(cmd)}
    if depends_on is not None:
        row["depends_on"] = depends_on
    return row


def _body(out: str) -> list[str]:
    """The lines between the fixed header and the closing brace.

    The header, the brace and the newline after it are pinned here and, whole,
    in the first two tests, so the tests that follow can be about one thing.
    """
    lines = out.split("\n")
    assert lines[:2] == HEADER
    assert lines[-2:] == ["}", ""]
    return lines[2:-2]


def test_a_small_dag_renders_exactly():
    jobs = [
        _job(10, state="completed", project="project-c", cmd=["fit_sweep"]),
        _job(
            11,
            state="running",
            project="project-c",
            cmd=["evaluate", "--k", "3"],
            depends_on=[10],
        ),
        _job(12, state="queued", project="project-a", cmd=["report"], depends_on=[11, 10]),
    ]
    out = _render_dot(jobs, set())
    assert out.split("\n") == [
        "digraph jobs {",
        '  node [shape=box, style="rounded,filled"];',
        r'  10 [label="10\nproject-c\ncompleted\nfit_sweep", color=green];',
        r'  11 [label="11\nproject-c\nrunning\nevaluate --k 3", color=gold];',
        r'  12 [label="12\nproject-a\nqueued\nreport", color=gray];',
        "  10 -> 11;",
        "  11 -> 12;",
        "  10 -> 12;",
        "}",
        "",
    ]
    # `split` above cannot tell "\n" from another separator: the whole string can.
    assert out.endswith("}\n")
    assert out.count("\n") == 9


def test_no_jobs_is_an_empty_digraph():
    assert _render_dot([], set()) == (
        'digraph jobs {\n  node [shape=box, style="rounded,filled"];\n}\n'
    )


@pytest.mark.parametrize(
    ("state", "color"),
    [
        ("completed", "green"),
        ("running", "gold"),
        ("assigned", "gold"),
        ("queued", "gray"),
        ("failed", "red"),
        ("cancelled", "magenta"),
        ("preempted", "magenta"),
        ("orphaned", "red"),
    ],
)
def test_each_state_is_drawn_in_its_colour(state, color):
    out = _render_dot([_job(7, state=state)], set())
    assert _body(out) == [rf'  7 [label="7\nproj-a\n{state}\nrun", color={color}];']


def test_a_state_the_table_does_not_know_is_white_and_a_known_one_is_not():
    # "vanished" is no state the broker has: JobState has no such member.
    out = _render_dot([_job(1, state="vanished"), _job(2, state="failed")], set())
    assert _body(out) == [
        r'  1 [label="1\nproj-a\nvanished\nrun", color=white];',
        r'  2 [label="2\nproj-a\nfailed\nrun", color=red];',
    ]


def test_an_orphan_is_red_whatever_its_own_state_and_only_an_orphan_is():
    jobs = [
        _job(1, state="failed"),
        _job(2, state="cancelled", depends_on=[1]),  # in orphan_ids
        _job(3, state="cancelled"),  # the same state, not in orphan_ids
        _job(4, state="completed"),  # in orphan_ids: the set decides, not the state
    ]
    # 99 is no job in the window: an id in the set that matches nothing changes nothing.
    out = _render_dot(jobs, {2, 4, 99})
    assert _body(out) == [
        r'  1 [label="1\nproj-a\nfailed\nrun", color=red];',
        r'  2 [label="2\nproj-a\ncancelled\nrun", color=red];',
        r'  3 [label="3\nproj-a\ncancelled\nrun", color=magenta];',
        r'  4 [label="4\nproj-a\ncompleted\nrun", color=red];',
        "  1 -> 2;",
    ]


@pytest.mark.parametrize(
    ("cmd", "shown"),
    [
        # 39, 40: shown whole. 40 is the longest a label shows.
        (["abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLM"], "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLM"),
        (["abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMN"], "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMN"),
        # 41: the first that is cut, to 37 characters and "..." (40 again).
        (["abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNO"], "abcdefghijklmnopqrstuvwxyzABCDEFGHIJK..."),
        (
            ["abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"],
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJK...",
        ),
        # Several arguments: it is the joined text that is measured and cut.
        (
            ["python", "-m", "pkg.module", "--option", "a-long-value"],
            "python -m pkg.module --option a-long-...",
        ),
        # 40 characters over several arguments: whole, the spaces counted.
        (
            ["python", "-m", "pkg.module", "--option", "a-lon"],
            "python -m pkg.module --option a-lon",
        ),
    ],
)
def test_a_command_is_shown_whole_up_to_40_characters_and_cut_to_37_and_dots_beyond(cmd, shown):
    assert len(shown) <= 40
    out = _render_dot([_job(1, cmd=cmd)], set())
    assert _body(out) == [rf'  1 [label="1\nproj-a\ncompleted\n{shown}", color=green];']


def test_double_quotes_in_any_field_become_apostrophes_so_the_label_stays_one_string():
    out = _render_dot(
        [_job(1, project='my"proj', state='s"t', cmd=["python", "-c", 'print("hi")'])], set()
    )
    assert _body(out) == [
        r"""  1 [label="1\nmy'proj\ns't\npython -c print('hi')", color=white];""",
    ]
    # Positive control: a label with no quote in it is not touched.
    assert _body(_render_dot([_job(2, cmd=["python", "-c", "print('hi')"])], set())) == [
        r"""  2 [label="2\nproj-a\ncompleted\npython -c print('hi')", color=green];""",
    ]


def test_an_edge_is_drawn_for_each_parent_in_the_window_whatever_the_job_order():
    jobs = [
        # The child is listed before its parents, as a newest-first `/jobs` lists it.
        _job(5, depends_on=[99, 4, 3]),  # 99 is outside the window: no edge to it
        _job(4, depends_on=[]),
        _job(3, depends_on=None),
    ]
    assert _body(_render_dot(jobs, set())) == [
        r'  5 [label="5\nproj-a\ncompleted\nrun", color=green];',
        r'  4 [label="4\nproj-a\ncompleted\nrun", color=green];',
        r'  3 [label="3\nproj-a\ncompleted\nrun", color=green];',
        "  4 -> 5;",
        "  3 -> 5;",
    ]


def test_a_row_with_no_depends_on_key_has_no_edges():
    """`_job` leaves the key out; the broker's payload always has it, an older one may not."""
    jobs = [_job(1), _job(2, depends_on=[1])]
    assert "depends_on" not in jobs[0]
    assert _body(_render_dot(jobs, set()))[-1] == "  1 -> 2;"
    assert len(_body(_render_dot(jobs, set()))) == 3


# --- the real command against the in-process broker -----------------------------------


@pytest.fixture
def graph(client, monkeypatch):
    """Run `job graph ...` through JobdClient against a real broker app."""

    class _SharedClient(JobdClient):
        def __exit__(self, *a) -> None:  # the TestClient outlives each command
            pass

    def _make() -> JobdClient:
        c = _SharedClient(base_url="http://testserver")
        c._client = client  # TestClient is an httpx.Client
        return c

    monkeypatch.setattr(cli_mod, "_client", _make)

    def run(*argv: str) -> str:
        r = CliRunner().invoke(cli_mod.app, ["graph", *argv])
        assert r.exit_code == 0, r.output
        assert r.stderr == ""
        return r.stdout

    return run


def test_job_graph_dot_draws_what_the_broker_sent(client, graph):
    parent = client.post(
        "/submit", json={"cmd": ["python", "train.py"], "cwd": "/tmp", "project": "project-a"}
    ).json()["id"]
    child = client.post(
        "/submit",
        json={
            "cmd": ["python", "eval.py", "--k", "3"],
            "cwd": "/tmp",
            "project": "project-b",
            "depends_on": [parent],
        },
    ).json()["id"]
    assert client.post(f"/jobs/{parent}/cancel").status_code == 200

    sent = client.get("/jobs").json()
    # The broker lists newest first, so the child precedes the parent it depends on:
    # `_render_dot` must draw the edge although the parent's row comes later.
    assert [j["id"] for j in sent] == [child, parent]
    rows = {j["id"]: j for j in sent}
    assert rows[parent]["state"] == "cancelled"
    child_state = rows[child]["state"]  # queued, or cancelled once the sweep has cascaded
    assert child_state in {"queued", "cancelled"}

    # Nodes in the order sent. The parent is cancelled (magenta); the child, whatever
    # its state, is the child of a cancelled parent, so it is an orphan: red.
    assert graph("--format", "dot").split("\n") == [
        "digraph jobs {",
        '  node [shape=box, style="rounded,filled"];',
        rf'  {child} [label="{child}\nproject-b\n{child_state}\npython eval.py --k 3", color=red];',
        rf'  {parent} [label="{parent}\nproject-a\ncancelled\npython train.py", color=magenta];',
        f"  {parent} -> {child};",
        "}",
        "",
    ]
