r"""`job graph --format dot` must be a graph graphviz accepts and draws as written.

`_render_dot` put a job's project, state and command into a DOT string after
turning `"` into `'` and nothing else. In a DOT string `\` is the escape
character, so a command that ended in one (`ls C:\`) wrote `\"` where the string
should have closed: graphviz read the quote as part of the label and stopped
with `syntax error in line N near '\'`, for the whole graph, not for that job.
A command with `\n`, `\l` or `\N` in it (`printf 'a\nb'`, `echo \N`) was drawn
as a line break, a left-justified break or the node's id. Each field now has its
backslashes doubled, which graphviz draws as one.

The first tests pin the text. The last runs the real `dot` over it and reads
back the lines it draws; it is skipped where graphviz is not installed, so the
text tests are what holds the fix there.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from job_cli.cli import _render_dot

DOT = shutil.which("dot")


def _job(job_id, *, state="completed", project="proj-a", cmd=("run",)):
    return {"id": job_id, "state": state, "project": project, "cmd": list(cmd), "depends_on": []}


def _node_line(out: str) -> str:
    lines = out.split("\n")
    assert len(lines) == 5, lines  # header (2), the node, the brace, the final newline
    return lines[2]


@pytest.mark.parametrize(
    ("cmd", "written"),
    [
        # A plain command, and one with a quote, are as they were: the control.
        (["python", "train.py"], r"python train.py"),
        (["python", "-c", 'print("hi")'], r"python -c print('hi')"),
        # A backslash is doubled, so graphviz draws one.
        (["printf", r"a\nb"], r"printf a\\nb"),
        (["echo", r"\N"], r"echo \\N"),
        (["echo", r"left\lright"], r"echo left\\lright"),
        # A trailing one is doubled too, so it cannot escape the closing quote.
        (["ls", "C:\\"], r"ls C:\\"),
        (["ls", "C:\\\\"], r"ls C:\\\\"),
        # And it is the quote that is still replaced when both meet: `\"` is two characters.
        (["echo", '\\"x\\"'], r"echo \\'x\\'"),
    ],
)
def test_a_backslash_in_a_command_is_doubled_in_the_label(cmd, written):
    out = _render_dot([_job(1, cmd=cmd)], set())
    assert _node_line(out) == rf'  1 [label="1\nproj-a\ncompleted\n{written}", color=green];'


def test_a_backslash_in_the_project_and_the_state_is_doubled_too():
    out = _render_dot([_job(1, project="c:\\work\\", state="s\\t")], set())
    # `c:\work\` + the `\n` that follows it: three backslashes before the n.
    assert _node_line(out) == r'  1 [label="1\nc:\\work\\\ns\\t\nrun", color=white];'


def test_the_cut_is_of_the_command_as_written_not_of_its_escaped_text():
    # The 37th character is a backslash: cut after it, then doubled, not cut in half.
    cut = _render_dot([_job(1, cmd=["a" * 36 + "\\" + "b" * 20])], set())
    assert (
        _node_line(cut)
        == r'  1 [label="1\nproj-a\ncompleted\n' + "a" * 36 + r'\\...", color=green];'
    )
    # Forty characters as written is whole, however many of them are doubled.
    whole = _render_dot([_job(1, cmd=["\\" * 40])], set())
    assert (
        _node_line(whole) == r'  1 [label="1\nproj-a\ncompleted\n' + "\\" * 80 + '", color=green];'
    )
    # Forty-one is cut to 37 and the dots, the same either way.
    longer = _render_dot([_job(1, cmd=["\\" * 41])], set())
    assert (
        _node_line(longer)
        == r'  1 [label="1\nproj-a\ncompleted\n' + "\\" * 74 + '...", color=green];'
    )


# --- the real graphviz ---------------------------------------------------------------


def _drawn(src: str) -> dict[str, list[str]]:
    """The text lines `dot` draws in each node, by node name."""
    assert DOT is not None
    p = subprocess.run(
        [DOT, "-Tjson"], input=src, capture_output=True, text=True, timeout=60, check=False
    )
    assert p.returncode == 0, p.stderr
    nodes = json.loads(p.stdout)["objects"]
    return {n["name"]: [op["text"] for op in n["_ldraw_"] if op["op"] == "T"] for n in nodes}


@pytest.mark.skipif(DOT is None, reason="graphviz (`dot`) is not installed")
@pytest.mark.parametrize(
    ("project", "cmd", "lines"),
    [
        # The control first: a harness that cannot draw this proves nothing about the rest.
        ("proj-a", ["python", "train.py"], ["proj-a", "python train.py"]),
        ("proj-a", ["python", "-c", 'print("hi")'], ["proj-a", "python -c print('hi')"]),
        # Drawn as written, not as a line break, a justified break or the node's id.
        ("proj-a", ["printf", r"a\nb"], ["proj-a", r"printf a\nb"]),
        ("proj-a", ["echo", r"\N"], ["proj-a", r"echo \N"]),
        ("proj-a", ["echo", r"left\lright"], ["proj-a", r"echo left\lright"]),
        # Drawn at all, not a syntax error that takes the whole graph with it.
        ("proj-a", ["ls", "C:\\"], ["proj-a", "ls C:\\"]),
        ("c:\\work\\", ["run"], ["c:\\work\\", "run"]),
    ],
)
def test_graphviz_draws_a_job_as_written(project, cmd, lines):
    jobs = [_job(1, project=project, cmd=cmd), _job(2, cmd=["after"])]
    drawn = _drawn(_render_dot(jobs, set()))
    assert drawn == {
        "1": ["1", lines[0], "completed", lines[1]],
        "2": ["2", "proj-a", "completed", "after"],
    }
