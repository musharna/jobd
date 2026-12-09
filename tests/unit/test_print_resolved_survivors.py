"""Exact output of `_print_resolved`, the table `job submit --explain` prints.

Its tests checked substrings (the header, a label, one value, one source), so
the nightly mutation run left 46 of its 139 mutants alive (#189): a row's label
could be upper-cased or wrapped in other text, the three time limits and
`requires` could lose their formatter, `preemptible` and `escalate_to_arc`
could print anything for true or false, a null value could read `NULL` or
`None`, an unknown source could read `None`, and the `submit_warning` line
could drop the warning, and no test noticed. Every assertion here compares the
whole output.

Which source wins, and with what value, is the broker's job and is tested in
tests/test_explain.py. This file pins how the CLI renders what it is sent, and
the last three tests run the real command against the in-process broker, so
the payloads written out below are checked against what /resolve really sends.
"""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from job_cli.cli import _print_resolved
from jobd.app import build_app
from jobd.client import JobdClient

ROW_KEYS = (
    "effective_priority",
    "effective_host_pin",
    "effective_max_wall_s",
    "effective_idle_timeout_s",
    "effective_checkpoint_grace_s",
    "effective_preemptible",
    "effective_requires",
    "effective_escalate_to_arc",
)


def _field(value, source: str) -> dict:
    return {"value": value, "source": source}


def _resolved(**over) -> dict:
    """A POST /resolve payload with a value in every row and the sources mixed.

    Every value renders differently from the `null` fallback, and every row
    with a formatter renders differently from `str()` of its value
    (`14400 (4h0m0s)`, `true`, `gpu=true needs=['cuda']`), so a row that loses
    its formatter shows.
    """
    r = {
        "project": "proj-a",
        "project_label": "proj-a",
        "matched_root": None,
        "effective_priority": _field(55, "project_default"),
        "effective_host_pin": _field("desktop", "cli"),
        "effective_max_wall_s": _field(14400, "project_default"),
        "effective_idle_timeout_s": _field(1800, "cli"),
        "effective_checkpoint_grace_s": _field(90, "cli"),
        "effective_preemptible": _field(True, "profile"),
        "effective_requires": _field(
            {"arch": "any", "os": "any", "gpu": True, "needs": ["cuda"], "idempotent": False},
            "project_default",
        ),
        "effective_escalate_to_arc": _field(True, "project_default"),
        "submit_warning": None,
    }
    r.update(over)
    return r


FULL_ROWS = [
    "  priority            55                        [source: project default]",
    "  host_pin            desktop                   [source: cli flag]",
    "  max_wall_s          14400 (4h0m0s)            [source: project default]",
    "  idle_timeout_s      1800 (0h30m0s)            [source: cli flag]",
    "  checkpoint_grace_s  90 (0h1m30s)              [source: cli flag]",
    "  preemptible         true                      [source: profile]",
    "  requires            gpu=true needs=['cuda']   [source: project default]",
    "  escalate_to_arc     true                      [source: project default]",
]
NO_WARNING = "  submit_warning: none"


def _out(*lines: str) -> str:
    return "".join(line + "\n" for line in lines)


def _printed(capsys, resolved: dict) -> str:
    _print_resolved(resolved)
    out = capsys.readouterr()
    assert out.err == ""
    return out.out


# --- the rows ------------------------------------------------------------------


def test_every_row_shows_its_value_in_its_format_and_its_source(capsys):
    assert _printed(capsys, _resolved()) == _out(
        "resolved config for project proj-a:", *FULL_ROWS, NO_WARNING
    )


def test_an_unregistered_project_reads_global_with_false_null_and_the_warning(capsys):
    # What /resolve sends for a project with no entry: every row from global.
    warning = "project 'proj-z' has no entry in projects.yaml; using global defaults"
    r = _resolved(
        project="proj-z",
        project_label="proj-z",
        effective_priority=_field(40, "global"),
        effective_host_pin=_field("any", "global"),
        effective_max_wall_s=_field(None, "global"),
        effective_idle_timeout_s=_field(None, "global"),
        effective_checkpoint_grace_s=_field(None, "global"),
        effective_preemptible=_field(False, "global"),
        effective_requires=_field(None, "global"),
        effective_escalate_to_arc=_field(False, "global"),
        submit_warning=warning,
    )
    assert _printed(capsys, r) == _out(
        "resolved config for project proj-z:",
        "  priority            40                        [source: global]",
        "  host_pin            any                       [source: global]",
        "  max_wall_s          null                      [source: global]",
        "  idle_timeout_s      null                      [source: global]",
        "  checkpoint_grace_s  null                      [source: global]",
        "  preemptible         false                     [source: global]",
        "  requires            null                      [source: global]",
        "  escalate_to_arc     false                     [source: global]",
        f"  submit_warning: {warning}",
    )


def test_a_null_value_reads_null_in_every_row(capsys):
    # The broker sends null only for the time limits and `requires`, whose
    # formatters print `null` themselves. The guard in `_row` keeps the other
    # rows from printing `None` (priority, host_pin) or `false` (the booleans)
    # for a null value.
    r = _resolved(**{key: _field(None, "global") for key in ROW_KEYS})
    assert _printed(capsys, r) == _out(
        "resolved config for project proj-a:",
        "  priority            null                      [source: global]",
        "  host_pin            null                      [source: global]",
        "  max_wall_s          null                      [source: global]",
        "  idle_timeout_s      null                      [source: global]",
        "  checkpoint_grace_s  null                      [source: global]",
        "  preemptible         null                      [source: global]",
        "  requires            null                      [source: global]",
        "  escalate_to_arc     null                      [source: global]",
        NO_WARNING,
    )


@pytest.mark.parametrize(
    ("source", "shown"),
    [
        ("cli", "cli flag"),
        ("project_default", "project default"),
        ("profile", "profile"),
        ("global", "global"),
        # A source this CLI has no label for (one a newer broker adds) is
        # shown as sent.
        ("site_default", "site_default"),
    ],
)
def test_each_source_reads_as_its_label(capsys, source, shown):
    r = _resolved(**{key: {**_resolved()[key], "source": source} for key in ROW_KEYS})
    rows = [line[: line.index("[source: ")] + f"[source: {shown}]" for line in FULL_ROWS]
    assert _printed(capsys, r) == _out("resolved config for project proj-a:", *rows, NO_WARNING)


# --- the identity line ------------------------------------------------------------


@pytest.mark.parametrize(
    ("over", "tail"),
    [
        # Rule 2: cwd supplied the identity; the line names the root.
        (
            {"project_label": "sweep_7", "matched_root": "/home/user/proj-a"},
            ["  identity from cwd: root /home/user/proj-a (submitted as sweep_7)"],
        ),
        # Rule 1 alone: the typed name folded onto the registered spelling.
        (
            {"project_label": "PROJ_A"},
            ["  identity by spelling: registered name (submitted as PROJ_A)"],
        ),
        # The registered name, typed exactly: nothing to explain.
        ({"project_label": "proj-a"}, []),
    ],
    ids=["cwd-root", "folded-spelling", "exact-name"],
)
def test_the_identity_line_says_how_the_project_was_found(capsys, over, tail):
    assert _printed(capsys, _resolved(**over)) == _out(
        "resolved config for project proj-a:", *FULL_ROWS, NO_WARNING, *tail
    )


# --- the real command against the in-process broker -----------------------------


@pytest.fixture
def explain(tmp_path, monkeypatch, sample_profiles_yaml, sample_classifier_yaml):
    """Run `job submit ... --explain` through JobdClient against a real broker app."""
    projects = tmp_path / "projects.yaml"
    projects.write_text(
        "projects:\n"
        "  project-c:\n"
        "    priority: 55\n"
        "    defaults:\n"
        "      max_wall_s: 14400\n"
        "      idle_timeout_s: 1800\n"
        "      host_pin: desktop\n"
        "      requires: {gpu: true, needs: [cuda]}\n"
        "      preemptible: true\n"
        "      escalate_to_arc: true\n"
        "  beta:\n"
        "    priority: 78\n"
        "    roots: ['/home/user/beta']\n"
        "  _default: { priority: 40 }\n"
    )
    broker = TestClient(
        build_app(
            db_url=f"sqlite:///{tmp_path}/jobd.db",
            projects_path=projects,
            profiles_path=sample_profiles_yaml,
            classifier_path=sample_classifier_yaml,
            logs_path=tmp_path / "logs",
        )
    )

    class _SharedClient(JobdClient):
        def __exit__(self, *a) -> None:  # the TestClient outlives each command
            pass

    def _make() -> JobdClient:
        c = _SharedClient(base_url="http://testserver")
        c._client = broker  # TestClient is an httpx.Client
        return c

    monkeypatch.setattr(cli_mod, "_client", _make)

    def run(*argv: str) -> str:
        r = CliRunner().invoke(cli_mod.app, ["submit", *argv, "--explain", "--", "./run.sh"])
        assert r.exit_code == 0, r.output
        assert r.stderr == ""
        # A dry run: nothing was queued.
        assert broker.get("/jobs").json() == []
        return r.stdout

    return run


def test_job_submit_explain_shows_the_brokers_resolution(explain):
    out = explain("--project", "project-c", "--cwd", "/tmp", "--priority-delta", "5")
    assert out == _out(
        "resolved config for project project-c:",
        "  priority            60                        [source: cli flag]",
        "  host_pin            desktop                   [source: project default]",
        "  max_wall_s          14400 (4h0m0s)            [source: project default]",
        "  idle_timeout_s      1800 (0h30m0s)            [source: project default]",
        "  checkpoint_grace_s  null                      [source: global]",
        "  preemptible         true                      [source: project default]",
        "  requires            gpu=true needs=['cuda']   [source: project default]",
        "  escalate_to_arc     true                      [source: project default]",
        NO_WARNING,
    )
    # The flags win over the project's defaults, and the source says so.
    out = explain(
        "--project",
        "project-c",
        "--cwd",
        "/tmp",
        "--checkpoint-grace",
        "90",
        "--no-preemptible",
        "--host",
        "laptop",
    )
    assert out == _out(
        "resolved config for project project-c:",
        "  priority            55                        [source: project default]",
        "  host_pin            laptop                    [source: cli flag]",
        "  max_wall_s          14400 (4h0m0s)            [source: project default]",
        "  idle_timeout_s      1800 (0h30m0s)            [source: project default]",
        "  checkpoint_grace_s  90 (0h1m30s)              [source: cli flag]",
        "  preemptible         false                     [source: cli flag]",
        "  requires            gpu=true needs=['cuda']   [source: project default]",
        "  escalate_to_arc     true                      [source: project default]",
        NO_WARNING,
    )


def test_job_submit_explain_for_an_unregistered_project(explain):
    out = explain("--project", "experimental", "--cwd", "/tmp")
    assert out == _out(
        "resolved config for project experimental:",
        "  priority            40                        [source: global]",
        "  host_pin            any                       [source: global]",
        "  max_wall_s          null                      [source: global]",
        "  idle_timeout_s      null                      [source: global]",
        "  checkpoint_grace_s  null                      [source: global]",
        "  preemptible         false                     [source: global]",
        "  requires            null                      [source: global]",
        "  escalate_to_arc     false                     [source: global]",
        "  submit_warning: project 'experimental' has no entry in projects.yaml;"
        " using global defaults",
    )


def test_job_submit_explain_names_the_root_that_supplied_the_identity(explain):
    out = explain("--project", "stage2_sweep", "--cwd", "/home/user/beta/sweeps")
    assert out == _out(
        "resolved config for project beta:",
        "  priority            78                        [source: project default]",
        "  host_pin            any                       [source: global]",
        "  max_wall_s          null                      [source: global]",
        "  idle_timeout_s      null                      [source: global]",
        "  checkpoint_grace_s  null                      [source: global]",
        "  preemptible         false                     [source: global]",
        "  requires            null                      [source: global]",
        "  escalate_to_arc     false                     [source: global]",
        NO_WARNING,
        "  identity from cwd: root /home/user/beta (submitted as stage2_sweep)",
    )
