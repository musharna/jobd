"""Exact output of `jobd.broker.projects._entry_to_yaml_dict`, the shape `GET /projects` returns.

The nightly mutation run left 36 of its mutants alive (#189): no test called it with a
`defaults:` block and compared what came back, so the key each default is written under,
the `is not None` test in front of each, the `requires` dump (`exclude_none=False` keeps
`gpu: null`), the `defaults` and `roots` keys and the `priority` key could each change
unnoticed.

Every result below is compared whole, as a dict, so a key that goes missing, a key that
appears (an unset default written as `None`) and a key under another spelling all fail.
"""

from __future__ import annotations

from dataclasses import fields

import pytest
import yaml

from jobd.broker.projects import _entry_to_yaml_dict
from jobd.config import ProjectDefaults, ProjectEntry, load_projects
from jobd.models import JobRequires

REQUIRES = JobRequires(arch="x86_64", os="linux", gpu=True, needs=["cuda-24gb"], idempotent=True)
REQUIRES_DUMPED = {
    "arch": "x86_64",
    "os": "linux",
    "gpu": True,
    "needs": ["cuda-24gb"],
    "idempotent": True,
}

# One set value per ProjectDefaults field, and what each is written as. None of them is
# the field's unset `None`, and each is inside the bounds `_parse_defaults` accepts, so
# the round trip through the real loader below keeps every one.
EVERY_DEFAULT = {
    "max_wall_s": 14400,
    "idle_timeout_s": 1800,
    "checkpoint_grace_s": 45,
    "host_pin": "desktop",
    "requires": REQUIRES,
    "preemptible": True,
    "priority": 70,
    "escalate_to_arc": True,
}
EVERY_DEFAULT_DUMPED = {**EVERY_DEFAULT, "requires": REQUIRES_DUMPED}

ROOTS = ["/srv/alpha", "/srv/alpha-scratch"]


def test_the_table_above_names_every_field_of_project_defaults():
    """A field added to ProjectDefaults must be added here too, or nothing below sees it."""
    assert set(EVERY_DEFAULT) == {f.name for f in fields(ProjectDefaults)}


def test_an_entry_with_nothing_set_is_its_priority_alone():
    # Nothing set: no `defaults` key (not an empty one, not one holding Nones), no `roots`.
    assert _entry_to_yaml_dict(ProjectEntry(priority=40)) == {"priority": 40}
    assert _entry_to_yaml_dict(ProjectEntry(priority=0)) == {"priority": 0}
    # And the same priority with one default set does grow the block.
    assert _entry_to_yaml_dict(
        ProjectEntry(priority=40, defaults=ProjectDefaults(max_wall_s=60))
    ) == {"priority": 40, "defaults": {"max_wall_s": 60}}


def test_every_default_and_the_roots_are_written_whole():
    entry = ProjectEntry(priority=55, defaults=ProjectDefaults(**EVERY_DEFAULT), roots=ROOTS)

    out = _entry_to_yaml_dict(entry)

    assert out == {"priority": 55, "defaults": EVERY_DEFAULT_DUMPED, "roots": ROOTS}
    assert list(out) == ["priority", "defaults", "roots"]
    assert type(out["roots"]) is list


@pytest.mark.parametrize("name", list(EVERY_DEFAULT))
def test_one_default_set_is_written_alone_under_its_own_key(name):
    """Only the field that is set is written: a mutant that flips one `is not None`
    drops that key, or writes `None` under it when it is unset."""
    entry = ProjectEntry(priority=55, defaults=ProjectDefaults(**{name: EVERY_DEFAULT[name]}))

    assert _entry_to_yaml_dict(entry) == {
        "priority": 55,
        "defaults": {name: EVERY_DEFAULT_DUMPED[name]},
    }


@pytest.mark.parametrize(
    ("name", "value", "written"),
    [
        # False is a value, not "unset": it overrides a `_default` floor of true.
        ("preemptible", False, False),
        # The same holds for escalate_to_arc (ProjectDefaults' docstring), which this
        # function used to test for truth and so dropped when false.
        ("escalate_to_arc", False, False),
        # 0 is the bottom of the defaults.priority bounds.
        ("priority", 0, 0),
        # An all-default `requires` is still a `requires`, and `gpu: null` is kept:
        # null there means "no GPU constraint", which a reader must be able to see.
        (
            "requires",
            JobRequires(),
            {"arch": "any", "os": "any", "gpu": None, "needs": [], "idempotent": False},
        ),
    ],
)
def test_a_set_default_that_is_falsy_is_still_written(name, value, written):
    entry = ProjectEntry(priority=55, defaults=ProjectDefaults(**{name: value}))

    assert _entry_to_yaml_dict(entry) == {"priority": 55, "defaults": {name: written}}


def test_roots_alone_are_written_without_a_defaults_block():
    entry = ProjectEntry(priority=60, roots=["/home/user/beta"])

    assert _entry_to_yaml_dict(entry) == {"priority": 60, "roots": ["/home/user/beta"]}


@pytest.mark.parametrize(
    "entry",
    [
        ProjectEntry(priority=55, defaults=ProjectDefaults(**EVERY_DEFAULT), roots=ROOTS),
        ProjectEntry(priority=55, defaults=ProjectDefaults(preemptible=False)),
        ProjectEntry(priority=55, defaults=ProjectDefaults(escalate_to_arc=False)),
        ProjectEntry(priority=55, defaults=ProjectDefaults(requires=JobRequires())),
        ProjectEntry(priority=40),
    ],
    ids=[
        "everything",
        "preemptible-false",
        "escalate-to-arc-false",
        "requires-all-default",
        "bare",
    ],
)
def test_what_it_writes_is_read_back_by_the_real_loader_as_the_same_entry(tmp_path, entry):
    """The docstring calls this "the YAML on-disk shape": written through real YAML into a
    projects.yaml, `load_projects` must read back the entry it came from."""
    path = tmp_path / "projects.yaml"
    path.write_text(yaml.safe_dump({"projects": {"alpha": _entry_to_yaml_dict(entry)}}))

    assert load_projects(path)["alpha"] == entry


@pytest.fixture
def sample_projects_yaml(tmp_path):
    """Overrides tests/conftest.py's table, so the suite's `client` serves these projects."""
    path = tmp_path / "projects.yaml"
    path.write_text(
        "projects:\n"
        "  _default: { priority: 40, defaults: { idle_timeout_s: 3600, escalate_to_arc: true } }\n"
        "  alpha:\n"
        "    priority: 55\n"
        "    roots: ['/srv/alpha', '/srv/alpha-scratch']\n"
        "    defaults:\n"
        "      max_wall_s: 14400\n"
        "      idle_timeout_s: 1800\n"
        "      checkpoint_grace_s: 45\n"
        "      host_pin: desktop\n"
        "      requires: { arch: x86_64, os: linux, gpu: true, needs: [cuda-24gb],"
        " idempotent: true }\n"
        "      preemptible: true\n"
        "      priority: 70\n"
        "      escalate_to_arc: true\n"
        "  bare: { priority: 30 }\n"
        "  optout: { priority: 50, defaults: { escalate_to_arc: false } }\n"
    )
    return path


def test_get_projects_returns_each_entry_in_this_shape(client):
    """Through the real route: the JSON body is this function's output, entry by entry."""
    response = client.get("/projects")

    assert response.status_code == 200
    assert response.json() == {
        "_default": {
            "priority": 40,
            "defaults": {"idle_timeout_s": 3600, "escalate_to_arc": True},
        },
        "alpha": {"priority": 55, "defaults": EVERY_DEFAULT_DUMPED, "roots": ROOTS},
        "bare": {"priority": 30},
        "optout": {"priority": 50, "defaults": {"escalate_to_arc": False}},
    }


def _resolved_escalate_to_arc(client, project):
    response = client.post("/resolve", json={"cmd": ["true"], "cwd": "/tmp", "project": project})
    assert response.status_code == 200, response.text
    return response.json()["effective_escalate_to_arc"]["value"]


def test_get_projects_shows_the_opt_out_that_resolution_applies(client):
    """`_default` sets escalate_to_arc: true for every project; `optout` sets it false,
    and `bare` says nothing. Resolution gives `optout` False and `bare` the floor's True.
    `GET /projects` must tell them apart: it used to write neither, so `optout` read as
    inheriting the floor it had opted out of."""
    projects = client.get("/projects").json()

    assert _resolved_escalate_to_arc(client, "optout") is False
    assert projects["optout"] == {"priority": 50, "defaults": {"escalate_to_arc": False}}

    assert _resolved_escalate_to_arc(client, "bare") is True
    assert projects["bare"] == {"priority": 30}
