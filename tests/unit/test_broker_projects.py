"""`jobd.broker.projects`: the `GET /projects` serializer and the priority overlay writer.

Two defects found in review, each with the test that fails on the old code:

* `_projects_to_jsonable` iterated the live, shared projects dict. `GET /projects`
  runs on the threadpool without `projects_mutation_lock` (taking it there would
  deadlock `_write_result`, which serializes while holding it), so a concurrent
  `job projects set <new-name>` inserting a key mid-iteration made the listing raise
  "dictionary changed size during iteration": a 500 for the reader.
* `_persist_projects` left its `.tmp` sibling behind whenever the write or the rename
  raised, in the state directory that is backed up with the database.

The rest are property tests of the module's invariants: what `_persist_projects`
writes is exactly the delta from the baseline, and a broker that reloads it gets back
the priorities it had; `_entry_to_yaml_dict` writes exactly the defaults that are set,
in a shape the real loader reads back as the same entry; and the JSON listing keeps
every project, in order, without sharing mutable state with the live table.
"""

from __future__ import annotations

import json
import sys
import threading
from dataclasses import fields
from pathlib import Path

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from jobd.broker import projects
from jobd.broker.projects import (
    _entry_to_jsonable,
    _entry_to_yaml_dict,
    _persist_projects,
    _projects_to_jsonable,
)
from jobd.config import (
    ProjectDefaults,
    ProjectEntry,
    load_effective_projects,
    load_project_overrides,
    load_projects,
)
from jobd.models import JobRequires

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=150,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def _state(overlay: Path, baseline: dict[str, int], current: dict[str, int]) -> dict:
    return {
        "base_priorities": dict(baseline),
        "projects": {name: ProjectEntry(priority=p) for name, p in current.items()},
        "paths": {"project_overrides": overlay},
    }


# --- GET /projects while a write adds a project -------------------------------


class _AddsAProjectWhenRead:
    """A table row that, when serialized, inserts a new project into the table.

    Stands in for another thread's `job projects set <new-name>` landing between two
    rows of the listing: deterministic where the real interleaving is not.
    """

    def __init__(self, table: dict, priority: int) -> None:
        self._table = table
        self._priority = priority
        self.defaults = ProjectDefaults()
        self.roots: list[str] = []

    @property
    def priority(self) -> int:
        self._table.setdefault("minted-mid-listing", ProjectEntry(priority=1))
        return self._priority


def test_a_project_added_while_the_table_is_listed_does_not_break_the_listing():
    table: dict = {"alpha": ProjectEntry(priority=10)}
    table["beta"] = _AddsAProjectWhenRead(table, 20)
    table["gamma"] = ProjectEntry(priority=30)

    listed = _projects_to_jsonable(table)

    # The rows that were there when the listing started, each whole and in order.
    assert listed == {
        "alpha": {"priority": 10},
        "beta": {"priority": 20},
        "gamma": {"priority": 30},
    }
    assert list(listed) == ["alpha", "beta", "gamma"]
    # The concurrent write itself landed; the next listing shows it.
    assert _projects_to_jsonable(table)["minted-mid-listing"] == {"priority": 1}


def test_a_table_nobody_writes_to_is_listed_whole():
    """Positive control: the plain path lists every row, `_default` included."""
    table = {
        "_default": ProjectEntry(priority=40),
        "alpha": ProjectEntry(priority=55, defaults=ProjectDefaults(max_wall_s=60)),
    }
    assert _projects_to_jsonable(table) == {
        "_default": {"priority": 40},
        "alpha": {"priority": 55, "defaults": {"max_wall_s": 60}},
    }
    assert _projects_to_jsonable({}) == {}


@pytest.fixture
def sample_projects_yaml(tmp_path):
    """Overrides tests/conftest.py's table with a large one, so a listing takes long
    enough for a concurrent set to land inside it."""
    path = tmp_path / "projects.yaml"
    rows = {f"p{i:04d}": {"priority": i % 101} for i in range(1500)}
    rows["_default"] = {"priority": 40}
    path.write_text(yaml.safe_dump({"projects": rows}))
    return path


def test_get_projects_answers_while_sets_mint_new_projects_through_the_real_routes(client):
    """The real routes on the real threadpool: one thread registers new projects while
    this one lists. Each new name inserts a key into the table the listing walks."""
    previous_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)  # interleave threads often, so the race shows quickly
    stop = threading.Event()
    set_statuses: list[int] = []

    def mint() -> None:
        i = 0
        while not stop.is_set():
            set_statuses.append(client.post(f"/projects/new-{i}", json={"priority": 7}).status_code)
            i += 1

    writer = threading.Thread(target=mint)
    writer.start()
    try:
        listings = [client.get("/projects") for _ in range(40)]
    finally:
        stop.set()
        writer.join()
        sys.setswitchinterval(previous_interval)

    assert set_statuses and set(set_statuses) == {200}
    assert [r.status_code for r in listings] == [200] * len(listings)
    final = client.get("/projects").json()
    # Every baseline row and every project the writer registered is listed.
    assert {f"p{i:04d}" for i in range(1500)} <= set(final)
    assert {f"new-{i}" for i in range(len(set_statuses))} <= set(final)


# --- _persist_projects: no temp file left behind ------------------------------


def test_a_rename_refused_by_the_filesystem_leaves_no_temp_file(tmp_path):
    """Real filesystem, no fakes: the overlay path is a directory, so the rename over
    it fails. The old overlay state stands, and nothing else is left in the state dir."""
    overlay = tmp_path / "project-priorities.yaml"
    overlay.mkdir()

    with pytest.raises(IsADirectoryError):
        _persist_projects(_state(overlay, {}, {"p": 9}))

    assert sorted(p.name for p in tmp_path.iterdir()) == ["project-priorities.yaml"]
    assert overlay.is_dir()
    # Positive control: once the path is writable the same call lands, and still leaves
    # only the overlay.
    overlay.rmdir()
    _persist_projects(_state(overlay, {}, {"p": 9}))
    assert overlay.read_text() == "priorities:\n  p: 9\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["project-priorities.yaml"]


def test_a_write_that_fails_part_way_leaves_no_temp_file_and_the_old_overlay_whole(
    tmp_path, monkeypatch
):
    overlay = tmp_path / "project-priorities.yaml"
    overlay.write_text("priorities:\n  old: 1\n")
    real_write_text = Path.write_text

    def _half_then_enospc(self, data, *args, **kwargs):
        real_write_text(self, data[: len(data) // 2], *args, **kwargs)
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_text", _half_then_enospc)
    with pytest.raises(OSError, match="No space left"):
        _persist_projects(_state(overlay, {}, {"p": 9}))
    monkeypatch.undo()

    assert sorted(p.name for p in tmp_path.iterdir()) == ["project-priorities.yaml"]
    assert overlay.read_text() == "priorities:\n  old: 1\n"
    # Positive control: the same call with a working disk replaces the overlay.
    _persist_projects(_state(overlay, {}, {"p": 9}))
    assert overlay.read_text() == "priorities:\n  p: 9\n"


def test_a_failed_rename_still_raises_the_original_error(tmp_path, monkeypatch):
    """Cleaning up must not replace the error the caller sees with its own."""
    overlay = tmp_path / "project-priorities.yaml"

    def _boom(src, dst):
        raise PermissionError(13, "read-only state dir")

    monkeypatch.setattr(projects.os, "replace", _boom)
    with pytest.raises(PermissionError, match="read-only state dir"):
        _persist_projects(_state(overlay, {}, {"p": 9}))
    assert list(tmp_path.iterdir()) == []


# --- properties: the overlay --------------------------------------------------

NAMES = st.text(min_size=1, max_size=12)
PRIORITIES = st.integers(min_value=0, max_value=100)


@st.composite
def _baseline_and_current(draw):
    """A baseline table and the runtime table grown from it: every baseline name kept
    (set/nudge never remove one), some re-priced, some new names minted."""
    baseline = draw(st.dictionaries(NAMES, PRIORITIES, max_size=8))
    current = {name: draw(st.one_of(st.just(p), PRIORITIES)) for name, p in baseline.items()}
    for name, p in draw(st.dictionaries(NAMES, PRIORITIES, max_size=4)).items():
        current.setdefault(name, p)
    return baseline, current


@PROPS
@given(_baseline_and_current())
def test_the_overlay_holds_exactly_the_priorities_that_differ_from_the_baseline(
    tmp_path_factory, tables
):
    baseline, current = tables
    overlay = tmp_path_factory.mktemp("state") / "project-priorities.yaml"

    _persist_projects(_state(overlay, baseline, current))

    expected = {n: p for n, p in current.items() if baseline.get(n) != p}
    assert load_project_overrides(overlay) == expected
    # Order is the table's, so the file diffs cleanly between writes.
    assert list(yaml.safe_load(overlay.read_text())["priorities"] or {}) == list(expected)
    assert sorted(p.name for p in overlay.parent.iterdir()) == [overlay.name]


@PROPS
@given(_baseline_and_current())
def test_a_reload_after_a_persist_restores_every_runtime_priority(tmp_path_factory, tables):
    """The point of the overlay: a restart (or POST /reload) reading the git baseline
    plus the overlay gets back the table the broker had."""
    baseline, current = tables
    config_dir = tmp_path_factory.mktemp("config")
    projects_yaml = config_dir / "projects.yaml"
    projects_yaml.write_text(
        yaml.safe_dump({"projects": {n: {"priority": p} for n, p in baseline.items()}})
    )
    overlay = tmp_path_factory.mktemp("state") / "project-priorities.yaml"
    # The broker's own baseline is what the loader reports, `_default` included.
    _, base_priorities = load_effective_projects(projects_yaml, overlay)
    runtime = {**base_priorities, **current}

    _persist_projects(_state(overlay, base_priorities, runtime))
    effective, reloaded_base = load_effective_projects(projects_yaml, overlay)

    assert {n: e.priority for n, e in effective.items()} == runtime
    assert reloaded_base == base_priorities


# --- properties: one entry's shape --------------------------------------------

REQUIRES = st.builds(
    JobRequires,
    arch=st.sampled_from(["any", "x86_64", "aarch64"]),
    os=st.sampled_from(["any", "linux", "darwin"]),
    gpu=st.sampled_from([None, True, False]),
    needs=st.lists(st.sampled_from(["cuda", "cuda-24gb", "rocm"]), max_size=2),
    idempotent=st.booleans(),
)
# A set value for each field inside the bounds `_parse_defaults` keeps, or None.
DEFAULT_VALUES = {
    "max_wall_s": st.integers(1, 7 * 24 * 3600),
    "idle_timeout_s": st.integers(1, 24 * 3600),
    "checkpoint_grace_s": st.integers(1, 300),
    "host_pin": st.text(min_size=1, max_size=10),
    "requires": REQUIRES,
    "preemptible": st.booleans(),
    "priority": PRIORITIES,
    "escalate_to_arc": st.booleans(),
}
ROOTS = st.lists(
    st.text(alphabet="abcxyz-_", min_size=1, max_size=6).map(lambda s: "/srv/" + s),
    max_size=3,
    unique=True,
)
ENTRIES = st.builds(
    ProjectEntry,
    priority=PRIORITIES,
    defaults=st.fixed_dictionaries({}, optional=DEFAULT_VALUES).map(
        lambda kw: ProjectDefaults(**kw)
    ),
    roots=ROOTS,
)


def test_the_strategy_above_covers_every_project_defaults_field():
    assert set(DEFAULT_VALUES) == {f.name for f in fields(ProjectDefaults)}


@PROPS
@given(ENTRIES)
def test_an_entry_is_written_with_exactly_the_defaults_it_sets(entry):
    out = _entry_to_yaml_dict(entry)

    set_fields = {
        f.name for f in fields(ProjectDefaults) if getattr(entry.defaults, f.name) is not None
    }
    assert out["priority"] == entry.priority
    assert set(out.get("defaults", {})) == set_fields
    assert ("defaults" in out) == bool(set_fields)
    assert out.get("roots", []) == entry.roots
    assert ("roots" in out) == bool(entry.roots)
    assert list(out) == [k for k in ("priority", "defaults", "roots") if k in out]
    # The HTTP shape is the same dict, and it is plain JSON (no NaN, no objects).
    assert _entry_to_jsonable(entry) == out
    assert json.loads(json.dumps(out, allow_nan=False)) == out


@PROPS
@given(ENTRIES)
def test_what_an_entry_is_written_as_the_real_loader_reads_back_as_that_entry(
    tmp_path_factory, entry
):
    path = tmp_path_factory.mktemp("cfg") / "projects.yaml"
    path.write_text(yaml.safe_dump({"projects": {"alpha": _entry_to_yaml_dict(entry)}}))

    assert load_projects(path)["alpha"] == entry


@PROPS
@given(st.dictionaries(NAMES, ENTRIES, max_size=6))
def test_the_listing_keeps_every_project_in_order_and_shares_nothing_mutable(table):
    listed = _projects_to_jsonable(table)

    assert list(listed) == list(table)
    assert listed == {name: _entry_to_yaml_dict(e) for name, e in table.items()}
    # A caller editing the response cannot reach the live table.
    before = {name: _entry_to_yaml_dict(e) for name, e in table.items()}
    for row in listed.values():
        row["priority"] = -1
        row.get("roots", []).append("/mutated")
        if "requires" in row.get("defaults", {}):
            row["defaults"]["requires"]["needs"].append("mutated")
    assert {name: _entry_to_yaml_dict(e) for name, e in table.items()} == before
