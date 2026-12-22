"""`jobd.broker.routes.config`: /projects writes, /reload and the readers beside them.

Three defects, each driven through the real routes on a real app:

- `/reload` assigned each table as soon as it loaded, so a profiles.yaml or
  classifier.yaml that failed to load left the NEW projects table live beside
  the OLD profiles and rules, behind a 500. The route's own comment promised "a
  failed load leaves state untouched".
- `POST /projects/{name}` and `/nudge` changed the live table and THEN wrote
  the overlay. When the write failed the caller got a 500, but the change stayed
  in memory (the scheduler priced jobs with it), and the NEXT successful write
  persisted it, because the overlay is written from the whole live table.
- Those writers mutated the very dict every reader iterates without the lock
  (GET /projects, /resolve, /submit, /events, /adopt). Adding a project while a
  reader was mid-iteration raised "dictionary changed size during iteration".

A failure of the overlay write is made real, not mocked: the overlay's parent
directory is a regular file, so `mkdir` fails as it would on a broken volume.
"""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
import yaml
from starlette.testclient import TestClient

import jobd.broker.projects as broker_projects
import jobd.config as jobd_config
from jobd.app import build_app

BASELINE = "projects:\n  project-b: { priority: 80 }\n  project-a: { priority: 55 }\n  _default: { priority: 40 }\n"


class Rig:
    def __init__(self, tmp_path: Path) -> None:
        self.dir = tmp_path
        self.projects = tmp_path / "projects.yaml"
        self.profiles = tmp_path / "profiles.yaml"
        self.classifier = tmp_path / "classifier.yaml"
        self.state_dir = tmp_path / "state"
        self.overlay = self.state_dir / "project-priorities.yaml"
        self.aside = tmp_path / "state.aside"
        self.projects.write_text(BASELINE)
        self.profiles.write_text("profiles:\n  small: { cpus: 1 }\n")
        self.classifier.write_text(
            "rules:\n  - id: r1\n    match:\n      - command_contains: train\n"
            "    suggest_profile: small\n    confidence: high\n"
        )
        self.app = build_app(
            db_url=f"sqlite:///{tmp_path}/jobd.db",
            projects_path=self.projects,
            profiles_path=self.profiles,
            classifier_path=self.classifier,
            logs_path=tmp_path / "logs",
            project_overrides_path=self.overlay,
        )
        self.client = TestClient(self.app, raise_server_exceptions=False)
        # Re-raises a route's exception here, so a reader that breaks shows why.
        self.raising = TestClient(self.app)

    def table(self) -> dict[str, int]:
        r = self.client.get("/projects")
        assert r.status_code == 200, r.text
        return {name: e["priority"] for name, e in r.json().items()}

    def on_disk(self) -> dict[str, int]:
        return yaml.safe_load(self.overlay.read_text())["priorities"]

    def break_overlay_dir(self) -> None:
        """Make the overlay unwritable for real: its directory is a file."""
        # Moved aside, not deleted: what the broker already saved must still be
        # there once the directory comes back, as after a real transient fault.
        if self.state_dir.is_dir():
            self.state_dir.rename(self.aside)
        self.state_dir.write_text("not a directory\n")

    def mend_overlay_dir(self) -> None:
        self.state_dir.unlink()
        if self.aside.is_dir():
            self.aside.rename(self.state_dir)


@pytest.fixture
def rig(tmp_path) -> Rig:
    return Rig(tmp_path)


# --- /reload is all-or-nothing ----------------------------------------------


def test_a_reload_whose_profiles_fail_to_load_keeps_the_old_projects(rig):
    rig.projects.write_text(BASELINE.replace("80", "99"))
    rig.profiles.write_text("[not, a, mapping]\n")

    assert rig.client.post("/reload").status_code == 500
    assert rig.table()["project-b"] == 80, "a failed reload half-applied the new projects"

    # Positive control: the same projects.yaml lands once profiles.yaml loads.
    rig.profiles.write_text("profiles:\n  small: { cpus: 1 }\n")
    assert rig.client.post("/reload").json() == {"reloaded": True}
    assert rig.table()["project-b"] == 99


def test_a_reload_whose_classifier_fails_to_load_keeps_the_old_profiles(rig):
    rig.projects.write_text(BASELINE.replace("80", "99"))
    rig.profiles.write_text("profiles:\n  small: { cpus: 1 }\n  big: { cpus: 8 }\n")
    rig.classifier.write_text("rules: no\n")

    assert rig.client.post("/reload").status_code == 500
    assert rig.table()["project-b"] == 80
    resolve = {"cmd": ["x"], "cwd": "/tmp", "project": "project-b", "profile": "big"}
    assert rig.client.post("/resolve", json=resolve).status_code == 404
    # The old classifier rules still answer.
    assert rig.client.post("/classify", json={"cmd": "train"}).json()["rule_id"] == "r1"

    rig.classifier.write_text("rules: []\n")
    assert rig.client.post("/reload").status_code == 200
    assert rig.table()["project-b"] == 99
    assert rig.client.post("/resolve", json=resolve).status_code == 200
    assert rig.client.post("/classify", json={"cmd": "train"}).json()["heavy"] is False


def test_a_reload_with_a_regex_that_does_not_compile_is_refused_naming_the_rule(rig, caplog):
    """A boot drops the rule so a typo cannot keep the broker down. A reload has
    the old rules still answering, so it refuses and says which rule and why."""
    good = rig.classifier.read_text()
    broken = good + (
        "  - id: r2\n    match:\n      - command_regex: 'train('\n"
        "    suggest_profile: small\n    confidence: high\n"
    )
    rig.projects.write_text(BASELINE.replace("80", "99"))
    rig.classifier.write_text(broken)
    why = (
        "classifier.yaml rule 'r2': command_regex 'train(' does not compile: "
        "missing ), unterminated subpattern at position 5"
    )

    refused = rig.client.post("/reload")
    assert (refused.status_code, refused.json()) == (
        500,
        {"detail": f"{why}. Nothing was reloaded; the old config still runs."},
    )
    assert f"/reload refused: {why}" in caplog.messages
    assert rig.table()["project-b"] == 80
    assert rig.client.post("/classify", json={"cmd": "train"}).json()["rule_id"] == "r1"

    # The same file at boot: the broker starts, without that rule.
    booted = TestClient(
        build_app(
            db_url=f"sqlite:///{rig.dir}/boot.db",
            projects_path=rig.projects,
            profiles_path=rig.profiles,
            classifier_path=rig.classifier,
            logs_path=rig.dir / "logs",
            project_overrides_path=rig.overlay,
        )
    )
    assert booted.post("/classify", json={"cmd": "train"}).json()["rule_id"] == "r1"
    assert f"classifier.yaml rule 'r2' ignored: {why.partition(': ')[2]}" in caplog.messages

    # Positive control: with the regex fixed, everything lands.
    rig.classifier.write_text(broken.replace("train(", "tune"))
    assert rig.client.post("/reload").json() == {"reloaded": True}
    assert rig.table()["project-b"] == 99
    assert rig.client.post("/classify", json={"cmd": "tune"}).json()["rule_id"] == "r2"


# --- a write that cannot be persisted does not happen -----------------------


def test_a_set_whose_overlay_write_fails_leaves_the_table_unchanged(rig):
    rig.break_overlay_dir()
    assert rig.client.post("/projects/project-b", json={"priority": 5}).status_code == 500
    assert rig.client.post("/projects/brand-new", json={"priority": 7}).status_code == 500
    assert rig.table() == {"project-b": 80, "project-a": 55, "_default": 40}

    # Positive control, and the leak the old code had: the next write that
    # succeeds persists only itself, not the earlier failed one.
    rig.mend_overlay_dir()
    r = rig.client.post("/projects/project-a", json={"priority": 60})
    assert r.status_code == 200
    assert r.json()["project"] == "project-a"
    assert rig.table() == {"project-b": 80, "project-a": 60, "_default": 40}
    assert rig.on_disk() == {"project-a": 60}


def test_a_nudge_whose_overlay_write_fails_leaves_the_table_unchanged(rig):
    rig.break_overlay_dir()
    assert rig.client.post("/projects/project-b/nudge", json={"delta": -30}).status_code == 500
    assert rig.client.post("/projects/fresh/nudge", json={"delta": 3}).status_code == 500
    assert rig.table() == {"project-b": 80, "project-a": 55, "_default": 40}

    rig.mend_overlay_dir()
    assert rig.client.post("/projects/fresh/nudge", json={"delta": 3}).status_code == 200
    assert rig.table() == {"project-b": 80, "project-a": 55, "_default": 40, "fresh": 43}
    assert rig.on_disk() == {"fresh": 43}


def test_a_failed_write_keeps_the_entrys_defaults_and_roots(rig):
    rig.projects.write_text(
        "projects:\n  rooted:\n    priority: 70\n    roots: ['/srv/rooted']\n"
        "    defaults: { max_wall_s: 600 }\n  _default: { priority: 40 }\n"
    )
    assert rig.client.post("/reload").status_code == 200
    before = rig.client.get("/projects").json()["rooted"]
    rig.break_overlay_dir()
    assert rig.client.post("/projects/rooted", json={"priority": 1}).status_code == 500
    assert rig.client.get("/projects").json()["rooted"] == before

    rig.mend_overlay_dir()
    r = rig.client.post("/projects/rooted/nudge", json={"delta": 5})
    assert r.status_code == 200
    assert r.json()["projects"]["rooted"] == {**before, "priority": 75}


# --- readers never see the table change under them --------------------------


def _set_from_another_thread(client: TestClient, name: str, priority: int) -> int:
    """POST a set on its own thread and wait for it: a real concurrent writer."""
    status: list[int] = []
    t = threading.Thread(
        target=lambda: status.append(
            client.post(f"/projects/{name}", json={"priority": priority}).status_code
        )
    )
    t.start()
    t.join()
    return status[0]


def test_a_project_added_while_get_projects_iterates_does_not_break_it(rig, monkeypatch):
    real = broker_projects._entry_to_jsonable
    fired: list[int] = []

    def _entry(entry):
        # The first entry GET /projects serializes: a writer lands right now.
        # (Claimed before the write starts: the write serializes entries too.)
        if not fired:
            fired.append(0)
            fired[0] = _set_from_another_thread(rig.client, "added-mid-read", 33)
        return real(entry)

    monkeypatch.setattr(broker_projects, "_entry_to_jsonable", _entry)
    r = rig.raising.get("/projects")
    assert fired == [200]
    assert r.status_code == 200, r.text
    # The reader saw one consistent table: the one before the write.
    assert set(r.json()) == {"project-b", "project-a", "_default"}
    # Positive control: the write itself landed.
    assert rig.table()["added-mid-read"] == 33


def test_a_project_added_while_resolve_iterates_does_not_break_it(rig, monkeypatch):
    real = jobd_config.project_key
    fired: list[int] = []

    def _key(name: str) -> str:
        # Called on each registered name while /resolve folds the typed one.
        # (Claimed before the write starts: the write folds names too.)
        if name == "project-b" and not fired:
            fired.append(0)
            fired[0] = _set_from_another_thread(rig.client, "added-mid-resolve", 33)
        return real(name)

    monkeypatch.setattr(jobd_config, "project_key", _key)
    body = {"cmd": ["x"], "cwd": "/tmp", "project": "PROJECT_A"}
    r = rig.raising.post("/resolve", json=body)
    assert fired == [200]
    assert r.status_code == 200, r.text
    assert r.json()["project"] == "project-a"
    assert r.json()["effective_priority"] == {"value": 55, "source": "project_default"}
    assert rig.table()["added-mid-resolve"] == 33


def test_a_reader_holding_the_table_does_not_see_a_later_write(rig):
    """The table a reader took is never changed under it: writes publish a new one."""
    shared = rig.app.state.shared
    held = shared["projects"]
    assert rig.client.post("/projects/project-b", json={"priority": 1}).status_code == 200
    assert rig.client.post("/projects/newer", json={"priority": 2}).status_code == 200
    assert {n: e.priority for n, e in held.items()} == {
        "project-b": 80,
        "project-a": 55,
        "_default": 40,
    }
    # Positive control: the live table has both writes.
    assert rig.table() == {"project-b": 1, "project-a": 55, "_default": 40, "newer": 2}


# --- table-driven: what each write lands on ---------------------------------

INT64_MAX = 2**63 - 1
INT64_MIN = -(2**63)


@pytest.mark.parametrize(
    ("sent", "landed"),
    [(INT64_MIN, 0), (-1, 0), (0, 0), (1, 1), (99, 99), (100, 100), (101, 100), (INT64_MAX, 100)],
)
def test_set_clamps_to_0_100_and_names_the_key_it_wrote(rig, sent, landed):
    r = rig.client.post("/projects/PROJECT_B", json={"priority": sent})
    assert r.status_code == 200, r.text
    # The spelling folds onto the registered entry; no second entry appears.
    assert r.json()["project"] == "project-b"
    assert r.json()["projects"]["project-b"]["priority"] == landed
    assert rig.table() == {"project-b": landed, "project-a": 55, "_default": 40}


@pytest.mark.parametrize("has_default", [True, False])
@pytest.mark.parametrize("delta", [INT64_MIN, -41, -40, -1, 0, 1, 60, 61, INT64_MAX])
def test_a_nudge_of_a_new_project_starts_where_resolve_prices_it(rig, has_default, delta):
    """A new name's nudge starts from the price /resolve gives that name before
    the nudge: `_default`'s, or 40 when the table has no `_default` row (which
    `load_projects` always adds, so only a table built some other way lacks it)."""
    shared = rig.app.state.shared
    if not has_default:
        shared["projects"] = {k: v for k, v in shared["projects"].items() if k != "_default"}
    body = {"cmd": ["x"], "cwd": "/tmp", "project": "newcomer"}
    before = rig.client.post("/resolve", json=body).json()["effective_priority"]
    assert before == {"value": 40, "source": "global"}

    r = rig.client.post("/projects/newcomer/nudge", json={"delta": delta})
    assert r.status_code == 200, r.text
    want = max(0, min(100, 40 + delta))
    assert r.json() == {
        "project": "newcomer",
        "projects": {
            "project-b": {"priority": 80},
            "project-a": {"priority": 55},
            **({"_default": {"priority": 40}} if has_default else {}),
            "newcomer": {"priority": want},
        },
    }
    after = rig.client.post("/resolve", json=body).json()["effective_priority"]
    assert after == {"value": want, "source": "project_default"}


@pytest.mark.parametrize(("delta", "landed"), [(-80, 0), (-81, 0), (19, 99), (20, 100), (21, 100)])
def test_a_nudge_of_a_registered_project_moves_it_from_its_own_priority(rig, delta, landed):
    r = rig.client.post("/projects/Project_B/nudge", json={"delta": delta})
    assert r.status_code == 200, r.text
    assert r.json()["project"] == "project-b"
    assert rig.table() == {"project-b": landed, "project-a": 55, "_default": 40}


def test_resolve_refuses_an_unknown_profile_and_uses_a_known_one(rig):
    body = {"cmd": ["x"], "cwd": "/tmp", "project": "project-a"}
    r = rig.client.post("/resolve", json={**body, "profile": "nope"})
    assert (r.status_code, r.json()["detail"]) == (404, "unknown profile: nope")
    # Positive control: a defined profile resolves; an empty one means none.
    assert rig.client.post("/resolve", json={**body, "profile": "small"}).status_code == 200
    r = rig.client.post("/resolve", json={**body, "profile": ""})
    assert r.status_code == 200
    assert r.json()["effective_requires"] == {"value": None, "source": "global"}


def test_classify_answers_from_the_loaded_rules(rig):
    hit = rig.client.post("/classify", json={"cmd": "python train.py"}).json()
    assert (hit["heavy"], hit["rule_id"], hit["suggest_profile"]) == (True, "r1", "small")
    miss = rig.client.post("/classify", json={"cmd": "ls -la"}).json()
    assert (miss["heavy"], miss["rule_id"]) == (False, None)
