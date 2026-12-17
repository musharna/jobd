"""Model-based properties of `jobd.broker.routes.config`'s /projects writes.

A random program of set / nudge / reload calls, with the overlay's directory
broken and mended and profiles.yaml broken and mended between them, runs against
the real routes on a throwaway app (no service, worker or subprocess). A plain
dict is the model. After every step:

- a write that answered 200 names, in `project`, the key it wrote, and its
  `projects` equals what GET /projects then shows;
- that key holds the expected clamp: `priority` for a set, the entry's own (else
  `_default`'s, else 40) plus `delta` for a nudge, always inside [0, 100];
- no other entry moved, and a write or reload that answered 500 moved nothing;
- the overlay on disk holds exactly the entries that differ from projects.yaml;
- /reload gives back the same table, so every name a write can mint survives
  the overlay's YAML round trip;
- /resolve prices the name at the table's priority.

Spelling resolution comes from `jobd.config.canonical_project_name` (tested in
its own module); what is under test here is what the routes do with it.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from urllib.parse import quote

import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from starlette.testclient import TestClient

from jobd.app import build_app
from jobd.config import ProjectEntry, canonical_project_name
from jobd.models import INT64_MAX, INT64_MIN

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=30,
    suppress_health_check=[HealthCheck.too_slow],
)

BASELINE = {"project-b": 80, "project-a": 55, "_default": 40}
PROFILES = "profiles:\n  small: { cpus: 1 }\n"

# Spellings that fold onto a registered name, ones that fold onto each other,
# YAML scalars that would load back as something other than a string, and
# names from several scripts. No `%`: starlette's TestClient percent-decodes a
# path that httpx has already decoded, so `%41` arrives as `A` in process
# though a real server delivers `%41`; the CLI's own encoding is covered by
# tests/test_cli_projects_write.py.
SPELLINGS = st.sampled_from(
    ["project-b", "PROJECT_B", "Project-B", "project_a", "_default", "_DEFAULT", "fresh",
     "FRESH", "fre-sh", "fre_sh", "null", "true", "~", "1", "0x10", "1e3", "yes", "-", "_",
     "*a", "&a", "!x", "#x", "? q", "a: b", "émigré", "ÉMIGRÉ", "名前", "ǅ", "ß", "SS",
     " lead", "trail ", "tab\tin"]
)  # fmt: skip
GENERATED = st.text(
    alphabet=st.characters(categories=("L", "N", "Pd", "Pc", "Zs", "So", "Sm")),
    min_size=1,
    max_size=10,
).filter(lambda s: s not in {".", ".."})
NAMES = SPELLINGS | GENERATED
INT64 = st.integers(INT64_MIN, INT64_MAX) | st.sampled_from(
    [INT64_MIN, INT64_MAX, -101, -100, -1, 0, 1, 99, 100, 101]
)
OPS = st.lists(
    st.one_of(
        st.tuples(st.just("set"), NAMES, INT64),
        st.tuples(st.just("nudge"), NAMES, INT64),
        st.tuples(st.just("reload")),
        st.tuples(st.just("break_overlay")),
        st.tuples(st.just("mend_overlay")),
        st.tuples(st.just("break_profiles")),
        st.tuples(st.just("mend_profiles")),
    ),
    max_size=10,
)


def _clamp(v: int) -> int:
    return max(0, min(100, v))


class _Broker:
    def __init__(self, root: Path) -> None:
        self.projects = root / "projects.yaml"
        self.profiles = root / "profiles.yaml"
        self.state_dir = root / "state"
        self.overlay = self.state_dir / "project-priorities.yaml"
        self.aside = root / "state.aside"
        self.projects.write_text(
            "projects:\n" + "".join(f"  {n}: {{ priority: {p} }}\n" for n, p in BASELINE.items())
        )
        self.profiles.write_text(PROFILES)
        (root / "classifier.yaml").write_text("rules: []\n")
        app = build_app(
            db_url=f"sqlite:///{root}/jobd.db",
            projects_path=self.projects,
            profiles_path=self.profiles,
            classifier_path=root / "classifier.yaml",
            logs_path=root / "logs",
            project_overrides_path=self.overlay,
        )
        self.client = TestClient(app, raise_server_exceptions=False)

    def table(self) -> dict[str, int]:
        r = self.client.get("/projects")
        assert r.status_code == 200, r.text
        return {n: e["priority"] for n, e in r.json().items()}

    def break_overlay(self) -> None:
        # Moved aside, not deleted: what the broker already saved must still be
        # there once the directory comes back, as after a real transient fault.
        if self.state_dir.is_dir():
            self.state_dir.rename(self.aside)
        self.state_dir.write_text("a file where the overlay's directory goes\n")

    def mend_overlay(self) -> None:
        if self.state_dir.is_file():
            self.state_dir.unlink()
        if self.aside.is_dir():
            self.aside.rename(self.state_dir)


def _check_write(b: _Broker, model: dict[str, int], r, key: str, want: int) -> None:
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["project"] == key
    model[key] = want
    shown = {n: e["priority"] for n, e in body["projects"].items()}
    assert shown == model
    assert shown == b.table()
    assert all(0 <= p <= 100 for p in shown.values())
    # The overlay holds exactly the runtime deltas from projects.yaml.
    on_disk = yaml.safe_load(b.overlay.read_text())["priorities"]
    assert on_disk == {n: p for n, p in model.items() if BASELINE.get(n) != p}


@PROPS
@given(ops=OPS)
def test_writes_reloads_and_failures_match_the_model(ops):
    with tempfile.TemporaryDirectory() as tmp:
        b = _Broker(Path(tmp))
        model = dict(BASELINE)
        overlay_ok = True
        profiles_ok = True
        for op in ops:
            kind = op[0]
            if kind in ("set", "nudge"):
                name, n = op[1], op[2]
                url = f"/projects/{quote(name, safe='')}"
                key = canonical_project_name({k: ProjectEntry(p) for k, p in model.items()}, name)
                if kind == "set":
                    r = b.client.post(url, json={"priority": n})
                    want = _clamp(n)
                else:
                    r = b.client.post(url + "/nudge", json={"delta": n})
                    base = model.get(key, model.get("_default", 40))
                    want = _clamp(base + n)
                if overlay_ok:
                    _check_write(b, model, r, key, want)
                else:
                    assert r.status_code == 500
                    assert b.table() == model, "a write that could not persist still landed"
            elif kind == "reload":
                r = b.client.post("/reload")
                if overlay_ok and profiles_ok:
                    assert r.status_code == 200, r.text
                elif profiles_ok:
                    # The overlay's directory is a file: reading the overlay
                    # fails, which is its own (unchanged) behaviour; it must
                    # still leave the table as it was.
                    assert r.status_code in (200, 500)
                else:
                    assert r.status_code == 500
                assert b.table() == model
            elif kind == "break_overlay":
                b.break_overlay()
                overlay_ok = False
            elif kind == "mend_overlay":
                b.mend_overlay()
                overlay_ok = True
            elif kind == "break_profiles":
                b.profiles.write_text("[not, a, mapping]\n")
                profiles_ok = False
            else:
                b.profiles.write_text(PROFILES)
                profiles_ok = True

        # Every priority the program left is the one /resolve prices a submit at.
        for name, priority in model.items():
            r = b.client.post("/resolve", json={"cmd": ["x"], "cwd": "/tmp", "project": name})
            assert r.status_code == 200, r.text
            assert r.json()["project"] == name
            assert r.json()["effective_priority"]["value"] == priority


@PROPS
@given(name=NAMES, priority=INT64, delta=INT64)
def test_set_then_nudge_is_set_of_the_clamped_sum(name, priority, delta):
    """`set p` then `nudge d` lands on clamp(clamp(p) + d), whatever the spelling,
    and a second spelling of the same project re-prices it rather than minting
    another entry."""
    with tempfile.TemporaryDirectory() as tmp:
        b = _Broker(Path(tmp))
        url = f"/projects/{quote(name, safe='')}"
        r1 = b.client.post(url, json={"priority": priority})
        assert r1.status_code == 200, r1.text
        key = r1.json()["project"]
        r2 = b.client.post(url + "/nudge", json={"delta": delta})
        assert r2.status_code == 200, r2.text
        assert r2.json()["project"] == key
        assert b.table()[key] == _clamp(_clamp(priority) + delta)
        assert len(b.table()) == len(BASELINE) + (key not in BASELINE)
