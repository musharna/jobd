"""Reproducibility audit: the same inputs give byte-identical outputs.

Across runs, processes and hash seeds (PYTHONHASHSEED), and regardless of the
order a directory, a database table or a mapping happens to enumerate in.

Two kinds of test live here:

- Guards that pass today. The cross-seed ones run the real interpreter once per
  hash seed and compare the outputs byte for byte, because a set of strings
  iterates in a different order under each seed and a single in-process run
  cannot see that. Each was seen failing with the `sorted(...)` it guards
  removed from the source.
- Strict xfails, one per defect found (see each `reason=`). Each holds the
  positive control (the path that is already order-independent) beside the
  assertion that fails, so the xfail cannot pass by the setup breaking.

Nothing here starts a broker service, a worker, a systemd scope or a GPU
process: brokers are in-process `build_app` apps behind Starlette's TestClient.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import select
from starlette.testclient import TestClient

from jobd import ctest_eta
from jobd.app import build_app
from jobd.arrays import render_cmd, render_template, sweep_member_subs
from jobd.broker import sweeper
from jobd.broker.constants import _UNMATCHEABLE_WARNING_PREFIX
from jobd.db import Job
from jobd.worker import capabilities

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Cross-hash-seed guards: one real interpreter per seed, outputs compared whole.
# ---------------------------------------------------------------------------

# Seed 0 turns hash randomization off; the others are fixed so a failure names
# the seed that produced it. Five seeds put two keys in both relative orders
# with probability 1 - 2**-4 per pair; the sets below have 3-4 keys, so the
# chance every seed agrees by luck on a broken path is far below 1e-3.
_SEEDS = ("0", "1", "2", "3", "4", "5")

_PROBE = r"""
import json, logging, sys

from jobd.arrays import render_cmd, render_env, sweep_member_subs
from jobd.config import ProjectEntry, project_from_cwd, project_key_collisions
from jobd.matcher import WorkerSnapshot, cwd_routability, submit_preflight
from jobd.mcp import server

out = {}


def snap(host, aliases=(), roots=()):
    return WorkerSnapshot(
        host=host, host_aliases=list(aliases), free_vram_gb=0.0,
        unregistered_vram_gb=0.0, free_ram_gb=8.0, idle_cpus=4,
        mount_roots=list(roots),
    )


def invalid(args):
    try:
        server._validate_arguments("jobd_submit", args)
    except server.InvalidArguments as e:
        return [str(e), e.hint]
    return None


ok = {"command": "true", "project": "p", "cwd": "/tmp"}
out["mcp_valid"] = invalid(dict(ok, extra={"env": {"ZED": "1", "ALPHA": "2"}}))
out["mcp_env_types"] = invalid(
    dict(ok, extra={"env": {"ZED": 1, "ALPHA": 2, "MID": [3], "kilo": None}})
)
out["mcp_unknown_keys"] = invalid(
    dict(ok, zeta=1, alpha=2, depends_on=[1], count=3)
)

fleet = [snap("zulu", ["any-gpu", "desk"]), snap("alpha", ["lap"]), snap("mike")]
out["preflight_known"] = submit_preflight(None, "desk", fleet, vram_gb=0.0)
out["preflight_unknown"] = submit_preflight(None, "dsk", fleet, vram_gb=0.0)

rooted = [
    snap("zulu", roots=["/srv", "/home", "/data"]),
    snap("zulu2", ["zulu"], roots=["/opt", "/home"]),
]
out["cwd_covered"] = cwd_routability("/home/u/x", "zulu", rooted)
out["cwd_uncovered"] = cwd_routability("/mnt/x", "zulu", rooted)

projects = {
    "Beta-One": ProjectEntry(priority=50, roots=["/w/shared"]),
    "beta_one": ProjectEntry(priority=50, roots=["/w/shared"]),
    "BETA-ONE": ProjectEntry(priority=50),
    "solo": ProjectEntry(priority=50, roots=["/w/solo"]),
    "_default": ProjectEntry(priority=40),
}
out["collisions"] = project_key_collisions(projects)
records = []
handler = logging.Handler()
handler.emit = lambda r: records.append(r.getMessage())
logging.getLogger("jobd").addHandler(handler)
out["cwd_solo"] = project_from_cwd(projects, "/w/solo/run")
out["cwd_ambiguous"] = project_from_cwd(projects, "/w/shared/run")
out["cwd_ambiguous_log"] = records

subs = sweep_member_subs([("lr", ["0.1", "0.01"]), ("seed", ["1", "2"])])
out["sweep"] = [
    [render_cmd(["train", "--lr", "{lr}", "--seed", "{seed}", "--out", "r{i}"], s),
     render_env({"Z": "{lr}", "A": "{i}"}, s)]
    for s in subs
]

sys.stdout.write(json.dumps(out))
"""


@pytest.fixture(scope="module")
def probe_by_seed() -> dict[str, str]:
    """The probe's stdout under each hash seed, from a fresh interpreter each."""
    outputs: dict[str, str] = {}
    for seed in _SEEDS:
        env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
        env["PYTHONHASHSEED"] = seed
        proc = subprocess.run(  # nosec B603 - fixed argv: this interpreter and a literal script
            [sys.executable, "-c", _PROBE],
            capture_output=True,
            text=True,
            env=env,
            cwd=REPO_ROOT,
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, (seed, proc.stderr)
        outputs[seed] = proc.stdout
    return outputs


def _outputs(probe_by_seed: dict[str, str]) -> list[dict]:
    """The probe's result under every seed, so each assertion below must hold
    in every process, not only the unrandomized one."""
    return [json.loads(probe_by_seed[seed]) for seed in _SEEDS]


def test_the_seeds_really_reorder_string_sets(probe_by_seed):
    """Positive control for every cross-seed test below: under these seeds a
    set of these strings does iterate in more than one order, so agreement
    between seeds is evidence and not an artefact of an unrandomized hash."""
    orders = set()
    for seed in _SEEDS:
        env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
        env["PYTHONHASHSEED"] = seed
        proc = subprocess.run(  # nosec B603 - fixed argv: this interpreter and a literal script
            [sys.executable, "-c", "print(list({'ZED', 'ALPHA', 'MID', 'kilo'}))"],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=True,
        )
        orders.add(proc.stdout)
    assert len(orders) > 1, orders
    # And the probe really ran under each seed.
    assert sorted(probe_by_seed) == sorted(_SEEDS)


def test_every_probe_output_is_byte_identical_across_hash_seeds(probe_by_seed):
    baseline = probe_by_seed["0"]
    assert baseline  # the probe wrote something
    for seed, text in probe_by_seed.items():
        assert text == baseline, f"PYTHONHASHSEED={seed} differs from 0"


def test_mcp_argument_errors_are_listed_in_one_order(probe_by_seed):
    for out in _outputs(probe_by_seed):
        # Positive control: the valid call is accepted.
        assert out["mcp_valid"] is None
        # `env` is an object of strings: jsonschema descends into the extra keys by
        # iterating a set, so only the server's sort by path fixes their order.
        assert out["mcp_env_types"] == [
            "extra/env/ALPHA: 2 is not of type 'string'; "
            "extra/env/MID: [3] is not of type 'string'; "
            "extra/env/ZED: 1 is not of type 'string'; "
            "extra/env/kilo: None is not of type 'string'",
            "Check the inputSchema for jobd_submit: allowed keys, required fields and types.",
        ]
        assert out["mcp_unknown_keys"] == [
            "<arguments>: Additional properties are not allowed "
            "('alpha', 'count', 'depends_on', 'zeta' were unexpected)",
            "`depends_on` belongs under `extra`; `count` belongs under `extra`. "
            "Check the inputSchema for jobd_submit: allowed keys, required fields and types.",
        ]


def test_preflight_and_mount_root_refusals_list_hosts_sorted(probe_by_seed):
    for out in _outputs(probe_by_seed):
        assert out["preflight_known"] is None
        assert out["preflight_unknown"] == (
            "unsatisfiable host_pin 'dsk': not in known workers "
            "['alpha', 'any-gpu', 'desk', 'lap', 'mike', 'zulu']"
        )
        assert out["cwd_covered"] is None
        assert out["cwd_uncovered"] == [
            True,
            "cwd '/mnt/x' is under no mount_root of host_pin='zulu' "
            "(roots: ['/data', '/home', '/opt', '/srv']). Pass --host "
            "<a-host-that-has-it>, or stage the data under a path that host advertises.",
        ]


def test_project_identity_messages_do_not_follow_set_order(probe_by_seed):
    for out in _outputs(probe_by_seed):
        assert out["collisions"] == {"beta_one": ["BETA-ONE", "Beta-One", "beta_one"]}
        assert out["cwd_solo"] == ["solo", "/w/solo"]
        assert out["cwd_ambiguous"] is None
        assert out["cwd_ambiguous_log"] == [
            "cwd '/w/shared/run' is claimed by more than one project (Beta-One, beta_one) "
            "— no cwd identity applied; narrow their roots or merge the projects"
        ]


def test_sweep_members_render_identically_in_every_process(probe_by_seed):
    for out in _outputs(probe_by_seed):
        assert out["sweep"] == [
            [["train", "--lr", "0.1", "--seed", "1", "--out", "r0"], {"Z": "0.1", "A": "0"}],
            [["train", "--lr", "0.1", "--seed", "2", "--out", "r1"], {"Z": "0.1", "A": "1"}],
            [["train", "--lr", "0.01", "--seed", "1", "--out", "r2"], {"Z": "0.01", "A": "2"}],
            [["train", "--lr", "0.01", "--seed", "2", "--out", "r3"], {"Z": "0.01", "A": "3"}],
        ]


# ---------------------------------------------------------------------------
# Array templates: equal substitution mappings must render equal commands.
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "arrays.render_template replaces keys one after another and rescans the "
        "text it has already substituted, so two equal subs mappings in different "
        "insertion order render different commands"
    ),
)
def test_equal_substitutions_render_the_same_text_in_any_key_order():
    # Positive control: disjoint values render the same in either order.
    plain_a = {"lr": "0.1", "seed": "7"}
    plain_b = {"seed": "7", "lr": "0.1"}
    assert render_template("--lr={lr} --seed={seed}", plain_a) == "--lr=0.1 --seed=7"
    assert render_template("--lr={lr} --seed={seed}", plain_b) == "--lr=0.1 --seed=7"

    # A value that itself contains a placeholder. The module docstring promises
    # "Order across keys is irrelevant"; the mappings are equal.
    first = {"x": "{y}", "y": "1"}
    second = {"y": "1", "x": "{y}"}
    assert first == second
    assert render_template("{x}", first) == render_template("{x}", second)


@pytest.fixture
def make_broker(tmp_path, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml):
    """Fresh in-process brokers, each on its own database and logs directory."""
    apps = []

    def make(name: str):
        app = build_app(
            db_url=f"sqlite:///{tmp_path}/{name}.db",
            projects_path=sample_projects_yaml,
            profiles_path=sample_profiles_yaml,
            classifier_path=sample_classifier_yaml,
            logs_path=tmp_path / f"{name}-logs",
        )
        app.state.audit_logs_dir = tmp_path / f"{name}-logs"
        apps.append(app)
        return app

    yield make
    for app in apps:
        app.state.engine.dispose()


def _member_cmds(client: TestClient, body: dict) -> list[list[str]]:
    r = client.post("/submit", json=body)
    assert r.status_code == 200, r.text
    return [client.get(f"/jobs/{jid}").json()["cmd"] for jid in r.json()["job_ids"]]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "a sweep value holding another axis's `{key}` is substituted again, so the "
        "same members get different commands when the sweep's axes are listed in "
        "another order (arrays.render_template via submit's render_cmd)"
    ),
)
def test_a_sweep_renders_the_same_members_whatever_order_its_axes_are_listed_in(make_broker):
    client = TestClient(make_broker("sweep"))
    base = {"cwd": "/tmp", "project": "project-a", "cmd": ["echo", "{x}", "{y}"]}

    # Positive control: plain values give the same members in either axis order
    # (one value per axis, so the product has one member either way).
    plain_xy = _member_cmds(
        client,
        dict(base, sweep=[{"key": "x", "values": ["a"]}, {"key": "y", "values": ["b"]}]),
    )
    plain_yx = _member_cmds(
        client,
        dict(base, sweep=[{"key": "y", "values": ["b"]}, {"key": "x", "values": ["a"]}]),
    )
    assert plain_xy == plain_yx == [["echo", "a", "b"]]

    # The same single member, x="{y}" and y="1", with its axes in either order.
    braced_xy = _member_cmds(
        client,
        dict(base, sweep=[{"key": "x", "values": ["{y}"]}, {"key": "y", "values": ["1"]}]),
    )
    braced_yx = _member_cmds(
        client,
        dict(base, sweep=[{"key": "y", "values": ["1"]}, {"key": "x", "values": ["{y}"]}]),
    )
    assert braced_xy == braced_yx


def test_sweep_member_order_and_index_are_a_pure_function_of_the_axes():
    """Guard: the product odometer and `{i}` are fixed by the axes as listed,
    and rendering a member twice gives the same text (no hidden state)."""
    axes = [("lr", ["0.1", "0.01"]), ("seed", ["1", "2", "3"])]
    subs = sweep_member_subs(axes)
    assert subs == sweep_member_subs(axes)
    assert [(s["lr"], s["seed"], s["i"]) for s in subs] == [
        ("0.1", "1", "0"),
        ("0.1", "2", "1"),
        ("0.1", "3", "2"),
        ("0.01", "1", "3"),
        ("0.01", "2", "4"),
        ("0.01", "3", "5"),
    ]
    cmd = ["run", "{lr}/{seed}/{i}", "{unknown}", "{}"]
    assert (
        render_cmd(cmd, subs[4])
        == render_cmd(cmd, subs[4])
        == [
            "run",
            "0.01/2/4",
            "{unknown}",
            "{}",
        ]
    )


# ---------------------------------------------------------------------------
# Filesystem enumeration order: os.scandir/readdir order is not an input.
# ---------------------------------------------------------------------------


def _cost_file(cwd: Path, build: str, body: str, mtime_ns: int) -> Path:
    temp = cwd / build / "Testing" / "Temporary"
    temp.mkdir(parents=True)
    path = temp / "CTestCostData.txt"
    path.write_text(body)
    os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def _predict_with_glob_order(monkeypatch, cwd: Path, *, reverse: bool):
    """`predict_ctest` with the real directory listing handed back in a chosen
    order, as two filesystems (or one, before and after a rebuild) may list it."""
    real_glob = Path.glob

    def ordered_glob(self, pattern, *args, **kwargs):
        found = sorted(real_glob(self, pattern, *args, **kwargs))
        return iter(found[::-1] if reverse else found)

    with monkeypatch.context() as m:
        m.setattr(Path, "glob", ordered_glob)
        return ctest_eta.predict_ctest(["ctest", "-R", "^unit_"], str(cwd))


@pytest.mark.xfail(
    strict=True,
    reason=(
        "ctest_eta._find_cost_file breaks an mtime tie between build*/ cost files "
        "by directory listing order, so the same build tree predicts different "
        "ETAs on different filesystems"
    ),
)
def test_ctest_eta_does_not_depend_on_directory_listing_order(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")
    t = 1_765_000_000 * 10**9

    # Positive control: distinct mtimes pick the newer file in either order.
    newer = tmp_path / "distinct"
    _cost_file(newer, "build-debug", "unit_a 3 10.0\nunit_b 1 5.0\n", t)
    _cost_file(newer, "build-release", "unit_a 3 1.0\n", t + 10**9)
    for reverse in (False, True):
        assert _predict_with_glob_order(monkeypatch, newer, reverse=reverse) == (
            ctest_eta.CtestPrediction(sum_cost_s=1.0, n_tests=1)
        )

    # Same mtime to the nanosecond (a `cp -p`, a tar extract, a coarse-mtime
    # filesystem): the answer is chosen by whichever directory is listed first.
    tied = tmp_path / "tied"
    _cost_file(tied, "build-debug", "unit_a 3 10.0\nunit_b 1 5.0\n", t)
    _cost_file(tied, "build-release", "unit_a 3 1.0\n", t)
    forward = _predict_with_glob_order(monkeypatch, tied, reverse=False)
    backward = _predict_with_glob_order(monkeypatch, tied, reverse=True)
    assert {forward, backward} <= {
        ctest_eta.CtestPrediction(sum_cost_s=15.0, n_tests=2),
        ctest_eta.CtestPrediction(sum_cost_s=1.0, n_tests=1),
    }
    assert forward == backward


class _ListedRoot:
    """`_POWER_SUPPLY_ROOT` stand-in: real entry directories, listed in a chosen
    order (sysfs lists them in its own order, not sorted)."""

    def __init__(self, entries: list[Path]):
        self._entries = entries

    def exists(self) -> bool:
        return True

    def iterdir(self):
        return iter(self._entries)


def _supply(root: Path, name: str, kind: str, status: str | None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "type").write_text(kind + "\n")
    if status is not None:
        (d / "status").write_text(status + "\n")
    return d


@pytest.mark.xfail(
    strict=True,
    reason=(
        "capabilities._on_battery returns None at the first battery with no status "
        "file, so a discharging battery listed after it is missed: the result (and "
        "the worker's low-power tag) depends on sysfs listing order"
    ),
)
def test_battery_state_does_not_depend_on_power_supply_listing_order(tmp_path, monkeypatch):
    ac = _supply(tmp_path, "AC", "Mains", None)
    on = _supply(tmp_path, "BAT1", "Battery", "Discharging")
    charging = _supply(tmp_path, "BAT2", "Battery", "Charging")
    bare = _supply(tmp_path, "BAT0", "Battery", None)

    def on_battery(entries: list[Path]):
        with monkeypatch.context() as m:
            m.setattr(capabilities, "_POWER_SUPPLY_ROOT", _ListedRoot(entries))
            return capabilities._on_battery()

    # Positive controls, each in both listing orders.
    assert on_battery([ac, on]) is True
    assert on_battery([on, ac]) is True
    assert on_battery([ac, charging]) is False
    assert on_battery([charging, ac]) is False
    assert on_battery([ac]) is None

    # "True if any battery reports Discharging": the same three entries.
    assert on_battery([on, bare, ac]) is True
    assert on_battery([bare, on, ac]) is True


# ---------------------------------------------------------------------------
# Database row order: the order workers first registered is not an input.
# ---------------------------------------------------------------------------


def _heartbeat(client: TestClient, host: str, **kw) -> None:
    body = {
        "host": host,
        "free_vram_gb": 4.0,
        "unregistered_vram_gb": 0.0,
        "free_ram_gb": 32.0,
        "idle_cpus": 8,
        "tags": ["python3"],
    }
    body.update(kw)
    r = client.post("/heartbeat", json=body)
    assert r.status_code == 200, r.text


def _fleet(make_broker, name: str, hosts: list[str], **kw):
    """A broker whose online workers registered, through the real route, in
    the order given."""
    app = make_broker(name)
    client = TestClient(app)
    for h in hosts:
        _heartbeat(client, h, **kw)
    return app, client


def _unmatcheable_warning(app) -> str | None:
    now = datetime.now(UTC).replace(tzinfo=None)
    with app.state.SessionLocal() as s:
        job = Job(
            project="project-a",
            priority=50,
            cmd_json='["true"]',
            cwd="/tmp",
            state="queued",
            submitted_at=now - timedelta(hours=1),
            requires_json='{"needs": ["nope"]}',
        )
        s.add(job)
        s.commit()
        jid = job.id
    sweeper.sweep_once(app.state.SessionLocal, app.state.audit_logs_dir, lambda: None)
    with app.state.SessionLocal() as s:
        return s.execute(select(Job.warning).where(Job.id == jid)).scalar_one()


@pytest.mark.xfail(
    strict=True,
    reason=(
        "sweep_once's unmatcheable warning lists online hosts in workers-table row "
        "order (an unordered SELECT), so the same fleet stamps a different "
        "warning, and that string is the sweeper's dedup key"
    ),
)
def test_unmatcheable_warning_text_does_not_depend_on_registration_order(make_broker):
    # Positive control: one host, the exact text.
    single, _ = _fleet(make_broker, "single", ["alpha"])
    assert _unmatcheable_warning(single) == (
        f"{_UNMATCHEABLE_WARNING_PREFIX} none of ['alpha'] advertise required capabilities"
    )

    first, _ = _fleet(make_broker, "ab", ["alpha", "bravo"])
    second, _ = _fleet(make_broker, "ba", ["bravo", "alpha"])
    assert _unmatcheable_warning(first) == (
        f"{_UNMATCHEABLE_WARNING_PREFIX} none of ['alpha', 'bravo'] advertise required capabilities"
    )
    assert _unmatcheable_warning(second) == _unmatcheable_warning(first)


def _dry_run_warnings(client: TestClient, **body) -> list[str]:
    payload = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a", "dry_run": True}
    payload.update(body)
    r = client.post("/submit", json=payload)
    assert r.status_code == 200, r.text
    return r.json()["validation"]["warnings"]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "submit's vram_fit_warning (and gpu_contention_warning) list eligible "
        "workers in workers-table row order, so the same submit to the same fleet "
        "stores a different warning on the job"
    ),
)
def test_submit_warnings_do_not_depend_on_registration_order(make_broker):
    _, ab = _fleet(make_broker, "ab", ["alpha", "bravo"], gpu=True)
    _, ba = _fleet(make_broker, "ba", ["bravo", "alpha"], gpu=True)

    # Positive control: the same two fleets already agree where the broker
    # sorts (the preflight's known-host list), so they hold the same hosts.
    typo_ab = _dry_run_warnings(ab, host_pin="charlie")
    typo_ba = _dry_run_warnings(ba, host_pin="charlie")
    assert (
        typo_ab
        == typo_ba
        == ["unsatisfiable host_pin 'charlie': not in known workers ['alpha', 'bravo']"]
    )

    big_ab = _dry_run_warnings(ab, vram_gb=10.0)
    big_ba = _dry_run_warnings(ba, vram_gb=10.0)
    assert len(big_ab) == 1
    assert big_ab[0].startswith("VRAM request 10 GB exceeds the usable free VRAM")
    assert big_ab == big_ba


# ---------------------------------------------------------------------------
# Persisted bytes.
# ---------------------------------------------------------------------------


def test_events_jsonl_lines_are_byte_identical_for_identical_rows(tmp_path):
    """Guard: the event writer adds nothing of its own (no clock, no reordering)
    to the row it is given, so equal rows give equal bytes; `ts` is the only
    clock in an event, and it is stamped by the caller."""
    from jobd.events import EVENTS_FILENAME, append_event

    row = {
        "ts": "2026-06-01T12:00:00+00:00",
        "source": "broker",
        "event": "sweep_warning",
        "job_id": 7,
        "project": "p",
        "payload": {"zeta": [3, 1], "alpha": {"b": 1, "a": 2}},
    }
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    append_event(first, row)
    append_event(second, json.loads(json.dumps(row)))
    expected = (
        '{"ts": "2026-06-01T12:00:00+00:00", "source": "broker", "event": '
        '"sweep_warning", "job_id": 7, "project": "p", "payload": '
        '{"zeta": [3, 1], "alpha": {"b": 1, "a": 2}}}\n'
    )
    assert (first / EVENTS_FILENAME).read_bytes() == expected.encode()
    assert (second / EVENTS_FILENAME).read_bytes() == expected.encode()
