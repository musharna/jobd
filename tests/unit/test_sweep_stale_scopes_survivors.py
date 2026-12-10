"""`_sweep_stale_scopes`: what it asks systemctl, which scopes it kills and how, and what it logs.

`test_scope_sweep.py` drives the sweep with a `subprocess.run` that reads one word of the
argv and none of the keywords, a `shutil.which` that ignores its argument, and it looks
for two unit names inside the warning; INFO is dropped before it is formatted at the
default level. So the nightly mutation run (#189) left 49 of the function's 112 mutants
alive (66 in a local run without a user manager, where `test_scope_sweep_real_execution.py`
cannot run): the name given to `shutil.which`, every argv element and keyword of both
systemctl calls, the wording of all four log lines, a blank line in the listing, and what
a scope that cannot be killed does to the scopes after it went unobserved.

Here every collaborator is a recorder and each argument, timeout and log line is compared
whole. The recorder for `subprocess.run` does with its flags what the real one does (no
`capture_output`: no stdout; no `text`: bytes; `check` with a non-zero exit:
CalledProcessError), so a dropped flag fails on what the sweep then does with the result,
and the last two tests run the real `subprocess.run` against a stub `systemctl` on PATH to
show the recorder and the real thing agree. Nothing here starts a systemd unit or signals
a process.
"""

from __future__ import annotations

import logging
import os
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path

import pytest

import jobd.worker.job_worker as jw

BROKER_URL = "http://sweep-survivors.invalid:8765"
NS = jw.scope_namespace(BROKER_URL)
OTHER_NS = jw.scope_namespace("http://another-broker.invalid:8765")
LEGACY = "jobd-3877.scope"  # made before 0.5.46: the name carries no namespace
SYSTEMCTL = "/fake/bin/systemctl"
CGROUPS = Path("/cgroups-that-do-not-exist")

LIST_ARGS = [
    "--user",
    "list-units",
    "--type=scope",
    "--all",
    "--plain",
    "--no-legend",
    "jobd-*.scope",
]


def own(job_id: int) -> str:
    return f"jobd-{NS}-{job_id}.scope"


def kill_args(unit: str) -> list[str]:
    return ["--user", "kill", "--signal=KILL", unit]


def killed_line(unit: str, pids: int) -> tuple[str, str]:
    return ("INFO", f"stale-scope sweep: killed {unit} ({pids} pid(s))")


def failed_line(unit: str, why: str) -> tuple[str, str]:
    return ("ERROR", f"stale-scope sweep: {unit}: {why}")


@dataclass
class Run:
    argv: list[str]
    kwargs: dict[str, object]


class World:
    """Everything `_sweep_stale_scopes` reaches for, scripted and recorded."""

    def __init__(self) -> None:
        self.systemctl: str | None = SYSTEMCTL
        self.which_calls: list[object] = []
        self.runs: list[Run] = []
        self.listing = ""  # stdout of `systemctl --user list-units`
        self.list_exit = 0
        self.list_stderr = ""
        self.list_raises: Exception | None = None
        self.kill_exit = 0  # exit status of `systemctl --user kill`
        self.kill_raises: dict[str, Exception] = {}  # by unit
        self.cgroup_of: dict[str, Path] = {}  # a unit absent from here has no cgroup
        self.resolve_raises: dict[str, Exception] = {}
        self.resolved: list[object] = []
        self.pids_of: dict[Path, list[int]] = {}  # what kill_scope reports it signalled
        self.kill_scope_raises: dict[Path, Exception] = {}
        self.killed: list[object] = []

    def list_scopes(self, *units: str) -> None:
        self.listing = "".join(
            f"{u} loaded active running [systemd-run] sleep 999\n" for u in units
        )

    def with_cgroups(self, *units: str) -> dict[str, Path]:
        for unit in units:
            self.cgroup_of[unit] = CGROUPS / unit
        return {unit: self.cgroup_of[unit] for unit in units}

    def which(self, name):
        self.which_calls.append(name)
        return self.systemctl if name == "systemctl" else None

    def run(self, args, *, capture_output=False, text=False, timeout=None, check=False, **rest):
        argv = list(args)
        flags = {"capture_output": capture_output, "text": text, "timeout": timeout, "check": check}
        self.runs.append(Run(argv, {**flags, **rest}))
        if "list-units" in argv:
            if self.list_raises is not None:
                raise self.list_raises
            exit_code, out, err = self.list_exit, self.listing, self.list_stderr
        else:
            if argv[-1] in self.kill_raises:
                raise self.kill_raises[argv[-1]]
            exit_code, out, err = self.kill_exit, "", ""
        # What subprocess.run does with the flags it is given; the last two tests check it
        # against the real thing.
        stdout = (out if text else out.encode()) if capture_output else None
        stderr = (err if text else err.encode()) if capture_output else None
        if check and exit_code:
            raise subprocess.CalledProcessError(exit_code, argv, stdout, stderr)
        return subprocess.CompletedProcess(argv, exit_code, stdout, stderr)

    def resolve(self, unit):
        self.resolved.append(unit)
        if unit in self.resolve_raises:
            raise self.resolve_raises[unit]
        return self.cgroup_of.get(unit)

    def kill_scope(self, path):
        self.killed.append(path)
        if path in self.kill_scope_raises:
            raise self.kill_scope_raises[path]
        return self.pids_of.get(path, [])


@pytest.fixture
def world(monkeypatch):
    jw.set_scope_namespace(BROKER_URL)  # tests/conftest.py puts the module's namespace back
    w = World()
    monkeypatch.setattr(jw.shutil, "which", w.which)
    monkeypatch.setattr(jw.subprocess, "run", w.run)
    monkeypatch.setattr(jw._cgroup_walk, "resolve_user_scope_path", w.resolve)
    monkeypatch.setattr(jw._cgroup_walk, "kill_scope", w.kill_scope)
    return w


@pytest.fixture
def records():
    """Every record `jobd.worker` emits, at any level and whether or not it propagates.

    The logger's level is WARNING unless `_setup_logging` ran, so without this the INFO
    line is never formatted, and `_setup_logging` makes the logger stop propagating, so
    `caplog` would see nothing after any test that ran it.
    """
    seen: list[logging.LogRecord] = []

    class _Keep(logging.Handler):
        def emit(self, record):
            seen.append(record)

    handler, level = _Keep(logging.DEBUG), jw.log.level
    jw.log.addHandler(handler)
    jw.log.setLevel(logging.DEBUG)
    try:
        yield seen
    finally:
        jw.log.removeHandler(handler)
        jw.log.setLevel(level)


def said(records) -> list[tuple[str, str]]:
    return [(r.levelname, r.getMessage()) for r in records]


# --- the listing -------------------------------------------------------------------------


def test_the_listing_asks_the_user_manager_for_every_jobd_scope_with_a_10s_timeout(world, records):
    unit = own(7)
    world.list_scopes(unit)
    world.with_cgroups(unit)

    assert jw._sweep_stale_scopes() == [unit]

    assert world.which_calls == ["systemctl"]
    assert [run.argv for run in world.runs] == [[SYSTEMCTL, *LIST_ARGS]]
    assert world.runs[0].kwargs["timeout"] == 10
    assert said(records) == [killed_line(unit, 0)]


def test_without_systemctl_nothing_is_listed_or_killed(world, records):
    unit = own(7)
    world.list_scopes(unit)
    world.with_cgroups(unit)
    world.systemctl = None

    assert jw._sweep_stale_scopes() == []
    assert world.which_calls == ["systemctl"]
    assert (world.runs, world.resolved, world.killed) == ([], [], [])
    assert said(records) == []

    # Control: the same listing is swept once systemctl is there, so the empty result above
    # is the missing systemctl and not an unreachable scope.
    world.systemctl = SYSTEMCTL
    assert jw._sweep_stale_scopes() == [unit]


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (OSError("bus unavailable"), "bus unavailable"),
        (
            subprocess.TimeoutExpired(["systemctl"], 10),
            "Command '['systemctl']' timed out after 10 seconds",
        ),
    ],
    ids=["oserror", "timeout"],
)
def test_a_listing_that_cannot_run_is_logged_and_sweeps_nothing(world, records, failure, reason):
    unit = own(3)
    world.list_scopes(unit)
    world.with_cgroups(unit)
    world.list_raises = failure

    assert jw._sweep_stale_scopes() == []
    assert said(records) == [("ERROR", f"stale-scope sweep: list-units failed: {reason}")]
    assert (world.resolved, world.killed) == ([], [])

    # Control: with the listing working, the same unit is swept and nothing is logged as an error.
    records.clear()
    world.list_raises = None
    assert jw._sweep_stale_scopes() == [unit]
    assert said(records) == [killed_line(unit, 0)]


def test_a_host_with_no_user_manager_sweeps_nothing_and_says_nothing(world, records):
    """In a container without systemd, `systemctl --user` exits 1 with "Failed to connect to
    bus: No medium found" and prints nothing on stdout. Having no systemctl at all is already
    a silent no-op, and a host with no user manager has no scope of ours to kill, so a
    non-zero exit is an empty sweep, not an error on every start (`check=False`)."""
    unit = own(7)
    world.with_cgroups(unit)
    world.list_exit, world.list_stderr = 1, "Failed to connect to bus: No medium found\n"

    assert jw._sweep_stale_scopes() == []
    assert said(records) == []
    assert len(world.runs) == 1

    # Control: a user manager that answers has its scope swept.
    world.list_exit, world.list_stderr = 0, ""
    world.list_scopes(unit)
    assert jw._sweep_stale_scopes() == [unit]
    assert said(records) == [killed_line(unit, 0)]


def test_blank_and_indented_lines_in_the_listing_are_skipped(world, records):
    first, second = own(1), own(2)
    world.with_cgroups(first, second)
    world.listing = (
        "\n"
        f"{first} loaded active running [systemd-run] sleep 999\n"
        "   \n"
        "\t\n"
        f"  {second}\n"  # indented, and nothing after the name
        "\n"
    )

    assert jw._sweep_stale_scopes() == [first, second]
    assert world.resolved == [first, second]
    assert said(records) == [killed_line(first, 0), killed_line(second, 0)]


# --- whose scopes ------------------------------------------------------------------------


def test_only_this_brokers_scopes_are_swept_and_the_others_are_named_in_one_warning(world, records):
    first, second = own(1), own(2147483647000)
    foreign = f"jobd-{OTHER_NS}-5.scope"
    not_scopes_of_ours = [
        "app-firefox-1234.scope",
        "jobd-abc.scope",
        f"jobd-{NS}-.scope",  # ours, no job id
        f"jobd-{NS}-5a.scope",  # ours, an id that is not all digits
        f"jobd-{NS}-5.scope.bak",  # ours, then more
        f"xjobd-{NS}-5.scope",  # more, then ours
        f"jobd-{NS}-5.service",
    ]
    assert OTHER_NS != NS
    world.with_cgroups(first, second)
    world.list_scopes(
        not_scopes_of_ours[0],
        first,
        foreign,
        *not_scopes_of_ours[1:4],
        LEGACY,
        second,
        *not_scopes_of_ours[4:],
    )

    assert jw._sweep_stale_scopes() == [first, second]

    # Only the two scopes of ours reached a kill path, and the warning names the other two,
    # in the order they were listed.
    assert world.resolved == [first, second]
    assert [run.argv for run in world.runs] == [[SYSTEMCTL, *LIST_ARGS]]
    assert said(records) == [
        killed_line(first, 0),
        killed_line(second, 0),
        (
            "WARNING",
            "stale-scope sweep: left 2 jobd scope(s) alone that are not in this worker's "
            f"namespace ({NS}): {foreign}, {LEGACY}. If one is a leftover from a worker older "
            "than 0.5.46, stop it with `systemctl --user kill --signal=KILL <unit>`.",
        ),
    ]


# --- how a scope is killed ---------------------------------------------------------------


def test_a_scope_with_a_cgroup_is_killed_through_it_and_reports_how_many_pids(world, records):
    a, b, c = own(101), own(102), own(103)
    cgroup = world.with_cgroups(a, b, c)
    world.pids_of = {cgroup[a]: [4001, 4002], cgroup[b]: [], cgroup[c]: [4003]}
    world.list_scopes(a, b, c)

    assert jw._sweep_stale_scopes() == [a, b, c]

    assert world.resolved == [a, b, c]
    assert world.killed == [cgroup[a], cgroup[b], cgroup[c]]
    assert [run.argv for run in world.runs] == [[SYSTEMCTL, *LIST_ARGS]]  # no `systemctl kill`
    assert said(records) == [killed_line(a, 2), killed_line(b, 0), killed_line(c, 1)]


def test_a_scope_with_no_cgroup_is_killed_through_systemctl_whatever_it_exits_with(world, records):
    gone, live = own(201), own(202)
    cgroup = world.with_cgroups(live)
    world.pids_of = {cgroup[live]: [4100]}
    world.kill_exit = 5  # `systemctl kill` of a unit that is no longer active
    world.listing = (
        f"{gone} loaded inactive dead [systemd-run] python train.py\n"
        f"{live} loaded active running [systemd-run] sleep 999\n"
    )

    assert jw._sweep_stale_scopes() == [gone, live]

    # `gone` has no cgroup, so only it goes through systemctl; `live` has one, so only it
    # goes through kill_scope.
    assert [run.argv for run in world.runs] == [
        [SYSTEMCTL, *LIST_ARGS],
        [SYSTEMCTL, *kill_args(gone)],
    ]
    assert world.runs[1].kwargs["timeout"] == 5
    assert world.killed == [cgroup[live]]
    assert said(records) == [killed_line(gone, 0), killed_line(live, 1)]


@pytest.mark.parametrize("where", ["kill_scope", "resolve", "systemctl"])
def test_a_scope_that_cannot_be_killed_is_logged_and_the_next_one_is_still_swept(
    world, records, where
):
    bad, good = own(301), own(302)
    cgroup = world.with_cgroups(good)
    world.pids_of = {cgroup[good]: [4200]}
    failure = OSError("no way")
    if where == "kill_scope":
        bad_cgroup = world.with_cgroups(bad)[bad]
        world.kill_scope_raises[bad_cgroup] = failure
    elif where == "resolve":
        world.resolve_raises[bad] = failure
    else:  # no cgroup, so `systemctl kill`, which cannot be run
        world.kill_raises[bad] = failure
    world.list_scopes(bad, good)

    assert jw._sweep_stale_scopes() == [good]

    assert said(records) == [failed_line(bad, "no way"), killed_line(good, 1)]


# --- the same, against a real process ---------------------------------------------------


class Stub:
    """A `systemctl` that is a real executable on PATH: it records the arguments it was
    started with and prints a canned listing, and `subprocess.run` really starts it."""

    def __init__(self, tmp_path: Path, monkeypatch) -> None:
        self.monkeypatch = monkeypatch
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        self.exe = bin_dir / "systemctl"
        self.argv_log = tmp_path / "argv.log"
        self.listing = tmp_path / "listing.txt"
        self.listing.write_text("")
        self.exe.write_text(
            textwrap.dedent(
                """\
                #!/bin/sh
                # One block per call: the program as started, its arguments, then "=".
                printf '%s\\n' "$0" "$@" >> "$STUB_ARGV_LOG"
                printf '=\\n' >> "$STUB_ARGV_LOG"
                case "$2" in
                    list-units) cat "$STUB_LISTING"; exit "$STUB_LIST_EXIT" ;;
                    *) exit "$STUB_KILL_EXIT" ;;
                esac
                """
            )
        )
        self.exe.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("STUB_ARGV_LOG", str(self.argv_log))
        monkeypatch.setenv("STUB_LISTING", str(self.listing))
        self.exits(list_units=0, kill=0)

    def exits(self, *, list_units: int, kill: int) -> None:
        self.monkeypatch.setenv("STUB_LIST_EXIT", str(list_units))
        self.monkeypatch.setenv("STUB_KILL_EXIT", str(kill))

    def calls(self) -> list[list[str]]:
        text = self.argv_log.read_text() if self.argv_log.exists() else ""
        return [block.splitlines() for block in text.split("=\n")[:-1]]


@pytest.fixture
def stub(tmp_path, monkeypatch):
    jw.set_scope_namespace(BROKER_URL)
    # Every scope is "without a cgroup" here, so each is killed by a `systemctl kill` process.
    monkeypatch.setattr(jw._cgroup_walk, "resolve_user_scope_path", lambda unit: None)
    return Stub(tmp_path, monkeypatch)


def test_a_real_systemctl_is_started_with_these_arguments_and_its_listing_is_read(stub, records):
    a, b = own(11), own(12)
    stub.listing.write_text(
        f"{a} loaded active running [systemd-run] sleep 999\n"
        f"jobd-{OTHER_NS}-9.scope loaded active running [systemd-run] sleep 999\n"
        f"{b} loaded inactive dead [systemd-run] python train.py\n"
    )
    stub.exits(list_units=0, kill=5)  # a unit that is already gone: kill exits non-zero

    assert jw._sweep_stale_scopes() == [a, b]

    # The foreign scope is listed and never reaches a process; only ours are killed.
    program = str(stub.exe)
    assert stub.calls() == [
        [program, *LIST_ARGS],
        [program, *kill_args(a)],
        [program, *kill_args(b)],
    ]
    said_at = {
        level: [m for lv, m in said(records) if lv == level] for level in ("INFO", "WARNING")
    }
    assert said_at["INFO"] == [killed_line(a, 0)[1], killed_line(b, 0)[1]]
    assert len(said_at["WARNING"]) == 1
    assert f"jobd-{OTHER_NS}-9.scope" in said_at["WARNING"][0]


def test_a_real_systemctl_that_exits_1_without_output_gives_an_empty_sweep(stub, records):
    a = own(21)
    stub.exits(list_units=1, kill=0)

    assert jw._sweep_stale_scopes() == []
    assert stub.calls() == [[str(stub.exe), *LIST_ARGS]]
    assert said(records) == []

    # Control: the same stub, answering, has its scope swept.
    stub.exits(list_units=0, kill=0)
    stub.listing.write_text(f"{a} loaded active running [systemd-run] sleep 999\n")
    assert jw._sweep_stale_scopes() == [a]
