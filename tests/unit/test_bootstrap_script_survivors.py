"""What `_bootstrap_script` writes, and what that script does when bash runs it.

`_bootstrap_script` builds the one script `job fleet add` pipes to
`ssh <target> bash -s`. Its tests looked for substrings of that text (`chmod 600
... worker.env`, `systemctl --user enable --now ...`) and ran the script under
real bash only with `systemd=False`, so the nightly mutation run left 25 of its
83 mutants alive (#189), in the steps nothing executed:

- `set -euo pipefail` could be mangled: a failing installer then no longer
  stopped the bootstrap (mutants 10, 11);
- the `update-worker.sh` write could lose its path or its `chmod 755` (25, 27,
  30), and the update unit's `ExecStart` is that file, which systemd cannot run
  without its execute bit;
- the three unit files could land at another path (48, 52-54, 58-60, 64, 65);
- `daemon-reload` and both `enable --now` lines could change (66-71), and so
  could the `loginctl` probe and the line that reports it (72-76).

Two kinds of test close them. The first two compare the whole script with a
literal, for each mode. The next four run it under a real bash, as `ssh <target>
bash -s` would (script on stdin, login umask 022), in a throwaway account, and
look at what is left on disk and what was called. That account's PATH holds
only `bash cat mkdir chmod` and recording stand-ins for `systemctl` and
`loginctl`, so neither the real ones nor a real installer can run, whatever a
regression does to the script.

The last two are not about survivors. mutmut cannot delete a call, so it never
showed that removing `shlex.quote` from `version` or `broker_url` left every
test that runs this function green (the audit S1 test tried only the host name
and the tags); and nothing ran the flags this function writes through the
installer's own argument parser.
"""

from __future__ import annotations

import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

import job_cli.fleet as fleet_mod
from job_cli.fleet import _bootstrap_script

REPO_ROOT = Path(__file__).resolve().parents[2]
BASH = shutil.which("bash") or "bash"

BROKER = "http://127.0.0.1:9999"
TOKEN = "sekrit-fleet-token-123"
HOST = "gpubox"
VERSION = "0.5.28"

# What the stand-in installer does when bash runs it: record its argv, one per line.
RECORD_ARGV = 'printf "%s\\n" "$@" > "$HOME/installer-argv"\n'


class _Assets:
    """Stands in for `_asset`: the two scripts `fleet add` would push, and the
    names it was asked for. The real installer must never run from a test."""

    def __init__(self) -> None:
        self.installer = "# stand-in installer\n"
        self.updater = "# stand-in updater\n"
        self.asked: list[str] = []

    def __call__(self, name: str) -> str:
        self.asked.append(name)
        return {"install-worker.sh": self.installer, "update-worker.sh": self.updater}[name]


@pytest.fixture(autouse=True)
def assets(monkeypatch) -> _Assets:
    stand_in = _Assets()
    monkeypatch.setattr(fleet_mod, "_asset", stand_in)
    return stand_in


@pytest.fixture
def stand_in_units(monkeypatch) -> None:
    """Short unit bodies, so the expected scripts below are written out whole."""
    monkeypatch.setattr(fleet_mod, "_WORKER_UNIT", "[stand-in worker unit]\n")
    monkeypatch.setattr(fleet_mod, "_UPDATE_SERVICE", "[stand-in update service]\n")
    monkeypatch.setattr(fleet_mod, "_UPDATE_TIMER", "[stand-in update timer]\n")


def _script(**over) -> str:
    kwargs = dict(
        broker_url=BROKER, token=TOKEN, host_name=HOST, version=VERSION, tags="", systemd=True
    )
    kwargs.update(over)
    return _bootstrap_script(**kwargs)


# --- the whole script ------------------------------------------------------------

WITH_SYSTEMD_AND_TAGS = r"""set -euo pipefail
umask 077
mkdir -p ~/jobd-worker ~/.config/jobd ~/.config/systemd/user
cat > ~/jobd-worker/.fleet-install.sh <<'JOBD_FLEET_EOF_7f3a'
# stand-in installer
JOBD_FLEET_EOF_7f3a
bash ~/jobd-worker/.fleet-install.sh --broker http://127.0.0.1:9999 --host gpubox --version 0.5.28 --tags 'gpu, big-vram'
cat > ~/jobd-worker/update-worker.sh <<'JOBD_FLEET_EOF_7f3a'
# stand-in updater
JOBD_FLEET_EOF_7f3a
chmod 755 ~/jobd-worker/update-worker.sh
cat > ~/.config/jobd/worker.env <<'JOBD_FLEET_EOF_7f3a'
JOBD_URL=http://127.0.0.1:9999
JOBD_API_TOKEN=sekrit-fleet-token-123
JOBD_WORKER_HOST=gpubox
JOBD_WORKER_TAGS=gpu, big-vram
JOBD_FLEET_EOF_7f3a
chmod 600 ~/.config/jobd/worker.env
cat > ~/.config/systemd/user/job-worker.service <<'JOBD_FLEET_EOF_7f3a'
[stand-in worker unit]
JOBD_FLEET_EOF_7f3a
cat > ~/.config/systemd/user/jobd-worker-update.service <<'JOBD_FLEET_EOF_7f3a'
[stand-in update service]
JOBD_FLEET_EOF_7f3a
cat > ~/.config/systemd/user/jobd-worker-update.timer <<'JOBD_FLEET_EOF_7f3a'
[stand-in update timer]
JOBD_FLEET_EOF_7f3a
systemctl --user daemon-reload
systemctl --user enable --now job-worker.service
systemctl --user enable --now jobd-worker-update.timer
linger=$(loginctl show-user "$USER" --property=Linger --value 2>/dev/null || echo unknown)
echo "fleet-add: linger=$linger"
echo "fleet-add: bootstrap complete"
"""

WITHOUT_SYSTEMD_OR_TAGS = r"""set -euo pipefail
umask 077
mkdir -p ~/jobd-worker ~/.config/jobd ~/.config/systemd/user
cat > ~/jobd-worker/.fleet-install.sh <<'JOBD_FLEET_EOF_7f3a'
# stand-in installer
JOBD_FLEET_EOF_7f3a
bash ~/jobd-worker/.fleet-install.sh --broker http://127.0.0.1:9999 --host gpubox --version 0.5.28
cat > ~/jobd-worker/update-worker.sh <<'JOBD_FLEET_EOF_7f3a'
# stand-in updater
JOBD_FLEET_EOF_7f3a
chmod 755 ~/jobd-worker/update-worker.sh
cat > ~/.config/jobd/worker.env <<'JOBD_FLEET_EOF_7f3a'
JOBD_URL=http://127.0.0.1:9999
JOBD_API_TOKEN=sekrit-fleet-token-123
JOBD_WORKER_HOST=gpubox
JOBD_FLEET_EOF_7f3a
chmod 600 ~/.config/jobd/worker.env
echo "fleet-add: bootstrap complete"
"""


def test_the_script_with_systemd_and_tags_is_exactly_this(assets, stand_in_units):
    script = _script(tags="gpu, big-vram", systemd=True)

    assert script == WITH_SYSTEMD_AND_TAGS
    # The installer is read first, the updater second, and nothing else is asked for.
    assert assets.asked == ["install-worker.sh", "update-worker.sh"]


def test_the_script_without_systemd_or_tags_is_exactly_this(assets, stand_in_units):
    script = _script(tags="", systemd=False)

    assert script == WITHOUT_SYSTEMD_OR_TAGS
    assert assets.asked == ["install-worker.sh", "update-worker.sh"]


# --- under a real bash ------------------------------------------------------------

# A stand-in for `systemctl`: logs its argv and which of the files the units and the
# worker read are on disk at that moment (C-locale glob order).
SYSTEMCTL_STUB = r"""shopt -s nullglob
{
  printf 'systemctl'; printf ' %s' "$@"
  printf ' | on disk:'
  for f in "$HOME"/.config/jobd/* "$HOME"/.config/systemd/user/*; do printf ' %s' "${f#"$HOME"/}"; done
  printf '\n'
} >> "$STUB_LOG"
"""

# A stand-in for `loginctl` logs its call, then does one of these.
LOGINCTL_LOG = r"""{ printf 'loginctl'; printf ' %s' "$@"; printf '\n'; } >> "$STUB_LOG"
"""
LINGER_IS_ON = "echo yes"
NO_BUS = 'echo "Failed to connect to bus: No medium found" >&2; exit 1'

# Every command a systemd bootstrap runs through the stand-ins, in order.
CALLS = [
    "systemctl --user daemon-reload",
    "systemctl --user enable --now job-worker.service",
    "systemctl --user enable --now jobd-worker-update.timer",
    "loginctl show-user tester --property=Linger --value",
]

ENV_FILE = ".config/jobd/worker.env"
UNIT_FILES = (
    ".config/systemd/user/job-worker.service",
    ".config/systemd/user/jobd-worker-update.service",
    ".config/systemd/user/jobd-worker-update.timer",
)
ON_DISK = " ".join((ENV_FILE, *UNIT_FILES))

# The login umask is 022; the script's own `umask 077` is what these modes show.
MODES_WITHOUT_UNITS = {
    ".config": 0o700,
    ".config/jobd": 0o700,
    ENV_FILE: 0o600,
    ".config/systemd": 0o700,
    ".config/systemd/user": 0o700,
    "installer-argv": 0o600,
    "jobd-worker": 0o700,
    "jobd-worker/.fleet-install.sh": 0o600,
    "jobd-worker/update-worker.sh": 0o755,
}
MODES_WITH_UNITS = {**MODES_WITHOUT_UNITS, **dict.fromkeys(UNIT_FILES, 0o600)}


@dataclass(frozen=True)
class Box:
    """A throwaway remote account: its HOME, the only PATH it has, a working
    directory away from HOME (a file written to a wrong relative path lands
    there), and the log the stand-in commands append to."""

    home: Path
    bin: Path
    cwd: Path
    log: Path


@dataclass(frozen=True)
class Ran:
    returncode: int
    stdout: str
    stderr: str


def _box(root: Path, *, systemctl: bool = False, loginctl: str | None = None) -> Box:
    """`loginctl` is what its stand-in does after logging (None: the account has no
    `loginctl` at all)."""
    box = Box(home=root / "home", bin=root / "bin", cwd=root / "cwd", log=root / "calls.log")
    for d in (box.home, box.bin, box.cwd):
        d.mkdir(parents=True)
    for tool in ("bash", "cat", "mkdir", "chmod"):
        real = shutil.which(tool)
        assert real, f"this test needs {tool} on the PATH"
        (box.bin / tool).symlink_to(real)
    stubs = {}
    if systemctl:
        stubs["systemctl"] = SYSTEMCTL_STUB
    if loginctl is not None:
        stubs["loginctl"] = LOGINCTL_LOG + loginctl + "\n"
    for name, body in stubs.items():
        stub = box.bin / name
        stub.write_text(f"#!{BASH}\n{body}")
        stub.chmod(0o755)
    return box


def _run(script: str, box: Box, *, user: str = "tester") -> Ran:
    """What `ssh <target> bash -s` does with the script, as an account whose
    login umask is 022."""
    proc = subprocess.run(
        [BASH, "-c", "umask 022 && exec bash -s"],
        input=script.encode("utf-8"),
        capture_output=True,
        cwd=box.cwd,
        env={
            "HOME": str(box.home),
            "PATH": str(box.bin),
            "USER": user,
            "LC_ALL": "C",
            "STUB_LOG": str(box.log),
        },
    )
    return Ran(proc.returncode, proc.stdout.decode("utf-8"), proc.stderr.decode("utf-8"))


def _modes(home: Path) -> dict[str, int]:
    return {
        str(p.relative_to(home)): stat.S_IMODE(p.stat().st_mode) for p in sorted(home.rglob("*"))
    }


def _calls(box: Box) -> list[str]:
    return box.log.read_text().splitlines() if box.log.exists() else []


def _called(box: Box) -> list[str]:
    """The commands the stand-ins were run as, in order, without `_calls`' snapshot."""
    return [call.split(" | ")[0] for call in _calls(box)]


def _directive(unit: str, key: str) -> str:
    (line,) = [ln for ln in unit.splitlines() if ln.startswith(f"{key}=")]
    return line.removeprefix(f"{key}=")


def test_a_systemd_bootstrap_leaves_these_files_and_makes_these_calls_in_order(tmp_path, assets):
    assets.installer = RECORD_ARGV
    box = _box(tmp_path, systemctl=True, loginctl=LINGER_IS_ON)

    ran = _run(_script(tags="gpu,cuda", systemd=True), box)

    assert ran == Ran(0, "fleet-add: linger=yes\nfleet-add: bootstrap complete\n", "")
    # Everything is where it belongs, with the modes the script's own umask and
    # chmods give it (the account's login umask is 022); nothing is anywhere else.
    assert _modes(box.home) == MODES_WITH_UNITS
    assert list(box.cwd.iterdir()) == []
    # The units are on disk when systemd is told to read them, and the env file
    # the worker needs is there before it is started.
    assert _calls(box) == [
        f"systemctl --user daemon-reload | on disk: {ON_DISK}",
        f"systemctl --user enable --now job-worker.service | on disk: {ON_DISK}",
        f"systemctl --user enable --now jobd-worker-update.timer | on disk: {ON_DISK}",
        CALLS[3],
    ]
    assert (box.home / "installer-argv").read_text().splitlines() == [
        "--broker",
        BROKER,
        "--host",
        HOST,
        "--version",
        VERSION,
        "--tags",
        "gpu,cuda",
    ]
    assert (box.home / "jobd-worker/.fleet-install.sh").read_text() == RECORD_ARGV
    assert (box.home / "jobd-worker/update-worker.sh").read_text() == assets.updater
    assert (box.home / ENV_FILE).read_text() == (
        f"JOBD_URL={BROKER}\nJOBD_API_TOKEN={TOKEN}\nJOBD_WORKER_HOST={HOST}\n"
        "JOBD_WORKER_TAGS=gpu,cuda\n"
    )
    # The real unit text, written whole and byte for byte.
    written = {u: (box.home / u).read_text(encoding="utf-8") for u in UNIT_FILES}
    assert written == dict(
        zip(
            UNIT_FILES,
            (fleet_mod._WORKER_UNIT, fleet_mod._UPDATE_SERVICE, fleet_mod._UPDATE_TIMER),
            strict=True,
        )
    )
    # And what those units name is what this script wrote: the env file both
    # services read, and the updater the update service runs.
    worker_unit, update_service, _timer = written.values()
    for unit in (worker_unit, update_service):
        env_file = Path(_directive(unit, "EnvironmentFile").replace("%h", str(box.home)))
        assert env_file == box.home / ENV_FILE
    updater = Path(_directive(update_service, "ExecStart").replace("%h", str(box.home)))
    assert updater == box.home / "jobd-worker/update-worker.sh"


def test_a_bootstrap_without_systemd_writes_no_unit_and_calls_nothing(tmp_path, assets):
    assets.installer = RECORD_ARGV
    # No stand-in systemctl or loginctl in this account at all: a call to either
    # is "command not found", which stops the script.
    box = _box(tmp_path)

    ran = _run(_script(systemd=False), box)

    assert ran == Ran(0, "fleet-add: bootstrap complete\n", "")
    assert _modes(box.home) == MODES_WITHOUT_UNITS
    assert list(box.cwd.iterdir()) == []
    assert (box.home / "installer-argv").read_text().splitlines() == [
        "--broker",
        BROKER,
        "--host",
        HOST,
        "--version",
        VERSION,
    ]


def test_a_failing_installer_stops_the_bootstrap_at_that_step(tmp_path, assets):
    """`set -e`: nothing after a failed step runs, and the script's status is that
    step's. The same script with a working installer completes."""
    failing_box = _box(tmp_path / "failing", systemctl=True, loginctl=LINGER_IS_ON)
    assets.installer = RECORD_ARGV + "exit 7\n"

    failed = _run(_script(systemd=True), failing_box)

    assert failed == Ran(7, "", "")
    assert sorted(_modes(failing_box.home)) == [
        ".config",
        ".config/jobd",
        ".config/systemd",
        ".config/systemd/user",
        "installer-argv",
        "jobd-worker",
        "jobd-worker/.fleet-install.sh",
    ]
    assert _called(failing_box) == []

    working_box = _box(tmp_path / "working", systemctl=True, loginctl=LINGER_IS_ON)
    assets.installer = RECORD_ARGV

    worked = _run(_script(systemd=True), working_box)

    assert worked == Ran(0, "fleet-add: linger=yes\nfleet-add: bootstrap complete\n", "")
    assert sorted(_modes(working_box.home)) == sorted(MODES_WITH_UNITS)
    assert _called(working_box) == CALLS


def test_a_host_where_loginctl_fails_is_reported_unknown_and_still_completes(tmp_path, assets):
    """The worker is already running by the time linger is probed; a probe that
    cannot answer (a `loginctl` that errors, or none at all) must neither fail the
    bootstrap nor print its error. With `loginctl` answering, the same script
    reports what it said."""
    assets.installer = RECORD_ARGV
    answering = _box(tmp_path / "answering", systemctl=True, loginctl=LINGER_IS_ON)
    erroring = _box(tmp_path / "erroring", systemctl=True, loginctl=NO_BUS)
    absent = _box(tmp_path / "absent", systemctl=True, loginctl=None)

    answered = _run(_script(systemd=True), answering)
    errored = _run(_script(systemd=True), erroring)
    missing = _run(_script(systemd=True), absent)

    assert answered == Ran(0, "fleet-add: linger=yes\nfleet-add: bootstrap complete\n", "")
    unknown = Ran(0, "fleet-add: linger=unknown\nfleet-add: bootstrap complete\n", "")
    assert errored == unknown
    assert missing == unknown
    # All three enabled the worker and the timer before probing; the one with a
    # `loginctl` asked it, and the one without had nothing to ask.
    assert _called(answering) == CALLS
    assert _called(erroring) == CALLS
    assert _called(absent) == CALLS[:3]


# --- values from the operator and the broker ---------------------------------------

BENIGN_ARGV = ["--broker", BROKER, "--host", HOST, "--version", VERSION]


def test_hostile_values_reach_the_installer_as_single_inert_arguments(tmp_path, assets):
    """Audit 2026-07-24 S1, for all four values the remote command line carries.
    `version` is the one the broker hands us; the existing real-bash test only
    tried the host name and the tags. Each payload names its own file, so a value
    that escaped its quotes is the file that exists afterwards. A benign set goes
    through the same script and arrives unchanged, with no `--tags` when none."""
    assets.installer = RECORD_ARGV
    hostile = {
        "broker_url": "http://127.0.0.1:9/x'; touch $HOME/PWNED-BROKER; echo '",
        "host_name": "box; touch $HOME/PWNED-HOST",
        "version": "0.5.28; touch $HOME/PWNED-VERSION",
        "tags": "gpu,cuda; touch $HOME/PWNED-TAGS",
    }
    nasty_token = "t$(touch $HOME/PWNED-TOKEN)`touch $HOME/PWNED-TOKEN2`\"\\ 'x'"
    box = _box(tmp_path / "hostile")

    ran = _run(_script(**hostile, token=nasty_token, systemd=False), box)

    assert ran == Ran(0, "fleet-add: bootstrap complete\n", "")
    assert sorted(p.name for p in box.home.rglob("PWNED*")) == []
    assert list(box.cwd.iterdir()) == []
    assert (box.home / "installer-argv").read_text().splitlines() == [
        "--broker",
        hostile["broker_url"],
        "--host",
        hostile["host_name"],
        "--version",
        hostile["version"],
        "--tags",
        hostile["tags"],
    ]
    # The secret and the other three values arrive in the env file byte for byte.
    assert (box.home / ENV_FILE).read_text() == (
        f"JOBD_URL={hostile['broker_url']}\n"
        f"JOBD_API_TOKEN={nasty_token}\n"
        f"JOBD_WORKER_HOST={hostile['host_name']}\n"
        f"JOBD_WORKER_TAGS={hostile['tags']}\n"
    )

    benign_box = _box(tmp_path / "benign")
    benign = _run(_script(systemd=False), benign_box)
    assert benign == Ran(0, "fleet-add: bootstrap complete\n", "")
    assert (benign_box.home / "installer-argv").read_text().splitlines() == BENIGN_ARGV


# --- the installer on the other end ------------------------------------------------


def test_the_installer_line_is_accepted_by_the_real_installer_and_a_renamed_flag_is_not(tmp_path):
    """The installer line is built from flag names no mutant can change (they sit in
    an f-string) and consumed by scripts/install-worker.sh's own parser. Run that
    parser, in its own `--dry-run` (it detects and prints; it installs nothing and
    starts nothing), on the line this function wrote."""
    prefix = "bash ~/jobd-worker/.fleet-install.sh "
    (line,) = [ln for ln in _script(tags="gpu, big-vram").splitlines() if ln.startswith(prefix)]
    args = line.removeprefix(prefix)
    installer = REPO_ROOT / "scripts" / "install-worker.sh"
    env = {"HOME": str(tmp_path), "PATH": "/usr/bin:/bin", "LC_ALL": "C"}

    def run_installer(arguments: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [BASH, "-c", f'bash "$1" {arguments} --dry-run', "_", str(installer)],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )

    accepted = run_installer(args)
    assert accepted.returncode == 0, accepted.stderr
    printed = accepted.stdout.splitlines()
    for expected in (
        "  host:  gpubox",
        "  extra: gpu, big-vram",
        "  broker: http://127.0.0.1:9999",
        "  jobd:   0.5.28 (pinned to the broker)",
        "(dry-run — exiting)",
    ):
        assert expected in printed, accepted.stdout

    # Control: the same run with a flag the installer does not have is refused, so
    # an installer that renamed `--tags` would fail the run above, not pass it.
    refused = run_installer(args.replace("--tags", "--extra-tags"))
    assert refused.returncode == 1
    assert "--extra-tags" in refused.stderr
