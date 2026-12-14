"""`_asset`: where `job fleet add` reads the two shell scripts it pushes.

A wheel carries them as `jobd/fleet_assets/<name>` (a pyproject force-include);
an editable install has no such directory and reads `<checkout>/scripts/<name>`
instead. Every test ran in an editable install, where the packaged lookup
always misses and falls through to the same scripts/ files, so the nightly run
(#189) left the packaged path unread: `resources.files(None)`, `"XXjobdXX"`,
`"JOBD"`, `"XXfleet_assetsXX"` and `"FLEET_ASSETS"` all fell back to the right
text. The refusal of an unknown name was never reached either.

Here the packaged lookup is answered by a stand-in for `importlib.resources`
that records the package it was asked for and serves a directory whose text
differs from the checkout's, and the checkout lookup is made from a module path
whose `parents[2]` and `parents[3]` hold different scripts. The last test is
real execution: a wheel built by `uv build`, unpacked where no checkout is
beside it, read by `_asset` in a fresh interpreter.
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

import job_cli.fleet as fleet_mod
from job_cli.fleet import _asset

REPO_ROOT = Path(__file__).resolve().parents[2]
NAMES = ("install-worker.sh", "update-worker.sh")


class _Resources:
    """Stands in for `importlib.resources`: `files(anchor)` is `root/anchor`."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.asked: list[object] = []

    def files(self, anchor):
        self.asked.append(anchor)
        return self.root / anchor


@pytest.fixture
def layout(tmp_path: Path, monkeypatch) -> SimpleNamespace:
    """A site with an installed `jobd` package, and a checkout whose module file
    is `checkout/src/job_cli/fleet.py`. `tmp_path/scripts` is one level too high."""
    site = tmp_path / "site"
    (site / "jobd").mkdir(parents=True)
    checkout = tmp_path / "checkout"
    (checkout / "scripts").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    for name in NAMES:
        (checkout / "scripts" / name).write_text(f"checkout {name}\n")
        (tmp_path / "scripts" / name).write_text(f"one level too high {name}\n")
    fake = _Resources(site)
    monkeypatch.setattr(fleet_mod, "resources", fake)
    monkeypatch.setattr(fleet_mod, "__file__", str(checkout / "src" / "job_cli" / "fleet.py"))
    return SimpleNamespace(site=site, checkout=checkout, resources=fake)


def _package(layout: SimpleNamespace) -> None:
    assets = layout.site / "jobd" / "fleet_assets"
    assets.mkdir()
    for name in NAMES:
        (assets / name).write_text(f"packaged {name}\n")


@pytest.mark.parametrize("name", NAMES)
def test_a_packaged_asset_is_read_from_jobd_fleet_assets(layout, name):
    _package(layout)

    assert _asset(name) == f"packaged {name}\n"
    assert layout.resources.asked == ["jobd"]


@pytest.mark.parametrize("name", NAMES)
def test_without_a_packaged_copy_the_checkouts_scripts_dir_is_read(layout, name):
    assert _asset(name) == f"checkout {name}\n"
    assert layout.resources.asked == ["jobd"]


def test_an_unknown_name_is_refused_with_this_message(layout):
    _package(layout)
    # Positive control: a known name is read.
    assert _asset("update-worker.sh") == "packaged update-worker.sh\n"

    for bad in ("job-worker.service", "../install-worker.sh", "INSTALL-WORKER.SH"):
        with pytest.raises(ValueError) as excinfo:
            _asset(bad)
        assert type(excinfo.value) is ValueError
        assert excinfo.value.args == (f"unknown fleet asset {bad!r}",)
    # Refused before anything was looked up.
    assert layout.resources.asked == ["jobd"]


@pytest.mark.parametrize("name", NAMES)
def test_this_checkout_reads_its_own_scripts(name):
    """The editable install the suite runs in: no `jobd/fleet_assets`, so the
    committed script itself is what goes over the wire."""
    assert _asset(name) == (REPO_ROOT / "scripts" / name).read_text()


def test_an_installed_wheel_reads_its_packaged_copies(tmp_path):
    """Real execution: build the wheel, unpack it where no checkout is beside
    it (so the fallback finds nothing), and read both assets from a fresh
    interpreter that imports `job_cli` and `jobd` from the unpacked wheel."""
    subprocess.run(
        ["uv", "build", "--wheel", "-o", str(tmp_path / "dist")],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
    )
    (wheel,) = (tmp_path / "dist").glob("jobd-*.whl")
    site = tmp_path / "a" / "b" / "site"
    zipfile.ZipFile(wheel).extractall(site)
    probe = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import job_cli.fleet as f, jobd;"
        "assert f.__file__.startswith(sys.argv[1]) and jobd.__file__.startswith(sys.argv[1]);"
        "sys.stdout.write('\\0'.join(f._asset(n) for n in sys.argv[2:]))"
    )

    proc = subprocess.run(
        [sys.executable, "-I", "-c", probe, str(site), *NAMES],
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0, proc.stderr
    # Where the fallback would look (`parents[2]` of the unpacked module) is empty.
    assert not (site.parent / "scripts").exists()
    assert proc.stdout.split("\0") == [(REPO_ROOT / "scripts" / n).read_text() for n in NAMES]
