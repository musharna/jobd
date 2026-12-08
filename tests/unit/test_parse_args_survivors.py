"""What `jobd --help` and `jobd --version` print, and whether the defaults the
help states are the ones the broker uses and the catalog lists.

The existing tests only check exit codes, so the nightly mutation run left 65
mutants of `_parse_args` alive (#189): every piece of the help text could be
blanked or replaced and nothing noticed. The help is the only documentation a
`pip install jobd` user sees without leaving the terminal.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from jobd import __version__
from jobd import main as main_mod

_CATALOG = Path(__file__).resolve().parents[2] / "docs" / "configuration.md"

USAGE = "usage: jobd [-h] [--version]"

DESCRIPTION = (
    "jobd broker daemon. Takes no positional arguments; configuration is via environment variables."
)

EPILOG = """\
Environment:
  JOBD_CONFIG_DIR  directory containing projects.yaml / profiles.yaml / classifier.yaml (default: /app/config)
  JOBD_DB_URL      SQLAlchemy URL for the jobd database (default:
                   sqlite:///$XDG_DATA_HOME/jobd/jobd.db, falling back to
                   ~/.local/share/jobd/jobd.db. The directory is created on
                   boot. The Docker image overrides this to /app/data.)
  JOBD_HOST        host/interface uvicorn binds to (default: 127.0.0.1; set to a tailscale IP in production)
  JOBD_PORT        port to bind (default: 8765)
  JOBD_LOGS_DIR    per-job stdout/stderr log directory (default: ./logs)
  JOBD_STATE_DIR   mutable broker state, incl. the runtime project-priority
                   overlay written by `job projects set/nudge` (default: the
                   SQLite DB's directory). MUST be writable; the config dir is
                   git-owned and mounted read-only, so it is never used for this.
  JOBD_DB_POOL_SIZE / JOBD_DB_MAX_OVERFLOW
                   SQLAlchemy pool sizing (defaults: 20 / 60)

For the CLI client see `job --help` (separate entry point)."""

# One value per variable; the help, the catalog and (where `run()` reads it)
# the broker must all agree with it.
DEFAULTS = {
    "JOBD_CONFIG_DIR": "/app/config",
    "JOBD_DB_URL": "sqlite:///$XDG_DATA_HOME/jobd/jobd.db",
    "JOBD_HOST": "127.0.0.1",
    "JOBD_PORT": "8765",
    "JOBD_LOGS_DIR": "./logs",
    "JOBD_DB_POOL_SIZE": "20",
    "JOBD_DB_MAX_OVERFLOW": "60",
}


def _help(capsys, monkeypatch) -> str:
    # Only the options block is wrapped to the terminal; pin it anyway.
    monkeypatch.setenv("COLUMNS", "200")
    with pytest.raises(SystemExit) as ei:
        main_mod._parse_args(["--help"])
    assert ei.value.code == 0
    return capsys.readouterr().out


def _help_entry(text: str, var: str) -> str:
    """The epilog lines for one variable, joined on single spaces."""
    entry: list[str] | None = None
    for line in text.split("Environment:\n", 1)[1].splitlines():
        header = line.startswith("  JOBD_")
        if entry is not None and (header or not line.strip()):
            break
        if entry is None and header:
            names = re.split(r"\s{2,}", line.strip())[0].split(" / ")
            if var in names:
                entry = []
        if entry is not None:
            entry.append(line)
    assert entry, f"--help has no entry for {var}"
    return " ".join(" ".join(entry).split())


def _catalog_default(var: str) -> str:
    for line in _CATALOG.read_text().splitlines():
        m = re.match(rf"\|\s*`{var}`\s*\|\s*`([^`]*)`\s*\|", line)
        if m:
            return m.group(1)
    raise AssertionError(f"no catalog row with a backticked default for {var}")


def test_help_prints_usage_description_and_the_environment_epilog_verbatim(capsys, monkeypatch):
    out = _help(capsys, monkeypatch)
    assert out.startswith(f"{USAGE}\n\n{DESCRIPTION}\n\n"), out
    # Raw formatting: the epilog's own line breaks survive, nothing rewraps.
    assert out.endswith(f"\n\n{EPILOG}\n"), out
    assert "--version" in out.split(DESCRIPTION, 1)[1].split(EPILOG, 1)[0]


def test_version_prints_the_package_version(capsys):
    with pytest.raises(SystemExit) as ei:
        main_mod._parse_args(["--version"])
    assert ei.value.code == 0
    assert capsys.readouterr().out == f"jobd {__version__}\n"


def test_no_arguments_parses_to_an_empty_namespace_and_ignores_sys_argv(monkeypatch):
    # Under pytest sys.argv holds pytest's own flags; parsing it would exit 2.
    monkeypatch.setattr("sys.argv", ["jobd", "--no-such-flag"])
    assert vars(main_mod._parse_args([])) == {}
    with pytest.raises(SystemExit) as ei:
        main_mod._parse_args(None)
    assert ei.value.code == 2


@pytest.mark.parametrize("var", sorted(DEFAULTS))
def test_help_and_catalog_state_the_same_default(capsys, monkeypatch, var):
    entry = _help_entry(_help(capsys, monkeypatch), var)
    if var in ("JOBD_DB_POOL_SIZE", "JOBD_DB_MAX_OVERFLOW"):
        stated = "(defaults: {} / {})".format(
            DEFAULTS["JOBD_DB_POOL_SIZE"], DEFAULTS["JOBD_DB_MAX_OVERFLOW"]
        )
    else:
        stated = f"(default: {DEFAULTS[var]}"
    assert stated in entry, entry
    assert _catalog_default(var) == DEFAULTS[var]


def test_the_defaults_run_uses_are_the_ones_documented(monkeypatch, tmp_path):
    for var in ("JOBD_DB_URL", "JOBD_CONFIG_DIR", "JOBD_HOST", "JOBD_PORT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setenv("JOBD_ALLOW_NO_AUTH", "1")
    monkeypatch.setattr("sys.argv", ["jobd"])
    captured: dict = {}
    monkeypatch.setattr(main_mod, "build_app", lambda **kw: captured.update(kw) or object())
    monkeypatch.setattr(main_mod.uvicorn, "run", lambda app, **kw: captured.update(kw))

    main_mod.run()

    cfg = DEFAULTS["JOBD_CONFIG_DIR"]
    assert captured["db_url"] == DEFAULTS["JOBD_DB_URL"].replace("$XDG_DATA_HOME", str(tmp_path))
    assert captured["projects_path"] == f"{cfg}/projects.yaml"
    assert captured["host"] == DEFAULTS["JOBD_HOST"]
    assert captured["port"] == int(DEFAULTS["JOBD_PORT"])
