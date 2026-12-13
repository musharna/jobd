"""`jobd.main.run`: what the broker is built from and what uvicorn is handed.

The nightly mutation run (#189) left 15 of this function's mutants alive. The
tests that go through `run()` (tests/test_configless_boot.py,
tests/unit/test_parse_args_survivors.py) unset every variable and look at
`db_url`, `projects_path`, `host` and `port`, so nothing saw:

- `JOBD_CONFIG_DIR`, `JOBD_HOST` or `JOBD_PORT` read under another name: with
  the variable unset, a misspelled name gives the same default;
- `profiles_path` or `classifier_path` replaced by None or dropped;
- the app uvicorn serves replaced by None;
- `proxy_headers=False` turned into True, None or dropped (uvicorn's own
  default is True: the source-IP ACL would then decide on X-Forwarded-For);
- `logging.basicConfig(level=None)`: under pytest the root logger already has
  pytest's handler, so basicConfig does nothing in-process and the level it
  was given is invisible there.

Here both calls are compared whole, with every variable unset and with every
variable set, and a fresh interpreter shows the logging a real start gets.

Unit tests only: `build_app` and `uvicorn.run` are replaced in every test, so
nothing here opens a socket or starts a broker, a worker, a systemd scope or a
GPU process. The fresh-interpreter test replaces them the same way.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest

from jobd import main as main_mod

# The tree this file sits in: the checkout, or mutmut's mutants/ copy of it.
ROOT = Path(__file__).resolve().parents[2]

# Every variable run() (or default_db_url, which it calls) reads. A test sets
# exactly the ones it names.
READ = ("JOBD_CONFIG_DIR", "JOBD_DB_URL", "JOBD_HOST", "JOBD_PORT", "XDG_DATA_HOME")


class _Booted:
    def __init__(self) -> None:
        self.app = object()
        self.basic_config: list[dict] = []
        self.build_app: list[dict] = []
        self.served: list[tuple[tuple, dict]] = []


@pytest.fixture
def boot(monkeypatch, tmp_path):
    """Call run() with exactly the given variables set; return what it did."""

    def _boot(**env: str) -> _Booted:
        for var in READ:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        for var, value in env.items():
            monkeypatch.setenv(var, value)
        monkeypatch.setattr("sys.argv", ["jobd"])
        booted = _Booted()
        monkeypatch.setattr(
            main_mod.logging, "basicConfig", lambda **kw: booted.basic_config.append(kw)
        )

        def fake_build_app(**kw):
            booted.build_app.append(kw)
            return booted.app

        monkeypatch.setattr(main_mod, "build_app", fake_build_app)
        monkeypatch.setattr(main_mod.uvicorn, "run", lambda *a, **kw: booted.served.append((a, kw)))
        main_mod.run()
        return booted

    return _boot


def test_with_nothing_set_run_builds_and_serves_the_documented_defaults(boot, tmp_path):
    booted = boot()

    db = tmp_path / "home" / ".local" / "share" / "jobd" / "jobd.db"
    assert booted.basic_config == [{"level": logging.INFO}]
    assert booted.build_app == [
        {
            "db_url": f"sqlite:///{db}",
            "projects_path": "/app/config/projects.yaml",
            "profiles_path": "/app/config/profiles.yaml",
            "classifier_path": "/app/config/classifier.yaml",
        }
    ]
    assert booted.served == [
        ((booted.app,), {"host": "127.0.0.1", "port": 8765, "proxy_headers": False})
    ]
    # False, not merely falsy: uvicorn treats None like its default only by luck.
    assert booted.served[0][1]["proxy_headers"] is False
    assert db.parent.is_dir()


def test_every_variable_run_reads_is_the_one_it_uses(boot, tmp_path):
    cfg = tmp_path / "cfg"
    db = tmp_path / "data" / "broker.db"
    booted = boot(
        JOBD_CONFIG_DIR=str(cfg),
        JOBD_DB_URL=f"sqlite:///{db}",
        # Loopback, so the autouse JOBD_DISABLE_TAILNET_ACL=1 + JOBD_ALLOW_NO_AUTH=1
        # still start; and not the default, so a misspelled name is seen.
        JOBD_HOST="127.0.0.9",
        JOBD_PORT="9123",
    )

    assert booted.build_app == [
        {
            "db_url": f"sqlite:///{db}",
            "projects_path": f"{cfg}/projects.yaml",
            "profiles_path": f"{cfg}/profiles.yaml",
            "classifier_path": f"{cfg}/classifier.yaml",
        }
    ]
    assert booted.served == [
        ((booted.app,), {"host": "127.0.0.9", "port": 9123, "proxy_headers": False})
    ]
    assert db.parent.is_dir()


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_a_blank_jobd_db_url_falls_back_to_the_default(boot, tmp_path, blank):
    xdg = tmp_path / "xdg"
    assert boot(JOBD_DB_URL=blank, XDG_DATA_HOME=str(xdg)).build_app[0]["db_url"] == (
        f"sqlite:///{xdg / 'jobd' / 'jobd.db'}"
    )
    # Positive control: the same variable, not blank, is used as given.
    given = f"sqlite:///{tmp_path / 'given' / 'x.db'}"
    assert boot(JOBD_DB_URL=given, XDG_DATA_HOME=str(xdg)).build_app[0]["db_url"] == given


# --- a fresh interpreter: the real logging, the real environment --------------

_START = """\
import json, logging, sys

import jobd.main as m

seen = {}
m.build_app = lambda **kw: seen.update(build_app=kw) or "the-app"
m.uvicorn.run = lambda app, **kw: seen.update(app=app, serve=kw)
sys.argv = ["jobd"]
m.run()
seen["root_level"] = logging.getLogger().level
seen["root_handlers"] = [type(h).__name__ for h in logging.getLogger().handlers]
print(json.dumps(seen))
"""


def test_a_fresh_interpreter_logs_at_info_and_serves_what_it_built(tmp_path):
    child = {k: v for k, v in os.environ.items() if not k.startswith(("JOBD_", "XDG_"))}
    child["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), *([child["PYTHONPATH"]] if child.get("PYTHONPATH") else [])]
    )
    child.update(HOME=str(tmp_path), JOBD_ALLOW_NO_AUTH="1")
    r = subprocess.run(
        [sys.executable, "-c", _START],
        env=child,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    seen = json.loads(r.stdout)
    assert seen == {
        "build_app": {
            "db_url": f"sqlite:///{tmp_path / '.local' / 'share' / 'jobd' / 'jobd.db'}",
            "projects_path": "/app/config/projects.yaml",
            "profiles_path": "/app/config/profiles.yaml",
            "classifier_path": "/app/config/classifier.yaml",
        },
        "app": "the-app",
        "serve": {"host": "127.0.0.1", "port": 8765, "proxy_headers": False},
        "root_level": logging.INFO,
        "root_handlers": ["StreamHandler"],
    }
