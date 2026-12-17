"""`jobd.main`: what the broker binds, reads and creates for edge-case values.

Each test here failed on the code before its fix, for the reason in its name:

- a blank `JOBD_HOST` reached uvicorn as `""`, which asyncio binds on EVERY
  interface, while `assert_auth_configured` reads the same blank as loopback,
  so `JOBD_ALLOW_NO_AUTH=1` + `JOBD_DISABLE_TAILNET_ACL=1` started an
  unauthenticated broker on 0.0.0.0 that the check exists to refuse;
- `JOBD_PORT` was read with a bare `int()` AFTER the database directory was
  created and `build_app` had opened the database: a blank value crashed, a
  value that was not a number named no variable, and one outside 0-65535 got
  as far as the bind;
- a blank `JOBD_CONFIG_DIR` read `/projects.yaml` (the filesystem root) and
  silently booted with no projects;
- `ensure_sqlite_parent` read the URL by hand, so a SQLite URL that names its
  driver (`sqlite+pysqlite:///...`) got no directory, a `file:` URI with
  `uri=true` made `file:/...` directories under the working directory instead
  of the database's own, and an in-memory URL that `build_app` then refuses
  left a directory behind;
- `default_db_url` put a path holding `?` into a URL, where SQLAlchemy reads
  everything from the `?` on as the query: the broker opened a different file.

Unit tests only: `build_app` and `uvicorn.run` are replaced wherever `run()` is
called. The sockets bound below are throwaway listeners on port 0, closed at
once; nothing here starts a broker, a worker, a systemd scope or a GPU process.
"""

from __future__ import annotations

import asyncio
import ipaddress
import pathlib
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import uvicorn
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

import jobd.app
from jobd import __version__
from jobd import main as main_mod
from jobd.main import default_db_url, ensure_sqlite_parent

READ = ("JOBD_CONFIG_DIR", "JOBD_DB_URL", "JOBD_HOST", "JOBD_PORT", "XDG_DATA_HOME")


class _Booted:
    def __init__(self) -> None:
        self.app = object()
        self.build_app: list[dict] = []
        self.served: list[dict] = []


@pytest.fixture
def boot(monkeypatch, tmp_path):
    """Call run() with exactly the given variables set; return what it did.

    The autouse fixture in tests/conftest.py sets JOBD_ALLOW_NO_AUTH=1 and
    JOBD_DISABLE_TAILNET_ACL=1: the combination the auth check refuses on a
    non-loopback host.
    """

    def _boot(booted: _Booted | None = None, **env: str) -> _Booted:
        for var in READ:
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("HOME", str(tmp_path / "home"))
        for var, value in env.items():
            monkeypatch.setenv(var, value)
        monkeypatch.setattr("sys.argv", ["jobd"])
        monkeypatch.setattr(main_mod.logging, "basicConfig", lambda **kw: None)
        booted = booted if booted is not None else _Booted()

        def fake_build_app(**kw):
            booted.build_app.append(kw)
            return booted.app

        monkeypatch.setattr(main_mod, "build_app", fake_build_app)
        monkeypatch.setattr(main_mod.uvicorn, "run", lambda app, **kw: booted.served.append(kw))
        main_mod.run()
        return booted

    return _boot


def _bound_addresses(host: str) -> list[str]:
    """Bind `host` the way uvicorn does (loop.create_server), port 0; the IPs."""

    async def _bind() -> list[str]:
        server = await asyncio.start_server(lambda r, w: None, host=host, port=0)
        try:
            return [sock.getsockname()[0] for sock in server.sockets]
        finally:
            server.close()
            await server.wait_closed()

    return asyncio.run(_bind())


def _opens(path: Path) -> int:
    """Open the database file at `path` with SQLAlchemy and run one query."""
    engine = create_engine(f"sqlite:///{path}")
    try:
        with engine.connect() as conn:
            return conn.execute(text("select 1")).scalar_one()
    finally:
        engine.dispose()


def _tree(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*")}


# --- JOBD_HOST ----------------------------------------------------------------


@pytest.mark.parametrize("blank", ["", " ", "\t\n"])
def test_a_blank_jobd_host_binds_loopback_as_the_auth_check_assumes(boot, blank):
    host = boot(JOBD_HOST=blank).served[0]["host"]

    # What uvicorn would really listen on: loopback only, never 0.0.0.0 / ::.
    addresses = _bound_addresses(host)
    assert addresses
    assert all(ipaddress.ip_address(a).is_loopback for a in addresses), addresses
    assert host == "127.0.0.1"


def test_a_set_jobd_host_is_bound_as_given_and_a_public_one_still_refused(boot):
    # Positive control: a loopback host other than the default reaches uvicorn.
    assert boot(JOBD_HOST="127.0.0.9").served[0]["host"] == "127.0.0.9"
    # Surrounding whitespace is dropped, as the auth check drops it.
    assert boot(JOBD_HOST=" 127.0.0.9\n").served[0]["host"] == "127.0.0.9"
    # And the check the blank used to slip past still refuses a real address.
    booted = _Booted()
    with pytest.raises(RuntimeError, match="UNAUTHENTICATED"):
        boot(booted, JOBD_HOST="100.64.0.1")
    assert booted.build_app == []
    assert booted.served == []


# --- JOBD_PORT ----------------------------------------------------------------


@pytest.mark.parametrize("blank", ["", "  ", "\t"])
def test_a_blank_jobd_port_is_the_default(boot, blank):
    assert boot(JOBD_PORT=blank).served[0]["port"] == 8765


@pytest.mark.parametrize(
    ("value", "port"), [("1", 1), ("65535", 65535), (" 9123 ", 9123), ("0", 0)]
)
def test_a_jobd_port_in_range_is_used(boot, value, port):
    assert boot(JOBD_PORT=value).served[0]["port"] == port


@pytest.mark.parametrize(
    ("value", "why"),
    [
        ("abc", "is not a whole number"),
        ("8765/tcp", "is not a whole number"),
        ("80.5", "is not a whole number"),
        ("-1", "is not a TCP port"),
        ("65536", "is not a TCP port"),
        ("99999999999999999999", "is not a TCP port"),
    ],
)
def test_a_bad_jobd_port_stops_the_broker_before_it_touches_the_disk(boot, tmp_path, value, why):
    db = tmp_path / "data" / "jobd.db"
    booted = _Booted()

    with pytest.raises(ValueError, match=r"^JOBD_PORT=") as exc:
        boot(booted, JOBD_PORT=value, JOBD_DB_URL=f"sqlite:///{db}")

    assert why in str(exc.value)
    assert repr(value.strip()) in str(exc.value)
    assert booted.build_app == []
    assert booted.served == []
    assert not db.parent.exists()

    # Positive control: the same boot with the port fixed builds and serves.
    boot(booted, JOBD_PORT="9123", JOBD_DB_URL=f"sqlite:///{db}")
    assert booted.served == [{"host": "127.0.0.1", "port": 9123, "proxy_headers": False}]
    assert db.parent.is_dir()


# --- JOBD_CONFIG_DIR ----------------------------------------------------------


@pytest.mark.parametrize("blank", ["", "  "])
def test_a_blank_jobd_config_dir_is_the_default_not_the_filesystem_root(boot, tmp_path, blank):
    got = boot(JOBD_CONFIG_DIR=blank).build_app[0]
    assert got["projects_path"] == "/app/config/projects.yaml"
    assert got["profiles_path"] == "/app/config/profiles.yaml"
    assert got["classifier_path"] == "/app/config/classifier.yaml"

    # Positive control: a set directory is used as given.
    cfg = tmp_path / "cfg"
    got = boot(JOBD_CONFIG_DIR=str(cfg)).build_app[0]
    assert got["projects_path"] == f"{cfg}/projects.yaml"


# --- ensure_sqlite_parent: the directory SQLite will really open in ------------


def test_a_sqlite_url_that_names_its_driver_gets_its_directory(tmp_path):
    db = tmp_path / "a" / "b" / "jobd.db"
    url = f"sqlite+pysqlite:///{db}"
    assert make_url(url).get_backend_name() == "sqlite"

    ensure_sqlite_parent(url)

    assert db.parent.is_dir()
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            assert conn.execute(text("select 1")).scalar_one() == 1
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    ("spelling", "subdir"),
    [
        ("file:{root}/u/jobd.db?uri=true", "u"),
        ("file://localhost{root}/u/jobd.db?uri=true", "u"),
        ("file:{root}/u%20v/jobd.db?uri=true&cache=shared", "u v"),
        ("file:{root}/u/jobd.db?uri=1&mode=rwc", "u"),
    ],
)
def test_a_file_uri_gets_the_directory_sqlite_opens_and_nothing_under_the_cwd(
    tmp_path, monkeypatch, spelling, subdir
):
    root = tmp_path / "root"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    url = "sqlite:///" + spelling.format(root=root)

    ensure_sqlite_parent(url)

    assert _tree(cwd) == set()
    assert _tree(root) == {subdir}
    # The real driver opens the database in the directory that was made.
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            conn.execute(text("create table t (x)"))
    finally:
        engine.dispose()
    assert _tree(root) == {subdir, f"{subdir}/jobd.db"}


def test_without_uri_true_a_file_prefix_is_a_plain_relative_name(tmp_path, monkeypatch):
    # Positive control for the URI test above: with no uri=true, pysqlite opens
    # the literal relative name `file:rel/jobd.db`, so `file:rel` under the
    # working directory IS the right directory to make.
    monkeypatch.chdir(tmp_path)
    url = "sqlite:///file:rel/jobd.db"

    ensure_sqlite_parent(url)

    assert _tree(tmp_path) == {"file:rel"}
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            assert conn.execute(text("select 1")).scalar_one() == 1
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    "spelling",
    ["{root}/m/jobd.db?mode=memory", "file:{root}/m/jobd.db?mode=memory&uri=true"],
)
def test_an_in_memory_url_build_app_refuses_leaves_no_directory(tmp_path, monkeypatch, spelling):
    monkeypatch.chdir(tmp_path)
    url = "sqlite:///" + spelling.format(root=tmp_path / "root")

    ensure_sqlite_parent(url)

    assert _tree(tmp_path) == set()
    # Positive control: the same path without mode=memory does get its directory.
    ensure_sqlite_parent(f"sqlite:///{tmp_path}/root/m/jobd.db")
    assert _tree(tmp_path) == {"root", "root/m"}


def test_a_spy_sees_one_mkdir_for_a_file_url_and_none_for_postgres(monkeypatch, tmp_path):
    calls: list[Path] = []
    real = pathlib.Path.mkdir

    def spy(self, *args, **kwargs):
        calls.append(Path(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "mkdir", spy)
    ensure_sqlite_parent("postgresql+psycopg://user@host/jobd")
    ensure_sqlite_parent("mysql://host/jobd")
    assert calls == []
    ensure_sqlite_parent(f"sqlite+pysqlite:///{tmp_path}/x/jobd.db")
    assert calls == [tmp_path / "x"]


# --- default_db_url: the URL names the file it was built from ----------------


def test_a_data_home_with_a_question_mark_is_refused_not_misread(monkeypatch, tmp_path):
    odd = tmp_path / "wh?at"
    monkeypatch.setenv("XDG_DATA_HOME", str(odd))

    with pytest.raises(SystemExit) as exc:
        default_db_url()

    msg = str(exc.value.code)
    assert str(odd / "jobd" / "jobd.db") in msg
    assert "JOBD_DB_URL" in msg

    # Positive control: an ordinary directory round-trips through the URL.
    plain = tmp_path / "plain dir é"
    monkeypatch.setenv("XDG_DATA_HOME", str(plain))
    url = default_db_url()
    assert make_url(url).database == str(plain / "jobd" / "jobd.db")
    ensure_sqlite_parent(url)
    assert _opens(plain / "jobd" / "jobd.db") == 1


@pytest.mark.parametrize(
    "spelling",
    [
        "file://elsewhere{root}/h/jobd.db?uri=true",  # SQLite: invalid uri authority
        "file:?uri=true",  # empty path: a private temporary database
        "file::memory:?uri=true",  # SQLite's own in-memory name, as a URI
    ],
)
def test_a_uri_that_names_no_file_on_disk_makes_no_directory(tmp_path, monkeypatch, spelling):
    monkeypatch.chdir(tmp_path)
    url = "sqlite:///" + spelling.format(root=tmp_path / "root")

    ensure_sqlite_parent(url)
    assert _tree(tmp_path) == set()
    assert main_mod._sqlite_file(url) is None

    # What SQLite itself does with it: refuses it, or opens no file here.
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            conn.execute(text("create table t (x)"))
    except OperationalError as exc:
        assert "invalid uri authority" in str(exc)
    finally:
        engine.dispose()
    assert _tree(tmp_path) == set()


def test_a_uri_path_ends_at_its_fragment_and_a_plain_name_with_uri_true_is_a_name(tmp_path):
    frag = f"sqlite:///file:{tmp_path}/f/jobd.db#frag?uri=true"
    assert main_mod._sqlite_file(frag) == tmp_path / "f" / "jobd.db"
    ensure_sqlite_parent(frag)
    engine = create_engine(frag)
    try:
        with engine.connect() as conn:
            conn.execute(text("create table t (x)"))
    finally:
        engine.dispose()
    assert _tree(tmp_path) == {"f", "f/jobd.db"}  # SQLite stopped at the `#` too
    # uri=true on a name that is not a `file:` URI: SQLite opens it as a name.
    plain = f"sqlite:///{tmp_path}/p/jobd.db?uri=true"
    assert main_mod._sqlite_file(plain) == tmp_path / "p" / "jobd.db"
    ensure_sqlite_parent(plain)
    assert _tree(tmp_path) == {"f", "f/jobd.db", "p"}
    engine = create_engine(plain)
    try:
        with engine.connect() as conn:
            assert conn.execute(text("select 1")).scalar_one() == 1
    finally:
        engine.dispose()
    assert _tree(tmp_path) == {"f", "f/jobd.db", "p", "p/jobd.db"}


# --- the module docstring's own entry point -----------------------------------


def test_python_dash_m_jobd_main_runs_the_broker_entry_point(monkeypatch, tmp_path):
    """`python -m jobd.main` (the module docstring) reaches run(): in-process,
    so the `__main__` guard is executed, with the broker and server replaced."""
    for var in READ:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    # As in a fresh `python -m`: jobd.main not yet imported (restored after).
    monkeypatch.delitem(sys.modules, "jobd.main")
    monkeypatch.setattr("sys.argv", ["jobd", "--version"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_module("jobd.main", run_name="__main__")
    assert exc.value.code == 0  # argparse's --version: run() was entered

    served: list[dict] = []
    monkeypatch.setattr("sys.argv", ["jobd"])
    monkeypatch.setattr(jobd.app, "build_app", lambda **kw: "the-app")
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: served.append({"app": app, **kw}))
    runpy.run_module("jobd.main", run_name="__main__")
    assert served == [{"app": "the-app", "host": "127.0.0.1", "port": 8765, "proxy_headers": False}]


def test_python_dash_m_jobd_main_version_in_a_fresh_interpreter():
    r = subprocess.run(
        [sys.executable, "-m", "jobd.main", "--version"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == f"jobd {__version__}"
