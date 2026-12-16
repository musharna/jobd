"""Property-based tests for `jobd.main`'s invariants.

1. The host uvicorn is handed is never blank, and the auth check and the bind
   always agree on whether it is loopback.
2. JOBD_PORT gives exactly the port written (0-65535, any surrounding
   whitespace), the default when blank, and otherwise a ValueError that names
   the variable.
3. `default_db_url()` round-trips: the file SQLAlchemy reads from the URL is
   the file the URL was built from, for any data directory without a `?`; one
   with a `?` is refused.
4. `ensure_sqlite_parent` creates exactly the directory SQLite then opens the
   database in, for a plain URL and for the same path written as a `file:`
   URI, and nothing for another database's URL.

Unit tests only: `_bind_host`/`_bind_port` are called directly, and SQLite
opens files under a temporary directory. Nothing starts a broker or a socket.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from urllib.parse import quote

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from jobd import auth
from jobd import main as main_mod

_SETTINGS = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])

# Characters an environment variable can hold: no NUL, no lone surrogate.
_env_text = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"),
    max_size=30,
)
_space = st.text(alphabet=" \t\n\r\x0b\x0c", max_size=4)

# One path component: no `/`, no NUL, not `.` / `..`, short enough for any fs.
_segment = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="/\x00"),
    min_size=1,
    max_size=12,
).filter(lambda s: s not in (".", "..") and len(s.encode()) <= 200)
# Components the URL syntax treats specially, mixed in so every run meets them.
_odd = st.sampled_from(["a?b", "?", "x#y", "%20", "%zz", " sp ", "é", "file:"])
_component = st.one_of(_segment, _odd)


def _with_env(name: str, value: str | None):
    mp = pytest.MonkeyPatch()
    if value is None:
        mp.delenv(name, raising=False)
    else:
        mp.setenv(name, value)
    return mp


# --- 1. host ------------------------------------------------------------------


@_SETTINGS
@given(raw=st.one_of(_env_text, _space, st.none()))
def test_the_bound_host_is_never_blank_and_auth_agrees_on_it(raw):
    mp = _with_env("JOBD_HOST", raw)
    try:
        host = main_mod._bind_host()
        seen_by_auth = auth.bind_host()
    finally:
        mp.undo()

    assert host
    assert host == host.strip()
    if raw is None or not raw.strip():
        assert host == "127.0.0.1"
    else:
        assert host == raw.strip()
    # The check that decides whether an unauthenticated broker may start judges
    # exactly the address that is bound, so its decision holds for the bind.
    assert seen_by_auth == host
    assert auth._is_loopback_host(seen_by_auth) == auth._is_loopback_host(host)


# --- 2. port ------------------------------------------------------------------


@_SETTINGS
@given(port=st.integers(0, 65535), lead=_space, trail=_space)
def test_a_port_in_range_is_read_exactly(port, lead, trail):
    mp = _with_env("JOBD_PORT", f"{lead}{port}{trail}")
    try:
        assert main_mod._bind_port() == port
    finally:
        mp.undo()


@_SETTINGS
@given(blank=st.one_of(_space, st.none()))
def test_a_blank_or_unset_port_is_the_default(blank):
    mp = _with_env("JOBD_PORT", blank)
    try:
        assert main_mod._bind_port() == 8765
    finally:
        mp.undo()


@_SETTINGS
@given(
    raw=st.one_of(
        st.integers(max_value=-1).map(str),
        st.integers(min_value=65536).map(str),
        _env_text.filter(lambda s: s.strip() and not _is_int(s)),
    )
)
def test_any_other_port_is_refused_naming_the_variable(raw):
    mp = _with_env("JOBD_PORT", raw)
    try:
        with pytest.raises(ValueError, match=r"^JOBD_PORT=") as exc:
            main_mod._bind_port()
    finally:
        mp.undo()
    assert repr(raw.strip()) in str(exc.value)


def _is_int(s: str) -> bool:
    try:
        int(s)
    except ValueError:
        return False
    return True


# --- 3. default_db_url --------------------------------------------------------


@_SETTINGS
@given(segments=st.lists(_component, min_size=1, max_size=4))
def test_the_default_url_names_the_file_it_was_built_from(segments):
    data_home = str(Path("/", *segments))
    mp = _with_env("XDG_DATA_HOME", data_home)
    try:
        expected = Path(data_home.strip()) / "jobd" / "jobd.db"
        if "?" in str(expected):
            with pytest.raises(SystemExit) as exc:
                main_mod.default_db_url()
            assert str(expected) in str(exc.value.code)
            return
        url = main_mod.default_db_url()
    finally:
        mp.undo()

    assert make_url(url).database == str(expected)
    assert main_mod._sqlite_file(url) == expected


# --- 4. ensure_sqlite_parent --------------------------------------------------


def _opens_and_writes(url: str) -> None:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            conn.execute(text("create table if not exists t (x)"))
            conn.commit()
    finally:
        engine.dispose()


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    segments=st.lists(_component, min_size=1, max_size=3),
    as_uri=st.booleans(),
    scheme=st.sampled_from(["sqlite", "sqlite+pysqlite"]),
)
def test_the_directory_made_is_the_one_sqlite_opens_the_database_in(segments, as_uri, scheme):
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as cwd:
        db = Path(root, *segments, "jobd.db")
        if as_uri:
            url = f"{scheme}:///file:{quote(os.fsencode(db))}?uri=true"
        elif "?" in str(db):
            return  # not expressible as a plain URL; the URI form covers it
        else:
            url = f"{scheme}:///{db}"

        mp = pytest.MonkeyPatch()
        mp.chdir(cwd)
        try:
            assert main_mod._sqlite_file(url) == db
            main_mod.ensure_sqlite_parent(url)
            assert db.parent.is_dir()
            assert not db.exists()
            _opens_and_writes(url)
        finally:
            mp.undo()

        assert db.is_file()
        assert os.listdir(cwd) == []


@_SETTINGS
@given(
    backend=st.sampled_from(
        ["postgresql", "postgresql+psycopg", "mysql", "mysql+pymysql", "oracle", "mssql"]
    ),
    name=st.from_regex(r"[a-z][a-z0-9_/]{0,15}", fullmatch=True),
)
def test_another_databases_url_names_no_local_file(backend, name):
    assert main_mod._sqlite_file(f"{backend}://user@host/{name}") is None
