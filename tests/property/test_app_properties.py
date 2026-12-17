"""Property tests for `jobd.app`'s invariants.

- `_state_dir_for`: a non-blank `$JOBD_STATE_DIR` always wins, stripped;
  otherwise the result is the directory of a file-backed `sqlite:///` database,
  or else the logs dir, and never the working directory spelled `""` or `"."`.
- The pool knobs: every whole number, however padded, sizes the pool; every
  other non-blank value is refused naming its variable, before any engine.
- The database refusal: `build_app` refuses a SQLite URL exactly when its
  connections do not share one database, and serves the ones that do.

The oracle for the last is the URL's construction (which family it was drawn
from), not anything `build_app` computes.
"""

from __future__ import annotations

import string
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import jobd.app as app_mod
from jobd.app import _state_dir_for, build_app

PROPS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
SLOW_PROPS = settings(
    max_examples=20,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)

LOGS = Path("/srv/jobd/logs")

# One path segment: any text a file name can hold, minus the separator and NUL,
# and minus the names `pathlib` folds away.
segment = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="/\x00?#"),
    min_size=1,
    max_size=12,
).filter(lambda s: s not in (".", "..") and ":memory:" not in s)


# -- _state_dir_for --------------------------------------------------------------


@PROPS
@given(
    state_dir=segment,
    pad=st.sampled_from(["", " ", "\t", " \n"]),
    db_url=st.one_of(
        st.builds(lambda d, f: f"sqlite:////{d}/{f}", segment, segment),
        st.just("postgresql://u@h/jobd"),
        st.just("sqlite:///jobd.db"),
    ),
)
def test_a_non_blank_JOBD_STATE_DIR_always_wins(monkeypatch, state_dir, pad, db_url):
    monkeypatch.setenv("JOBD_STATE_DIR", f"{pad}/{state_dir}{pad}")
    got = _state_dir_for(db_url, LOGS)
    # str.strip() takes more than these pads off a segment that starts or ends
    # in whitespace of its own: the contract is the stripped value.
    assert got == Path(f"/{state_dir}".strip())


@PROPS
@given(dirs=st.lists(segment, min_size=1, max_size=4), name=segment, absolute=st.booleans())
def test_a_file_database_keeps_state_in_its_own_directory(monkeypatch, dirs, name, absolute):
    monkeypatch.delenv("JOBD_STATE_DIR", raising=False)
    rel = "/".join([*dirs, name])
    db_url = f"sqlite:///{'/' if absolute else ''}{rel}"
    got = _state_dir_for(db_url, LOGS)
    assert got == Path(("/" if absolute else "") + "/".join(dirs))
    assert str(got) not in ("", ".")


@PROPS
@given(name=segment, query=st.sampled_from(["", "?timeout=30"]))
def test_a_database_in_the_working_directory_keeps_state_in_the_logs_dir(monkeypatch, name, query):
    monkeypatch.delenv("JOBD_STATE_DIR", raising=False)
    for db_url in (f"sqlite:///{name}{query}", f"sqlite:///./{name}{query}"):
        assert _state_dir_for(db_url, LOGS) == LOGS


@PROPS
@given(
    db_url=st.builds(
        lambda scheme, rest: f"{scheme}://{rest}",
        st.sampled_from(["postgresql", "postgresql+psycopg", "mysql", "sqlite"]),
        st.text(alphabet=string.ascii_letters + string.digits + "@:.", max_size=20),
    )
)
def test_a_url_that_is_not_a_sqlite_file_keeps_state_in_the_logs_dir(monkeypatch, db_url):
    """`sqlite://` plus anything not starting with `/` names no file."""
    monkeypatch.delenv("JOBD_STATE_DIR", raising=False)
    assert _state_dir_for(db_url, LOGS) == LOGS


# -- the pool knobs ----------------------------------------------------------------


class _EngineReached(Exception):
    pass


@pytest.fixture
def pool_kwargs(monkeypatch, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml):
    """Call build_app up to its create_engine; return the pool arguments it chose."""
    for var in ("JOBD_DB_POOL_SIZE", "JOBD_DB_MAX_OVERFLOW"):
        monkeypatch.delenv(var, raising=False)
    seen: list[dict] = []

    def fake_create_engine(_url, **kwargs):
        seen.append(kwargs)
        raise _EngineReached

    monkeypatch.setattr(app_mod, "create_engine", fake_create_engine)

    def run(tmp: Path) -> dict | None:
        seen.clear()
        try:
            build_app(
                db_url=f"sqlite:///{tmp}/jobd.db",
                projects_path=sample_projects_yaml,
                profiles_path=sample_profiles_yaml,
                classifier_path=sample_classifier_yaml,
                logs_path=tmp / "logs",
            )
        except _EngineReached:
            [kwargs] = seen
            return {k: kwargs[k] for k in ("pool_size", "max_overflow")}
        raise AssertionError("build_app got past create_engine")  # pragma: no cover

    return run


@PROPS
@given(
    var=st.sampled_from(["JOBD_DB_POOL_SIZE", "JOBD_DB_MAX_OVERFLOW"]),
    n=st.integers(min_value=-(10**6), max_value=10**6),
    pad=st.sampled_from(["", " ", "\t", "  \n"]),
)
def test_every_whole_number_sizes_the_pool(monkeypatch, tmp_path, pool_kwargs, var, n, pad):
    other = "JOBD_DB_MAX_OVERFLOW" if var == "JOBD_DB_POOL_SIZE" else "JOBD_DB_POOL_SIZE"
    # monkeypatch is per test, not per example: an earlier example's value stays.
    monkeypatch.delenv(other, raising=False)
    monkeypatch.setenv(var, f"{pad}{n}{pad}")
    got = pool_kwargs(tmp_path)
    key = {"JOBD_DB_POOL_SIZE": "pool_size", "JOBD_DB_MAX_OVERFLOW": "max_overflow"}
    assert got[key[var]] == n
    assert got[key[other]] == {"pool_size": 20, "max_overflow": 60}[key[other]]


def _not_an_int(s: str) -> bool:
    try:
        int(s)
    except ValueError:
        return True
    return False


@PROPS
@given(
    var=st.sampled_from(["JOBD_DB_POOL_SIZE", "JOBD_DB_MAX_OVERFLOW"]),
    value=st.text(
        alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"),
        min_size=1,
        max_size=10,
    ).filter(lambda s: s.strip() and _not_an_int(s.strip())),
)
@example(var="JOBD_DB_POOL_SIZE", value="20.0")
@example(var="JOBD_DB_MAX_OVERFLOW", value="4k")
def test_anything_else_is_refused_by_name_before_the_engine(
    monkeypatch, tmp_path, pool_kwargs, var, value
):
    for v in ("JOBD_DB_POOL_SIZE", "JOBD_DB_MAX_OVERFLOW"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv(var, value)
    with pytest.raises(ValueError) as refused:
        pool_kwargs(tmp_path)
    assert str(refused.value).startswith(f"{var}={value.strip()!r} is not a whole number")
    # Positive control: blank is the default, in the same environment otherwise.
    monkeypatch.setenv(var, " ")
    assert pool_kwargs(tmp_path) == {"pool_size": 20, "max_overflow": 60}


# -- the database refusal -------------------------------------------------------


def _shared(tmp: Path, name: str, form: str) -> str:
    return {
        "plain": f"sqlite:///{tmp}/{name}.db",
        "uri": f"sqlite:///file:{tmp}/{name}.db?uri=true",
        "uri+opts": f"sqlite:///file:{tmp}/{name}.db?cache=private&uri=true",
        # memdb shares one in-memory database in-process under a name that
        # starts with "/"; the tmp dir's name keeps it unique per example.
        "memdb-shared": f"sqlite:///file:/{tmp.name}-{name}?vfs=memdb&uri=true",
    }[form]


def _private(name: str, form: str) -> str:
    return {
        "memory": "sqlite:///:memory:",
        "bare": "sqlite://",
        "mode=memory": f"sqlite:///file:{name}?mode=memory&uri=true",
        "uri-memory": "sqlite:///file::memory:?uri=true",
        "uri-empty": "sqlite:///file:?uri=true",
        # ...and under any other name, each connection gets its own.
        "memdb-private": f"sqlite:///file:{name}?vfs=memdb&uri=true",
    }[form]


ascii_name = st.text(alphabet=string.ascii_lowercase + string.digits, min_size=1, max_size=8)


@SLOW_PROPS
@given(
    shared=st.booleans(),
    name=ascii_name,
    shared_form=st.sampled_from(["plain", "uri", "uri+opts", "memdb-shared"]),
    private_form=st.sampled_from(
        ["memory", "bare", "mode=memory", "uri-memory", "uri-empty", "memdb-private"]
    ),
)
def test_a_sqlite_url_is_refused_exactly_when_its_connections_do_not_share_it(
    monkeypatch,
    tmp_path_factory,
    sample_projects_yaml,
    sample_profiles_yaml,
    sample_classifier_yaml,
    shared,
    name,
    shared_form,
    private_form,
):
    monkeypatch.setattr(app_mod, "sweep_once", lambda *_a: None)
    for var in ("JOBD_DB_POOL_SIZE", "JOBD_DB_MAX_OVERFLOW", "JOBD_STATE_DIR"):
        monkeypatch.delenv(var, raising=False)
    tmp = tmp_path_factory.mktemp("db")
    db_url = _shared(tmp, name, shared_form) if shared else _private(name, private_form)

    def build():
        return build_app(
            db_url=db_url,
            projects_path=sample_projects_yaml,
            profiles_path=sample_profiles_yaml,
            classifier_path=sample_classifier_yaml,
            logs_path=tmp / "logs",
        )

    if not shared:
        with pytest.raises(ValueError, match="jobd cannot keep its jobs in"):
            build()
        return
    app = build()
    try:
        if shared_form != "memdb-shared":
            assert (tmp / f"{name}.db").is_file()
        engine = app.state.engine
        from sqlalchemy import inspect

        with engine.connect() as a, engine.connect() as b:
            assert inspect(a).has_table("jobs") and inspect(b).has_table("jobs")
    finally:
        app.state.engine.dispose()
