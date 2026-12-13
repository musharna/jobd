"""`jobd.main.ensure_sqlite_parent`: which directory it creates, when it creates
none, and the exact error when it cannot.

The nightly mutation run (#189) left 11 of this function's mutants alive. The
tests in tests/test_configless_boot.py check that a nested directory appears,
that three in-memory or non-SQLite URLs "must not raise", and that the error
names two keywords, so nothing saw:

- the query split on whitespace, on `XX?XX`, or from the right: the existing
  query-string test has no `/` in its query, so the parent comes out the same;
- `exist_ok` turned off: every test's directory was new, never already there;
- `:memory:` (or an empty path) not returning early: the function then runs
  `Path(":memory:").parent.mkdir()`, which is `.` and already exists, so
  nothing on disk changes and "must not raise" still holds.

Here the directory created is compared with the one SQLAlchemy itself reads
from the URL (`make_url(url).database`) and every entry under the test's
directory is listed; a URL with no local file must make no `mkdir` call at
all, beside a file URL that makes exactly one; and the refusal is compared
whole. SQLite then opens the database in the created directory, so the check
ends at the real driver rather than at our belief about it.

Two mutants stay alive because nothing can tell them apart from the original:
`.split("?")` with no limit and `.split("?", 2)`; only the first piece, `[0]`,
is read, and it is the same whatever the limit.
"""

from __future__ import annotations

import pathlib
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from jobd.main import ensure_sqlite_parent


def _tree(root: Path) -> set[str]:
    """Every entry under `root`, as POSIX paths relative to it."""
    return {p.relative_to(root).as_posix() for p in root.rglob("*")}


@pytest.fixture
def mkdirs(monkeypatch) -> list[Path]:
    """Every Path.mkdir call made while the test runs; the real mkdir still runs."""
    calls: list[Path] = []
    real = pathlib.Path.mkdir

    def spy(self, *args, **kwargs):
        calls.append(Path(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "mkdir", spy)
    return calls


def _opens(url: str) -> int:
    """Open the database the way the broker does and run one query."""
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            return conn.execute(text("select 1")).scalar_one()
    finally:
        engine.dispose()


@pytest.mark.parametrize(
    "query",
    [
        "",
        "?check_same_thread=false",
        # A `/` in a query value: the path is everything before the FIRST `?`.
        "?vfs=unix-none&x=a/b",
        "?a=x/y?b=1",
    ],
)
def test_it_creates_exactly_the_directory_sqlalchemy_reads_from_the_url(tmp_path, mkdirs, query):
    url = f"sqlite:///{tmp_path}/a/b/jobd.db{query}"
    assert Path(make_url(url).database).parent == tmp_path / "a" / "b"

    ensure_sqlite_parent(url)

    assert mkdirs[0] == tmp_path / "a" / "b"
    assert _tree(tmp_path) == {"a", "a/b"}
    assert _opens(f"sqlite:///{tmp_path}/a/b/jobd.db") == 1


def test_a_directory_that_already_exists_is_kept_as_it_is(tmp_path):
    existing = tmp_path / "data"
    existing.mkdir()
    (existing / "jobd.db").write_bytes(b"")
    (existing / "keep.txt").write_text("untouched")

    ensure_sqlite_parent(f"sqlite:///{existing}/jobd.db")
    ensure_sqlite_parent(f"sqlite:///{existing}/jobd.db")  # and again: still fine

    assert _tree(tmp_path) == {"data", "data/jobd.db", "data/keep.txt"}
    assert (existing / "keep.txt").read_text() == "untouched"
    assert _opens(f"sqlite:///{existing}/jobd.db") == 1


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://host/db",
        "postgresql://user@host/jobd?sslmode=require",
        "sqlite://",
        "sqlite:///",
        "sqlite:///:memory:",
        "sqlite:///:memory:?cache=shared",
    ],
)
def test_a_url_with_no_local_file_makes_no_directory_at_all(tmp_path, monkeypatch, mkdirs, url):
    monkeypatch.chdir(tmp_path)
    ensure_sqlite_parent(url)
    assert mkdirs == []
    assert _tree(tmp_path) == set()

    # Positive control, same spy, same directory: a file URL makes one mkdir.
    ensure_sqlite_parent("sqlite:///rel/jobd.db")
    assert mkdirs == [Path("rel")]
    assert _tree(tmp_path) == {"rel"}


def test_it_refuses_with_the_path_the_reason_and_the_way_out(tmp_path):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("i am a file")

    with pytest.raises(SystemExit) as exc:
        ensure_sqlite_parent(f"sqlite:///{blocker}/sub/jobd.db?mode=rwc")

    assert exc.value.code == (
        f"jobd: cannot create the database directory {blocker}/sub (Not a directory).\n"
        "  Set JOBD_DB_URL to a writable location, e.g.\n"
        "    JOBD_DB_URL=sqlite:///$HOME/.local/share/jobd/jobd.db jobd"
    )
    assert isinstance(exc.value.__cause__, NotADirectoryError)
    assert _tree(tmp_path) == {"not-a-dir"}

    # Positive control: the same function, one directory over, succeeds.
    ensure_sqlite_parent(f"sqlite:///{tmp_path}/ok/sub/jobd.db?mode=rwc")
    assert _tree(tmp_path) == {"not-a-dir", "ok", "ok/sub"}
