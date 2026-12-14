"""Where `_state_dir_for` puts mutable broker state, for every input it reads.

The nightly mutation run (#189) left 4 mutants of `jobd.app._state_dir_for`
alive, all on `$JOBD_STATE_DIR`: every test unsets it (or never sets it), so
the variable's name, the strip and the path it becomes could all change unseen.
Each test here compares the exact `Path` returned.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jobd.app import _state_dir_for

LOGS = Path("/srv/jobd/logs")


@pytest.fixture(autouse=True)
def _no_state_dir(monkeypatch):
    monkeypatch.delenv("JOBD_STATE_DIR", raising=False)


def test_JOBD_STATE_DIR_wins_over_the_database_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("JOBD_STATE_DIR", f"  {tmp_path}/state \n")
    assert _state_dir_for("sqlite:////var/lib/jobd/jobd.db", LOGS) == tmp_path / "state"
    # Positive control: unset, the same database's directory is used.
    monkeypatch.delenv("JOBD_STATE_DIR")
    assert _state_dir_for("sqlite:////var/lib/jobd/jobd.db", LOGS) == Path("/var/lib/jobd")


def test_a_blank_JOBD_STATE_DIR_is_unset(monkeypatch):
    monkeypatch.setenv("JOBD_STATE_DIR", "   ")
    assert _state_dir_for("sqlite:////var/lib/jobd/jobd.db", LOGS) == Path("/var/lib/jobd")
    monkeypatch.setenv("JOBD_STATE_DIR", "")
    assert _state_dir_for("postgresql://h/db", LOGS) == LOGS


def test_the_variable_is_read_by_its_exact_upper_case_name(monkeypatch):
    monkeypatch.setenv("jobd_state_dir", "/lower")
    assert _state_dir_for("postgresql://h/db", LOGS) == LOGS
    monkeypatch.setenv("JOBD_STATE_DIR", "/upper")
    assert _state_dir_for("postgresql://h/db", LOGS) == Path("/upper")


@pytest.mark.parametrize(
    ("db_url", "expected"),
    [
        ("sqlite:////data/jobd.db", Path("/data")),
        ("sqlite:///rel/dir/jobd.db", Path("rel/dir")),
        ("sqlite:///jobd.db", LOGS),  # the working directory: no dir of its own
        ("sqlite:///./jobd.db", LOGS),
        ("sqlite:///:memory:", LOGS),
        # ":memory:" anywhere in the URL counts as no file, even under a directory;
        # SQLite's own name for it is lower case, so ":MEMORY:" is a file.
        ("sqlite:////data/:memory:", LOGS),
        ("sqlite:////data/:MEMORY:", Path("/data")),
        ("sqlite://", LOGS),
        ("postgresql://u@h/jobd", LOGS),
    ],
)
def test_without_the_variable_a_file_databases_directory_else_the_logs_dir(db_url, expected):
    assert _state_dir_for(db_url, LOGS) == expected
