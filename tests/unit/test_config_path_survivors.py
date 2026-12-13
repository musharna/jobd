"""`capabilities._config_path` over a real HOME and real files.

It answers `$JOBD_WORKER_CONFIG` when it is set (whether or not the file exists:
a named file that is missing is the loader's to report), else
`~/.config/jobd/worker.yaml` when it exists, else None. `HOME` is pointed at
`tmp_path` (`Path.home()` reads it on POSIX) and every file is real.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import jobd.worker.capabilities as caps


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("JOBD_WORKER_CONFIG", raising=False)
    return tmp_path


def default_file(home):
    return home / ".config" / "jobd" / "worker.yaml"


def write_default(home, text):
    f = default_file(home)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    return f


def test_the_default_is_used_exactly_when_it_exists(home):
    assert caps._config_path() is None
    f = write_default(home, "arch: arm64\n")
    got = caps._config_path()
    assert got == f
    assert got == Path(str(home)) / ".config" / "jobd" / "worker.yaml"


def test_a_file_beside_the_default_is_not_the_default(home):
    """Only `~/.config/jobd/worker.yaml` counts, spelled exactly: not a capitalised
    directory or file name. The control is the real name."""
    (home / ".config" / "JOBD").mkdir(parents=True)
    (home / ".config" / "JOBD" / "worker.yaml").write_text("arch: arm64\n")
    (home / ".config" / "jobd").mkdir()
    (home / ".config" / "jobd" / "WORKER.YAML").write_text("arch: arm64\n")
    (home / ".CONFIG" / "jobd").mkdir(parents=True)
    (home / ".CONFIG" / "jobd" / "worker.yaml").write_text("arch: arm64\n")
    # a case-insensitive filesystem cannot tell these apart; this suite runs on Linux
    if (home / ".config" / "jobd" / "worker.yaml").exists():
        pytest.skip("case-insensitive filesystem")
    assert caps._config_path() is None
    write_default(home, "arch: arm64\n")
    assert caps._config_path() == default_file(home)


def test_the_env_variable_wins_over_the_default_even_when_its_file_is_missing(home, monkeypatch):
    write_default(home, "arch: arm64\n")
    named = home / "elsewhere.yaml"
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(named))
    assert caps._config_path() == named
    monkeypatch.setenv("JOBD_WORKER_CONFIG", "relative/worker.yaml")
    assert caps._config_path() == Path("relative/worker.yaml")
    # set but empty is unset: the default answers
    monkeypatch.setenv("JOBD_WORKER_CONFIG", "")
    assert caps._config_path() == default_file(home)


def test_only_jobd_worker_config_names_the_file(home, monkeypatch):
    named = home / "named.yaml"
    monkeypatch.setenv("jobd_worker_config", str(named))
    assert caps._config_path() is None
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(named))
    assert caps._config_path() == named
