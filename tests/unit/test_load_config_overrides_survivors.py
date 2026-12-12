"""`capabilities._load_config_overrides` over real files and the real YAML parser.

It reads the file `_config_path` names as YAML and answers `{}` for no file, an
empty or null document, a file it cannot read, YAML it cannot parse, or bytes
that are not UTF-8. `HOME` is pointed at `tmp_path` and every file is real.
"""

from __future__ import annotations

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


def test_a_config_file_is_read_as_yaml_whole(home):
    write_default(home, "arch: arm64\nos: linux\ngpu: false\ntags: [cuda, always-on]\n")
    assert caps._load_config_overrides() == {
        "arch": "arm64",
        "os": "linux",
        "gpu": False,
        "tags": ["cuda", "always-on"],
    }


def test_the_file_the_env_variable_names_is_the_one_read(home, monkeypatch):
    write_default(home, "arch: from-default\n")
    named = home / "named.yaml"
    named.write_text("arch: from-env\n")
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(named))
    assert caps._load_config_overrides() == {"arch": "from-env"}


@pytest.mark.parametrize(
    "body",
    [
        "",
        "null\n",
        "# only a comment\n",
        "arch: [unclosed\n",
        b"\xff\xfe\x00\x01\xc3\x28",
    ],
    ids=["empty", "null", "comment-only", "malformed", "not-utf8"],
)
def test_a_file_with_nothing_usable_is_no_overrides(home, body):
    f = default_file(home)
    f.parent.mkdir(parents=True)
    if isinstance(body, bytes):
        f.write_bytes(body)
    else:
        f.write_text(body)
    assert caps._load_config_overrides() == {}
    # the control: the same file with a key in it
    f.write_text("gpu: true\n")
    assert caps._load_config_overrides() == {"gpu": True}


def test_no_file_and_an_unreadable_file_are_no_overrides(home, monkeypatch):
    assert caps._load_config_overrides() == {}
    # named but missing: an OSError from the read, not an error out of the loader
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(home / "missing.yaml"))
    assert caps._load_config_overrides() == {}
    # a directory where the file should be
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(home))
    assert caps._load_config_overrides() == {}
    # the control
    (home / "missing.yaml").write_text("os: darwin\n")
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(home / "missing.yaml"))
    assert caps._load_config_overrides() == {"os": "darwin"}
