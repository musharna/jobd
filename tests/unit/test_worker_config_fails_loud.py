"""A worker.yaml that cannot be used stops capability detection with its reason.

`capabilities._load_config_overrides` answered `{}` for a named file that was
missing, a file it could not read or decode, YAML it could not parse, and (via
`detect`) a document that was not a mapping or a `tags:` that was not a list.
Every key in such a file was dropped without a word, `gpu: false` included, so
a host held off GPU work went on advertising its GPU. A quoted `gpu: "false"`
went the other way: `bool("false")` is True.

Each test here writes a real file, reads it with the real loader through the
real `detect`, and ends with the control: the same path holding a valid file,
whose overrides land.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import jobd.worker.capabilities as caps
from jobd.worker.capabilities import Capabilities, WorkerConfigError

DETECTED = Capabilities(arch="x86_64", os="linux", gpu=True, tags=["cuda"])
VALID = "arch: arm64\ngpu: false\ntags: [held-off-gpu]\n"
FROM_VALID = Capabilities(arch="arm64", os="linux", gpu=False, tags=["held-off-gpu"])


@pytest.fixture
def host(monkeypatch, tmp_path):
    """A GPU host whose HOME is empty; returns tmp_path."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("JOBD_WORKER_CONFIG", raising=False)
    monkeypatch.delenv("JOBD_WORKER_TAGS", raising=False)
    monkeypatch.setattr(
        caps, "platform", SimpleNamespace(machine=lambda: "x86_64", system=lambda: "Linux")
    )
    monkeypatch.setattr(caps, "_has_nvidia", lambda: True)
    monkeypatch.setattr(caps, "_auto_tags", lambda: ["cuda"])
    return tmp_path


def _refused(path, *needles: str) -> str:
    with pytest.raises(WorkerConfigError) as info:
        caps.detect()
    msg = str(info.value)
    assert repr(str(path)) in msg, msg
    for needle in needles:
        assert needle in msg, msg
    return msg


@pytest.mark.parametrize(
    ("body", "needles"),
    [
        ("gpu: false\ntags: [a, b\n", ("cannot be read", "ParserError")),
        (b"gpu: false\n\xff\xfe\n", ("cannot be read", "UnicodeDecodeError")),
        ("- gpu: false\n", ("must be a mapping", "got a list")),
        ("just a string\n", ("must be a mapping", "got a str", "'just a string'")),
        ("tags: cuda\n", ("tags must be a list", "got 'cuda'")),
        ("tags: {cuda: 1}\n", ("tags must be a list", "got {'cuda': 1}")),
        ('gpu: "false"\n', ("gpu must be true or false", "got 'false'")),
        ("gpu: off-please\n", ("gpu must be true or false", "got 'off-please'")),
    ],
    ids=[
        "malformed",
        "not-utf8",
        "list",
        "str",
        "tags-str",
        "tags-map",
        "gpu-quoted",
        "gpu-word",
    ],
)
def test_an_unusable_named_file_is_refused_naming_it_then_a_valid_one_lands(
    host, monkeypatch, body, needles
):
    cfg = host / "worker.yaml"
    if isinstance(body, bytes):
        cfg.write_bytes(body)
    else:
        cfg.write_text(body)
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(cfg))
    msg = _refused(cfg, *needles)
    assert "(JOBD_WORKER_CONFIG)" in msg or "cannot be read" not in msg

    cfg.write_text(VALID)
    assert caps.detect() == FROM_VALID


def test_the_default_file_is_held_to_the_same_rules(host):
    cfg = host / "home" / ".config" / "jobd" / "worker.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("gpu: false\ntags: [a, b\n")
    _refused(cfg, "(default path) cannot be read", "ParserError")

    cfg.write_text(VALID)
    assert caps.detect() == FROM_VALID


def test_a_named_file_that_is_missing_or_a_directory_is_refused(host, monkeypatch):
    missing = host / "typo-worker.yaml"
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(missing))
    _refused(missing, "(JOBD_WORKER_CONFIG) cannot be read", "FileNotFoundError")

    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(host))
    _refused(host, "(JOBD_WORKER_CONFIG) cannot be read", "IsADirectoryError")

    missing.write_text(VALID)
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(missing))
    assert caps.detect() == FROM_VALID


def test_no_file_and_an_empty_file_are_still_no_overrides(host, monkeypatch):
    """The two cases that are not errors: nothing configured."""
    assert caps.detect() == DETECTED  # no default file, nothing named
    cfg = host / "worker.yaml"
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(cfg))
    for body in ("", "null\n", "# only a comment\n"):
        cfg.write_text(body)
        assert caps.detect() == DETECTED, body
    cfg.write_text("gpu: 0\n")  # an integer 0/1 is still read as the bool it was
    assert caps.detect() == Capabilities("x86_64", "linux", False, ["cuda"])
