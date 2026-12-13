"""`capabilities.detect` compared whole: arch, os, gpu and tags after every layer.

The nightly mutation run (#189) left 21 of its 64 mutants alive.
`tests/test_capabilities.py` drives it on two machine names (`x86_64`,
`aarch64`), one system (`Linux`), and reads the tags with `in`. So the
lowercasing of the machine name, the other arch aliases, an unknown or empty
machine, every other system name, the de-duplication of `$JOBD_WORKER_TAGS`,
each config key that is absent while another is present, and the `str()`/`bool()`
coercions were never observed.

Here `platform`, `_has_nvidia` and `_auto_tags` are stand-ins that answer as the
test says (the GPU probe and the host's tools are the machine's, not the
test's). `$JOBD_WORKER_TAGS` is set in the real environment and the config is a
real YAML file read by the real loader. Every test compares the whole
`Capabilities`. The last test drives the real `platform` and checks it against
`os.uname()` and `sys.platform`, which do not go through `platform`.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import pytest

import jobd.worker.capabilities as caps
from jobd.worker.capabilities import Capabilities

AUTO = ["python3", "python3.11", "cuda"]


@pytest.fixture
def host(monkeypatch, tmp_path):
    """Set the host's answers; returns a function that runs `detect()` on them.

    The config file is `tmp_path/worker.yaml`, absent unless `config` is given.
    """
    cfg = tmp_path / "worker.yaml"
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(cfg))
    monkeypatch.delenv("JOBD_WORKER_TAGS", raising=False)

    def run(machine="x86_64", system="Linux", gpu=False, auto=AUTO, env=None, config=None):
        monkeypatch.setattr(
            caps, "platform", SimpleNamespace(machine=lambda: machine, system=lambda: system)
        )
        monkeypatch.setattr(caps, "_has_nvidia", lambda: gpu)
        # a fresh list each call: detect() appends to what _auto_tags returns
        monkeypatch.setattr(caps, "_auto_tags", lambda: list(auto))
        if env is None:
            monkeypatch.delenv("JOBD_WORKER_TAGS", raising=False)
        else:
            monkeypatch.setenv("JOBD_WORKER_TAGS", env)
        if config is None:
            cfg.unlink(missing_ok=True)
        else:
            cfg.write_text(config)
        return caps.detect()

    return run


def test_the_machine_name_is_lowercased_then_mapped_to_its_arch(host):
    cases = {
        "x86_64": "x86_64",
        "X86_64": "x86_64",
        "amd64": "x86_64",
        "AMD64": "x86_64",
        "aarch64": "arm64",
        "arm64": "arm64",
        "ARM64": "arm64",
        "armv7l": "arm7",
        "arm": "arm7",
        # not in the map: passed through, lowercased
        "riscv64": "riscv64",
        "PPC64LE": "ppc64le",
        # no machine name at all
        "": "unknown",
    }
    got = {m: host(machine=m).arch for m in cases}
    assert got == cases


def test_only_linux_darwin_and_windows_are_named_any_other_system_is_unknown(host):
    cases = {
        "Linux": "linux",
        "Darwin": "darwin",
        "Windows": "windows",
        "linux": "linux",
        "FreeBSD": "unknown",
        "Java": "unknown",
        "": "unknown",
    }
    got = {s: host(system=s).os for s in cases}
    assert got == cases


def test_with_no_env_and_no_config_detect_is_the_auto_detected_host(host):
    assert host(machine="aarch64", system="Darwin", gpu=True) == Capabilities(
        arch="arm64", os="darwin", gpu=True, tags=AUTO
    )
    assert host(gpu=False, auto=[]) == Capabilities(arch="x86_64", os="linux", gpu=False, tags=[])


def test_env_tags_are_appended_once_each_after_the_auto_tags(host):
    """A tag already auto-detected, or named twice, is not added again."""
    got = host(env="cuda, gpu-box ,gpu-box,python3,always-on")
    assert got == Capabilities(
        arch="x86_64",
        os="linux",
        gpu=False,
        tags=[*AUTO, "gpu-box", "always-on"],
    )


def test_every_config_key_replaces_its_detected_value(host):
    """`tags` replaces the whole list (env tags included); each value is coerced:
    `str()` for arch, os and each tag, `bool()` for gpu."""
    got = host(
        gpu=False,
        env="from-env",
        config="arch: arm7\nos: plan9\ngpu: 1\ntags: [cuda-24gb, 8, true]\n",
    )
    assert got == Capabilities(arch="arm7", os="plan9", gpu=True, tags=["cuda-24gb", "8", "True"])
    got = host(gpu=True, config="arch: 64\nos: linux\ngpu: 0\ntags: []\n")
    assert got == Capabilities(arch="64", os="linux", gpu=False, tags=[])


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ("arch: arm64\n", Capabilities("arm64", "linux", True, [*AUTO, "from-env"])),
        ("os: darwin\n", Capabilities("x86_64", "darwin", True, [*AUTO, "from-env"])),
        ("gpu: false\n", Capabilities("x86_64", "linux", False, [*AUTO, "from-env"])),
        ("tags: [only]\n", Capabilities("x86_64", "linux", True, ["only"])),
        # a key spelled otherwise is not that key
        ("ARCH: arm64\nOS: darwin\nGPU: false\nTAGS: [x]\n", None),
        # tags that are not a list are ignored, not iterated
        ("tags: cuda\n", None),
        ("tags: {a: 1}\n", None),
        # a document that is not a mapping is no overrides
        ("- arch: arm64\n", None),
        ("just a string\n", None),
    ],
    ids=["arch", "os", "gpu", "tags", "uppercase-keys", "tags-str", "tags-map", "list", "str"],
)
def test_each_config_key_alone_leaves_the_others_detected(host, config, expected):
    """None as expected means: exactly what detection alone gives, the control."""
    detected = Capabilities("x86_64", "linux", True, [*AUTO, "from-env"])
    got = host(gpu=True, env="from-env", config=config)
    assert got == (detected if expected is None else expected)


def test_real_platform_names_this_host(monkeypatch, tmp_path):
    """No stand-in for `platform`: arch and os come from the real interpreter and
    are checked against `os.uname()` and `sys.platform`. The GPU probe and the
    tools stay stand-ins (they are the machine's, not the test's)."""
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(tmp_path / "absent.yaml"))
    monkeypatch.delenv("JOBD_WORKER_TAGS", raising=False)
    monkeypatch.setattr(caps, "_has_nvidia", lambda: False)
    monkeypatch.setattr(caps, "_auto_tags", lambda: ["probe"])
    expected_os = {"linux": "linux", "darwin": "darwin", "win32": "windows"}.get(
        sys.platform, "unknown"
    )
    machine = os.uname().machine.lower() if hasattr(os, "uname") else ""
    expected_arch = {
        "x86_64": "x86_64",
        "amd64": "x86_64",
        "aarch64": "arm64",
        "arm64": "arm64",
        "armv7l": "arm7",
        "arm": "arm7",
    }.get(machine, machine or "unknown")
    assert caps.detect() == Capabilities(
        arch=expected_arch, os=expected_os, gpu=False, tags=["probe"]
    )
