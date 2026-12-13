"""`capabilities._wsl` over a `/proc/version` the test writes.

The nightly mutation run (#189) left all 8 mutants of `_wsl` alive: every test
replaced the whole function with True or False. So the file it reads, the
case-folding that lets WSL1's `Microsoft` and WSL2's `microsoft` both count, and
the False for an unreadable file were never observed.

`Path` in the module is replaced by one that sends the path `_wsl` asks for to a
real file under `tmp_path` and records the path, so the real `read_text` runs on
real bytes and the path asked for is on the record.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import jobd.worker.capabilities as caps

# Real kernel strings, as each flavour of host prints them.
WSL2 = (
    "Linux version 5.15.153.1-microsoft-standard-WSL2 (root@941d701f84f1) "
    "(gcc (GCC) 11.2.0) #1 SMP Fri Mar 29 23:14:13 UTC 2024\n"
)
WSL1 = "Linux version 4.4.0-19041-Microsoft (Microsoft@Microsoft.com) (gcc version 5.4.0 (GCC) )\n"
NATIVE = "Linux version 6.8.0-49-generic (buildd@lcy02-amd64-103) (gcc 13.2.0) #49-Ubuntu SMP\n"


def with_proc_version(monkeypatch, tmp_path, text):
    """Point `/proc/version` at a real file holding `text` (None: no such file)."""
    asked: list = []
    real = tmp_path / "version"
    if text is not None:
        real.write_text(text)

    def fake_path(p):
        asked.append(p)
        return real if p == "/proc/version" else Path(tmp_path / "elsewhere")

    monkeypatch.setattr(caps, "Path", fake_path)
    return asked


@pytest.mark.parametrize(
    ("text", "expected"),
    [(WSL2, True), (WSL1, True), (NATIVE, False), ("", False)],
    ids=["wsl2-lowercase", "wsl1-capitalised", "native-linux", "empty"],
)
def test_wsl_is_microsoft_in_proc_version_in_any_case(monkeypatch, tmp_path, text, expected):
    asked = with_proc_version(monkeypatch, tmp_path, text)
    assert caps._wsl() is expected
    assert asked == ["/proc/version"]


def test_an_unreadable_proc_version_is_not_wsl(monkeypatch, tmp_path):
    """No file to read is an OSError, and that is False, not an error. The control:
    the same path, once the file exists, is read and answers."""
    asked = with_proc_version(monkeypatch, tmp_path, None)
    assert caps._wsl() is False
    assert asked == ["/proc/version"]
    (tmp_path / "version").write_text(WSL2)
    assert caps._wsl() is True
