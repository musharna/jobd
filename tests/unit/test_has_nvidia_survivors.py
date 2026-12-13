"""`capabilities._has_nvidia` asked in a world a test lays out: which probe answers, in what order.

The nightly mutation run (#189) left 8 of the 14 mutants of `_has_nvidia` alive.
`tests/test_capabilities.py` reaches it through two tests only: the WSL stub path
(with `pathlib.Path.exists` patched for every path in the process) and the pynvml
fallback with every path absent. So the name `which` is asked for, the `/proc`
driver file, a `which` hit, a `/proc` hit, and the False when nothing answers
were never observed.

Each probe here is a stand-in that records the question and gives the answer the
test chose: `which`, every `Path(...)` built in the module and its `exists()`,
and the `pynvml` module itself. Each test compares the answer and the whole
sequence of questions, so a probe asked under another name or skipped shows. The
last test drives the real `shutil.which` over a PATH of a stub executable, and
the real import machinery for a missing `pynvml`.

Nothing here starts a process or touches NVML: `pynvml` is always a stand-in or
absent.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

import jobd.worker.capabilities as caps

WSL_STUB = "/usr/lib/wsl/lib/nvidia-smi"
PROC_DRIVER = "/proc/driver/nvidia/version"


def run_has_nvidia(monkeypatch, *, on_path=False, present=(), proc_raises=False, nvml="ok"):
    """Run `_has_nvidia` on a host that answers as told.

    `on_path`: `which("nvidia-smi")` finds it. `present`: the paths that exist.
    `proc_raises`: `exists()` on the `/proc` driver file raises OSError.
    `nvml`: "ok" (init succeeds), "fail" (init raises), or "absent" (no module).
    Returns the answer and every question asked, in order.
    """
    asked: list[tuple] = []

    def which(name):
        asked.append(("which", name))
        return "/stub/bin/nvidia-smi" if on_path and name == "nvidia-smi" else None

    class FakePath:
        def __init__(self, p):
            self.p = p

        def exists(self):
            asked.append(("exists", self.p))
            if proc_raises and self.p == PROC_DRIVER:
                raise PermissionError(13, "Permission denied", self.p)
            return self.p in present

    def nvml_init():
        asked.append(("nvmlInit",))
        if nvml == "fail":
            raise RuntimeError("NVML Shared Library Not Found")

    def nvml_shutdown():
        asked.append(("nvmlShutdown",))

    monkeypatch.setattr(caps, "shutil", SimpleNamespace(which=which))
    monkeypatch.setattr(caps, "Path", FakePath)
    if nvml == "absent":
        # None in sys.modules makes `import pynvml` raise ImportError.
        monkeypatch.setitem(sys.modules, "pynvml", None)
    else:
        fake = SimpleNamespace(nvmlInit=nvml_init, nvmlShutdown=nvml_shutdown)
        monkeypatch.setitem(sys.modules, "pynvml", fake)
    return caps._has_nvidia(), asked


WHICH = ("which", "nvidia-smi")
WSL = ("exists", WSL_STUB)
PROC = ("exists", PROC_DRIVER)
NVML = [("nvmlInit",), ("nvmlShutdown",)]


def test_nvidia_smi_on_the_path_is_enough_and_nothing_else_is_asked(monkeypatch):
    assert run_has_nvidia(monkeypatch, on_path=True) == (True, [WHICH])
    # the control: off the PATH, the next probe is asked
    got, asked = run_has_nvidia(monkeypatch, on_path=False, present={WSL_STUB})
    assert (got, asked) == (True, [WHICH, WSL])


def test_the_wsl_stub_is_enough_and_the_driver_file_is_not_asked(monkeypatch):
    assert run_has_nvidia(monkeypatch, present={WSL_STUB}) == (True, [WHICH, WSL])
    # the stub is looked for at its exact path, not a variant of it
    got, asked = run_has_nvidia(monkeypatch, present={WSL_STUB.upper()}, nvml="absent")
    assert (got, asked) == (False, [WHICH, WSL, PROC])


def test_the_proc_driver_file_is_enough_and_nvml_is_not_touched(monkeypatch):
    assert run_has_nvidia(monkeypatch, present={PROC_DRIVER}) == (True, [WHICH, WSL, PROC])
    got, asked = run_has_nvidia(monkeypatch, present={PROC_DRIVER.upper()}, nvml="absent")
    assert (got, asked) == (False, [WHICH, WSL, PROC])


def test_an_unreadable_proc_falls_through_to_nvml(monkeypatch):
    """An OSError from the `/proc` check is not an answer: NVML is asked next."""
    got, asked = run_has_nvidia(monkeypatch, proc_raises=True, nvml="ok")
    assert (got, asked) == (True, [WHICH, WSL, PROC, *NVML])
    got, asked = run_has_nvidia(monkeypatch, proc_raises=True, nvml="fail")
    assert (got, asked) == (False, [WHICH, WSL, PROC, ("nvmlInit",)])


@pytest.mark.parametrize(
    ("nvml", "expected"),
    [
        ("ok", (True, [WHICH, WSL, PROC, *NVML])),
        ("fail", (False, [WHICH, WSL, PROC, ("nvmlInit",)])),
        ("absent", (False, [WHICH, WSL, PROC])),
    ],
)
def test_with_no_file_signal_nvml_decides(monkeypatch, nvml, expected):
    """An init that succeeds is shut down again and is a GPU; one that raises, or
    no `pynvml` to import, is no GPU."""
    assert run_has_nvidia(monkeypatch, nvml=nvml) == expected


def test_real_which_over_a_path_of_one_stub_executable(monkeypatch, tmp_path):
    """No stand-in for `which`: the real `shutil.which` over a PATH holding only
    what this test put there. Before the stub exists, the real import machinery
    is asked for a `pynvml` that is not there, and the answer is False; after,
    `which` answers and no path or module is consulted."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    monkeypatch.setenv("PATH", str(bindir))
    looked_at: list[str] = []

    class FakePath:
        def __init__(self, p):
            self.p = p

        def exists(self):
            looked_at.append(self.p)
            return False

    monkeypatch.setattr(caps, "Path", FakePath)
    monkeypatch.setitem(sys.modules, "pynvml", None)

    before = caps._has_nvidia()
    assert (before, looked_at) == (False, [WSL_STUB, PROC_DRIVER])

    stub = bindir / "nvidia-smi"
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)
    looked_at.clear()
    after = caps._has_nvidia()
    assert (after, looked_at) == (True, [])
