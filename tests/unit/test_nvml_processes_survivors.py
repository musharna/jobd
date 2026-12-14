"""What `_nvml_processes` and `_nvidia_dev_nodes` return and log, input by input.

The nightly mutation run left every mutant of both functions with no test: each
test of the probe replaces them whole. So the device loop, the bytes-to-MiB
conversion, a process with no memory reading, all three log lines and the glob
pattern could all change unseen.

`pynvml` is replaced in `sys.modules` by a stand-in that records every call, so
no GPU is touched. `_nvidia_dev_nodes` is also run for real once, against this
host's /dev.
"""

from __future__ import annotations

import glob as real_glob
import logging
import sys
from types import SimpleNamespace

import pytest

from jobd import gpu_holder_probe

LOGGER = "jobd.gpu_holder_probe"
MIB = 1024 * 1024


class _FakeNvml:
    """A pynvml stand-in: `devices[i]` is device i's process list, or an exception."""

    def __init__(self, devices, *, init_error=None, count_error=None):
        self.devices = devices
        self.init_error = init_error
        self.count_error = count_error
        self.calls = []

    def nvmlInit(self):
        self.calls.append(("init",))
        if self.init_error:
            raise self.init_error

    def nvmlDeviceGetCount(self):
        self.calls.append(("count",))
        if self.count_error:
            raise self.count_error
        return len(self.devices)

    def nvmlDeviceGetHandleByIndex(self, i):
        self.calls.append(("handle", i))
        if isinstance(self.devices[i], Exception):
            raise self.devices[i]
        return f"handle-{i}"

    def nvmlDeviceGetComputeRunningProcesses(self, handle):
        self.calls.append(("procs", handle))
        return self.devices[int(handle.rsplit("-", 1)[1])]


def _proc(pid, used):
    return SimpleNamespace(pid=pid, usedGpuMemory=used)


def _logged(caplog):
    return [(r.levelname, r.getMessage()) for r in caplog.records if r.name == LOGGER]


@pytest.fixture
def nvml(monkeypatch):
    def _install(fake):
        monkeypatch.setitem(sys.modules, "pynvml", fake)
        return fake

    return _install


def test_each_process_on_each_device_in_whole_mib(nvml, caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    fake = nvml(
        _FakeNvml(
            [
                [_proc(101, 3 * MIB + MIB - 1), _proc("102", 2048 * MIB)],
                [_proc(201, 1)],
            ]
        )
    )
    assert gpu_holder_probe._nvml_processes() == [(101, 0, 3), (102, 0, 2048), (201, 1, 0)]
    assert fake.calls == [
        ("init",),
        ("count",),
        ("handle", 0),
        ("procs", "handle-0"),
        ("handle", 1),
        ("procs", "handle-1"),
    ]
    assert _logged(caplog) == []


def test_a_process_without_a_memory_reading_holds_zero(nvml):
    # pynvml reports None for a process whose memory NVML could not read ([N/A]).
    nvml(_FakeNvml([[_proc(7, None), _proc(8, 0), _proc(9, MIB)]]))
    assert gpu_holder_probe._nvml_processes() == [(7, 0, 0), (8, 0, 0), (9, 0, 1)]


def test_a_reading_past_float_precision_is_still_floored_exactly(nvml):
    # usedGpuMemory is a C unsigned long long; float division would round this up.
    used = 2**60 + MIB - 1
    nvml(_FakeNvml([[_proc(5, used)]]))
    assert gpu_holder_probe._nvml_processes() == [(5, 0, 2**40)]


def test_a_device_that_fails_is_logged_and_the_next_one_still_read(nvml, caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    nvml(_FakeNvml([RuntimeError("gpu fell off the bus"), [_proc(42, 10 * MIB)]]))
    assert gpu_holder_probe._nvml_processes() == [(42, 1, 10)]
    assert _logged(caplog) == [
        ("WARNING", "nvml device=0 enumerate failed: gpu fell off the bus"),
    ]


def test_no_device_count_is_logged_and_gives_nothing(nvml, caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    fake = nvml(_FakeNvml([[_proc(1, MIB)]], count_error=RuntimeError("count broke")))
    assert gpu_holder_probe._nvml_processes() == []
    assert fake.calls == [("init",), ("count",)]
    assert _logged(caplog) == [("WARNING", "nvmlDeviceGetCount failed: count broke")]
    # Positive control: the same probe with a working NVML reads the device.
    nvml(_FakeNvml([[_proc(1, MIB)]]))
    assert gpu_holder_probe._nvml_processes() == [(1, 0, 1)]


def test_an_nvml_that_will_not_start_is_a_debug_line_and_nothing(nvml, caplog):
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    fake = nvml(_FakeNvml([[_proc(1, MIB)]], init_error=RuntimeError("no driver")))
    assert gpu_holder_probe._nvml_processes() == []
    assert fake.calls == [("init",)]
    assert _logged(caplog) == [("DEBUG", "nvml unavailable: no driver")]
    # Positive control: the same probe with a working NVML reads the device.
    nvml(_FakeNvml([[_proc(1, MIB)]]))
    assert gpu_holder_probe._nvml_processes() == [(1, 0, 1)]


def test_no_pynvml_installed_is_a_debug_line_and_nothing(monkeypatch, caplog, nvml):
    caplog.set_level(logging.DEBUG, logger=LOGGER)
    monkeypatch.setitem(sys.modules, "pynvml", None)  # what a missing install looks like
    assert gpu_holder_probe._nvml_processes() == []
    [(level, message)] = _logged(caplog)
    assert level == "DEBUG"
    assert message.startswith("nvml unavailable: import of pynvml halted")
    # Positive control: the same probe with a working NVML reads the device.
    nvml(_FakeNvml([[_proc(1, MIB)]]))
    assert gpu_holder_probe._nvml_processes() == [(1, 0, 1)]


def test_the_device_nodes_are_the_dev_nvidia_glob_sorted(monkeypatch):
    asked = []

    def _glob(pattern):
        asked.append(pattern)
        return ["/dev/nvidiactl", "/dev/nvidia1", "/dev/nvidia0", "/dev/nvidia-uvm"]

    monkeypatch.setattr(gpu_holder_probe, "glob", _glob)
    assert gpu_holder_probe._nvidia_dev_nodes() == [
        "/dev/nvidia-uvm",
        "/dev/nvidia0",
        "/dev/nvidia1",
        "/dev/nvidiactl",
    ]
    assert asked == ["/dev/nvidia*"]


def test_the_device_nodes_on_this_host_match_a_real_glob():
    # Real execution: whatever this host has (nothing, on a CPU-only runner).
    assert gpu_holder_probe._nvidia_dev_nodes() == sorted(real_glob.glob("/dev/nvidia*"))
