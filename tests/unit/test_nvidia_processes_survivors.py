"""`nvidia_processes`: every CUDA process on every device, as (pid, MiB).

A whole-module mutation sweep of `job_worker` (#189) left 14 of its 15 mutants
alive: the tests that reach it replace it with a lambda, or run it on a host
without NVML, so the device loop, the handle each device's process list is
asked for, the MiB conversion (floor division by 1024*1024), a process whose
memory the driver will not report (`usedGpuMemory` None, which is 0, not an
error) and a device that refuses the query (skipped, the rest still read) were
observed by nothing.

Here `pynvml` is a scripted stand-in that records each call, and the list is
compared whole.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import jobd.worker.job_worker as jw

MIB = 1024 * 1024


class _NVMLError(Exception):
    pass


class _Nvml:
    NVMLError = _NVMLError

    def __init__(self, devices: list) -> None:
        # One entry per device: a list of processes, or an exception to raise.
        self.devices = devices
        self.calls: list[tuple] = []

    def nvmlDeviceGetCount(self) -> int:
        self.calls.append(("count",))
        return len(self.devices)

    def nvmlDeviceGetHandleByIndex(self, i):
        self.calls.append(("handle", i))
        return f"handle-{i}"

    def nvmlDeviceGetComputeRunningProcesses(self, handle):
        self.calls.append(("procs", handle))
        answer = self.devices[int(handle.rsplit("-", 1)[1])]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _proc(pid: int, used: int | None) -> SimpleNamespace:
    return SimpleNamespace(pid=pid, usedGpuMemory=used)


@pytest.fixture
def nvml(monkeypatch):
    def install(devices: list, *, ok: bool = True) -> _Nvml:
        fake = _Nvml(devices)
        monkeypatch.setattr(jw, "pynvml", fake)
        monkeypatch.setattr(jw, "_NVML_OK", ok)
        return fake

    return install


def test_every_process_on_every_device_in_whole_mib(nvml):
    fake = nvml(
        [
            [_proc(11, 3 * MIB + MIB - 1), _proc(12, None)],
            _NVMLError("not supported"),
            [_proc(13, 0), _proc(14, 2048 * MIB)],
        ]
    )
    out = jw.nvidia_processes()

    assert out == [(11, 3), (12, 0), (13, 0), (14, 2048)]
    assert all(type(mib) is int for _, mib in out)
    assert fake.calls == [
        ("count",),
        ("handle", 0),
        ("procs", "handle-0"),
        ("handle", 1),
        ("procs", "handle-1"),
        ("handle", 2),
        ("procs", "handle-2"),
    ]


def test_a_device_that_refuses_does_not_hide_the_next_one(nvml):
    fake = nvml([_NVMLError("gone"), [_proc(21, 5 * MIB)]])
    assert jw.nvidia_processes() == [(21, 5)]
    assert ("procs", "handle-1") in fake.calls


def test_without_nvml_nothing_is_asked(nvml):
    fake = nvml([[_proc(11, MIB)]], ok=False)
    assert jw.nvidia_processes() == []
    assert fake.calls == []
    # ...and the same driver answers once NVML is up.
    nvml([[_proc(11, MIB)]], ok=True)
    assert jw.nvidia_processes() == [(11, 1)]
