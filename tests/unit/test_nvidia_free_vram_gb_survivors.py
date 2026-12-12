"""`nvidia_free_vram_gb`: device 0's free memory in GiB, rounded to 2 places.

A whole-module mutation sweep of `job_worker` (#189) left 15 of its 17
mutants alive: every test that reaches it replaces it with a lambda, so which
device it asks, the handle it reads, the GiB conversion and its rounding, and
the 0.0 it answers when NVML is down or refuses were observed by nothing.

Here `pynvml` is a scripted stand-in that records each call.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import jobd.worker.job_worker as jw

GIB = 1024**3


class _NVMLError(Exception):
    pass


class _Nvml:
    NVMLError = _NVMLError

    def __init__(self, free: int | Exception) -> None:
        self.free = free
        self.calls: list[tuple] = []

    def nvmlDeviceGetHandleByIndex(self, i):
        self.calls.append(("handle", i))
        return f"handle-{i}"

    def nvmlDeviceGetMemoryInfo(self, handle):
        self.calls.append(("memory", handle))
        if isinstance(self.free, Exception):
            raise self.free
        return SimpleNamespace(free=self.free, total=48 * GIB, used=0)


@pytest.fixture
def nvml(monkeypatch):
    def install(free, *, ok: bool = True) -> _Nvml:
        fake = _Nvml(free)
        monkeypatch.setattr(jw, "pynvml", fake)
        monkeypatch.setattr(jw, "_NVML_OK", ok)
        return fake

    return install


def test_device_zeros_free_bytes_in_gib_to_two_places(nvml):
    # 7.2561 GiB: two places is 7.26, three would be 7.256.
    fake = nvml(int(7.2561 * GIB))
    assert jw.nvidia_free_vram_gb() == 7.26
    assert fake.calls == [("handle", 0), ("memory", "handle-0")]


def test_a_refused_query_is_zero(nvml):
    nvml(_NVMLError("unknown error"))
    assert jw.nvidia_free_vram_gb() == 0.0
    # ...beside the same query answered.
    nvml(3 * GIB)
    assert jw.nvidia_free_vram_gb() == 3.0


def test_without_nvml_it_is_zero_and_nothing_is_asked(nvml):
    fake = nvml(3 * GIB, ok=False)
    assert jw.nvidia_free_vram_gb() == 0.0
    assert fake.calls == []
