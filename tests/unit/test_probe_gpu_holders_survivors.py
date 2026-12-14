"""`probe_gpu_holders`' whole result, row by row, for every way a PID can be seen.

The nightly mutation run (#189) left 3 mutants of
`jobd.gpu_holder_probe.probe_gpu_holders` alive. tests/unit/test_gpu_holder_probe.py
reads fields one at a time and never sees a PID twice in NVML's list (a process
on two GPUs), never reads the GPU id of a row seen by both signals, and checks
only that the order is sorted, not which rows it holds. Each test here compares
the whole list of `GpuHolder`s, with both signals replaced on the module.
"""

from __future__ import annotations

import pytest

from jobd import gpu_holder_probe
from jobd.gpu_holder_probe import GpuHolder


@pytest.fixture
def signals(monkeypatch):
    seen = {"nvml": [], "fuser": set()}
    monkeypatch.setattr(gpu_holder_probe, "_nvml_processes", lambda: list(seen["nvml"]))
    monkeypatch.setattr(gpu_holder_probe, "_fuser_nvidia_pids", lambda: set(seen["fuser"]))
    return seen


def test_every_source_is_one_row_sorted_by_pid_with_nvmls_reading(signals):
    signals["nvml"] = [(300, 1, 512), (100, 0, 2048)]
    signals["fuser"] = {300, 200}
    assert gpu_holder_probe.probe_gpu_holders(known_pids={200, 300}) == [
        GpuHolder(pid=100, gpu_id=0, mem_mb=2048, source="nvml", known=False),
        GpuHolder(pid=200, gpu_id=None, mem_mb=None, source="fuser", known=True),
        GpuHolder(pid=300, gpu_id=1, mem_mb=512, source="both", known=True),
    ]


def test_a_pid_on_two_gpus_keeps_its_first_gpu_and_reading(signals):
    signals["nvml"] = [(700, 0, 1000), (700, 1, 3000)]
    assert gpu_holder_probe.probe_gpu_holders() == [
        GpuHolder(pid=700, gpu_id=0, mem_mb=1000, source="nvml", known=False)
    ]
    # The same holder seen by fuser too keeps the first reading as well.
    signals["fuser"] = {700}
    assert gpu_holder_probe.probe_gpu_holders() == [
        GpuHolder(pid=700, gpu_id=0, mem_mb=1000, source="both", known=False)
    ]


def test_known_pids_are_copied_and_an_empty_set_tags_nothing(signals):
    signals["nvml"] = [(5, 0, 10)]
    signals["fuser"] = {6}
    known = {5}
    got = gpu_holder_probe.probe_gpu_holders(known_pids=known)
    assert [(h.pid, h.known) for h in got] == [(5, True), (6, False)]
    assert known == {5}
    assert [h.known for h in gpu_holder_probe.probe_gpu_holders(known_pids=set())] == [
        False,
        False,
    ]
