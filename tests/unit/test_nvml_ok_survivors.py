"""`_nvml_ok` probes NVML once and keeps the answer, a failure as `False`.

A whole-module mutation sweep of `job_worker` (#189) left 2 of its 5 mutants
alive: no test read what a failed probe left behind, so keeping `None` (which
probes again on every call, and a hung driver hangs every heartbeat) or `True`
(a host without a GPU advertises one) went unobserved. Here a counting stand-in
for `pynvml` is probed twice per test and both answers and the count compared.
"""

from __future__ import annotations

import pytest

import jobd.worker.job_worker as jw


class _Nvml:
    def __init__(self, error: Exception | None) -> None:
        self.error = error
        self.inits = 0

    def nvmlInit(self) -> None:
        self.inits += 1
        if self.error is not None:
            raise self.error


@pytest.fixture
def unprobed(monkeypatch):
    monkeypatch.setattr(jw, "_NVML_OK", None)

    def install(error: Exception | None) -> _Nvml:
        nvml = _Nvml(error)
        monkeypatch.setattr(jw, "pynvml", nvml)
        return nvml

    return install


def test_a_failed_probe_answers_false_and_is_not_repeated(unprobed):
    nvml = unprobed(RuntimeError("driver hung"))
    assert jw._nvml_ok() is False
    assert jw._nvml_ok() is False
    assert nvml.inits == 1
    assert jw._NVML_OK is False


def test_a_missing_module_is_a_failed_probe(monkeypatch):
    # The import fallback leaves `pynvml = None`: the probe's AttributeError
    # is a failure like any other.
    monkeypatch.setattr(jw, "_NVML_OK", None)
    monkeypatch.setattr(jw, "pynvml", None)
    assert jw._nvml_ok() is False


def test_a_successful_probe_answers_true_and_is_not_repeated(unprobed):
    nvml = unprobed(None)
    assert jw._nvml_ok() is True
    assert jw._nvml_ok() is True
    assert nvml.inits == 1


def test_a_kept_answer_is_returned_without_probing(unprobed, monkeypatch):
    nvml = unprobed(None)
    monkeypatch.setattr(jw, "_NVML_OK", False)
    assert jw._nvml_ok() is False
    assert nvml.inits == 0
