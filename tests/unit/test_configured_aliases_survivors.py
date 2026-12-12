"""`_configured_aliases`: the host aliases a worker answers to.

A whole-module mutation sweep of `job_worker` (#189) left 11 of its 22 mutants
alive: no test read the aliases at all. The built-in names (`any`, and
`any-gpu` on a host with NVML), the variable they are extended from
(`JOBD_WORKER_ALIASES`), its comma separator, and the rule that a name already
present is not added twice were each observed by nothing.
"""

from __future__ import annotations

import pytest

import jobd.worker.job_worker as jw


@pytest.fixture
def nvml(monkeypatch):
    monkeypatch.delenv("JOBD_WORKER_ALIASES", raising=False)

    def set_ok(ok: bool) -> None:
        monkeypatch.setattr(jw, "_nvml_ok", lambda: ok)

    return set_ok


def test_a_gpu_host_answers_to_any_and_any_gpu(nvml):
    nvml(True)
    assert jw._configured_aliases() == ["any", "any-gpu"]


def test_a_host_without_nvml_answers_to_any_only(nvml):
    nvml(False)
    assert jw._configured_aliases() == ["any"]


def test_the_variable_adds_each_comma_separated_name_once(nvml, monkeypatch):
    nvml(True)
    monkeypatch.setenv("JOBD_WORKER_ALIASES", " lab , any-gpu,, box 2 ,lab,any")
    assert jw._configured_aliases() == ["any", "any-gpu", "lab", "box 2"]


def test_a_single_name_is_added(nvml, monkeypatch):
    nvml(False)
    monkeypatch.setenv("JOBD_WORKER_ALIASES", "desk")
    assert jw._configured_aliases() == ["any", "desk"]
