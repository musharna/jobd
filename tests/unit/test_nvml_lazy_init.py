"""Importing the worker module does not touch the GPU driver.

`job_worker` used to call `pynvml.nvmlInit()` at import. On a host whose GPU
driver is hung, `nvmlInit()` blocks, so `jobd-worker --help`, any tool that
imports the worker, and every test module that imports it hung with it. NVML is
now initialized on first use, once, with the same success/failure answer the
import-time call gave.

Each case runs in a fresh interpreter with a stand-in `pynvml` that records its
calls, so the real driver is never involved and the import is a first import.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

FAKE_PYNVML = textwrap.dedent(
    """\
    import os


    class NVMLError(Exception):
        pass


    def _record(name):
        with open(os.environ["FAKE_NVML_LOG"], "a") as f:
            f.write(name + "\\n")


    def nvmlInit():
        _record("nvmlInit")
        if os.environ.get("FAKE_NVML_FAIL"):
            raise NVMLError("driver not loaded")


    def nvmlDeviceGetCount():
        _record("nvmlDeviceGetCount")
        return 0


    def nvmlShutdown():
        _record("nvmlShutdown")
    """
)

CHILD = textwrap.dedent(
    """\
    import json, os, pathlib

    log = pathlib.Path(os.environ["FAKE_NVML_LOG"])
    calls = lambda: log.read_text().split() if log.exists() else []

    from jobd.worker import job_worker

    out = {"after_import": calls()}
    out["aliases"] = job_worker._configured_aliases()
    out["aliases_again"] = job_worker._configured_aliases()
    out["processes"] = job_worker.nvidia_processes()
    out["after_use"] = calls()
    caps = job_worker._caps()
    out["caps_cached"] = caps is job_worker._caps()
    print(json.dumps(out))
    """
)


def _run_child(tmp_path, *, driver_fails: bool) -> dict:
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "pynvml.py").write_text(FAKE_PYNVML)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"JOBD_URL", "JOBD_API_TOKEN", "JOBD_WORKER_ALIASES", "FAKE_NVML_FAIL"}
    }
    env["PYTHONPATH"] = str(fake)
    env["FAKE_NVML_LOG"] = str(tmp_path / "calls.log")
    if driver_fails:
        env["FAKE_NVML_FAIL"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", CHILD],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_import_leaves_the_driver_alone_and_first_use_initializes_once(tmp_path):
    out = _run_child(tmp_path, driver_fails=False)
    assert out["after_import"] == []
    # Positive control: the stand-in is the pynvml the worker uses, and a
    # working driver still makes this a GPU worker.
    assert out["aliases"] == ["any", "any-gpu"]
    assert out["aliases_again"] == ["any", "any-gpu"]
    assert out["processes"] == []
    assert out["after_use"] == ["nvmlInit", "nvmlDeviceGetCount"]
    assert out["caps_cached"] is True


def test_a_driver_that_fails_is_tried_once_and_the_worker_runs_without_gpu(tmp_path):
    out = _run_child(tmp_path, driver_fails=True)
    assert out["after_import"] == []
    assert out["aliases"] == ["any"]
    assert out["aliases_again"] == ["any"]
    assert out["processes"] == []
    assert out["after_use"] == ["nvmlInit"]
    assert out["caps_cached"] is True


@pytest.mark.parametrize("flag", [True, False])
def test_a_set_flag_is_used_without_initializing(monkeypatch, flag):
    """Tests (and the worker) may set `_NVML_OK` directly; the lazy path must honor it."""
    from jobd.worker import job_worker

    def _must_not_init():
        raise AssertionError("nvmlInit called although _NVML_OK was set")

    monkeypatch.setattr(job_worker, "_NVML_OK", flag)
    monkeypatch.setattr(job_worker, "pynvml", SimpleNamespace(nvmlInit=_must_not_init))
    assert job_worker._nvml_ok() is flag
