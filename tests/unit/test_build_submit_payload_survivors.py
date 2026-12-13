"""`_build_submit_payload`: the MCP tool's first-class `gpu` reaches the broker.

The nightly mutation run (#189) left two mutants alive that drop `gpu` from
the loop copying first-class keys (`"XXgpuXX"`, `"GPU"`): every test of the
tool's submit body either set no `gpu` or also checked nothing that `gpu`
changed. With the key gone, `gpu=true` submitted a CPU job, and an `extra.gpu`
set the other way won over the first-class field. Each test compares the whole
payload, and one drives the in-process broker to see what it recorded.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from jobd.client import JobdClient
from jobd.mcp.tools import _build_submit_payload, jobd_submit

BASE = {"command": "python train.py", "project": "p", "cwd": "/tmp"}


def test_first_class_gpu_is_copied_whole_and_wins_over_extra():
    assert _build_submit_payload({**BASE, "gpu": True}) == {
        "command": "python train.py",
        "project": "p",
        "cwd": "/tmp",
        "submitted_via": "mcp",
        "gpu": True,
    }
    # An explicit gpu=false is a value too, not an absent key.
    assert _build_submit_payload({**BASE, "gpu": False}) == {
        "command": "python train.py",
        "project": "p",
        "cwd": "/tmp",
        "submitted_via": "mcp",
        "gpu": False,
    }
    # The first-class field wins over the same key in `extra`; the extra's
    # other keys still come through.
    assert _build_submit_payload({**BASE, "gpu": True, "extra": {"gpu": False, "priority": 3}}) == {
        "command": "python train.py",
        "project": "p",
        "cwd": "/tmp",
        "submitted_via": "mcp",
        "gpu": True,
        "priority": 3,
    }
    # Positive control: with no gpu anywhere the payload carries no gpu key.
    assert _build_submit_payload(dict(BASE)) == {
        "command": "python train.py",
        "project": "p",
        "cwd": "/tmp",
        "submitted_via": "mcp",
    }


def test_the_broker_records_a_gpu_requirement_only_when_gpu_is_true(app):
    jc = JobdClient(base_url="http://testserver")
    jc._client = TestClient(app)

    gpu_job = jobd_submit(jc, {**BASE, "gpu": True, "extra": {"gpu": False}})
    cpu_job = jobd_submit(jc, dict(BASE))

    gpu_info = jc.status(gpu_job["job_id"])
    cpu_info = jc.status(cpu_job["job_id"])
    assert gpu_info["requires"]["gpu"] is True, gpu_info["requires"]
    assert not (cpu_info["requires"] or {}).get("gpu"), cpu_info["requires"]
