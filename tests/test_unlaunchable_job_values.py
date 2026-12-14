"""A job no process can be started with is refused at submit, and a worker that
meets one anyway settles it instead of raising.

POSIX cannot carry a NUL byte inside an argument, a directory name or an
environment value, and an environment NAME cannot contain `=`. `subprocess.Popen`
refuses all of these with ValueError, before any process exists. The broker
accepted them, so such a job was queued and claimed normally; the worker's launch
then raised ValueError, which its OSError handler did not catch, and the job was
left `assigned` with nothing recorded about why. The heartbeat reconcile later put
it back in the queue (or wrote it off as `worker_restarted`) for the next worker to
fail on in the same silent way.

The tests run the real `subprocess.Popen` and the real broker app in-process.
"""

from __future__ import annotations

import subprocess
import sys

import pytest
from fastapi.testclient import TestClient

import jobd.worker.job_worker as jw
from jobd import procident

LOAD = {
    "host": "launch-test",
    "free_vram_gb": 0.0,
    "unregistered_vram_gb": 0.0,
    "free_ram_gb": 8.0,
    "idle_cpus": 4,
}
VALID = {"cmd": ["echo", "{i}"], "cwd": "/tmp", "project": "project-a", "env": {"A": "1"}}


# (what is wrong, the change to VALID that makes it so, text the 422 must name)
UNLAUNCHABLE = {
    "env name holding '='": ({"env": {"A=B": "1"}}, "env name 'A=B'"),
    "env name holding NUL": ({"env": {"A\x00": "1"}}, "env name 'A\\x00'"),
    "env value holding NUL": ({"env": {"A": "x\x00y"}}, "env['A']"),
    "cmd arg holding NUL": ({"cmd": ["echo", "a\x00b"]}, "cmd[1]"),
    "cwd holding NUL": ({"cwd": "/tmp\x00x"}, "cwd"),
    "sweep value holding NUL": (
        {"sweep": [{"key": "lr", "values": ["0.1", "0\x00"]}], "cmd": ["echo", "{lr}"]},
        "sweep value",
    ),
}


@pytest.mark.parametrize("case", list(UNLAUNCHABLE))
def test_submit_refuses_a_value_no_process_can_be_started_with(client: TestClient, case):
    change, named = UNLAUNCHABLE[case]

    r = client.post("/submit", json={**VALID, **change})

    assert r.status_code == 422, r.text
    said = " ".join(d["msg"] for d in r.json()["detail"])
    assert named in said
    assert "NUL byte" in said or "'='" in said
    assert client.get("/jobs").json() == [], "a refused submit must queue nothing"

    # Positive control: the same submit with launchable values is queued, and its
    # env reaches the claiming worker intact (`=` and spaces in a VALUE are fine).
    ok = client.post("/submit", json={**VALID, "env": {"A": "x=1 y"}})
    assert ok.status_code == 200, ok.text
    assert ok.json()["state"] == "queued"
    assert client.post("/heartbeat", json=LOAD).status_code == 200
    claimed = client.post("/next-job", json=LOAD).json()
    assert (claimed["id"], claimed["env"]) == (ok.json()["id"], {"A": "x=1 y"})


def test_resolve_refuses_them_too(client: TestClient):
    """/resolve takes the same model, so a dry run cannot approve what submit refuses."""
    assert client.post("/resolve", json={**VALID, "env": {"A=B": "1"}}).status_code == 422
    assert client.post("/resolve", json=VALID).status_code == 200


def test_adopt_refuses_a_nul_instead_of_failing_inside(client: TestClient):
    """/adopt builds a JobSubmit from its cmd and cwd; a NUL there is a 422 at the
    door, not a validation error raised inside the handler (a 500). No real
    process's argv or cwd can hold one, so it describes nothing adoptable."""
    hb = {**LOAD, "host": "w1", "tags": [procident.ADOPT_WORKER_TAG]}
    assert client.post("/heartbeat", json=hb).status_code == 200
    body = {"pid": 4242, "start_ticks": 1000, "host": "w1", "project": "project-a"}

    bad_cmd = client.post("/adopt", json={**body, "cmd": ["python", "a\x00b"], "cwd": "/tmp"})
    bad_cwd = client.post("/adopt", json={**body, "cmd": ["python"], "cwd": "/tmp\x00x"})

    assert (bad_cmd.status_code, bad_cwd.status_code) == (422, 422), (bad_cmd.text, bad_cwd.text)
    ok = client.post("/adopt", json={**body, "cmd": ["python", "train.py"], "cwd": "/tmp"})
    assert ok.status_code == 200, ok.text
    assert ok.json()["state"] == "running"


def _claim(client: TestClient, cwd: str) -> int:
    sub = client.post("/submit", json={"cmd": ["true"], "cwd": cwd, "project": "project-a"})
    assert sub.status_code == 200, sub.text
    assert client.post("/heartbeat", json=LOAD).status_code == 200
    claim = client.post("/next-job", json=LOAD).json()
    assert (claim["id"], claim["state"]) == (sub.json()["id"], "assigned")
    return claim["id"]


# A row queued before this broker refused such values (or handed out by an older
# broker) still reaches the worker, so the worker must settle it whatever it is.
WORKER_CASES = {
    "env name holding '='": ([sys.executable, "-c", "pass"], {"A=B": "1"}),
    "argv holding NUL": ([sys.executable, "-c", "pass", "a\x00b"], {}),
    "env value holding NUL": ([sys.executable, "-c", "pass"], {"A": "x\x00y"}),
}


# The function passes timeout=10.0, which Starlette's TestClient warns it ignores.
@pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")
@pytest.mark.parametrize("case", list(WORKER_CASES))
def test_the_worker_settles_a_job_popen_refuses_instead_of_raising(client, tmp_path, case):
    cmd, env = WORKER_CASES[case]
    # The OS-level fact this rests on, checked here rather than assumed.
    with pytest.raises(ValueError) as refused:
        subprocess.Popen(cmd, env=env, cwd=str(tmp_path))

    # Positive control on the same rig: a launchable job starts and posts nothing.
    ok_id = _claim(client, str(tmp_path))
    ok_cmd = [sys.executable, "-I", "-c", "print('ok')"]
    proc = jw._spawn_workload(client, ok_id, ok_cmd, str(tmp_path), {"LC_ALL": "C.UTF-8"})
    assert proc is not None and proc.stdout is not None
    assert proc.stdout.read() == b"ok\n"
    proc.stdout.close()
    assert proc.wait() == 0
    assert client.get(f"/jobs/{ok_id}").json()["state"] == "assigned"

    bad_id = _claim(client, str(tmp_path))
    assert jw._spawn_workload(client, bad_id, cmd, str(tmp_path), env) is None

    job = client.get(f"/jobs/{bad_id}").json()
    assert (job["state"], job["exit_code"]) == ("failed", 127)
    assert client.get(f"/jobs/{bad_id}/output").json()["tail"] == (
        f"[worker setup error] {refused.value}\n"
    )
