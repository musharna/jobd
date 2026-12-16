"""Audit: optional packages, external binaries and files that are absent.

jobd leans on things a host may not have: the ``worker`` extra's NVML binding
(``pynvml``), ``ssh`` for ``job fleet add``, ``systemd-run`` for job scopes,
``fuser`` for the GPU-holder probe, ``/proc/<pid>/*`` for adoption, and
directories it creates on first use (the job log dir, the checkpoint dir). Each
test here takes one of them away and asks what the caller sees: a clear,
one-line refusal naming the missing thing, or a working fallback. Each one also
holds the control: the same call with the thing present works.

Tests marked ``xfail(strict=True)`` reproduce a bug found by this audit (see the
``reason``). Where the bug shows as one specific exception, ``raises=`` names
it, so a broken positive control (an ``AssertionError``) fails the run instead
of hiding inside the expected failure. No source module is changed here.

Nothing here starts a broker, a worker daemon, a systemd scope or a GPU
process: the CLI and the broker entry point run in this process with the
network mocked (respx) or ``uvicorn.run`` replaced, and the only processes
started are this interpreter (``sys.executable``) and shell stubs standing in
for ``ssh``, ``fuser`` and ``systemd-run``.
"""

from __future__ import annotations

import json
import logging
import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import respx
from httpx import Response

import jobd.worker.job_worker as jw
from jobd import gpu_holder_probe, procident

_BROKER = "http://127.0.0.1:9999"
_LINUX = sys.platform.startswith("linux")


def _stub(bin_dir: Path, name: str, body: str) -> Path:
    """An executable shell script called `name` in `bin_dir`."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    path = bin_dir / name
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _worker_client() -> MagicMock:
    """A broker the worker's run_job talks to: every POST is a 200, no signals."""
    client = MagicMock()

    def _get(path, **_kw):
        resp = MagicMock()
        resp.status_code = 404
        resp.json.return_value = {"signal": None}
        return resp

    client.get.side_effect = _get
    client.post.return_value = MagicMock(status_code=200)
    return client


def _posts(client: MagicMock, suffix: str) -> list:
    return [c for c in client.post.call_args_list if str(c.args[0]).endswith(suffix)]


@pytest.fixture
def no_orphan_sweep(monkeypatch):
    """run_job ends with a /proc sweep that SIGKILLs any child of this process
    it does not track, which under pytest is the test runner's business."""
    monkeypatch.setattr(jw, "_sweep_reparented_orphans_if_solo", lambda *_a: None)


# --- 1. the checkpoint directory cannot be created ---------------------------


@pytest.mark.xfail(
    strict=True,
    raises=NotADirectoryError,
    reason="run_job: an uncreatable checkpoint dir raises before any terminal post; job stays assigned",
)
def test_a_checkpoint_dir_the_worker_cannot_create_fails_the_job_instead_of_stranding_it(
    tmp_path, monkeypatch, no_orphan_sweep
):
    """`_ensure_checkpoint_dir` runs inside `run_job` after admission and before
    the spawn, outside the try/finally that guarantees a terminal post. When its
    mkdir fails (root on a read-only or full disk, a file where a directory goes)
    the OSError leaves `run_job` with nothing posted: the job sits `assigned`
    until the broker's reconcile requeues it, with no reason recorded anywhere
    the user looks, and is re-offered to the same worker."""
    marker = tmp_path / "workload-ran"
    cmd = [sys.executable, "-c", f"open({str(marker)!r}, 'w').write('ran')"]

    # Control: a root the worker can create under runs the job to completion.
    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(tmp_path / "ckpt"))
    ok = _worker_client()
    jw.run_job(ok, {"id": 41, "cmd": cmd, "cwd": str(tmp_path), "fast_path": True}, set())
    assert [c.kwargs["json"] for c in _posts(ok, "/jobs/41/complete")] == [
        {"exit_code": 0, "final_state": "completed"}
    ]
    assert (tmp_path / "ckpt" / "41").is_dir()
    assert marker.read_text() == "ran"
    marker.unlink()

    # The bug: a regular file where the checkpoint root should be.
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(blocker))
    client = _worker_client()
    jw.run_job(client, {"id": 42, "cmd": cmd, "cwd": str(tmp_path), "fast_path": True}, set())

    completes = [c.kwargs["json"] for c in _posts(client, "/jobs/42/complete")]
    assert len(completes) == 1, client.post.call_args_list
    assert completes[0]["final_state"] == "failed"
    logged = b"".join(c.kwargs.get("content", b"") for c in _posts(client, "/jobs/42/log"))
    assert str(blocker).encode() in logged
    assert not marker.exists()  # nothing was launched


# --- 2. `job fleet add` on a machine without ssh -----------------------------


def _run_job_cli(monkeypatch, argv: list[str]) -> int | str | None:
    """`job ...` through its console-script entry point (job_cli.cli.main),
    which is where a user's traceback or one-line error comes from."""
    import job_cli.cli as cli_mod

    monkeypatch.setattr(cli_mod, "BASE", _BROKER)
    monkeypatch.setattr(sys, "argv", ["job", *argv])
    with pytest.raises(SystemExit) as done:
        cli_mod.main()
    return done.value.code


@pytest.mark.xfail(
    strict=True,
    raises=FileNotFoundError,
    reason="job fleet add: no ssh on PATH is a FileNotFoundError traceback, not a one-line error",
)
@respx.mock
def test_fleet_add_without_ssh_says_ssh_is_missing(tmp_path, monkeypatch, capsys):
    """`fleet add` runs `subprocess.run(["ssh", ...])` bare; `job`'s main()
    catches only broker errors, so a host without an ssh client (a minimal
    container, Windows without OpenSSH) prints a traceback ending in
    `FileNotFoundError: ... 'ssh'` after it has already contacted the broker."""
    respx.get(f"{_BROKER}/health").mock(
        return_value=Response(200, json={"status": "ok", "version": "0.5.28"})
    )

    # Control: an ssh client on PATH is run with the target and `bash -s`.
    argv_file = tmp_path / "ssh-argv"
    with_ssh = tmp_path / "with-ssh"
    _stub(with_ssh, "ssh", f'printf "%s\\n" "$@" > {argv_file}\ncat >/dev/null\n')
    monkeypatch.setenv("PATH", f"{with_ssh}:{os.environ['PATH']}")
    assert _run_job_cli(monkeypatch, ["fleet", "add", "me@gpubox", "--dry-run"]) == 0
    assert argv_file.read_text().splitlines() == ["me@gpubox", "bash -s"]
    capsys.readouterr()

    # The bug: no ssh anywhere on PATH.
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    code = _run_job_cli(monkeypatch, ["fleet", "add", "me@gpubox", "--dry-run"])
    out = capsys.readouterr()
    assert code == 1
    assert "ssh" in out.out + out.err
    assert "Traceback" not in out.out + out.err


# --- 3. `jobd` with a job-log directory it cannot create ---------------------


class _Served(BaseException):
    """Raised in place of serving: the broker got past every start-up step."""


@pytest.mark.xfail(
    strict=True,
    raises=NotADirectoryError,
    reason="jobd: an uncreatable JOBD_LOGS_DIR (default ./logs) is a raw OSError traceback from build_app",
)
def test_jobd_names_a_log_dir_it_cannot_create(tmp_path, monkeypatch):
    """`main.run` turns an uncreatable database directory into a one-line
    SystemExit naming JOBD_DB_URL (`ensure_sqlite_parent`), but the job-log
    directory, `./logs` relative to wherever `jobd` was started unless
    JOBD_LOGS_DIR is set, is created deep in `build_app` with a bare mkdir.
    Started from a directory it cannot write (`/` under a systemd unit with no
    WorkingDirectory, as a normal user), or with JOBD_LOGS_DIR pointing under a
    file, the broker dies with an OSError traceback that never names the
    setting."""
    import jobd.main as main_mod

    def serve(app, **_kw):
        raise _Served

    monkeypatch.setattr(main_mod.uvicorn, "run", serve)
    monkeypatch.setattr(sys, "argv", ["jobd"])
    monkeypatch.setenv("JOBD_CONFIG_DIR", str(tmp_path / "no-config"))
    monkeypatch.setenv("JOBD_DB_URL", f"sqlite:///{tmp_path}/db/jobd.db")

    # Control: a log dir it can create, and the broker gets as far as serving.
    monkeypatch.setenv("JOBD_LOGS_DIR", str(tmp_path / "logs"))
    with pytest.raises(_Served):
        main_mod.run()
    assert (tmp_path / "logs").is_dir()

    # The bug: a regular file where the log directory's parent should be.
    blocker = tmp_path / "a-file"
    blocker.write_text("")
    logs = blocker / "logs"
    monkeypatch.setenv("JOBD_LOGS_DIR", str(logs))
    with pytest.raises(SystemExit) as stopped:
        main_mod.run()
    assert str(logs) in str(stopped.value.code)
    assert "JOBD_LOGS_DIR" in str(stopped.value.code)


# --- 4. `job adopt` when the process's /proc entries vanish ------------------

_START_TICKS = 123456


def _fake_proc_entry(root: Path, pid: int, *, cmdline: bytes | None, cwd: Path | None) -> None:
    """`/proc/<pid>` as procident reads it: `stat` and `status` always, the rest optional."""
    d = root / str(pid)
    d.mkdir(parents=True)
    # Field 3 (state) is the first after the last ')'; field 22 (start time) is
    # the 20th, index 19.
    tail = ["S"] + ["0"] * 18 + [str(_START_TICKS)] + ["0"] * 10
    (d / "stat").write_text(f"{pid} (train (x)) " + " ".join(tail) + "\n")
    # read_identity tells a process from a thread by its Tgid; a process leads its own group.
    (d / "status").write_text(f"Name:\ttrain (x)\nTgid:\t{pid}\nPid:\t{pid}\n")
    if cmdline is not None:
        (d / "cmdline").write_bytes(cmdline)
    if cwd is not None:
        (d / "cwd").symlink_to(cwd)


@pytest.mark.skipif(not _LINUX, reason="adoption reads Linux /proc")
@respx.mock
def test_job_adopt_of_a_process_that_exits_mid_read_says_so(tmp_path, monkeypatch, capsys):
    """`read_identity` reads `/proc/<pid>/stat`, then `cmdline`, then `cwd`.
    `read_stat` turns a missing stat into "no such process", and `job adopt`
    turns that (ProcessLookupError) into `cannot adopt pid N: ...` and exit 1.
    A process that exits between the stat read and the cmdline read takes the
    other path: `/proc/<pid>/cmdline` is gone, the FileNotFoundError is not
    among the exceptions `adopt` catches, and the user gets a traceback for
    the same condition the first case reports in one line."""
    proc_root = tmp_path / "proc"
    monkeypatch.setattr(procident, "_PROC", proc_root)
    route = respx.post(f"{_BROKER}/adopt").mock(return_value=Response(200, json={"id": 9}))
    adopt = ["adopt", "--pid", "{pid}", "--project", "p", "--host", "box"]

    def run(pid: int) -> int | str | None:
        return _run_job_cli(monkeypatch, [a.format(pid=pid) for a in adopt])

    # Control 1: the whole entry is there, and the broker gets its identity.
    _fake_proc_entry(proc_root, 4241, cmdline=b"python\0train.py\0", cwd=tmp_path)
    assert run(4241) == 0
    assert json.loads(capsys.readouterr().out) == {"id": 9}
    sent = json.loads(route.calls.last.request.content)
    assert {k: sent[k] for k in ("pid", "start_ticks", "cmd", "cwd", "host")} == {
        "pid": 4241,
        "start_ticks": _START_TICKS,
        "cmd": ["python", "train.py"],
        "cwd": str(tmp_path),
        "host": "box",
    }

    # Control 2: gone before the stat read is one line and exit 1.
    assert run(4242) == 1
    assert capsys.readouterr().err == "cannot adopt pid 4242: no such process: pid 4242\n"

    # The bug: gone after the stat read, before the cmdline read.
    _fake_proc_entry(proc_root, 4243, cmdline=None, cwd=None)
    assert run(4243) == 1
    err = capsys.readouterr().err
    assert err.startswith("cannot adopt pid 4243: ")
    assert route.call_count == 1  # only control 1 reached the broker


# --- 5. GPU holders that `fuser` saw but that have since exited --------------


def _reaped_pid() -> int:
    """A PID that existed a moment ago and no longer does."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    return child.pid


@pytest.mark.skipif(not _LINUX, reason="the second-pass filter reads Linux /proc")
@pytest.mark.xfail(
    strict=True,
    reason="gpu_holder_probe: when every fuser PID has exited, the no-/proc fallback reports them all",
)
def test_gpu_holders_that_have_all_exited_are_not_reported(tmp_path, monkeypatch):
    """`_fuser_nvidia_pids` keeps a PID only while `/proc/<pid>` exists, then
    returns `real if real else pids`: the fallback meant for hosts without
    /proc also fires on Linux whenever the filter leaves nothing, so when every
    holder fuser listed has exited by the time of the check, all of them come
    back. `GET /gpu-holders` and `job gpu-holders` then list processes that no
    longer exist as unknown GPU holders, the "kill or STOP it?" list."""
    assert os.path.isdir("/proc")
    dead = _reaped_pid()
    assert not os.path.exists(f"/proc/{dead}")
    live = os.getpid()
    monkeypatch.setattr(gpu_holder_probe, "_nvidia_dev_nodes", lambda: ["/dev/nvidia0"])
    monkeypatch.setattr(gpu_holder_probe, "_nvml_processes", lambda: [])
    bin_dir = tmp_path / "bin"
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    # Control: with one holder still alive, the dead one is filtered out.
    _stub(bin_dir, "fuser", f"echo ' {live} {dead}'\n")
    assert gpu_holder_probe._fuser_nvidia_pids() == {live}

    # The bug: every holder gone.
    _stub(bin_dir, "fuser", f"echo ' {dead}'\n")
    assert gpu_holder_probe._fuser_nvidia_pids() == set()
    assert gpu_holder_probe.probe_gpu_holders(known_pids=set()) == []


# --- 6. NVML that will not start ---------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="worker: an NVML init failure is swallowed with no log line; GPU host reports 0 free VRAM silently",
)
def test_an_nvml_that_will_not_start_is_logged_with_its_reason(monkeypatch, caplog):
    """`_nvml_ok` catches every exception from `nvmlInit()` and answers False
    with nothing logged, and no caller logs it either. On a GPU host where
    `nvidia-smi` is on PATH but NVML cannot start (the driver/library version
    mismatch after a driver upgrade without a reboot), `detect()` still
    advertises `gpu: true` and the `cuda` tag while every heartbeat reports
    0 GB free VRAM, so GPU jobs queue behind this worker forever and its log
    never says why."""
    pynvml = pytest.importorskip("pynvml")

    class _Nvml:
        NVMLError = pynvml.NVMLError

        def __init__(self, error: Exception | None) -> None:
            self.error = error

        def nvmlInit(self) -> None:
            if self.error is not None:
                raise self.error

    caplog.set_level(logging.DEBUG, logger="jobd.worker")

    # Control: NVML starts, the probe says so, and nothing is warned.
    monkeypatch.setattr(jw, "_NVML_OK", None)
    monkeypatch.setattr(jw, "pynvml", _Nvml(None))
    assert jw._nvml_ok() is True
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

    # The bug: NVML refuses to start, and the reason goes nowhere.
    error = pynvml.NVMLError(pynvml.NVML_ERROR_LIB_RM_VERSION_MISMATCH)
    monkeypatch.setattr(jw, "_NVML_OK", None)
    monkeypatch.setattr(jw, "pynvml", _Nvml(error))
    assert jw._nvml_ok() is False
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any(str(error) in m for m in warned), warned


# --- 7. the worker on a host without the NVML binding ------------------------

_NO_PYNVML = textwrap.dedent(
    """
    import json, sys, types
    sys.modules["pynvml"] = None  # what a missing nvidia-ml-py looks like to `import`

    import jobd.worker.job_worker as jw
    from jobd import gpu_holder_probe
    from jobd.worker import capabilities

    out = {
        "binding": jw.pynvml,
        "nvml_ok": jw._nvml_ok(),
        "sample": repr(jw.gpu_sample()),
        "free_vram_gb": jw.nvidia_free_vram_gb(),
        "procs": jw.nvidia_processes(),
        "admission": jw.gpu_admission_check(8.0, set()),
        "aliases": jw._configured_aliases(),
        "max_cuda_vram_gb": capabilities._max_cuda_vram_gb(),
        "holder_probe_nvml": gpu_holder_probe._nvml_processes(),
    }

    # Control: the same module with a binding that answers.
    class NVMLError(Exception):
        pass

    fake = types.SimpleNamespace(
        NVMLError=NVMLError,
        nvmlInit=lambda: None,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda i: f"gpu{i}",
        nvmlDeviceGetMemoryInfo=lambda h: types.SimpleNamespace(free=6 * 1024**3, used=0),
        nvmlDeviceGetComputeRunningProcesses=lambda h: [
            types.SimpleNamespace(pid=4242, usedGpuMemory=512 * 1024**2)
        ],
    )
    jw.pynvml = fake
    jw._NVML_OK = None
    out["control"] = {
        "nvml_ok": jw._nvml_ok(),
        "free_vram_gb": jw.nvidia_free_vram_gb(),
        "procs": jw.nvidia_processes(),
        "aliases": jw._configured_aliases(),
    }
    print(json.dumps(out))
    """
)


def test_the_worker_without_the_nvml_binding_reads_as_a_host_with_no_gpu():
    """A fresh interpreter in which `import pynvml` fails, as on a host where
    nvidia-ml-py is not installed: the worker module still imports (the binding
    is optional), and every GPU surface reads "no GPU" rather than raising. In
    the same process a binding that answers is then seen, so the "no GPU"
    readings come from the missing binding, not from a dead code path."""
    env = {k: v for k, v in os.environ.items() if k != "JOBD_WORKER_ALIASES"}
    done = subprocess.run(
        [sys.executable, "-c", _NO_PYNVML],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env=env,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == {
        "binding": None,
        "nvml_ok": False,
        "sample": "GpuSample(nvml=False, procs=(), card_used_mib=None, error=None)",
        "free_vram_gb": 0.0,
        "procs": [],
        "admission": {
            "blocked": False,
            "required_gb": 8.0,
            "free_gb": 0.0,
            "foreign_pids": [],
            "foreign_vram_gb": 0.0,
        },
        "aliases": ["any"],
        "max_cuda_vram_gb": 0,
        "holder_probe_nvml": [],
        "control": {
            "nvml_ok": True,
            "free_vram_gb": 6.0,
            "procs": [[4242, 512]],
            "aliases": ["any", "any-gpu"],
        },
    }


# --- 8. a host without systemd-run -------------------------------------------


def test_without_systemd_run_a_job_runs_unscoped_and_completes(
    tmp_path, monkeypatch, no_orphan_sweep
):
    """`_wrap_in_scope` finds `systemd-run` on PATH (macOS, a container, a host
    without a user systemd): when it is absent the job runs as a plain child
    and still completes. With a `systemd-run` on PATH the same command is
    wrapped in a named scope, so the unscoped run is the absence, not a
    default."""
    cmd = [sys.executable, "-c", "print('ran-unscoped')"]
    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(tmp_path / "ckpt"))

    # Control: a systemd-run on PATH wraps the command in this job's scope.
    with_systemd = tmp_path / "with-systemd"
    stub = _stub(with_systemd, "systemd-run", 'exec "$@"\n')
    monkeypatch.setenv("PATH", str(with_systemd))
    wrapped, unit = jw._wrap_in_scope(cmd, {}, 7)
    assert unit == jw.scope_unit_name(7)
    assert wrapped[:6] == [
        str(stub),
        "--user",
        "--scope",
        "--quiet",
        "--same-dir",
        f"--unit={unit}",
    ]
    assert wrapped[-4:] == ["--", *cmd]

    # Absent: unwrapped, and the job runs to completion with its output posted.
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert jw._wrap_in_scope(cmd, {}, 7) == (cmd, None)
    client = _worker_client()
    jw.run_job(client, {"id": 7, "cmd": cmd, "cwd": str(tmp_path)}, set())
    assert [c.kwargs["json"] for c in _posts(client, "/jobs/7/complete")] == [
        {"exit_code": 0, "final_state": "completed"}
    ]
    logged = b"".join(c.kwargs.get("content", b"") for c in _posts(client, "/jobs/7/log"))
    assert logged == b"ran-unscoped\n"


# --- 9. a GPU host without `fuser` -------------------------------------------


@pytest.mark.skipif(not _LINUX, reason="the second-pass filter reads Linux /proc")
def test_without_fuser_the_device_probe_is_empty_and_with_it_names_the_holder(
    tmp_path, monkeypatch
):
    """psmisc is not installed everywhere (slim images, some WSL distros). With
    /dev/nvidia* nodes present and no `fuser` on the real PATH the device probe
    returns nothing rather than raising; with a `fuser` on PATH the holder it
    prints is returned, so the empty answer is the missing binary's."""
    monkeypatch.setattr(gpu_holder_probe, "_nvidia_dev_nodes", lambda: ["/dev/nvidia0"])
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert gpu_holder_probe._fuser_nvidia_pids() == set()

    with_fuser = tmp_path / "with-fuser"
    _stub(with_fuser, "fuser", f"echo ' {os.getpid()}'\n")
    monkeypatch.setenv("PATH", str(with_fuser))
    assert gpu_holder_probe._fuser_nvidia_pids() == {os.getpid()}
