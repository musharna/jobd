"""Exact behaviour of `jobd.worker.job_worker._spawn_workload`.

The nightly mutation run (#189) listed 36 surviving mutants of it. Its one
caller in the suite, `test_run_job_survivors.py`, replaces it with a recorder,
so nothing ran the function itself: not the process it starts (the command, the
directory, the environment, stderr folded into stdout, an unbuffered binary
pipe), not the INFO line it logs before starting (the `jobd.worker` logger sits
at WARNING by default, so that record is dropped before any handler sees it),
and not the failure branch: the two POSTs that settle the job (path, body,
timeout), the ERROR lines, and what a POST that fails does.

So every test here runs the real `subprocess.Popen`: a real child for the start
path, and a real refusal by the OS for the other (an executable that does not
exist, a file that is not executable, a bare name not on the child's PATH, a
working directory that does not exist, a file given as one). The broker is an
`httpx.Client` on a `MockTransport` that records each request whole, timeout
included, and can fail a path on request; one more test sends a real failure
to the real broker app, in-process, and reads back the job's state, exit code
and log. Log records are taken by a handler of this file's own, with the logger
at DEBUG for the test, and compared whole: logger, level, format string,
arguments.

Every test that makes the function fail first makes it start a workload on the
same rig and checks that nothing was posted for it, so a function that settled
every job, or posted on success, fails it.

Two of its 60 mutants cannot fail any test, because they do not change what
`Popen` does: `text=False` -> `text=None` and `text=False` dropped. `None` is
`Popen`'s own default for `text`, and with `encoding`, `errors` and
`universal_newlines` also unset the pipe stays binary either way.
"""

from __future__ import annotations

import io
import json
import logging
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import jobd.worker.job_worker as jw

LOGGER = "jobd.worker"
JOB_ID = 4711

# The format strings the function logs, written out in full: they are the
# contract, so they are not rebuilt from the code under test.
START_MSG = "starting job %s: %s"
SPAWN_FAILED_MSG = "failed to start job %s: %s"
POST_FAILED_MSG = "job %s: setup-error log POST failed: %s"
RETRY_MSG = "complete POST error for job %s (attempt %s): %s"

# Both POSTs name timeout=10.0, which httpx spreads over its four phases. The
# client below has another default, so a POST that dropped the argument would
# carry that one instead.
POST_TIMEOUT = {"connect": 10.0, "read": 10.0, "write": 10.0, "pool": 10.0}
CLIENT_DEFAULT_TIMEOUT = 33.0

# The terminal POST: a workload that never started is exit 127 (the shell's
# "command not found"), failed.
COMPLETE_BODY = {"exit_code": 127, "final_state": "failed"}

# The child's environment is exactly the dict it is handed. LC_ALL keeps
# CPython's locale coercion (PEP 538) from adding LC_CTYPE to it.
CHILD_ENV = {"LC_ALL": "C.UTF-8", "JOBD_SPAWN_PROBE": "a value with spaces"}

# Prints what the child was started with as one JSON line on stdout, then a
# line on stderr, then one more on stdout, flushing each: the order the bytes
# arrive in on the one pipe shows that stderr is folded into stdout.
REPORT_CHILD = (
    "import json, os, sys\n"
    "sys.stdout.write(json.dumps({'argv': sys.argv[1:], 'cwd': os.getcwd(),"
    " 'env': dict(os.environ)}, sort_keys=True) + '\\n')\n"
    "sys.stdout.flush()\n"
    "sys.stderr.write('to stderr\\n')\n"
    "sys.stderr.flush()\n"
    "sys.stdout.write('to stdout again\\n')\n"
    "sys.stdout.flush()\n"
)

# Writes one line, then waits for the file named by argv[1] before writing a
# second. The wait gives up by itself after 30 s ("gave up"), so a pipe that
# cannot hand over a partial chunk fails the test instead of hanging it; the
# 30 s is a deadlock breaker, not what the test measures.
WAIT_CHILD = (
    "import os, sys, time\n"
    "sys.stdout.write('ready\\n')\n"
    "sys.stdout.flush()\n"
    "deadline = time.monotonic() + 30\n"
    "while not os.path.exists(sys.argv[1]) and time.monotonic() < deadline:\n"
    "    time.sleep(0.01)\n"
    "sys.stdout.write('went on\\n' if os.path.exists(sys.argv[1]) else 'gave up\\n')\n"
    "sys.stdout.flush()\n"
)


# --- rig -------------------------------------------------------------------


@pytest.fixture
def records() -> Iterator[list[logging.LogRecord]]:
    """Every record `jobd.worker` emits during the test.

    The logger is set to DEBUG for the test: at its default (WARNING, from the
    root) the INFO line is dropped before any handler is asked. A handler of
    this file's own, which formats nothing, and propagation to the root off for
    the test: pytest's capture handler sits on the root and re-raises a format
    error from inside the call, which production's logging only prints. With
    it in the way, a mutant that breaks a log call died of that error, out of
    the function, before the comparison this file exists to make ran.
    """
    kept: list[logging.LogRecord] = []

    class _Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            kept.append(record)

    logger = logging.getLogger(LOGGER)
    handler = _Keep(level=logging.DEBUG)
    old_level, old_propagate = logger.level, logger.propagate
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        yield kept
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def _whole(records: list[logging.LogRecord]) -> list[tuple]:
    """(logger, level, format string, arguments) per record; an exception
    argument as (its type, its text), so two equal errors compare equal."""

    def arg(a):
        return (type(a), str(a)) if isinstance(a, BaseException) else a

    return [(r.name, r.levelno, r.msg, tuple(arg(a) for a in r.args)) for r in records]


def _started(cmd: list[str]) -> tuple:
    return (LOGGER, logging.INFO, START_MSG, (JOB_ID, cmd))


class Broker:
    """An `httpx.Client` on a transport that records every request whole:
    (method, path, body, content-type, timeout). `fail_on` maps a path to the
    exception its POST raises, as a broker that cannot be reached would;
    `fail_once` raises it for the path's first POST only, as a blip would."""

    def __init__(self) -> None:
        self.requests: list[tuple] = []
        self.fail_on: dict[str, Exception] = {}
        self.fail_once: dict[str, Exception] = {}
        self.client = httpx.Client(
            base_url="http://broker.test",
            transport=httpx.MockTransport(self._answer),
            timeout=CLIENT_DEFAULT_TIMEOUT,
        )

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(
            (
                request.method,
                request.url.path,
                request.read(),
                request.headers.get("content-type"),
                request.extensions["timeout"],
            )
        )
        if request.url.path in self.fail_on:
            raise self.fail_on[request.url.path]
        if request.url.path in self.fail_once:
            raise self.fail_once.pop(request.url.path)
        return httpx.Response(200, json={})


@pytest.fixture
def broker() -> Iterator[Broker]:
    b = Broker()
    try:
        yield b
    finally:
        b.client.close()


def _log_post(text: str) -> tuple:
    return (
        "POST",
        f"/jobs/{JOB_ID}/log",
        f"[worker setup error] {text}\n".encode(),
        None,
        POST_TIMEOUT,
    )


def _complete_post() -> tuple:
    return (
        "POST",
        f"/jobs/{JOB_ID}/complete",
        json.dumps(COMPLETE_BODY, separators=(",", ":")).encode(),
        "application/json",
        POST_TIMEOUT,
    )


def _finish(proc: subprocess.Popen) -> bytes:
    """Everything the child wrote, once it has exited 0."""
    assert proc.stdout is not None
    out = proc.stdout.read()
    proc.stdout.close()
    assert proc.wait() == 0
    return out


def _start_a_workload(broker: Broker, tmp_path: Path) -> None:
    """The positive control: a valid start on the same rig posts nothing."""
    before = list(broker.requests)
    cmd = [sys.executable, "-I", "-c", "print('ok')"]
    proc = jw._spawn_workload(broker.client, JOB_ID, cmd, str(tmp_path), dict(CHILD_ENV))
    assert isinstance(proc, subprocess.Popen)
    assert _finish(proc) == b"ok\n"
    assert broker.requests == before


# --- the start path --------------------------------------------------------


def test_the_workload_gets_this_command_directory_and_environment_and_nothing_else(
    broker, records, tmp_path
):
    workdir = tmp_path / "work dir"
    workdir.mkdir()
    cmd = [sys.executable, "-I", "-c", REPORT_CHILD, "first arg", "--flag=2"]

    proc = jw._spawn_workload(broker.client, JOB_ID, cmd, str(workdir), dict(CHILD_ENV))

    assert type(proc) is subprocess.Popen
    assert proc.args == cmd
    out = _finish(proc)
    report, rest = out.split(b"\n", 1)
    assert json.loads(report) == {
        "argv": ["first arg", "--flag=2"],
        "cwd": str(workdir),
        "env": CHILD_ENV,
    }
    # stderr arrives on stdout's pipe, in the order it was written.
    assert rest == b"to stderr\nto stdout again\n"
    assert proc.stderr is None
    assert proc.stdin is None
    assert broker.requests == []
    assert _whole(records) == [_started(cmd)]
    assert records[0].getMessage() == f"starting job {JOB_ID}: {cmd!r}"


def test_stdout_is_an_unbuffered_byte_pipe_so_a_chunk_arrives_while_the_workload_runs(
    broker, tmp_path
):
    go = tmp_path / "go"
    cmd = [sys.executable, "-I", "-c", WAIT_CHILD, str(go)]

    proc = jw._spawn_workload(broker.client, JOB_ID, cmd, str(tmp_path), dict(CHILD_ENV))

    assert proc is not None
    # bufsize=0 in binary mode: the raw file, whose read(4096) returns what has
    # arrived. A BufferedReader (bufsize -1 or 1) would wait for 4096 bytes or
    # EOF; a TextIOWrapper (text=True) would hand back str.
    assert type(proc.stdout) is io.FileIO
    first = proc.stdout.read(4096)
    assert first == b"ready\n"
    go.touch()
    assert _finish(proc) == b"went on\n"
    assert broker.requests == []


# --- the failure path: a real refusal by the OS ----------------------------


def _missing_executable(tmp_path: Path) -> tuple[list[str], str, dict, str]:
    path = str(tmp_path / "no-such-launcher")
    return [path, "arg"], str(tmp_path), {}, f"[Errno 2] No such file or directory: {path!r}"


def _not_executable(tmp_path: Path) -> tuple[list[str], str, dict, str]:
    path = tmp_path / "launcher.sh"
    path.write_text("#!/bin/sh\necho never\n")
    path.chmod(0o644)
    return [str(path)], str(tmp_path), {}, f"[Errno 13] Permission denied: {str(path)!r}"


def _bare_name_not_on_path(tmp_path: Path) -> tuple[list[str], str, dict, str]:
    # Popen looks a bare name up on the PATH of the env it is given.
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    name = "jobd-no-such-tool"
    text = f"[Errno 2] No such file or directory: {name!r}"
    return [name], str(tmp_path), {"PATH": str(empty)}, text


def _missing_cwd(tmp_path: Path) -> tuple[list[str], str, dict, str]:
    cwd = str(tmp_path / "gone")
    text = f"[Errno 2] No such file or directory: {cwd!r}"
    return [sys.executable, "-c", "pass"], cwd, {}, text


def _cwd_is_a_file(tmp_path: Path) -> tuple[list[str], str, dict, str]:
    cwd = str(tmp_path / "a-file")
    Path(cwd).write_text("")
    text = f"[Errno 20] Not a directory: {cwd!r}"
    return [sys.executable, "-c", "pass"], cwd, {}, text


FAILURES = {
    "missing executable": (_missing_executable, FileNotFoundError),
    "not executable": (_not_executable, PermissionError),
    "bare name not on PATH": (_bare_name_not_on_path, FileNotFoundError),
    "missing cwd": (_missing_cwd, FileNotFoundError),
    "cwd is a file": (_cwd_is_a_file, NotADirectoryError),
}


@pytest.mark.parametrize("case", list(FAILURES))
def test_a_workload_that_cannot_start_settles_the_job_as_127_failed(
    case, broker, records, tmp_path
):
    make, error_type = FAILURES[case]
    _start_a_workload(broker, tmp_path)
    records.clear()
    cmd, cwd, env, text = make(tmp_path)

    assert jw._spawn_workload(broker.client, JOB_ID, cmd, cwd, env) is None

    assert broker.requests == [_log_post(text), _complete_post()]
    assert _whole(records) == [
        _started(cmd),
        (LOGGER, logging.ERROR, SPAWN_FAILED_MSG, (JOB_ID, (error_type, text))),
    ]
    assert records[1].getMessage() == f"failed to start job {JOB_ID}: {text}"


# --- the failure path: the broker cannot be told ---------------------------


def test_a_log_post_that_fails_is_logged_and_the_complete_is_still_sent(broker, records, tmp_path):
    # The log line is best effort; the terminal report is not. It used to share
    # one try with the log POST, so this failure skipped it and the job sat
    # `assigned` until the broker's reconcile requeued or orphaned it.
    _start_a_workload(broker, tmp_path)
    records.clear()
    cmd, cwd, env, text = _missing_executable(tmp_path)
    broker.fail_on[f"/jobs/{JOB_ID}/log"] = httpx.ConnectError("broker unreachable")

    assert jw._spawn_workload(broker.client, JOB_ID, cmd, cwd, env) is None

    assert broker.requests == [_log_post(text), _complete_post()]
    assert _whole(records) == [
        _started(cmd),
        (LOGGER, logging.ERROR, SPAWN_FAILED_MSG, (JOB_ID, (FileNotFoundError, text))),
        (
            LOGGER,
            logging.ERROR,
            POST_FAILED_MSG,
            (JOB_ID, (httpx.ConnectError, "broker unreachable")),
        ),
    ]
    assert (
        records[2].getMessage() == f"job {JOB_ID}: setup-error log POST failed: broker unreachable"
    )


def test_a_complete_post_that_fails_is_retried_until_it_lands(
    broker, records, tmp_path, monkeypatch
):
    monkeypatch.setattr(jw, "_COMPLETE_RETRY_BACKOFF_S", (0, 0, 0, 0))
    _start_a_workload(broker, tmp_path)
    records.clear()
    cmd, cwd, env, text = _missing_executable(tmp_path)
    broker.fail_once[f"/jobs/{JOB_ID}/complete"] = httpx.ReadTimeout("no answer")

    assert jw._spawn_workload(broker.client, JOB_ID, cmd, cwd, env) is None

    assert broker.requests == [_log_post(text), _complete_post(), _complete_post()]
    assert _whole(records) == [
        _started(cmd),
        (LOGGER, logging.ERROR, SPAWN_FAILED_MSG, (JOB_ID, (FileNotFoundError, text))),
        (LOGGER, logging.WARNING, RETRY_MSG, (JOB_ID, 1, (httpx.ReadTimeout, "no answer"))),
    ]


# --- the real broker -------------------------------------------------------


def _claim(client: TestClient, cmd: list[str], cwd: str) -> int:
    """Submit a job and claim it as host `spawn-test`, so it is ASSIGNED."""
    load = {
        "host": "spawn-test",
        "free_vram_gb": 0.0,
        "unregistered_vram_gb": 0.0,
        "free_ram_gb": 8.0,
        "idle_cpus": 4,
    }
    sub = client.post(
        "/submit", json={"cmd": cmd, "cwd": cwd, "project": "project-a", "host_pin": "any"}
    )
    assert sub.status_code == 200, sub.text
    assert client.post("/heartbeat", json=load).status_code == 200
    claim = client.post("/next-job", json=load)
    assert claim.status_code == 200, claim.text
    assert claim.json()["id"] == sub.json()["id"]
    assert claim.json()["state"] == "assigned"
    return sub.json()["id"]


# The function passes timeout=10.0, which Starlette's TestClient warns it ignores.
@pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")
def test_the_real_broker_records_a_spawn_failure_as_failed_127_with_the_error_in_the_log(
    client, tmp_path
):
    ok_cmd = [sys.executable, "-I", "-c", "print('ok')"]
    ok_id = _claim(client, ok_cmd, str(tmp_path))
    proc = jw._spawn_workload(client, ok_id, ok_cmd, str(tmp_path), dict(CHILD_ENV))
    assert proc is not None
    assert _finish(proc) == b"ok\n"
    # Started, nothing posted: the job is still the claim's.
    assert client.get(f"/jobs/{ok_id}").json()["state"] == "assigned"
    assert client.get(f"/jobs/{ok_id}/output").json()["size_bytes"] == 0

    bad = str(tmp_path / "no-such-launcher")
    bad_id = _claim(client, [bad], str(tmp_path))
    assert jw._spawn_workload(client, bad_id, [bad], str(tmp_path), {}) is None

    job = client.get(f"/jobs/{bad_id}").json()
    assert (job["state"], job["exit_code"]) == ("failed", 127)
    assert client.get(f"/jobs/{bad_id}/output").json()["tail"] == (
        f"[worker setup error] [Errno 2] No such file or directory: {bad!r}\n"
    )
