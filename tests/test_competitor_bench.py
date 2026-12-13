"""The head-to-head benchmark's scorers and its sandbox (benchmarks/competitors).

A scorer that called everything right (or wrong) would make the table a
fixture of our belief, so every checker here gets the wrong answer the run
actually produced, or the one a broken tool would, next to the right one.

The sandbox tests are the safety contract: the harness must never reach the
default broker port, inherit a broker token, or let a tool see systemd-run.
The last test drives the real jobd broker, worker and CLI through the
adapter, with a listener on the default broker port that must hear nothing.
"""

from __future__ import annotations

import socket
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "competitors"))

import sandbox as sbx  # noqa: E402
import tasks as T  # noqa: E402
from tasks import JobResult  # noqa: E402


def ok(out: bytes = b"", code: int = 0) -> JobResult:
    return JobResult("ok", code, out)


# ------------------------------------------------------------------ checkers


def test_argv_fails_on_the_output_pueue_gives_without_escape() -> None:
    # What `pueue add -- printf '%s|' 'a b' ...` produced: sh split the argv.
    assert T.check_argv(JobResult("failed", 127, b"sh: 1: a: not found\n")).status == "fail"
    assert T.check_argv(ok(b"a b|/root|\xc3\xbc|x y|")).status == "fail"  # expanded $HOME, glob
    assert T.check_argv(JobResult("failed", 1, T.ARGV_TRICKY_OUT)).status == "fail"
    assert T.check_argv(ok(T.ARGV_TRICKY_OUT)).status == "pass"


def test_exit_code_needs_the_code_and_the_success_control() -> None:
    three = JobResult("failed", 3, b"")
    assert T.check_exit_codes(JobResult("ok", 3, b""), ok()).status == "fail"
    assert T.check_exit_codes(JobResult("failed", 1, b""), ok()).status == "fail"
    assert T.check_exit_codes(three, JobResult("ok", None, b"")).status == "fail"
    assert T.check_exit_codes(three, JobResult("failed", 0, b"")).status == "fail"
    assert T.check_exit_codes(three, ok()).status == "pass"


def test_streams_need_both() -> None:
    assert T.check_streams(ok(b"to-stdout\n")).status == "fail"
    assert T.check_streams(ok(b"to-stdout\nto-stderr\n")).status == "pass"


def test_fips_key_matches_hashlib_and_a_wrong_digest_fails(monkeypatch) -> None:
    T.check_fips_key()
    right = "".join(f"{d}  {n}\n" for n, (_, d) in T.FIPS_180_2.items()).encode()
    assert T.check_fips(ok(right)).status == "pass"
    wrong = right.replace(b"ba7816bf", b"ba7816bE")
    assert T.check_fips(ok(wrong)).status == "fail"
    bad_key = dict(T.FIPS_180_2, **{"b1_abc.txt": (b"abd", T.FIPS_180_2["b1_abc.txt"][1])})
    monkeypatch.setattr(T, "FIPS_180_2", bad_key)
    with pytest.raises(AssertionError, match="answer key"):
        T.check_fips_key()


def test_big_output_fails_on_the_tail_and_on_the_chunk_newlines() -> None:
    # jobd's `job logs` returned the last 1 MiB; `job logs -f` added a newline
    # at each 64 KiB chunk boundary. Both are wrong; only the exact bytes pass.
    assert T.check_big_output(ok(T.BIG_OUTPUT[-1_048_576:])).status == "fail"
    split = T.BIG_OUTPUT[:65536] + b"\n" + T.BIG_OUTPUT[65536:]
    assert T.check_big_output(ok(split)).status == "fail"
    assert T.check_big_output(ok(T.BIG_OUTPUT)).status == "pass"


def test_stream_diff_names_the_first_differing_line_even_when_it_is_line_1() -> None:
    # Index 0 is falsy: a truthiness test on the index dropped the detail
    # exactly when the very first line differed.
    want = b"1\n2\n3\n"
    assert T.describe_stream_diff(want, b"X\n2\n3\n") == (
        "+0 bytes on the 6-byte log; first difference at line 1: [b'X', b'2']"
    )
    assert T.describe_stream_diff(want, b"1\n2\nX\n") == (
        "+0 bytes on the 6-byte log; first difference at line 3: [b'X', b'']"
    )
    # Positive control: nothing differs, so no line is named.
    assert T.describe_stream_diff(want, want) == "+0 bytes on the 6-byte log"


def test_binary_output_fails_on_replacement_characters() -> None:
    assert T.check_binary(ok(b"\xef\xbf\xbd\xef\xbf\xbdok\n")).status == "fail"
    assert T.check_binary(ok(T.BINARY_OUT)).status == "pass"


def test_cwd() -> None:
    assert T.check_cwd(ok(b"/elsewhere\n"), "/w/cwd-check").status == "fail"
    assert T.check_cwd(ok(b"/w/cwd-check\n"), "/w/cwd-check").status == "pass"


def test_deps_no_when_the_dependent_runs_after_a_failure() -> None:
    # nq: queue order only, so the dependent ran although its parent failed.
    assert T.check_deps(True, ok(), True).status == "no"
    assert T.check_deps(False, JobResult("stays-queued", None, b""), False).status == "no"
    assert T.check_deps(False, JobResult("refused-at-submit", None, b""), True).status == "yes"
    assert T.check_deps(False, JobResult("cancelled", None, b""), True).status == "yes"


def test_cancel_queued() -> None:
    assert T.check_cancel_queued(True, True).status == "no"
    assert T.check_cancel_queued(False, False).status == "error"
    assert T.check_cancel_queued(False, True).status == "yes"


def test_kill_running() -> None:
    assert T.check_kill_running(True, JobResult("cancelled", None, b"")).status == "no"
    assert T.check_kill_running(False, ok()).status == "no"
    assert T.check_kill_running(False, JobResult("cancelled", None, b"")).status == "yes"


def test_parallel_limit_is_exact() -> None:
    serial = [(0, 1), (1, 2), (2, 3), (3, 4)]
    pairs = [(0, 1), (0, 1), (1, 2), (1, 2)]
    flood = [(0, 1)] * 4
    assert T.max_overlap(serial) == 1
    assert T.check_parallel(serial, 2, 4).status == "no"
    assert T.check_parallel(flood, 2, 4).status == "no"
    assert T.check_parallel(pairs[:3], 2, 4).status == "error"
    assert T.check_parallel(pairs, 2, 4).status == "yes"


def test_array() -> None:
    assert T.check_array({0: "{i}", 1: "{i}", 2: "{i}", 3: "{i}"}, 4).status == "no"
    assert T.check_array({0: "0", 1: "1", 2: "2", 3: "3"}, 4).status == "yes"


def test_gpu_fit_against_the_fixture_fleet() -> None:
    cap = {h: gb for h, gb in T.FLEET_GB.items() if gb is not None}
    right = {4: "bravo", 16: "charlie", 28: "alpha", 40: None}
    assert T.check_gpu_fit(right, cap).status == "yes"
    # What gpushift did with no per-process GPU readings: VRAM ignored.
    assert T.check_gpu_fit({**right, 16: "bravo"}, cap).status == "no"
    assert T.check_gpu_fit({**right, 40: "alpha"}, cap).status == "no"
    assert T.check_gpu_fit({**right, 4: None}, cap).status == "no"
    assert T.check_gpu_fit({4: "bravo", 16: "charlie"}, cap).status == "no"


def test_fixture_fleet_is_the_perf_fixture() -> None:
    sys.path.insert(0, str(ROOT / "benchmarks" / "perf"))
    from workloads import WORKERS

    assert {w["host"]: (w["free_vram_gb"] if w["gpu"] else None) for w in WORKERS} == T.FLEET_GB


def test_time_limit_retry_persist() -> None:
    long_timeout = JobResult("timeout", None, b"")
    assert T.check_time_limit(ok(), 30.0, ok()).status == "no"
    assert T.check_time_limit(long_timeout, 31.0, ok()).status == "no"
    assert T.check_time_limit(long_timeout, 2.5, JobResult("timeout", None, b"")).status == "error"
    # Stopped in time but reported as an ordinary failure: not a time limit
    # a user can see, so not "yes".
    killed = T.check_time_limit(JobResult("failed", -15, b""), 2.5, ok())
    assert (killed.status, killed.detail) == (
        "partial",
        "stopped after 2.5 s but reported failed, not a time-out",
    )
    assert T.check_time_limit(long_timeout, 2.5, ok()).status == "yes"
    assert T.check_retry(JobResult("failed", 1, b""), 1).status == "no"
    assert T.check_retry(ok(), 2).status == "yes"
    assert T.check_persist(JobResult("lost", None, b""), False).status == "no"
    assert T.check_persist(ok(), True, "had to `pueue start`").status == "partial"
    assert T.check_persist(ok(), True).status == "yes"


def test_multi_host() -> None:
    assert T.check_multi_host(["w0"] * 6).status == "no"
    assert T.check_multi_host([None] * 6).status == "no"
    assert T.check_multi_host(["w0", "w1", "w0"]).status == "yes"


# --------------------------------------------------------- output parsing


def test_strip_gpushift_log_with_and_without_trailing_newline() -> None:
    # Copied from gpushift 0.1.24 job logs.
    raw = (
        b"=== gpushift job 1 attempt 1 | 2026-12-12 21:45:11 | preset=cpu gpus=[] resume=False\n"
        b"=== cwd: /w\n=== cmd: printf '%s|' 'a b'\n"
        b"a b|$HOME|\xc3\xbc|*|=== gpushift: job 1 done (exit code 0) after 0s\n"
    )
    assert T.strip_gpushift_log(raw) == T.ARGV_TRICKY_OUT
    raw2 = raw.replace(b"*|=== gpushift", b"*|\nto-stderr\n=== gpushift")
    assert T.strip_gpushift_log(raw2) == T.ARGV_TRICKY_OUT + b"\nto-stderr\n"
    assert T.strip_gpushift_log(raw) != raw


def test_parse_nq_file() -> None:
    done = b"exec nq sh -c 'exit 3'\n\nout\nerr\n\n[exited with status 3.]\n"
    assert T.parse_nq_file(done) == (3, b"out\nerr\n")
    assert T.parse_nq_file(b"exec nq printf x\n\nx\n[exited with status 0.]\n") == (0, b"x")
    assert T.parse_nq_file(b"exec nq sleep 9\n\n") == (None, b"")
    assert T.parse_nq_file(b"garbage") == (None, b"")


def test_parse_hq_exit() -> None:
    assert T.parse_hq_exit("Program terminated with exit code 3.") == 3
    assert T.parse_hq_exit("Time limit reached") is None
    assert T.parse_hq_exit(None) is None


# ------------------------------------------------------------------ sandbox


def test_sandbox_url_refuses_the_default_port_and_anything_not_loopback() -> None:
    for url, port in [
        ("http://127.0.0.1:8765", 8765),
        ("http://127.0.0.1:8765", 40000),
        ("http://localhost:40000", 40000),
        ("http://100.64.0.1:40000", 40000),
        ("https://127.0.0.1:40000", 40000),
        ("http://127.0.0.1:40001", 40000),
    ]:
        with pytest.raises(sbx.SandboxViolation):
            sbx.assert_sandbox_url(url, port)
    assert sbx.assert_sandbox_url("http://127.0.0.1:40000", 40000) == "http://127.0.0.1:40000"


def test_free_port_skips_the_default_broker_port(monkeypatch) -> None:
    ports = iter([8765, 41234])

    class FakeSock:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def bind(self, addr):
            self.port = next(ports)

        def getsockname(self):
            return ("127.0.0.1", self.port)

    monkeypatch.setattr(sbx.socket, "socket", lambda *a: FakeSock())
    assert sbx.free_port() == 41234


def test_child_env_is_built_from_scratch(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("JOBD_URL", "http://127.0.0.1:8765")
    monkeypatch.setenv("JOBD_API_TOKEN", "real-token")
    monkeypatch.setenv("HTTPS_PROXY", "http://real-proxy:3128")
    sb = sbx.Sandbox.create(tmp_path, [])
    env = sb.child_env(EXTRA="1")
    assert "JOBD_API_TOKEN" not in env and "JOBD_URL" not in env
    assert env["HTTPS_PROXY"] == sbx.DEAD_PROXY and env["https_proxy"] == sbx.DEAD_PROXY
    assert env["HOME"].startswith(str(sb.root)) and env["PATH"] == str(sb.path_dir)
    assert env["BENCH_SANDBOX_ID"] == sb.run_id and env["EXTRA"] == "1"


def test_path_farm_hides_systemd_from_system_dirs_only(tmp_path, monkeypatch) -> None:
    system = tmp_path / "usr-bin"
    system.mkdir()
    for name in ("systemd-run", "nvidia-smi", "ls"):
        (system / name).write_text("#!/bin/sh\n")
        (system / name).chmod(0o755)
    shim = tmp_path / "shim"
    shim.mkdir()
    (shim / "systemd-run").write_text("#!/bin/sh\nexit 1\n")
    (shim / "systemd-run").chmod(0o755)
    monkeypatch.setattr(sbx, "SYSTEM_BIN_DIRS", (str(system),))

    farm = sbx.build_path_farm(tmp_path / "a", [])
    assert sorted(p.name for p in farm.iterdir()) == ["ls"]
    farm = sbx.build_path_farm(tmp_path / "b", [shim])
    assert (farm / "systemd-run").resolve() == (shim / "systemd-run").resolve()


# ------------------------------------------------------- real execution


def _listen_on_default_port():
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("127.0.0.1", sbx.DEFAULT_BROKER_PORT))
    except OSError:
        s.close()
        return None, None
    s.listen(8)
    s.settimeout(0.2)
    hits: list[tuple] = []
    stop = threading.Event()

    def accept():
        while not stop.is_set():
            try:
                c, addr = s.accept()
            except (TimeoutError, OSError):
                continue
            hits.append(addr)
            c.close()

    threading.Thread(target=accept, daemon=True).start()
    return hits, lambda: (stop.set(), s.close())


@pytest.mark.timeout(120)
def test_jobd_adapter_runs_a_real_broker_and_never_touches_the_default_port(tmp_path) -> None:
    """Real broker, worker and `job` CLI in a sandbox. A listener on the
    default broker port stands in for a real broker; it must hear nothing,
    and every process the sandbox started must be gone afterwards."""
    from adapters import Jobd

    hits, stop = _listen_on_default_port()
    if hits is None:
        pytest.skip("the default broker port is in use on this host; refusing to test near it")
    sb = sbx.Sandbox.create(tmp_path, [])
    try:
        t = Jobd(sb, tmp_path / "no-tools")
        assert t.port != sbx.DEFAULT_BROKER_PORT
        t.start()
        assert sb.pids(), "the sandbox should see the broker and worker it started"
        good = t.submit(T.ARGV_TRICKY, sb.root / "work")
        t.wait(good)
        assert T.check_argv(t.wait_terminal(good)).status == "pass"
        bad = t.submit(["sh", "-c", "exit 3"], sb.root / "work")
        t.wait(bad)
        r = t.wait_terminal(bad)
        assert (r.state, r.exit_code) == ("failed", 3)
    finally:
        sb.reap()
        stop()
    assert hits == [], f"something connected to the default broker port: {hits}"
    assert sb.pids() == [], "reap left processes running"
