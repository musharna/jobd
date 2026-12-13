"""One adapter per tool: the same small verbs, each done the tool's own way.

Every adapter drives the real tool through its own CLI, the way its docs show
a user doing it. jobd's adapter also reads job records from the broker's HTTP
API (what `job status` itself calls) and, for the GPU task only, sends worker
heartbeats itself (see ``Jobd.gpu_placements``).

A verb a tool cannot do raises ``Unsupported`` with the reason, which the
table prints as "no".
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import signal
import subprocess  # nosec B404 - only for TimeoutExpired; Sandbox runs the processes
import sys
import time
from pathlib import Path

from sandbox import Sandbox, assert_sandbox_url, free_port, wait_until
from tasks import (
    GPU_JOBS_GB,
    JobResult,
    Outcome,
    Refused,
    Unsupported,
    parse_hq_exit,
    parse_nq_file,
    strip_gpushift_log,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TERMINAL = {"ok", "failed", "cancelled", "timeout", "lost", "other"}
JOBD_TIME_LIMIT_REASONS = frozenset(
    {"wall_timeout", "wall_clock_exceeded", "idle_timeout", "first_output_timeout"}
)


class Tool:
    name = "?"
    # What "no MCP server" was checked against, printed in the table.
    mcp_reason = "no MCP server in the release"

    def __init__(self, sb: Sandbox, tools_dir: Path):
        self.sb = sb
        self.tools = tools_dir

    # --- lifecycle
    def version(self) -> str:
        raise NotImplementedError

    def noop_argv(self) -> list[str]:
        """The cheapest call of the tool's client: start-up cost alone."""
        raise NotImplementedError

    def start(self, parallel: int = 1, hosts: int = 1) -> None:
        raise NotImplementedError

    def daemon_pids(self) -> list[int]:
        return self.sb.pids()

    def health(self) -> str | None:
        """None, or why the tool's own daemon is gone although the harness
        did not stop it (a crash during the task)."""
        return None

    def _died(self, proc, log_name: str) -> str | None:
        if proc is None or proc.poll() is None:
            return None
        log = (self.sb.root / f"{log_name}.log").read_text(errors="replace")
        i = log.find("panicked at")
        last = log[i:].split("\n")[0:3] if i >= 0 else log.strip().splitlines()[-1:]
        return f"{log_name} exited with status {proc.returncode} during the task: " + " ".join(
            x.strip() for x in last
        )

    def restart(self) -> str | None:
        """Stop and start the daemon; return a note if the user would have to
        do something more for queued work to continue."""
        raise Unsupported("no daemon restart")

    # --- jobs
    def submit(
        self,
        argv: list[str],
        cwd: Path,
        *,
        after: str | None = None,
        time_limit: int | None = None,
        retries: int | None = None,
        naive: bool = False,
        env_extra: dict[str, str] | None = None,
    ) -> str:
        raise NotImplementedError

    def submit_chain(self, argv_a: list[str], argv_b: list[str], cwd: Path) -> tuple[str, str]:
        a = self.submit(argv_a, cwd)
        return a, self.submit(argv_b, cwd, after=a)

    def submit_array(self, argv: list[str], cwd: Path, n: int) -> list[str]:
        raise Unsupported("no job arrays")

    def wait(self, jid: str, timeout: float = 60.0) -> None:
        raise NotImplementedError

    def result(self, jid: str) -> JobResult:
        raise NotImplementedError

    def cancel(self, jid: str) -> None:
        raise NotImplementedError

    def wait_terminal(self, jid: str, timeout: float = 60.0) -> JobResult:
        return wait_until(
            lambda: (r := self.result(jid)).state in TERMINAL and r,
            timeout,
            interval=0.1,
            what=f"{self.name} job {jid} to finish",
        )

    # --- coverage-only verbs
    def gpu_placements(self) -> tuple[dict[int, str | None], dict[str, float], str]:
        raise Unsupported("no GPU-aware placement")

    def mcp_roundtrip(self, cwd: Path) -> Outcome:
        raise Unsupported(self.mcp_reason)


# ======================================================================= jobd


class Jobd(Tool):
    name = "jobd"

    def noop_argv(self):
        return [str(self.bin / "job"), "--version"]

    def __init__(self, sb: Sandbox, tools_dir: Path):
        super().__init__(sb, tools_dir)
        self.bin = Path(sys.executable).parent
        self.port = free_port()
        self.url = assert_sandbox_url(f"http://127.0.0.1:{self.port}", self.port)
        d = sb.dir("jobd")
        self.broker_env = sb.child_env(
            JOBD_HOST="127.0.0.1",
            JOBD_PORT=str(self.port),
            JOBD_ALLOW_NO_AUTH="1",
            JOBD_CONFIG_DIR=str(sb.dir("jobd/cfg")),
            JOBD_STATE_DIR=str(sb.dir("jobd/state")),
            JOBD_DB_URL=f"sqlite:///{d}/state/jobd.db",
            JOBD_LOGS_DIR=str(sb.dir("jobd/logs")),
        )
        self.client_env = sb.child_env(JOBD_URL=self.url)
        self.broker = None

    def _http(self):
        import httpx

        # trust_env=False: the sandbox proxies are dead on purpose; loopback is direct.
        return httpx.Client(base_url=self.url, trust_env=False, timeout=10.0)

    def version(self) -> str:
        out = self.sb.run([str(self.bin / "job"), "--version"], self.client_env).stdout
        return out.decode().strip().split()[-1]

    def _start_broker(self) -> None:
        self.broker = self.sb.popen([str(self.bin / "jobd")], self.broker_env, "jobd-broker")
        wait_until(
            lambda: self._http().get("/livez").status_code == 200, 30, what="jobd broker /livez"
        )

    def start(self, parallel: int = 1, hosts: int = 1) -> None:
        self._start_broker()
        for k in range(hosts):
            env = self.sb.child_env(
                JOBD_URL=self.url,
                JOBD_WORKER_HOST=f"w{k}",
                JOBD_WORKER_MAX_CONCURRENT_JOBS=str(parallel),
            )
            self.sb.popen([str(self.bin / "jobd-worker")], env, f"jobd-worker-{k}")
        if hosts:
            wait_until(
                lambda: len(self._http().get("/workers").json()) >= hosts,
                30,
                what="jobd workers to register",
            )

    def restart(self) -> None:
        self.broker.send_signal(signal.SIGTERM)
        self.broker.wait(timeout=30)
        self._start_broker()

    def health(self):
        return self._died(self.broker, "jobd-broker")

    def _job(self, args: list[str], env_extra: dict[str, str] | None = None, timeout=60.0):
        env = {**self.client_env, **(env_extra or {})}
        return self.sb.run([str(self.bin / "job"), *args], env, timeout=timeout)

    def submit(self, argv, cwd, *, after=None, time_limit=None, retries=None, naive=False,
               env_extra=None) -> str:  # fmt: skip
        flags = ["-p", "bench", "--no-eta", "--cwd", str(cwd)]
        if after:
            flags += ["--depends-on", after]
        if time_limit:
            flags += ["--max-wall", str(time_limit)]
        if retries:
            flags += ["--retries", str(retries)]
        return self._submit_ids(["submit", *flags, "--", *argv], env_extra)[0]

    def _submit_ids(self, args: list[str], env_extra=None) -> list[str]:
        res = self._job(args, env_extra)
        for line in res.stdout.decode().splitlines():
            with contextlib.suppress(ValueError):
                d = json.loads(line)
                if isinstance(d, dict) and "job_ids" in d:
                    return [str(i) for i in d["job_ids"]]
                if isinstance(d, dict) and "id" in d:
                    return [str(d["id"])]
        err = res.stderr.decode(errors="replace").strip()
        if "broker refused" in err:
            raise Refused(err[:300])
        raise RuntimeError(f"jobd submit printed no job id: {res.stdout[:300]!r} {err[:300]!r}")

    def submit_array(self, argv, cwd, n) -> list[str]:
        return self._submit_ids(["submit", "-p", "bench", "--no-eta", "--cwd", str(cwd),
                                 "--count", str(n), "--", *argv])  # fmt: skip

    def wait(self, jid, timeout=60.0) -> None:
        self._job(["wait", jid], timeout=timeout)

    def result(self, jid) -> JobResult:
        with self._http() as c:
            j = c.get(f"/jobs/{jid}").json()
        state = {
            "completed": "ok",
            "failed": "failed",
            "cancelled": "cancelled",
            "preempted": "other",
            "orphaned": "lost",
            "scheduling_timeout": "timeout",
        }.get(j["state"], j["state"])
        # The names jobd writes: the worker's watchdog (`_watchdog_kill` in
        # src/jobd/worker/job_worker.py) and the broker's sweeper backstop.
        if j.get("termination_reason") in JOBD_TIME_LIMIT_REASONS:
            state = "timeout"
        out = b""
        if state in TERMINAL:
            out = self._job(["logs", jid, "-n", str(64 * 1024 * 1024)]).stdout
        return JobResult(state, j.get("exit_code"), out, j.get("worker"), j)

    def cancel(self, jid) -> None:
        self._job(["cancel", jid])

    def gpu_placements(self):
        """The broker and its matcher are real; the four workers are the
        heartbeats of the perf fixture's fleet (benchmarks/perf/workloads.py),
        sent over the same HTTP endpoint a real worker uses, because this box
        has no GPU. Each job is offered to the smallest-VRAM host first, so a
        matcher that ignored VRAM would hand it to the wrong one."""
        sys.path.insert(0, str(REPO / "benchmarks" / "perf"))
        from workloads import WORKERS  # the repo's own fleet fixture

        self.start(hosts=0)
        fleet = {w["host"]: w for w in WORKERS}
        cap = {h: w["free_vram_gb"] for h, w in fleet.items() if w["gpu"]}
        order = sorted(fleet, key=lambda h: fleet[h]["free_vram_gb"])
        placements: dict[int, str | None] = {}
        with self._http() as c:
            for need in GPU_JOBS_GB:
                # The fixture workers' mount_roots include /tmp; the job never runs.
                res = self._job(["submit", "-p", "bench", "--no-eta", "--cwd", "/tmp", "--gpu",
                                 "--vram-required", str(need), "--", "true"])  # fmt: skip  # nosec B108 - a cwd label sent as data, never created
                jid = str(json.loads(res.stdout.decode().splitlines()[0])["id"])
                placements[need] = None
                for host in order:
                    w = fleet[host]
                    c.post("/heartbeat", json=w).raise_for_status()
                    q = {k: w[k] for k in ("host", "free_vram_gb", "unregistered_vram_gb",
                                           "free_ram_gb", "idle_cpus", "arch", "os", "gpu",
                                           "tags", "mount_roots")}  # fmt: skip
                    got = c.post("/next-job", json={**q, "wait_s": 0}).json()
                    if got and str(got["id"]) == jid:
                        placements[need] = host
                        break
                self.cancel(jid)
        return placements, cap, "live VRAM from worker heartbeats (fixture fleet)"

    def mcp_roundtrip(self, cwd: Path) -> Outcome:
        """A real MCP stdio session against jobd-mcp: list the tools, submit a
        command, poll its status and read its log, all as tool calls."""
        import anyio
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        params = StdioServerParameters(
            command=str(self.bin / "jobd-mcp"), args=[], env=self.client_env, cwd=str(cwd)
        )

        async def go() -> Outcome:
            async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
                await s.initialize()
                tools = sorted(t.name for t in (await s.list_tools()).tools)
                sub = await s.call_tool(
                    "jobd_submit",
                    {"command": "echo mcp-$((40+2))", "project": "bench", "cwd": str(cwd)},
                )
                jid = json.loads(sub.content[0].text)["job_id"]
                state = None
                for _ in range(300):
                    st = await s.call_tool("jobd_status", {"job_id": jid})
                    state = json.loads(st.content[0].text)["state"]
                    if state not in ("queued", "assigned", "running"):
                        break
                    await anyio.sleep(0.1)
                logs = await s.call_tool("jobd_logs", {"job_id": jid})
                tail = json.loads(logs.content[0].text).get("log_tail", "")
                if state == "completed" and tail.strip() == "mcp-42":
                    return Outcome("yes", f"{len(tools)} tools; submit/status/logs round trip")
                return Outcome("no", f"state={state} log={tail[:60]!r}")

        return anyio.run(go)


# ====================================================================== pueue


class Pueue(Tool):
    name = "pueue"

    def noop_argv(self):
        return [str(self.tools / "bin" / "pueue"), "--version"]

    def __init__(self, sb, tools_dir):
        super().__init__(sb, tools_dir)
        self.d = sb.dir("pueue")
        self.cfg = self.d / "pueue.yml"
        self.cfg.write_text(
            "shared:\n"
            f"  pueue_directory: {self.d}/data\n"
            f"  runtime_directory: {self.d}/run\n"
            "  use_unix_socket: true\n"
            f"  unix_socket_path: {self.d}/run/pueue.sock\n"
        )
        (self.d / "data").mkdir()
        (self.d / "run").mkdir()
        self.env = sb.child_env()
        self.removed: set[str] = set()
        self.daemon = None

    def _q(self, *args, env_extra=None, timeout=60.0, cwd=None):
        return self.sb.run([str(self.tools / "bin" / "pueue"), "-c", str(self.cfg), *args],
                           {**self.env, **(env_extra or {})}, cwd=cwd, timeout=timeout)  # fmt: skip

    def version(self) -> str:
        return self._q("--version").stdout.decode().split()[-1]

    def _start_daemon(self):
        self.daemon = self.sb.popen(
            [str(self.tools / "bin" / "pueued"), "-c", str(self.cfg)], self.env, "pueued"
        )
        wait_until(lambda: self._q("status", "--json").returncode == 0, 30, what="pueued")

    def start(self, parallel=1, hosts=1):
        if hosts > 1:
            raise Unsupported("single machine; its README puts distributed execution out of scope")
        self._start_daemon()
        self._q("parallel", str(parallel))

    def restart(self):
        self._q("shutdown")
        self.daemon.wait(timeout=30)
        self._start_daemon()
        groups = json.loads(self._q("status", "--json").stdout)["groups"]
        if groups["default"]["status"] == "Paused":
            # pueue pauses a group whose tasks a shutdown interrupted; resuming
            # is the user's documented next step.
            self._q("start")
            return "the queue came back paused after the restart; the job ran after `pueue start`"
        return None

    def health(self):
        return self._died(self.daemon, "pueued")

    def submit(self, argv, cwd, *, after=None, time_limit=None, retries=None, naive=False,
               env_extra=None):  # fmt: skip
        if time_limit:
            raise Unsupported("no per-task time limit")
        if retries:
            raise Unsupported("no automatic retry (`pueue restart` re-queues by hand)")
        flags = ["--print-task-id", "--working-directory", str(cwd)]
        if not naive:
            flags.append("--escape")
        if after:
            flags += ["--after", after]
        res = self._q("add", *flags, "--", *argv, env_extra=env_extra, cwd=cwd)
        jid = res.stdout.decode().strip()
        # pueue hands a removed task's id to the next task added.
        self.removed.discard(jid)
        return jid

    def wait(self, jid, timeout=60.0):
        # Not suppressed: every caller either times this wait or reads the
        # state right after it, so a swallowed TimeoutExpired would turn a hang
        # into a 60 s "measurement" or hide it. It propagates and the cell is
        # scored "error", as for the other tools.
        self._q("wait", jid, timeout=timeout)

    def _status(self, jid):
        tasks = json.loads(self._q("status", "--json").stdout)["tasks"]
        return tasks.get(jid)

    def result(self, jid):
        if jid in self.removed:
            return JobResult("cancelled", None, b"")
        t = self._status(jid)
        if t is None:
            return JobResult("lost", None, b"")
        st = t["status"]
        if not isinstance(st, dict) or "Done" not in st:
            name = st if isinstance(st, str) else next(iter(st))
            return JobResult(name.lower(), None, b"", raw=t)
        res = st["Done"]["result"]
        if res == "Success":
            state, code = "ok", 0
        elif isinstance(res, dict) and "Failed" in res:
            state, code = "failed", res["Failed"]
        elif res == "Killed":
            state, code = "cancelled", None
        else:
            state, code = "failed", None
        # Plain `log --full` (not --json: that one errors on output that is not
        # UTF-8) prints the task's raw bytes when stdout is not a terminal.
        out = self._q("log", jid, "--full").stdout
        return JobResult(state, code, out, "local", t)

    def cancel(self, jid):
        t = self._status(jid)
        st = t["status"] if t else None
        if isinstance(st, dict) and ("Queued" in st or "Stashed" in st) or st in ("Queued",):
            self._q("remove", jid)
            self.removed.add(jid)
        else:
            self._q("kill", jid)


# ============================================================ task-spooler


class TaskSpooler(Tool):
    name = "task-spooler"

    def noop_argv(self):
        return [str(self.tools / "bin" / "tsp"), "-V"]

    def __init__(self, sb, tools_dir):
        super().__init__(sb, tools_dir)
        d = sb.dir("tsp")
        self.env = sb.child_env(TS_SOCKET=str(d / "ts.sock"), TMPDIR=str(sb.dir("tsp/out")),
                                TS_MAXFINISHED="10000")  # fmt: skip
        self.exe = str(self.tools / "bin" / "tsp")
        self.removed: set[str] = set()

    def _t(self, *args, env_extra=None, cwd=None, timeout=60.0):
        return self.sb.run([self.exe, *args], {**self.env, **(env_extra or {})}, cwd=cwd,
                           timeout=timeout)  # fmt: skip

    def version(self):
        return (self.tools / "VERSION-task-spooler").read_text().strip()

    def start(self, parallel=1, hosts=1):
        if hosts > 1:
            raise Unsupported("single machine")
        self._t("-S", str(parallel))

    def restart(self):
        self._t("-K")
        self._t("-S", "1")

    def submit(self, argv, cwd, *, after=None, time_limit=None, retries=None, naive=False,
               env_extra=None):  # fmt: skip
        if time_limit:
            raise Unsupported("no per-job time limit")
        if retries:
            raise Unsupported("no automatic retry")
        flags = ["-D", after] if after else []
        return self._t(*flags, *argv, env_extra=env_extra, cwd=cwd).stdout.decode().strip()

    def wait(self, jid, timeout=60.0):
        self._t("-w", jid, timeout=timeout)

    def result(self, jid):
        st = self._t("-s", jid).stdout.decode().strip()
        if not st:
            # Gone from the server: removed by us (`tsp -r`), or the server died.
            return JobResult("cancelled" if jid in self.removed else "lost", None, b"")
        if st in ("queued", "running", "allocating"):
            return JobResult(st, None, b"")
        info = self._t("-i", jid).stdout.decode()
        m = re.search(r"Exit status: died with exit code (-?\d+)", info)
        if st == "skipped":
            return JobResult("cancelled", None, b"", raw={"info": info})
        if m:
            code = int(m.group(1))
            state = "ok" if code == 0 else "failed"
        elif "killed by signal" in info:
            state, code = "cancelled", None
        else:
            state, code = "other", None
        path = self._t("-o", jid).stdout.decode().strip()
        out = Path(path).read_bytes() if path and Path(path).is_file() else b""
        return JobResult(state, code, out, "local", {"info": info})

    def cancel(self, jid):
        st = self._t("-s", jid).stdout.decode().strip()
        if st == "queued":
            self._t("-r", jid)
            self.removed.add(jid)
        else:
            self._t("-k", jid)


# ======================================================================== nq


class Nq(Tool):
    name = "nq"

    def noop_argv(self):
        return [str(self.tools / "bin" / "nq"), "-h"]

    def __init__(self, sb, tools_dir):
        super().__init__(sb, tools_dir)
        self.qdir = sb.dir("nq")
        self.env = sb.child_env(NQDIR=str(self.qdir))
        self.exe = str(self.tools / "bin" / "nq")

    def version(self):
        return (self.tools / "VERSION-nq").read_text().strip()

    def start(self, parallel=1, hosts=1):
        if hosts > 1:
            raise Unsupported("single machine")
        if parallel != 1:
            raise Unsupported("one queue runs one job at a time (a second NQDIR is a second queue)")

    def submit(self, argv, cwd, *, after=None, time_limit=None, retries=None, naive=False,
               env_extra=None):  # fmt: skip
        if time_limit:
            raise Unsupported("no per-job time limit")
        if retries:
            raise Unsupported("no automatic retry")
        # nq has no conditional dependency: every job waits for all earlier
        # ones, whatever their exit. `after` is therefore met by queue order.
        res = self.sb.run([self.exe, *argv], {**self.env, **(env_extra or {})}, cwd=cwd)
        return res.stdout.decode().strip()

    def wait(self, jid, timeout=60.0):
        self.sb.run([self.exe, "-w", jid], self.env, cwd=self.qdir, timeout=timeout)

    def result(self, jid):
        f = self.qdir / jid
        if not f.exists():
            return JobResult("cancelled", None, b"")
        code, out = parse_nq_file(f.read_bytes())
        pid = int(jid.rsplit(".", 1)[1])
        if code is None:
            alive = Path(f"/proc/{pid}").exists()
            return JobResult("running" if alive else "cancelled", None, out)
        return JobResult("ok" if code == 0 else "failed", code, out, "local")

    def cancel(self, jid):
        # nq's way: the job's file name carries its pid; kill it.
        with contextlib.suppress(ProcessLookupError):
            os.kill(int(jid.rsplit(".", 1)[1]), signal.SIGTERM)

    def restart(self):
        raise Unsupported("no daemon: each queued job is its own waiting process")


# ================================================================ HyperQueue


class HyperQueue(Tool):
    name = "hyperqueue"

    def noop_argv(self):
        return [str(self.tools / "bin" / "hq"), "--version"]

    def __init__(self, sb, tools_dir):
        super().__init__(sb, tools_dir)
        self.d = sb.dir("hq")
        self.exe = str(self.tools / "bin" / "hq")
        self.env = sb.child_env()
        self.server = None
        self.workers: list = []
        self.worker_args: list[list[str]] = []

    def _h(self, *args, timeout=60.0, cwd=None, env_extra=None):
        return self.sb.run([self.exe, "--server-dir", str(self.d / "srv"), *args],
                           {**self.env, **(env_extra or {})}, cwd=cwd, timeout=timeout)  # fmt: skip

    def version(self):
        return self.sb.run([self.exe, "--version"], self.env).stdout.decode().split()[-1]

    def _start_server(self):
        self.server = self.sb.popen(
            [self.exe, "server", "start", "--server-dir", str(self.d / "srv"),
             "--host", "127.0.0.1", "--journal", str(self.d / "journal.bin")],
            self.env, "hq-server",
        )  # fmt: skip
        wait_until(lambda: self._h("server", "info").returncode == 0, 30, what="hq server")

    def _start_workers(self):
        self.workers = [
            self.sb.popen(
                [self.exe, "worker", "start", "--server-dir", str(self.d / "srv"), *a],
                self.env,
                f"hq-worker-{i}",
            )  # fmt: skip
            for i, a in enumerate(self.worker_args)
        ]
        n = len(self.worker_args)
        wait_until(
            lambda: len(json.loads(self._h("--output-mode", "json", "worker", "list").stdout)) >= n,
            30,
            what="hq workers",
        )

    def start(self, parallel=1, hosts=1, resources: list[list[str]] | None = None):
        self._start_server()
        self.worker_args = resources or [
            ["--cpus", str(parallel), "--hostname", f"w{k}"] for k in range(hosts)
        ]
        self._start_workers()

    def restart(self):
        self._h("server", "stop")
        self.server.wait(timeout=30)
        for w in self.workers:
            # A worker outlives its server only until it notices the server is
            # gone. One that has not exited in 30 s is killed, so the old and
            # new workers never run side by side.
            try:
                w.wait(timeout=30)
            except subprocess.TimeoutExpired:
                w.kill()
                w.wait(timeout=10)
        self._start_server()
        self._start_workers()

    def health(self):
        return self._died(self.server, "hq-server")

    def submit(self, argv, cwd, *, after=None, time_limit=None, retries=None, naive=False,
               env_extra=None, extra=None):  # fmt: skip
        if retries:
            raise Unsupported(
                "no re-run of a task that exits non-zero (--crash-limit covers worker crashes)"
            )
        if after:
            raise Unsupported("dependencies only between tasks of one job file")
        flags = ["--cwd", str(cwd)]
        if time_limit:
            flags += ["--time-limit", f"{time_limit}s"]
        out = self._h("submit", *flags, *(extra or []), "--", *argv, cwd=cwd,
                      env_extra=env_extra).stdout.decode()  # fmt: skip
        m = re.search(r"job ID: (\d+)", out)
        if not m:
            raise RuntimeError(f"hq submit: {out[:300]!r}")
        return f"{m.group(1)}.0"

    def submit_chain(self, argv_a, argv_b, cwd):
        """HQ's dependency mechanism: two tasks in one job file, the second
        with `deps = [0]`."""
        f = self.d / f"chain-{time.monotonic_ns()}.toml"
        f.write_text(
            f'name = "chain"\n\n[[task]]\nid = 0\ncommand = {json.dumps(argv_a)}\n'
            f"cwd = {json.dumps(str(cwd))}\n\n"
            f"[[task]]\nid = 1\ncommand = {json.dumps(argv_b)}\ncwd = {json.dumps(str(cwd))}\n"
            "deps = [0]\n"
        )
        out = self._h("job", "submit-file", str(f), cwd=cwd).stdout.decode()
        m = re.search(r"job ID: (\d+)", out)
        if not m:
            raise RuntimeError(f"hq submit-file: {out[:300]!r}")
        return f"{m.group(1)}.0", f"{m.group(1)}.1"

    def submit_array(self, argv, cwd, n):
        # HQ passes the member index in $HQ_TASK_ID, not by substitution.
        argv = [a.replace("{i}", "${HQ_TASK_ID}") for a in argv]
        jid = self.submit(argv, cwd, extra=["--array", f"0-{n - 1}"]).split(".")[0]
        return [f"{jid}.{i}" for i in range(n)]

    def wait(self, jid, timeout=60.0):
        self._h("job", "wait", jid.split(".")[0], timeout=timeout)

    def result(self, jid):
        job, task = (int(x) for x in jid.split("."))
        info = json.loads(self._h("--output-mode", "json", "job", "info", str(job)).stdout)[0]
        t = next((t for t in info["tasks"] if t["id"] == task), None)
        if t is None:
            return JobResult("queued", None, b"")
        st = t["state"]
        if st not in ("finished", "failed", "canceled", "aborted"):
            return JobResult(st, None, b"")
        err = t.get("error")
        code = 0 if st == "finished" else parse_hq_exit(err)
        # "aborted": a dependent whose dependency failed, never started.
        state = {"finished": "ok", "failed": "failed", "canceled": "cancelled",
                 "aborted": "cancelled"}[st]  # fmt: skip
        if err and "time limit" in err.lower():
            state = "timeout"
        out = self._h("job", "cat", str(job), "stdout", "--tasks", str(task)).stdout
        out += self._h("job", "cat", str(job), "stderr", "--tasks", str(task)).stdout
        return JobResult(state, code, out, str(t.get("worker")), t)

    def cancel(self, jid):
        self._h("job", "cancel", jid.split(".")[0])

    def gpu_placements(self):
        """HQ has no notion of VRAM: the operator declares a per-worker amount
        as a generic `sum` resource and each job asks for some. Here the
        declared amounts are the fixture fleet's free VRAM in MiB."""
        from tasks import FLEET_GB

        args = []
        for host, gb in FLEET_GB.items():
            a = ["--cpus", "4", "--hostname", host]
            if gb is not None:
                a += ["--resource", f"vram=sum({int(gb * 1024)})"]
            args.append(a)
        self.start(resources=args)
        # Worker ids follow registration order, not start order: ask the server.
        listed = json.loads(self._h("--output-mode", "json", "worker", "list").stdout)
        names = {w["id"]: w["configuration"]["hostname"] for w in listed}
        ids = {}
        for need in GPU_JOBS_GB:
            ids[need] = self.submit(["sleep", "0.3"], self.sb.root / "work",
                                    extra=["--resource", f"vram={need * 1024}"])  # fmt: skip
        placements: dict[int, str | None] = {}
        for need, jid in ids.items():
            try:
                r = self.wait_terminal(jid, timeout=10 if need > 31 else 30)
                wid = int(r.host) if r.host and r.host.isdigit() else None
                placements[need] = names.get(wid) if r.state == "ok" else None
            except TimeoutError:
                placements[need] = None
        cap = {h: gb for h, gb in FLEET_GB.items() if gb is not None}
        return placements, cap, "static amounts the operator declares per worker"


# ================================================================== gpushift


class Gpushift(Tool):
    name = "gpushift"
    mcp_reason = "no MCP server; ships Claude Code hooks and slash commands instead"

    def noop_argv(self):
        return [str(self.tools / "gpushift-venv" / "bin" / "gpushift"), "--version"]

    def __init__(self, sb, tools_dir, home_name="gs", fake_gpus_mib: str = "0"):
        super().__init__(sb, tools_dir)
        self.exe = str(self.tools / "gpushift-venv" / "bin" / "gpushift")
        self.home = sb.dir(home_name)
        procs = sb.root / "gpu-procs.json"
        procs.write_text("{}")
        self.env = sb.child_env(
            GPUSHIFT_HOME=str(self.home),
            # No GPU here: gpushift's own test switches stand in for the driver.
            # FAKE_GPU_PROCS={} is "no other program holds GPU memory".
            GPUSHIFT_FAKE_GPUS=fake_gpus_mib,
            GPUSHIFT_FAKE_GPU_PROCS=str(procs),
            GPUSHIFT_FAKE_RAM="65536",
        )
        self.peers: list[Gpushift] = []

    def _g(self, *args, env_extra=None, cwd=None, timeout=60.0):
        return self.sb.run([self.exe, *args], {**self.env, **(env_extra or {})}, cwd=cwd,
                           timeout=timeout)  # fmt: skip

    def version(self):
        return self._g("--version").stdout.decode().split()[-1]

    def start(self, parallel=1, hosts=1):
        (self.home / "config.toml").write_text(
            f'slots = {parallel}\nui_port = 0\ncpu_reserve = 0\n\n[notify]\ndesktop = "off"\n'
        )
        self._g("start")
        wait_until(lambda: self._g("status").returncode == 0, 30, what="gpushift daemon")
        if hosts > 1:
            port = free_port()
            out = self._g("serve", "--listen", f"127.0.0.1:{port}").stdout.decode()
            token = re.search(r"--token (\S+)", out).group(1)
            for k in range(1, hosts):
                peer = Gpushift(self.sb, self.tools, home_name=f"gs-node{k}")
                (peer.home / "config.toml").write_text(
                    f'slots = {parallel}\nui_port = 0\ncpu_reserve = 0\n\n[notify]\ndesktop = "off"\n'
                )
                peer._g("join", f"http://127.0.0.1:{port}", "--token", token, "--name", f"node{k}")
                self.peers.append(peer)
            wait_until(lambda: "online" in self._g("nodes").stdout.decode(), 30,
                       what="gpushift node to join")  # fmt: skip

    def restart(self):
        self._g("stop")
        wait_until(lambda: "daemon: running" not in self._g("status").stdout.decode(), 30,
                   what="gpushift daemon to stop")  # fmt: skip
        self._g("start")

    def submit(self, argv, cwd, *, after=None, time_limit=None, retries=None, naive=False,
               env_extra=None, preset=("--cpu",)):  # fmt: skip
        if time_limit:
            raise Unsupported("no per-job time limit")
        if retries:
            raise Unsupported("no automatic retry (`gpushift retry` re-queues by hand)")
        flags = [*preset, "--json"]
        if after:
            flags += ["--after", after]
        if self.peers:
            flags += ["--node", "any"]
        res = self._g("submit", *flags, "--", *argv, env_extra=env_extra, cwd=cwd)
        try:
            return str(json.loads(res.stdout)["id"])
        except ValueError as e:
            raise RuntimeError(f"gpushift submit: {res.stdout[:300]!r} {res.stderr[:300]!r}") from e

    def wait(self, jid, timeout=60.0):
        self._g("wait", jid, timeout=timeout)

    def result(self, jid):
        j = json.loads(self._g("show", jid, "--json").stdout)
        st = j["state"]
        if st not in ("done", "failed", "cancelled", "canceled", "frozen"):
            return JobResult(st, None, b"", raw=j)
        state = {"done": "ok", "failed": "failed"}.get(st, "cancelled")
        log = Path(j["log"])
        out = strip_gpushift_log(log.read_bytes()) if log.is_file() else b""
        host = j.get("on_node") or "local"
        return JobResult(state, j.get("exit_code"), out, host, j)

    def cancel(self, jid):
        self._g("cancel", jid)

    def gpu_placements(self):
        """Three fake GPUs on one machine with the fixture fleet's free VRAM;
        each job asks for one GPU and its VRAM need."""
        from tasks import FLEET_GB

        gpus = {h: gb for h, gb in FLEET_GB.items() if gb is not None}
        names = list(gpus)
        self.env["GPUSHIFT_FAKE_GPUS"] = ",".join(str(int(gb * 1024)) for gb in gpus.values())
        self.start(parallel=4)
        ids = {
            need: self.submit(
                ["sleep", "0.3"], self.sb.root / "work", preset=("--one", "--vram", f"{need}G")
            )  # fmt: skip
            for need in GPU_JOBS_GB
        }
        placements: dict[int, str | None] = {}
        for need, jid in ids.items():
            try:
                r = self.wait_terminal(jid, timeout=10 if need > 31 else 30)
                g = r.raw.get("gpus") or []
                placements[need] = names[g[0]] if r.state == "ok" and g else None
            except TimeoutError:
                placements[need] = None
        return placements, gpus, "fake GPUs (gpushift's test switch) on one machine"


ALL = {t.name: t for t in (Jobd, Pueue, TaskSpooler, Nq, HyperQueue, Gpushift)}
