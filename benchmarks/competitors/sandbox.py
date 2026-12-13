"""The sandbox every tool in the head-to-head runs inside.

Nothing here may reach a real broker, a systemd unit, a GPU or the network:

- Every child process gets an environment built from scratch (``child_env``),
  never a copy of ours: HOME, TMPDIR and every state dir sit under one temp
  directory, so no tool reads or writes the user's own config or queue.
- PATH is a symlink farm of the system bin dirs minus ``HIDDEN`` (systemd-run,
  systemctl, nvidia-smi, sudo...), so no tool can start a systemd scope,
  register a user unit or read a real GPU, even if it tries.
- Every proxy variable points at a closed loopback port and NO_PROXY covers
  only loopback, so a tool that reaches for the internet over HTTP fails
  instead of leaving the box. Tools talk to their own daemons on 127.0.0.1
  only.
- The jobd broker binds a random free loopback port. ``assert_sandbox_url``
  refuses any jobd URL that is not loopback, or that is the default broker
  port (8765), where a real broker on this machine would be listening.
- Every child carries ``BENCH_SANDBOX_ID`` in its environment; ``reap`` kills
  every process that carries this run's id, daemons that forked themselves
  into the background included.
"""

from __future__ import annotations

import contextlib
import os
import signal
import socket
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

# A real jobd broker listens here by default (job_cli.cli.BASE). Never touch it.
DEFAULT_BROKER_PORT = 8765
# Discard port on loopback: nothing listens there, so a proxied request fails fast.
DEAD_PROXY = "http://127.0.0.1:9"
HIDDEN = frozenset(
    {
        "systemd-run",
        "systemctl",
        "loginctl",
        "busctl",
        "nvidia-smi",
        "rocm-smi",
        "amd-smi",
        "sudo",
        "su",
        "ssh",
        "scp",
        "curl",
        "wget",
    }
)
SYSTEM_BIN_DIRS = ("/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin")


class SandboxViolation(RuntimeError):
    """The harness was about to touch something outside its sandbox."""


def assert_sandbox_url(url: str, expected_port: int) -> str:
    """Return ``url`` if it names this run's loopback broker, else raise."""
    parts = urlsplit(url)
    if parts.scheme != "http" or parts.hostname != "127.0.0.1":
        raise SandboxViolation(f"jobd URL {url!r} is not this sandbox's loopback broker")
    if parts.port == DEFAULT_BROKER_PORT or expected_port == DEFAULT_BROKER_PORT:
        raise SandboxViolation(
            f"jobd URL {url!r} uses the default broker port {DEFAULT_BROKER_PORT}, "
            "where a real broker may be listening"
        )
    if parts.port != expected_port:
        raise SandboxViolation(f"jobd URL {url!r} is not the port this sandbox bound")
    return url


def free_port() -> int:
    """A free loopback port that is never the default broker port."""
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port != DEFAULT_BROKER_PORT:
            return port


def build_path_farm(dest: Path, extra_dirs: list[Path]) -> Path:
    """Symlink every executable on the system bin dirs into ``dest``, minus
    ``HIDDEN``. ``extra_dirs`` (the tools under test, and stand-ins the
    harness wrote itself) come first and are not filtered."""
    dest.mkdir(parents=True, exist_ok=True)
    system = [Path(p) for p in SYSTEM_BIN_DIRS]
    for d in [*extra_dirs, *system]:
        if not d.is_dir():
            continue
        for f in d.iterdir():
            if (d in system and f.name in HIDDEN) or (dest / f.name).is_symlink():
                continue
            if f.is_file() and os.access(f, os.X_OK):
                (dest / f.name).symlink_to(f.resolve())
    return dest


@dataclass
class Sandbox:
    root: Path
    run_id: str
    path_dir: Path
    _procs: list[subprocess.Popen] = field(default_factory=list)

    @classmethod
    def create(cls, base: Path | None, tool_dirs: list[Path]) -> Sandbox:
        root = Path(tempfile.mkdtemp(prefix="jobd-bench-", dir=base))
        run_id = uuid.uuid4().hex
        sb = cls(root=root, run_id=run_id, path_dir=root / "bin")
        build_path_farm(sb.path_dir, tool_dirs)
        for d in ("home", "tmp", "work"):
            (root / d).mkdir()
        return sb

    def dir(self, name: str) -> Path:
        p = self.root / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def child_env(self, **extra: str) -> dict[str, str]:
        env = {
            "PATH": str(self.path_dir),
            "HOME": str(self.root / "home"),
            "TMPDIR": str(self.root / "tmp"),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "TERM": "dumb",
            "COLUMNS": "200",
            "NO_COLOR": "1",
            "XDG_CONFIG_HOME": str(self.root / "home" / ".config"),
            "XDG_STATE_HOME": str(self.root / "home" / ".local" / "state"),
            "XDG_DATA_HOME": str(self.root / "home" / ".local" / "share"),
            "XDG_CACHE_HOME": str(self.root / "home" / ".cache"),
            "XDG_RUNTIME_DIR": str(self.dir("run")),
            "BENCH_SANDBOX_ID": self.run_id,
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
        }
        for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy"):
            env[var] = DEAD_PROXY
        env.update(extra)
        return env

    def popen(self, argv: list[str], env: dict[str, str], log_name: str, cwd: Path | None = None):
        """Start a long-running child with output to a log file, never a pipe
        (a daemon that inherits a pipe keeps the reader blocked forever)."""
        # Popen gives the child its own copy of the descriptor, so ours is
        # closed as soon as the child has started; the child's copy lives as
        # long as the child (and anything it forks).
        with open(self.root / f"{log_name}.log", "ab") as log:
            p = subprocess.Popen(  # nosec B603 - argv built by the harness, no shell
                argv,
                env=env,
                cwd=cwd or self.root / "work",
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        self._procs.append(p)
        return p

    def run(
        self,
        argv: list[str],
        env: dict[str, str],
        cwd: Path | None = None,
        timeout: float = 60.0,
        check: bool = False,
    ) -> subprocess.CompletedProcess[bytes]:
        """Run a short client command; output is captured to temp files, not
        pipes, so a client that forks a daemon cannot hold us."""
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            p = subprocess.run(  # nosec B603 - argv built by the harness, no shell
                argv,
                env=env,
                cwd=cwd or self.root / "work",
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                timeout=timeout,
                check=False,
            )
            out.seek(0)
            err.seek(0)
            res = subprocess.CompletedProcess(argv, p.returncode, out.read(), err.read())
        if check and res.returncode != 0:
            raise RuntimeError(
                f"{argv[:3]} exited {res.returncode}: {res.stderr.decode(errors='replace')[-500:]}"
            )
        return res

    def pids(self) -> list[int]:
        """Every live process whose environment carries this run's id."""
        needle = f"BENCH_SANDBOX_ID={self.run_id}".encode()
        found = []
        for d in Path("/proc").iterdir():
            if not d.name.isdigit():
                continue
            try:
                if needle in (d / "environ").read_bytes().split(b"\0"):
                    found.append(int(d.name))
            except OSError:
                continue
        return found

    def rss_kib(self, pids: list[int]) -> int:
        total = 0
        for pid in pids:
            with contextlib.suppress(OSError):
                for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
        return total

    def reap(self, grace: float = 3.0) -> None:
        """Stop every process this sandbox started, forked daemons included."""
        for sig in (signal.SIGTERM, signal.SIGKILL):
            pids = [p for p in self.pids() if p != os.getpid()]
            for pid in pids:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.kill(pid, sig)
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline and any(_alive(p) for p in pids):
                time.sleep(0.05)
        for p in self._procs:
            with contextlib.suppress(Exception):
                p.wait(timeout=1)
        self._procs.clear()


def _alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def wait_until(pred, timeout: float, interval: float = 0.05, what: str = "condition"):
    """Poll ``pred`` until it returns a truthy value; raise TimeoutError with
    ``what`` if it never does. Returns that value."""
    deadline = time.monotonic() + timeout
    last_exc: Exception | None = None
    while time.monotonic() < deadline:
        try:
            v = pred()
        except Exception as e:  # a daemon that is still starting refuses connections
            last_exc = e
            v = None
        if v:
            return v
        time.sleep(interval)
    raise TimeoutError(f"timed out after {timeout}s waiting for {what}: {last_exc!r}")
