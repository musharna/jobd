"""Self-describe worker capabilities for the jobd broker.

Detects:
- arch (x86_64 / arm64 / arm7 / etc.)
- os (linux / darwin / windows)
- gpu (NVIDIA present)
- tags (cuda, nvidia-smi, python3, R, docker, ffmpeg, wsl, always-on, low-power)

Layered overrides (later wins):
  auto-detect  <  $JOBD_WORKER_TAGS (appends)  <  ~/.config/jobd/worker.yaml
"""

from __future__ import annotations

import contextlib
import os
import platform
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

_POWER_SUPPLY_ROOT = Path("/sys/class/power_supply")

_ARCH_MAP = {
    "x86_64": "x86_64",
    "amd64": "x86_64",
    "aarch64": "arm64",
    "arm64": "arm64",
    "armv7l": "arm7",
    "arm": "arm7",
}


@dataclass
class Capabilities:
    arch: str = "unknown"
    os: str = "unknown"
    gpu: bool = False
    tags: list[str] = field(default_factory=list)
    # How detect() built `tags` around the power-supply reading: the tags it
    # probed other than the power tag, and the $JOBD_WORKER_TAGS appended after
    # it. None when worker.yaml replaced the tags (the operator's list stands)
    # or the object was built by hand.
    power_recipe: tuple[tuple[str, ...], tuple[str, ...]] | None = field(
        default=None, compare=False, repr=False
    )


def with_current_power(caps: Capabilities) -> Capabilities:
    """`caps` with the power tag read now, as detect() would build it: the rest
    of detection is fixed for a worker's lifetime (and probes NVML), but
    `always-on` / `low-power` follow the plug. Capabilities detect() did not
    build (no recipe) are returned as they are."""
    recipe = getattr(caps, "power_recipe", None)
    if recipe is None:
        return caps
    probed, env = recipe
    tags = _with_env_tags([*probed, *_power_tags()], env)
    return caps if tags == caps.tags else replace(caps, tags=tags)


def _has_nvidia() -> bool:
    if shutil.which("nvidia-smi"):
        return True
    if Path("/usr/lib/wsl/lib/nvidia-smi").exists():
        return True
    try:
        if Path("/proc/driver/nvidia/version").exists():
            return True
    except OSError:
        pass
    try:
        import pynvml

        pynvml.nvmlInit()
    except Exception:
        return False
    # The init answered the question; a shutdown that fails does not unfind the GPU.
    with contextlib.suppress(Exception):
        pynvml.nvmlShutdown()
    return True


# VRAM tier thresholds in GiB. A worker advertises every tier its total VRAM
# exceeds — so a 32 GB GPU advertises cuda + cuda-8gb + cuda-12gb + cuda-16gb
# + cuda-24gb + cuda-32gb. Jobs that just want "any CUDA" stay on `cuda`.
# A job's cuda-Ngb tag is also its VRAM request when vram_gb is unset
# (matcher._vram_request_gb), so cuda-32gb alone never fits a 32 GB card.
# 8 GB is the floor so an RTX 2080-class GPU advertises a discoverable tier.
_CUDA_TIERS_GB = (8, 12, 16, 24, 32)


def _max_cuda_vram_gb() -> int:
    """Return total VRAM (GB, rounded to nearest int) of the largest visible
    NVIDIA GPU.

    Round-to-nearest, not floor: NVIDIA GPUs are sold in clean nominal sizes
    (12 / 16 / 24 / 32 GB) but the driver reserves a slice, so a 12 GB card
    reports ~11.6 GiB. Floor would push it below the cuda-12gb threshold and
    the GPU silently fails to advertise its own class. Rounding to 12 is the
    intuitive answer.

    Returns 0 if pynvml isn't available or no devices are visible. A device
    whose handle or memory query raises (a GPU NVML reports as lost) is
    skipped: the cards beside it still count.
    """
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            count = pynvml.nvmlDeviceGetCount()
            best = 0
            for i in range(count):
                try:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                except Exception:
                    continue
                gb = round(info.total / (1024**3))
                if gb > best:
                    best = gb
            return best
        finally:
            with contextlib.suppress(Exception):
                pynvml.nvmlShutdown()
    except Exception:
        return 0


def _cuda_tier_tags(total_gb: int) -> list[str]:
    """All cuda-Ngb tags whose threshold the GPU's total VRAM meets."""
    return [f"cuda-{t}gb" for t in _CUDA_TIERS_GB if total_gb >= t]


def _wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def _system_battery_status(supply: Path) -> str | None:
    """The `status` of `supply` if it is one of the host's own batteries, None if
    it is not a battery or is a peripheral's (`scope` Device: a wireless mouse
    or headset). Raises OSError if any of it cannot be read, FileNotFoundError
    for a battery with no `status`."""
    type_f = supply / "type"
    if not type_f.exists() or type_f.read_text().strip() != "Battery":
        return None
    scope_f = supply / "scope"
    if scope_f.exists() and scope_f.read_text().strip() == "Device":
        return None
    return (supply / "status").read_text().strip()


def _on_battery() -> bool | None:
    """Return True if any of the host's batteries reports Discharging, False if
    there is one and none are, None if unknown (no battery, or one that could
    not be read). Peripheral batteries (`scope` Device) are not the host's.
    The answer does not depend on the order the supplies are listed in."""
    try:
        if not _POWER_SUPPLY_ROOT.exists():
            return None
        supplies = list(_POWER_SUPPLY_ROOT.iterdir())
    except OSError:
        return None
    found_any = False
    unknown = False
    for p in supplies:
        try:
            status = _system_battery_status(p)
        except OSError:
            unknown = True
            continue
        if status is None:
            continue
        if status == "Discharging":
            return True
        found_any = True
    if unknown or not found_any:
        return None
    return False


def _auto_tags() -> list[str]:
    tags: list[str] = []
    for tool in ("python3", "R", "docker", "ffmpeg", "nvidia-smi"):
        if shutil.which(tool):
            tags.append(tool)
    py_ver = f"python{platform.python_version_tuple()[0]}.{platform.python_version_tuple()[1]}"
    if py_ver not in tags:
        tags.append(py_ver)
    if _has_nvidia():
        if "cuda" not in tags:
            tags.append("cuda")
        # Granularity tags: a job that needs a specific VRAM floor can ask for
        # `cuda-32gb` instead of `cuda`. Without these, `needs:["cuda"]` would
        # match any CUDA host (incl. a 12 GB laptop GPU) — surprising when the
        # user thought of "CUDA work" as desktop-only by default.
        for t in _cuda_tier_tags(_max_cuda_vram_gb()):
            if t not in tags:
                tags.append(t)
    if _wsl():
        tags.append("wsl")
    tags.extend(_power_tags())
    return tags


# The tags read from the power supply, which change while a worker runs.
POWER_TAGS = ("always-on", "low-power")


def _power_tags() -> list[str]:
    """`always-on` on a battery host plugged in, `low-power` on one running on
    battery, neither when that is unknown."""
    battery = _on_battery()
    if battery is False:
        return ["always-on"]
    if battery is True:
        return ["low-power"]
    return []


def _with_env_tags(tags: list[str], env: list[str] | tuple[str, ...]) -> list[str]:
    """`tags` with each $JOBD_WORKER_TAGS tag not already in it appended."""
    for t in env:
        if t not in tags:
            tags.append(t)
    return tags


def _env_extra_tags() -> list[str]:
    raw = os.environ.get("JOBD_WORKER_TAGS", "")
    return [t.strip() for t in raw.split(",") if t.strip()]


def _config_path() -> Path | None:
    envp = os.environ.get("JOBD_WORKER_CONFIG")
    if envp:
        return Path(envp)
    default = Path.home() / ".config" / "jobd" / "worker.yaml"
    return default if default.exists() else None


class WorkerConfigError(ValueError):
    """worker.yaml exists (or was named) but cannot be used as written."""


def _load_config_overrides() -> dict:
    """The overrides in worker.yaml: {} when there is no file or it is empty.

    A file that is named but missing, unreadable, not UTF-8, not YAML, or not a
    mapping raises WorkerConfigError. It used to read as no overrides, so a typo
    in the file silently dropped every key in it, `gpu: false` included: a host
    held off GPU work went on advertising its GPU and took GPU jobs.
    """
    p = _config_path()
    if p is None:
        return {}
    source = "JOBD_WORKER_CONFIG" if os.environ.get("JOBD_WORKER_CONFIG") else "default path"
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError, ValueError) as e:
        raise WorkerConfigError(
            f"worker config {str(p)!r} ({source}) cannot be read: {type(e).__name__}: {e}"
        ) from e
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise WorkerConfigError(
            f"worker config {str(p)!r} must be a mapping of keys (arch, os, gpu, tags), "
            f"got a {type(data).__name__}: {data!r}"
        )
    if "tags" in data and not isinstance(data["tags"], list):
        raise WorkerConfigError(
            f"worker config {str(p)!r}: tags must be a list, e.g. [cuda, always-on], "
            f"got {data['tags']!r}"
        )
    # bool("false") is True: a quoted `gpu: "false"` would turn the opt-out on its head.
    if "gpu" in data and data["gpu"] not in (True, False):
        raise WorkerConfigError(
            f"worker config {str(p)!r}: gpu must be true or false, got {data['gpu']!r}"
        )
    return data


def detect() -> Capabilities:
    """Return the current host's capabilities, honoring overrides."""
    raw_machine = platform.machine().lower()
    arch = _ARCH_MAP.get(raw_machine, raw_machine or "unknown")
    system = platform.system().lower()  # linux / darwin / windows
    if system not in ("linux", "darwin", "windows"):
        system = "unknown"
    gpu = _has_nvidia()
    tags = _auto_tags()
    env = _env_extra_tags()
    recipe: tuple[tuple[str, ...], tuple[str, ...]] | None = (
        tuple(t for t in tags if t not in POWER_TAGS),
        tuple(env),
    )

    # env var appends
    tags = _with_env_tags(tags, env)

    # config-file overrides (arch, os, gpu, tags — replaces if provided)
    ov = _load_config_overrides()
    if "arch" in ov:
        arch = str(ov["arch"])
    if "os" in ov:
        system = str(ov["os"])
    if "gpu" in ov:
        gpu = bool(ov["gpu"])
    if "tags" in ov:
        tags = [str(t) for t in ov["tags"]]
        recipe = None

    return Capabilities(arch=arch, os=system, gpu=gpu, tags=tags, power_recipe=recipe)
