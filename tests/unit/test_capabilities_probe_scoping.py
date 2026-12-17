"""`capabilities` probes where one bad device or supply decided the whole answer.

Three probes read a list of things (GPUs, power supplies) or a pair of calls
(NVML init and shutdown) and let one failing member decide for all of them:

- `_max_cuda_vram_gb`: one GPU whose handle or memory query raised (a card
  NVML reports as lost) made the whole answer 0, so a host with a healthy
  24 GB card beside it advertised no `cuda-Ngb` tier at all.
- `_has_nvidia`: an `nvmlInit()` that succeeded followed by an
  `nvmlShutdown()` that raised answered False: the GPU it had just found was
  reported as absent, so `detect()` gave `gpu=False` on a GPU host.
- `_on_battery`: a battery-powered peripheral (a wireless mouse's
  `hidpp_battery_*`, `scope` = `Device`) has `type` = `Battery` and is
  usually `Discharging`, so a desktop or a laptop on mains with a wireless
  mouse was tagged `low-power`. And one battery with no `status`, or one
  supply that could not be read, answered None before a discharging battery
  read after it, so the answer depended on `iterdir` order.

Every tree here is real files under `tmp_path`; `Ordered` only fixes the order
`iterdir` yields them in, so each order is tried. `pynvml` is always a stand-in.
"""

from __future__ import annotations

import itertools
import sys
from types import SimpleNamespace

import pytest

import jobd.worker.capabilities as caps

GIB = 1024**3


# --- _max_cuda_vram_gb: one card cannot zero the rest ------------------------


def fake_nvml(totals, *, bad=frozenset(), bad_call="nvmlDeviceGetMemoryInfo"):
    """A `pynvml` with one card per entry of `totals` (bytes); cards whose index
    is in `bad` raise from `bad_call`, as NVML does for a GPU that fell off the bus."""
    calls: list[tuple] = []

    def handle(i):
        calls.append(("nvmlDeviceGetHandleByIndex", i))
        if bad_call == "nvmlDeviceGetHandleByIndex" and i in bad:
            raise RuntimeError("NVML_ERROR_GPU_IS_LOST")
        return i

    def memory(h):
        calls.append(("nvmlDeviceGetMemoryInfo", h))
        if bad_call == "nvmlDeviceGetMemoryInfo" and h in bad:
            raise RuntimeError("NVML_ERROR_GPU_IS_LOST")
        return SimpleNamespace(total=totals[h])

    mod = SimpleNamespace(
        nvmlInit=lambda: calls.append(("nvmlInit",)),
        nvmlDeviceGetCount=lambda: len(totals),
        nvmlDeviceGetHandleByIndex=handle,
        nvmlDeviceGetMemoryInfo=memory,
        nvmlShutdown=lambda: calls.append(("nvmlShutdown",)),
    )
    return mod, calls


@pytest.mark.parametrize("bad_call", ["nvmlDeviceGetMemoryInfo", "nvmlDeviceGetHandleByIndex"])
def test_a_lost_card_does_not_zero_the_healthy_card_beside_it(monkeypatch, bad_call):
    """Card 0 is lost, card 1 is a healthy 24 GB card: the answer is 24, every
    card is asked, and NVML is shut down once. The control: no card lost."""
    for bad in ({0}, {1}):
        mod, calls = fake_nvml([24 * GIB, 24 * GIB], bad=bad, bad_call=bad_call)
        monkeypatch.setitem(sys.modules, "pynvml", mod)
        assert caps._max_cuda_vram_gb() == 24, (bad, bad_call)
        assert ("nvmlDeviceGetHandleByIndex", 1) in calls
        assert calls[-1] == ("nvmlShutdown",)
        assert calls.count(("nvmlShutdown",)) == 1

    mod, _ = fake_nvml([8 * GIB, 24 * GIB])
    monkeypatch.setitem(sys.modules, "pynvml", mod)
    assert caps._max_cuda_vram_gb() == 24


def test_every_card_lost_is_still_zero(monkeypatch):
    mod, calls = fake_nvml([24 * GIB, 16 * GIB], bad={0, 1})
    monkeypatch.setitem(sys.modules, "pynvml", mod)
    assert caps._max_cuda_vram_gb() == 0
    assert calls[-1] == ("nvmlShutdown",)


def test_a_lost_card_still_lets_detect_advertise_the_healthy_cards_tiers(monkeypatch, tmp_path):
    """Through the real `_auto_tags` and `detect`: the healthy 24 GB card's tiers
    are advertised although card 0 is lost."""
    mod, _ = fake_nvml([24 * GIB, 24 * GIB], bad={0})
    monkeypatch.setitem(sys.modules, "pynvml", mod)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("JOBD_WORKER_CONFIG", raising=False)
    monkeypatch.delenv("JOBD_WORKER_TAGS", raising=False)
    monkeypatch.setattr(caps, "_has_nvidia", lambda: True)
    monkeypatch.setattr(caps, "_wsl", lambda: False)
    monkeypatch.setattr(caps, "_on_battery", lambda: None)
    monkeypatch.setattr(caps, "shutil", SimpleNamespace(which=lambda name: None))
    tags = caps.detect().tags
    assert [t for t in tags if t.startswith("cuda")] == [
        "cuda",
        "cuda-8gb",
        "cuda-12gb",
        "cuda-16gb",
        "cuda-24gb",
    ]


# --- _has_nvidia: a failed shutdown does not unfind the GPU ------------------


def nvml_only(monkeypatch, *, init_raises=False, shutdown_raises=False):
    """No file signal; NVML decides. Returns the calls made to it."""
    calls: list[str] = []

    def init():
        calls.append("init")
        if init_raises:
            raise RuntimeError("NVML Shared Library Not Found")

    def shutdown():
        calls.append("shutdown")
        if shutdown_raises:
            raise RuntimeError("NVML_ERROR_UNINITIALIZED")

    monkeypatch.setattr(caps, "shutil", SimpleNamespace(which=lambda name: None))
    monkeypatch.setattr(caps, "Path", lambda p: SimpleNamespace(exists=lambda: False))
    monkeypatch.setitem(
        sys.modules, "pynvml", SimpleNamespace(nvmlInit=init, nvmlShutdown=shutdown)
    )
    return calls


def test_an_init_that_succeeded_is_a_gpu_even_when_shutdown_raises(monkeypatch):
    calls = nvml_only(monkeypatch, shutdown_raises=True)
    assert caps._has_nvidia() is True
    assert calls == ["init", "shutdown"]
    # the controls: a clean shutdown is a GPU, an init that raises is none
    calls = nvml_only(monkeypatch)
    assert caps._has_nvidia() is True
    assert calls == ["init", "shutdown"]
    calls = nvml_only(monkeypatch, init_raises=True)
    assert caps._has_nvidia() is False
    assert calls == ["init"]


# --- _on_battery: system batteries only, and the same answer in any order ----


class Ordered:
    """`_POWER_SUPPLY_ROOT` over a real directory whose `iterdir` yields the
    entries in the order the test gives, so an order-dependent answer shows."""

    def __init__(self, root, order):
        self.root = root
        self.order = order

    def exists(self):
        return self.root.exists()

    def iterdir(self):
        return iter([self.root / name for name in self.order])


def build(root, supplies):
    """`supplies`: name -> dict of sysfs attribute -> value; a value of `DIR`
    makes that attribute a directory, so reading it raises IsADirectoryError."""
    root.mkdir()
    for name, attrs in supplies.items():
        d = root / name
        d.mkdir()
        for attr, value in attrs.items():
            if value is DIR:
                (d / attr).mkdir()
            else:
                (d / attr).write_text(value + "\n")
    return root


DIR = object()


def answers_in_every_order(monkeypatch, root):
    names = sorted(p.name for p in root.iterdir())
    got = set()
    for order in itertools.permutations(names):
        monkeypatch.setattr(caps, "_POWER_SUPPLY_ROOT", Ordered(root, order))
        got.add(caps._on_battery())
    return got


def test_a_peripheral_battery_is_not_the_hosts_battery(monkeypatch, tmp_path):
    """A wireless mouse's battery (`scope` Device, discharging) does not make the
    host `low-power`: beside a full laptop battery the answer is False, and
    alone (a desktop) it is None, as a desktop with no battery is. The control:
    a system battery that is discharging is True, with or without a `scope`."""
    mouse = {"type": "Battery", "scope": "Device", "status": "Discharging"}
    cases = {
        "laptop on mains, wireless mouse": (
            {"BAT0": {"type": "Battery", "status": "Full"}, "hidpp_battery_0": mouse},
            {False},
        ),
        "desktop, wireless mouse": ({"AC": {"type": "Mains"}, "hidpp_battery_0": mouse}, {None}),
        "system scope discharging": (
            {"BAT0": {"type": "Battery", "scope": "System", "status": "Discharging"}},
            {True},
        ),
        "no scope discharging, beside a mouse": (
            {"BAT0": {"type": "Battery", "status": "Discharging"}, "hidpp_battery_0": mouse},
            {True},
        ),
    }
    got = {
        label: answers_in_every_order(monkeypatch, build(tmp_path / str(i), tree))
        for i, (label, (tree, _)) in enumerate(cases.items())
    }
    assert got == {label: want for label, (_, want) in cases.items()}


def test_a_discharging_battery_wins_in_any_order(monkeypatch, tmp_path):
    """A battery with no `status`, or a supply whose `type` cannot be read, beside
    a discharging battery: True, whichever is read first. The controls: each
    alone, or beside a full battery, is still None (unknown)."""
    discharging = {"type": "Battery", "status": "Discharging"}
    full = {"type": "Battery", "status": "Full"}
    no_status = {"type": "Battery"}
    unreadable = {"type": DIR}
    cases = {
        "no status beside discharging": ({"BAT0": no_status, "BAT1": discharging}, {True}),
        "unreadable beside discharging": ({"BAT0": unreadable, "BAT1": discharging}, {True}),
        "no status beside full": ({"BAT0": no_status, "BAT1": full}, {None}),
        "unreadable beside full": ({"BAT0": unreadable, "BAT1": full}, {None}),
        "no status alone": ({"BAT0": no_status}, {None}),
        "unreadable alone": ({"BAT0": unreadable}, {None}),
        "unreadable status beside discharging": (
            {"BAT0": {"type": "Battery", "status": DIR}, "BAT1": discharging},
            {True},
        ),
        "unreadable scope beside full": (
            {"BAT0": {"type": "Battery", "scope": DIR, "status": "Full"}},
            {None},
        ),
    }
    got = {
        label: answers_in_every_order(monkeypatch, build(tmp_path / str(i), tree))
        for i, (label, (tree, _)) in enumerate(cases.items())
    }
    assert got == {label: want for label, (_, want) in cases.items()}


def test_an_unlistable_root_is_unknown(monkeypatch, tmp_path):
    """`iterdir` on a root that exists but cannot be listed (here a file) is
    None, not a crash. The control: the same name as a directory with a full
    battery in it."""
    root = tmp_path / "power_supply"
    root.write_text("not a directory\n")
    monkeypatch.setattr(caps, "_POWER_SUPPLY_ROOT", root)
    assert caps._on_battery() is None
    root.unlink()
    build(root, {"BAT0": {"type": "Battery", "status": "Full"}})
    assert caps._on_battery() is False
