"""`capabilities._auto_tags` compared whole: what it asks the host and the list it builds.

The nightly mutation run (#189) left 24 of the 41 mutants of `_auto_tags` alive.
`tests/test_capabilities.py` reaches it only through `detect()`, with
`shutil.which` answering for nvidia-smi and python3 alone, `_on_battery()` the
real answer of whatever machine runs the suite, and `in` checks for a tag or
two. So the R, docker and ffmpeg tags, the python version tag, both power tags
and the order of the list were never observed. Two more mutants (a `None` where
the python tag goes) died only because that `None` crashed an unrelated
`startswith` in another test.

Every probe `_auto_tags` makes is replaced here by a stand-in that records the
question and gives the answer a test chose, so each test compares the whole list
and the whole sequence of questions, and the machine that runs the suite cannot
change either. The last two tests drive the real `shutil.which` (over a PATH of
stub executables) and the real `_on_battery` (over a fake power-supply tree),
because a stand-in only encodes what its author believes the host answers.

Two mutants stay alive on purpose, and are equivalent: in `if "cuda" not in
tags`, the string is compared with a list that holds only the five tool names
and `python{major}.{minor}`, so the guard is true whatever the string says.

Nothing here starts a process or touches NVML: the GPU probes are always
stand-ins, and `which` only looks for files.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import jobd.worker.capabilities as caps

# The tools `_auto_tags` looks for, in the order it looks: the order of the tags.
TOOLS = ("python3", "R", "docker", "ffmpeg", "nvidia-smi")
# Three different parts, so reading the wrong part of the tuple shows.
VERSION = ("3", "11", "9")
PY = "python3.11"

# Taken at import, before any test replaces it, so a stand-in built twice in one
# test wraps the real function and not the previous stand-in.
_REAL_CUDA_TIER_TAGS = caps._cuda_tier_tags

ASKED_FOR_TOOLS = [("which", t) for t in TOOLS]


def run_auto_tags(
    monkeypatch,
    *,
    on_path=(),
    version=VERSION,
    nvidia=False,
    vram_gb=0,
    wsl=False,
    battery=None,
):
    """Run `_auto_tags` on a host that answers as told.

    Returns the list it built and every question it asked, in order. The tier
    table is the real `_cuda_tier_tags`, called through a recorder, so the tags
    a card gets are the shipped ones and its argument is on the record.
    """
    asked: list[tuple] = []

    def which(name):
        asked.append(("which", name))
        return f"/stub/bin/{name}" if name in on_path else None

    def has_nvidia():
        asked.append(("has_nvidia",))
        return nvidia

    def max_cuda_vram_gb():
        asked.append(("max_cuda_vram_gb",))
        return vram_gb

    def cuda_tier_tags(total_gb):
        asked.append(("cuda_tier_tags", total_gb))
        return _REAL_CUDA_TIER_TAGS(total_gb)

    def is_wsl():
        asked.append(("wsl",))
        return wsl

    def on_battery():
        asked.append(("on_battery",))
        return battery

    monkeypatch.setattr(caps, "shutil", SimpleNamespace(which=which))
    monkeypatch.setattr(caps, "platform", SimpleNamespace(python_version_tuple=lambda: version))
    monkeypatch.setattr(caps, "_has_nvidia", has_nvidia)
    monkeypatch.setattr(caps, "_max_cuda_vram_gb", max_cuda_vram_gb)
    monkeypatch.setattr(caps, "_cuda_tier_tags", cuda_tier_tags)
    monkeypatch.setattr(caps, "_wsl", is_wsl)
    monkeypatch.setattr(caps, "_on_battery", on_battery)
    return caps._auto_tags(), asked


def test_a_tool_is_tagged_by_name_when_which_finds_it_and_only_then(monkeypatch):
    """Each case is a PATH; the literal is the tags that PATH must produce.

    A tool absent from the PATH is absent from the list (the empty PATH and every
    single-tool PATH show it for the other four), and a present one is there under
    its own spelling: `R` is not `r`, `nvidia-smi` is not `NVIDIA-SMI`. The last
    PATH names the tools in the reverse of the order `_auto_tags` asks for them:
    the list follows the asking, not the PATH.
    """
    cases = {
        (): [PY],
        ("python3",): ["python3", PY],
        ("R",): ["R", PY],
        ("docker",): ["docker", PY],
        ("ffmpeg",): ["ffmpeg", PY],
        ("nvidia-smi",): ["nvidia-smi", PY],
        tuple(reversed(TOOLS)): ["python3", "R", "docker", "ffmpeg", "nvidia-smi", PY],
    }
    got = {on_path: run_auto_tags(monkeypatch, on_path=on_path)[0] for on_path in cases}
    assert got == cases


def test_it_asks_which_about_each_tool_by_name_and_nothing_else_on_a_plain_host(monkeypatch):
    tags, asked = run_auto_tags(monkeypatch, on_path=())
    assert tags == [PY]
    assert asked == [*ASKED_FOR_TOOLS, ("has_nvidia",), ("wsl",), ("on_battery",)]


def test_the_python_tag_is_major_dot_minor_of_the_interpreter_and_nothing_else(monkeypatch):
    """Never the micro version, never the same part twice, never padded."""
    cases = {
        ("3", "11", "9"): [PY],
        ("3", "9", "18"): ["python3.9"],
        ("4", "0", "1"): ["python4.0"],
    }
    got = {v: run_auto_tags(monkeypatch, version=v)[0] for v in cases}
    assert got == cases


def test_a_cuda_host_gets_cuda_then_every_tier_its_vram_meets_and_a_plain_host_neither(
    monkeypatch,
):
    """The tiers come from the largest card `_max_cuda_vram_gb` reports, after `cuda`.

    A host with no NVIDIA signal gets neither, whatever VRAM the probe would have
    said, and is not asked for it: reading VRAM initializes NVML.
    """
    two_tiers = ["cuda", "cuda-8gb", "cuda-12gb"]
    all_tiers = [*two_tiers, "cuda-16gb", "cuda-24gb", "cuda-32gb"]
    cases = {
        0: ["cuda"],
        7: ["cuda"],
        8: ["cuda", "cuda-8gb"],
        11: ["cuda", "cuda-8gb"],
        12: two_tiers,
        15: two_tiers,
        16: [*two_tiers, "cuda-16gb"],
        24: [*two_tiers, "cuda-16gb", "cuda-24gb"],
        32: all_tiers,
        48: all_tiers,
    }
    got = {}
    asked_by_vram = {}
    for vram_gb in cases:
        tags, asked = run_auto_tags(monkeypatch, nvidia=True, vram_gb=vram_gb)
        got[vram_gb] = tags
        asked_by_vram[vram_gb] = asked
    assert got == {vram_gb: [PY, *tags] for vram_gb, tags in cases.items()}
    # the tier table is asked once, with the probe's own answer, between the
    # NVIDIA check and the WSL check
    assert asked_by_vram == {
        vram_gb: [
            *ASKED_FOR_TOOLS,
            ("has_nvidia",),
            ("max_cuda_vram_gb",),
            ("cuda_tier_tags", vram_gb),
            ("wsl",),
            ("on_battery",),
        ]
        for vram_gb in cases
    }

    # the control: no NVIDIA signal, 32 GB available to be reported
    tags, asked = run_auto_tags(monkeypatch, nvidia=False, vram_gb=32)
    assert tags == [PY]
    assert asked == [*ASKED_FOR_TOOLS, ("has_nvidia",), ("wsl",), ("on_battery",)]


def test_the_wsl_tag_is_there_exactly_when_the_host_is_wsl(monkeypatch):
    got = {wsl: run_auto_tags(monkeypatch, wsl=wsl)[0] for wsl in (True, False)}
    assert got == {True: [PY, "wsl"], False: [PY]}


def test_a_host_on_battery_is_low_power_one_that_is_not_is_always_on_an_unknown_one_neither(
    monkeypatch,
):
    """`_on_battery()` answers False (a battery, none discharging), True (one is
    discharging) or None (no battery to read). None is "unknown", not "mains": it
    gets no power tag, and the one tag each other answer gets is its own."""
    got = {b: run_auto_tags(monkeypatch, battery=b)[0] for b in (False, True, None)}
    assert got == {False: [PY, "always-on"], True: [PY, "low-power"], None: [PY]}


def test_a_host_with_everything_lists_tools_python_cuda_tiers_wsl_power_in_that_order(
    monkeypatch,
):
    expected = [
        "python3",
        "R",
        "docker",
        "ffmpeg",
        "nvidia-smi",
        PY,
        "cuda",
        "cuda-8gb",
        "cuda-12gb",
        "cuda-16gb",
        "cuda-24gb",
        "cuda-32gb",
        "wsl",
    ]
    got = {
        battery: run_auto_tags(
            monkeypatch,
            on_path=TOOLS,
            nvidia=True,
            vram_gb=32,
            wsl=True,
            battery=battery,
        )[0]
        for battery in (False, True)
    }
    assert got == {False: [*expected, "always-on"], True: [*expected, "low-power"]}


def test_real_which_over_a_path_of_stub_executables(monkeypatch, tmp_path):
    """No stand-in for `which`: the real `shutil.which` over a PATH holding only
    what this test put there, since the PATH a worker runs under is what decides
    its tool tags. The GPU, WSL and battery probes stay stand-ins (NVML and the
    host's /proc and /sys are the machine's, not the test's); the python tag is
    checked against `sys.version_info`, not against `platform` again."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    monkeypatch.setenv("PATH", str(bindir))
    monkeypatch.setattr(caps, "_has_nvidia", lambda: False)
    monkeypatch.setattr(caps, "_wsl", lambda: False)
    monkeypatch.setattr(caps, "_on_battery", lambda: None)
    py = f"python{sys.version_info.major}.{sys.version_info.minor}"

    def stub(name):
        path = bindir / name
        path.write_text("#!/bin/sh\nexit 0\n")
        path.chmod(0o755)

    empty = caps._auto_tags()
    for name in ("python3", "docker", "nvidia-smi"):
        stub(name)
    some = caps._auto_tags()
    for name in ("R", "ffmpeg"):
        stub(name)
    every = caps._auto_tags()

    assert empty == [py]
    assert some == ["python3", "docker", "nvidia-smi", py]
    assert every == ["python3", "R", "docker", "ffmpeg", "nvidia-smi", py]


def test_real_on_battery_over_a_fake_power_supply_tree(monkeypatch, tmp_path):
    """No stand-in for `_on_battery`: the real function reads a tree laid out the
    way the kernel lays out /sys/class/power_supply, and `_auto_tags` turns its
    answer into the tag. Every other probe is a stand-in. Each supply holds only
    the files `_on_battery` reads today (`type`, and `status` for a battery); give
    the tree more if that function learns to read more."""
    monkeypatch.setattr(caps, "shutil", SimpleNamespace(which=lambda name: None))
    monkeypatch.setattr(caps, "platform", SimpleNamespace(python_version_tuple=lambda: VERSION))
    monkeypatch.setattr(caps, "_has_nvidia", lambda: False)
    monkeypatch.setattr(caps, "_wsl", lambda: False)

    def tree(name, supplies):
        root = tmp_path / name
        root.mkdir()
        for supply, (kind, status) in supplies.items():
            d = root / supply
            d.mkdir()
            (d / "type").write_text(kind + "\n")
            if status is not None:
                (d / "status").write_text(status + "\n")
        return root

    roots = {
        "discharging": tree("a", {"BAT0": ("Battery", "Discharging"), "AC": ("Mains", None)}),
        "charging": tree("b", {"BAT0": ("Battery", "Charging"), "AC": ("Mains", None)}),
        "full": tree("c", {"BAT0": ("Battery", "Full"), "AC": ("Mains", None)}),
        "not charging": tree("d", {"BAT0": ("Battery", "Not charging")}),
        "second one discharging": tree(
            "e", {"BAT0": ("Battery", "Full"), "BAT1": ("Battery", "Discharging")}
        ),
        "no battery": tree("f", {"AC": ("Mains", None)}),
        "no such directory": tmp_path / "does-not-exist",
    }
    got = {}
    for label, root in roots.items():
        monkeypatch.setattr(caps, "_POWER_SUPPLY_ROOT", root)
        got[label] = caps._auto_tags()
    assert got == {
        "discharging": [PY, "low-power"],
        "charging": [PY, "always-on"],
        "full": [PY, "always-on"],
        "not charging": [PY, "always-on"],
        "second one discharging": [PY, "low-power"],
        "no battery": [PY],
        "no such directory": [PY],
    }
