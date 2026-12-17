"""Property-based tests of `jobd.worker.capabilities`: the invariants its
callers rely on, over inputs a table would not think of.

- the cuda-Ngb tiers are a prefix of the ladder, grow with VRAM, and never name
  more than the card has;
- `$JOBD_WORKER_TAGS` round-trips any list of tags however it is padded;
- `detect` layers auto-detect < env < worker.yaml exactly as documented, with
  no duplicate tags, and a worker.yaml written by `yaml.safe_dump` round-trips;
- `_max_cuda_vram_gb` is the largest healthy card, whichever cards are lost;
- `_on_battery` matches its docstring on any power-supply tree, in any order.

Deterministic (`derandomize=True`, no example database) and bounded. Every
file is real and every YAML document goes through the real parser; `platform`,
the GPU probe and NVML are stand-ins (they are the machine's, not the test's).
Nothing here starts a worker, a broker or a GPU process.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import jobd.worker.capabilities as caps
from jobd.worker.capabilities import Capabilities

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=80,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)

GIB = 1024**3
LADDER = [f"cuda-{t}gb" for t in caps._CUDA_TIERS_GB]


# --- cuda tiers ---------------------------------------------------------------


@PROPS
@given(st.integers(min_value=-(2**63), max_value=2**63), st.integers(min_value=0, max_value=64))
def test_cuda_tiers_are_a_prefix_that_grows_with_vram(gb, more):
    tags = caps._cuda_tier_tags(gb)
    assert tags == LADDER[: len(tags)]
    assert all(gb >= int(t[len("cuda-") : -len("gb")]) for t in tags)
    # the next rung, if any, is one the card does not reach
    if len(tags) < len(LADDER):
        assert gb < caps._CUDA_TIERS_GB[len(tags)]
    bigger = caps._cuda_tier_tags(gb + more)
    assert bigger[: len(tags)] == tags


# --- $JOBD_WORKER_TAGS --------------------------------------------------------

# A tag as an operator would write one: no comma (the separator) and no
# whitespace at either end (which is stripped).
TAG = st.text(
    alphabet=st.characters(blacklist_categories=("Cs", "Cc"), blacklist_characters=","),
    min_size=1,
    max_size=12,
).filter(lambda s: s == s.strip())
PAD = st.sampled_from(["", " ", "  ", "\t"])


@PROPS
@given(st.lists(st.tuples(PAD, TAG, PAD)), st.lists(PAD, max_size=3))
def test_env_tags_round_trip_however_they_are_padded(monkeypatch, padded, empties):
    tags = [t for _, t, _ in padded]
    raw = ",".join([*(f"{a}{t}{b}" for a, t, b in padded), *empties])
    monkeypatch.setenv("JOBD_WORKER_TAGS", raw)
    assert caps._env_extra_tags() == tags
    # the control: the variable unset is no tags
    monkeypatch.delenv("JOBD_WORKER_TAGS")
    assert caps._env_extra_tags() == []


# --- detect: the layers -------------------------------------------------------

WORD = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",)),
    max_size=10,
)


@pytest.fixture
def host(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "empty-home"))
    monkeypatch.delenv("JOBD_WORKER_CONFIG", raising=False)
    monkeypatch.delenv("JOBD_WORKER_TAGS", raising=False)
    monkeypatch.setattr(
        caps, "platform", SimpleNamespace(machine=lambda: "x86_64", system=lambda: "Linux")
    )
    return tmp_path


@PROPS
@given(
    auto=st.lists(TAG, unique=True, max_size=6),
    env=st.lists(TAG, max_size=6),
    gpu=st.booleans(),
)
def test_env_tags_append_after_auto_once_each_with_no_duplicates(host, monkeypatch, auto, env, gpu):
    monkeypatch.setattr(caps, "_has_nvidia", lambda: gpu)
    monkeypatch.setattr(caps, "_auto_tags", lambda: list(auto))
    monkeypatch.setenv("JOBD_WORKER_TAGS", ",".join(env))
    expected = list(auto)
    for t in env:
        if t not in expected:
            expected.append(t)
    got = caps.detect()
    assert got == Capabilities(arch="x86_64", os="linux", gpu=gpu, tags=expected)
    assert len(set(got.tags)) == len(got.tags)


@PROPS
@given(
    arch=st.none() | WORD,
    os_=st.none() | WORD,
    gpu=st.none() | st.booleans(),
    tags=st.none() | st.lists(WORD, max_size=5),
    detected_gpu=st.booleans(),
    env=st.lists(TAG, max_size=3),
)
def test_a_safe_dumped_worker_yaml_round_trips_through_detect(
    host, monkeypatch, arch, os_, gpu, tags, detected_gpu, env
):
    """Each key present replaces its detected value exactly as written; each key
    absent leaves it detected (env tags included)."""
    monkeypatch.setattr(caps, "_has_nvidia", lambda: detected_gpu)
    monkeypatch.setattr(caps, "_auto_tags", lambda: ["auto"])
    monkeypatch.setenv("JOBD_WORKER_TAGS", ",".join(env))
    doc = {
        k: v
        for k, v in {"arch": arch, "os": os_, "gpu": gpu, "tags": tags}.items()
        if v is not None
    }
    cfg = host / "worker.yaml"
    cfg.write_text(yaml.safe_dump(doc), encoding="utf-8")
    monkeypatch.setenv("JOBD_WORKER_CONFIG", str(cfg))

    detected_tags = ["auto", *dict.fromkeys(t for t in env if t != "auto")]
    assert caps.detect() == Capabilities(
        arch=arch if arch is not None else "x86_64",
        os=os_ if os_ is not None else "linux",
        gpu=gpu if gpu is not None else detected_gpu,
        tags=tags if tags is not None else detected_tags,
    )


# --- _max_cuda_vram_gb --------------------------------------------------------


@PROPS
@given(
    st.lists(
        st.tuples(st.integers(min_value=0, max_value=200 * GIB), st.booleans()),
        max_size=8,
    )
)
def test_max_vram_is_the_largest_healthy_card(monkeypatch, cards):
    """`cards`: (total bytes, lost). A lost card raises from its memory query."""
    shutdowns = []

    def memory(i):
        total, lost = cards[i]
        if lost:
            raise RuntimeError("NVML_ERROR_GPU_IS_LOST")
        return SimpleNamespace(total=total)

    mod = SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlDeviceGetCount=lambda: len(cards),
        nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetMemoryInfo=memory,
        nvmlShutdown=lambda: shutdowns.append(1),
    )
    monkeypatch.setitem(sys.modules, "pynvml", mod)
    healthy = [round(total / GIB) for total, lost in cards if not lost]
    assert caps._max_cuda_vram_gb() == max(healthy, default=0)
    assert shutdowns == [1]


# --- _on_battery --------------------------------------------------------------

UNREADABLE = "<unreadable>"  # written as a directory, so read_text raises

SUPPLY = st.fixed_dictionaries(
    {},
    optional={
        "type": st.sampled_from(["Battery", "Mains", "USB", UNREADABLE]),
        "scope": st.sampled_from(["System", "Device", "Unknown", UNREADABLE]),
        "status": st.sampled_from(
            ["Discharging", "Charging", "Full", "Not charging", "Unknown", UNREADABLE]
        ),
    },
)


def oracle(supplies):
    """The docstring, restated: True if any of the host's batteries is
    Discharging; else None if any could not be read or there is none; else False.
    A supply that is not a battery, or is a peripheral's, does not count."""
    discharging = unknown = found = False
    for s in supplies:
        kind = s.get("type")
        if kind is None:
            continue
        if kind == UNREADABLE:
            unknown = True
            continue
        if kind != "Battery":
            continue
        if s.get("scope") == UNREADABLE:
            unknown = True
            continue
        if s.get("scope") == "Device":
            continue
        status = s.get("status")
        if status in (None, UNREADABLE):
            unknown = True
        elif status == "Discharging":
            discharging = True
        else:
            found = True
    if discharging:
        return True
    if unknown or not found:
        return None
    return False


class Ordered:
    def __init__(self, root: Path, order):
        self.root = root
        self.order = order

    def exists(self):
        return True

    def iterdir(self):
        return iter([self.root / name for name in self.order])


@PROPS
@given(
    st.lists(SUPPLY, max_size=5).flatmap(
        lambda s: st.tuples(st.just(s), st.permutations(range(len(s))))
    )
)
def test_on_battery_matches_its_docstring_in_any_order(monkeypatch, case):
    supplies, order = case
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for i, attrs in enumerate(supplies):
            sup = root / f"supply{i}"
            sup.mkdir()
            for attr, value in attrs.items():
                if value == UNREADABLE:
                    (sup / attr).mkdir()
                else:
                    (sup / attr).write_text(value + "\n")
        want = oracle(supplies)
        monkeypatch.setattr(
            caps, "_POWER_SUPPLY_ROOT", Ordered(root, [f"supply{i}" for i in order])
        )
        assert caps._on_battery() is want
        monkeypatch.setattr(caps, "_POWER_SUPPLY_ROOT", root)
        assert caps._on_battery() is want


def test_the_property_harness_is_not_vacuous():
    """The controls for the oracle itself: each answer is reachable."""
    assert oracle([{"type": "Battery", "status": "Discharging"}]) is True
    assert oracle([{"type": "Battery", "status": "Full"}]) is False
    assert oracle([{"type": "Mains"}]) is None
    assert oracle([{"type": "Battery", "scope": "Device", "status": "Discharging"}]) is None
