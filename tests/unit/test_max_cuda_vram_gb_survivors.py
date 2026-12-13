"""`capabilities._max_cuda_vram_gb` over a stand-in NVML: the GB it reports and every call it makes.

The nightly mutation run (#189) left 18 of its 18 mutants alive: every test
replaced the whole function with a number. So the bytes-to-GiB divisor, the
round-to-nearest the docstring promises (a 12 GB card reports ~11.6 GiB), the
largest-card choice, the index each handle is asked for, the shutdown that must
not lose the answer, and the 0 on failure were never observed.

`pynvml` here is a stand-in module that records each call and answers from a
list of card sizes the test chose. Every test compares the returned GB and the
whole sequence of calls. The last test drives the real import machinery for a
`pynvml` that is not installed.

Nothing here touches NVML: `pynvml` is always a stand-in or absent.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

import jobd.worker.capabilities as caps

GIB = 1024**3


def fake_nvml(totals, *, fail_at=None, shutdown_raises=False):
    """A `pynvml` with one card per entry of `totals` (bytes), recording each call.

    `fail_at`: the name of the call that raises instead of answering.
    """
    calls: list[tuple] = []

    def step(name, *args):
        calls.append((name, *args))
        if name == fail_at:
            raise RuntimeError(f"NVML error in {name}")

    def init():
        step("nvmlInit")

    def count():
        step("nvmlDeviceGetCount")
        return len(totals)

    def handle(i):
        step("nvmlDeviceGetHandleByIndex", i)
        return f"handle-{i}"

    def memory(h):
        step("nvmlDeviceGetMemoryInfo", h)
        return SimpleNamespace(total=totals[int(h.rsplit("-", 1)[1])])

    def shutdown():
        calls.append(("nvmlShutdown",))
        if shutdown_raises:
            raise RuntimeError("NVML shutdown failed")

    mod = SimpleNamespace(
        nvmlInit=init,
        nvmlDeviceGetCount=count,
        nvmlDeviceGetHandleByIndex=handle,
        nvmlDeviceGetMemoryInfo=memory,
        nvmlShutdown=shutdown,
    )
    return mod, calls


def per_card(n):
    out = []
    for i in range(n):
        out += [("nvmlDeviceGetHandleByIndex", i), ("nvmlDeviceGetMemoryInfo", f"handle-{i}")]
    return out


def run(monkeypatch, totals, **kw):
    mod, calls = fake_nvml(totals, **kw)
    monkeypatch.setitem(sys.modules, "pynvml", mod)
    return caps._max_cuda_vram_gb(), calls


@pytest.mark.parametrize(
    ("total_bytes", "gb"),
    [
        # what a 12 GB card's driver reports: rounds up to its nominal size
        (int(11.6 * GIB), 12),
        # just over the half rounds up, just under it rounds down
        (int(11.52 * GIB), 12),
        (int(11.48 * GIB), 11),
        (24 * GIB, 24),
        (32 * GIB, 32),
        # a sliver of a GiB is no GiB at all
        (int(0.4 * GIB), 0),
    ],
)
def test_one_card_reports_its_total_in_gib_rounded_to_nearest(monkeypatch, total_bytes, gb):
    got, calls = run(monkeypatch, [total_bytes])
    assert got == gb
    assert calls == [("nvmlInit",), ("nvmlDeviceGetCount",), *per_card(1), ("nvmlShutdown",)]


def test_the_largest_card_wins_wherever_it_sits(monkeypatch):
    """Every card is asked by its own index; the answer is the largest, whether it
    comes first, last, or ties another."""
    cases = {
        (8, 24, 12): 24,
        (24, 8, 12): 24,
        (8, 12, 24): 24,
        (16, 16): 16,
    }
    got = {}
    for sizes in cases:
        gb, calls = run(monkeypatch, [s * GIB for s in sizes])
        got[sizes] = gb
        n = len(sizes)
        assert calls == [("nvmlInit",), ("nvmlDeviceGetCount",), *per_card(n), ("nvmlShutdown",)]
    assert got == cases


def test_no_card_reports_zero_and_still_shuts_nvml_down(monkeypatch):
    assert run(monkeypatch, []) == (0, [("nvmlInit",), ("nvmlDeviceGetCount",), ("nvmlShutdown",)])
    # the control: one card, same path, reports its size
    assert run(monkeypatch, [8 * GIB])[0] == 8


def test_a_shutdown_that_fails_does_not_lose_the_answer(monkeypatch):
    got, calls = run(monkeypatch, [16 * GIB, 24 * GIB], shutdown_raises=True)
    assert got == 24
    assert calls == [("nvmlInit",), ("nvmlDeviceGetCount",), *per_card(2), ("nvmlShutdown",)]


@pytest.mark.parametrize(
    ("fail_at", "expected_calls"),
    [
        ("nvmlInit", [("nvmlInit",)]),
        ("nvmlDeviceGetCount", [("nvmlInit",), ("nvmlDeviceGetCount",), ("nvmlShutdown",)]),
        (
            "nvmlDeviceGetMemoryInfo",
            [
                ("nvmlInit",),
                ("nvmlDeviceGetCount",),
                ("nvmlDeviceGetHandleByIndex", 0),
                ("nvmlDeviceGetMemoryInfo", "handle-0"),
                ("nvmlShutdown",),
            ],
        ),
    ],
)
def test_an_nvml_error_reports_zero_and_shuts_down_what_it_started(
    monkeypatch, fail_at, expected_calls
):
    """An init that fails has nothing to shut down; any later failure still shuts
    NVML down. The control in the same test: the same card with no failure."""
    assert run(monkeypatch, [24 * GIB], fail_at=fail_at) == (0, expected_calls)
    assert run(monkeypatch, [24 * GIB])[0] == 24


def test_real_import_of_a_missing_pynvml_reports_zero(monkeypatch):
    """No stand-in module: `import pynvml` goes through the real import machinery
    and fails, and that is 0, not an error. The control installs a stand-in."""
    monkeypatch.setitem(sys.modules, "pynvml", None)
    assert caps._max_cuda_vram_gb() == 0
    mod, _ = fake_nvml([12 * GIB])
    monkeypatch.setitem(sys.modules, "pynvml", mod)
    assert caps._max_cuda_vram_gb() == 12
