"""Every function of `jobd.matcher`, each return value compared exactly.

The nightly mutation run (issue #189) left mutants of `jobd.matcher` alive
(33 in `submit_preflight` alone): its tests read a refusal for "not None" or
one substring, and ran each comparison away from its boundary, so a `>` that
became `>=`, a reason string, the text of a warning and the order of a
`continue` went unobserved.

The matcher is pure (no DB, no clock, no process), so every test here calls
it directly and compares the whole value it returns: the exact bool, the
exact float, the exact list, the exact message. Each comparison is made at
its boundary from both sides, and every refusal sits beside an input that
the same function accepts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from jobd import matcher
from jobd.matcher import WorkerSnapshot
from jobd.models import JobRequires

T0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)


@dataclass
class Job:
    id: int = 1
    priority: int = 50
    submitted_at: datetime = T0
    host_pin: str = "any"
    vram_gb: float = 0.0
    ram_gb: float = 0.0
    cpus: int = 1
    requires: JobRequires | None = None


def snap(
    host: str = "h",
    *,
    aliases: tuple[str, ...] = (),
    free_vram: float = 30.0,
    unreg: float = 0.0,
    free_ram: float = 28.0,
    cpus: int = 10,
    arch: str = "x86_64",
    os: str = "linux",
    gpu: bool = True,
    tags: tuple[str, ...] = (),
    roots: tuple[str, ...] = (),
) -> WorkerSnapshot:
    return WorkerSnapshot(
        host=host,
        host_aliases=list(aliases),
        free_vram_gb=free_vram,
        unregistered_vram_gb=unreg,
        free_ram_gb=free_ram,
        idle_cpus=cpus,
        arch=arch,
        os=os,
        gpu=gpu,
        tags=list(tags),
        mount_roots=list(roots),
    )


def req(**kw) -> JobRequires:
    return JobRequires(**kw)


# ---- _effective_vram_gb ---------------------------------------------------


def test_effective_vram_is_free_minus_the_one_gb_margin():
    assert matcher._effective_vram_gb(snap(free_vram=8.5, unreg=22.9)) == 7.5
    assert matcher._effective_vram_gb(snap(free_vram=0.25)) == -0.75
    assert matcher.SAFETY_MARGIN_VRAM_GB == 1.0
