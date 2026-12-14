"""Exact behaviour of `jobd.procident._require_linux`.

A whole-module mutation sweep of `jobd.procident` (#189) left 1 of its 5
mutants alive: `AdoptUnsupported(None)` in place of the message. The tests that
reach the refusal only asked that it is raised, so a refusal that tells the
user nothing (the CLI prints `str(e)` as the reason `job adopt` failed) passed.
"""

from __future__ import annotations

import sys

import pytest

from jobd import procident


@pytest.mark.parametrize("platform", ["linux", "linux2"])
def test_linux_passes(monkeypatch, platform):
    monkeypatch.setattr(sys, "platform", platform)
    assert procident._require_linux() is None


@pytest.mark.parametrize("platform", ["darwin", "win32", "freebsd14", "cygwin"])
def test_other_platforms_are_refused_with_the_platform_named(monkeypatch, platform):
    # positive control on the same rig: Linux passes
    monkeypatch.setattr(sys, "platform", "linux")
    assert procident._require_linux() is None

    monkeypatch.setattr(sys, "platform", platform)
    with pytest.raises(procident.AdoptUnsupported) as exc:
        procident._require_linux()
    assert type(exc.value) is procident.AdoptUnsupported
    assert exc.value.args == (f"process adoption needs Linux /proc; this platform is {platform!r}",)
    assert str(exc.value) == (f"process adoption needs Linux /proc; this platform is '{platform}'")


def test_read_stat_refuses_off_linux_before_touching_proc(monkeypatch, tmp_path):
    """`read_stat` asks first: off Linux it refuses even when a stat file exists."""
    (tmp_path / "4242").mkdir()
    tail = " ".join(["S"] + ["0"] * 18 + ["777"])
    (tmp_path / "4242" / "stat").write_text(f"4242 (x) {tail}\n")
    monkeypatch.setattr(procident, "_PROC", tmp_path)

    monkeypatch.setattr(sys, "platform", "linux")
    assert procident.read_stat(4242) == procident.ProcStat(start_ticks=777, state="S")

    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(procident.AdoptUnsupported) as exc:
        procident.read_stat(4242)
    assert str(exc.value) == "process adoption needs Linux /proc; this platform is 'darwin'"
