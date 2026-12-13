"""`capabilities._env_extra_tags`: the tags `$JOBD_WORKER_TAGS` adds, read from the real environment.

Each case sets (or removes) the real variable and compares the whole list, so the
variable's name, the comma it splits on, the trimming, the dropping of empty
items and the empty list for an unset variable all show.
"""

from __future__ import annotations

import pytest

import jobd.worker.capabilities as caps


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, []),
        ("", []),
        ("gpu-a", ["gpu-a"]),
        ("gpu-a,gpu-b", ["gpu-a", "gpu-b"]),
        # trimmed, empty items dropped, order kept, duplicates left to detect()
        ("  gpu-a , gpu-b ,, ,gpu-a,", ["gpu-a", "gpu-b", "gpu-a"]),
        # only the comma separates: a space inside an item is part of it
        ("big box,gpu-a", ["big box", "gpu-a"]),
        (" , ,", []),
    ],
)
def test_the_variable_is_split_on_commas_trimmed_and_emptied_of_blanks(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("JOBD_WORKER_TAGS", raising=False)
    else:
        monkeypatch.setenv("JOBD_WORKER_TAGS", raw)
    assert caps._env_extra_tags() == expected


def test_only_jobd_worker_tags_is_read(monkeypatch):
    """A lowercase or differently named variable adds nothing; the control is the
    real name with the same value."""
    monkeypatch.delenv("JOBD_WORKER_TAGS", raising=False)
    monkeypatch.setenv("jobd_worker_tags", "lower")
    monkeypatch.setenv("JOBD_WORKER_TAG", "singular")
    assert caps._env_extra_tags() == []
    monkeypatch.setenv("JOBD_WORKER_TAGS", "lower")
    assert caps._env_extra_tags() == ["lower"]
