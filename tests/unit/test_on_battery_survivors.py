"""`capabilities._on_battery` over power-supply trees laid out the way the kernel lays them out.

`_on_battery` answers True (a battery is discharging), False (there is a battery
and none is) or None (unknown: no tree, no battery, or a battery with no status).
Each test builds real directories under `tmp_path`, points `_POWER_SUPPLY_ROOT`
at them, and compares the answer for every tree at once, so a missing case
shows. The trees use the kernel's spellings (`Battery`, `Mains`, `Discharging`,
`Not charging`), newline-terminated as sysfs writes them.

`iterdir` order is the filesystem's, so no tree here has an answer that depends
on which supply is read first.
"""

from __future__ import annotations

import jobd.worker.capabilities as caps


def build(root, supplies):
    """`supplies` maps a supply name to (type, status); None leaves that file out."""
    root.mkdir()
    for name, (kind, status) in supplies.items():
        d = root / name
        d.mkdir()
        if kind is not None:
            (d / "type").write_text(kind + "\n")
        if status is not None:
            (d / "status").write_text(status + "\n")
    return root


def answers(monkeypatch, roots):
    got = {}
    for label, root in roots.items():
        monkeypatch.setattr(caps, "_POWER_SUPPLY_ROOT", root)
        got[label] = caps._on_battery()
    return got


def test_each_tree_gets_its_answer(monkeypatch, tmp_path):
    roots = {
        "no tree": tmp_path / "absent",
        "empty tree": build(tmp_path / "a", {}),
        "mains only": build(tmp_path / "b", {"AC": ("Mains", None)}),
        "discharging": build(tmp_path / "c", {"BAT0": ("Battery", "Discharging")}),
        "charging": build(tmp_path / "d", {"BAT0": ("Battery", "Charging")}),
        "full beside mains": build(
            tmp_path / "e", {"BAT0": ("Battery", "Full"), "AC": ("Mains", None)}
        ),
        "not charging": build(tmp_path / "f", {"BAT0": ("Battery", "Not charging")}),
        "battery with no status": build(tmp_path / "g", {"BAT0": ("Battery", None)}),
        "full beside a battery with no status": build(
            tmp_path / "h", {"BAT0": ("Battery", "Full"), "BAT1": ("Battery", None)}
        ),
        "two full": build(
            tmp_path / "i", {"BAT0": ("Battery", "Full"), "BAT1": ("Battery", "Full")}
        ),
    }
    assert answers(monkeypatch, roots) == {
        "no tree": None,
        "empty tree": None,
        "mains only": None,
        "discharging": True,
        "charging": False,
        "full beside mains": False,
        "not charging": False,
        "battery with no status": None,
        "full beside a battery with no status": None,
        "two full": False,
    }


def test_a_supply_with_no_type_file_is_skipped_not_an_error(monkeypatch, tmp_path):
    """A supply directory with no `type` is passed over: the battery beside it
    still answers. The control is the same battery alone."""
    roots = {
        "untyped beside full": build(
            tmp_path / "a", {"ucsi-source": (None, None), "BAT0": ("Battery", "Full")}
        ),
        "untyped beside discharging": build(
            tmp_path / "b", {"ucsi-source": (None, None), "BAT0": ("Battery", "Discharging")}
        ),
        "untyped only": build(tmp_path / "c", {"ucsi-source": (None, None)}),
        "full alone": build(tmp_path / "d", {"BAT0": ("Battery", "Full")}),
    }
    assert answers(monkeypatch, roots) == {
        "untyped beside full": False,
        "untyped beside discharging": True,
        "untyped only": None,
        "full alone": False,
    }


def test_type_and_status_are_matched_exactly_as_the_kernel_spells_them(monkeypatch, tmp_path):
    """`battery` is not `Battery` and `discharging` is not `Discharging`: a supply
    that spells them otherwise is not a battery, or not discharging."""
    roots = {
        "lowercase type": build(tmp_path / "a", {"BAT0": ("battery", "Discharging")}),
        "lowercase status": build(tmp_path / "b", {"BAT0": ("Battery", "discharging")}),
        "kernel spelling": build(tmp_path / "c", {"BAT0": ("Battery", "Discharging")}),
    }
    assert answers(monkeypatch, roots) == {
        "lowercase type": None,
        "lowercase status": False,
        "kernel spelling": True,
    }


def test_an_unreadable_supply_makes_the_answer_unknown(monkeypatch, tmp_path):
    """A `type` that cannot be read (here a directory, so `read_text` raises
    IsADirectoryError) is an OSError, and the answer is None, not a crash. The
    control: the same tree with a readable `type`."""
    broken = build(tmp_path / "a", {"BAT0": (None, "Full")})
    (broken / "BAT0" / "type").mkdir()
    fine = build(tmp_path / "b", {"BAT0": ("Battery", "Full")})
    assert answers(monkeypatch, {"broken": broken, "fine": fine}) == {
        "broken": None,
        "fine": False,
    }
