"""Property tests for `jobd.mcp.skills`: the invariants the manifest rests on.

1. Whatever JSON-shaped frontmatter an author writes, the loader returns
   exactly what YAML reads from the bytes, and that value survives a strict
   JSON round trip unchanged: the manifest a client receives equals the
   frontmatter it re-parses.
2. `_json_fault` agrees with an independent oracle (a strict `json` round
   trip plus UTF-8 encodability) on values that mix JSON and non-JSON leaves.
3. Every served file's manifest entry is the sha256 and length of the exact
   bytes on disk, in path order, SKILL.md included, and the served text
   encodes back to those bytes.
4. A directory name loads iff it is at most 64 characters of lowercase
   alphanumerics joined by single hyphens, checked by an oracle written here
   without a regex.

Hypothesis is already a dev dependency (pyproject `dev`).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import string
import tempfile
from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st

from jobd.mcp import skills

_SETTINGS = settings(
    max_examples=150,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)

# NEL, LS and PS are YAML 1.1 line breaks that PyYAML's dumper writes bare and
# its loader then folds: a dumper quirk, not the loader under test.
_text = st.text(
    alphabet=st.characters(blacklist_categories=["Cs"], blacklist_characters="\x85  "),
    max_size=20,
)
_json_leaf = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | _text
)
_json = st.recursive(
    _json_leaf,
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(_text, inner, max_size=4),
    max_leaves=12,
)


def _write(root: Path, name: str, md: bytes, extra: dict[str, bytes] | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_bytes(md)
    for rel, data in (extra or {}).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_bytes(data)
    return d


def _md(frontmatter: dict[str, Any], body: str = "# Body\n") -> bytes:
    dumped = yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False)
    return f"---\n{dumped}---\n{body}".encode()


# --- 1. what is served is what the bytes say --------------------------------


@_SETTINGS
@given(extra=st.dictionaries(_text.filter(lambda k: k not in ("name", "description")), _json))
@example(extra={"x": "2024-01-01", "y": "yes", "z": "1e3", "<<": 1})
def test_loaded_frontmatter_is_the_yaml_and_survives_strict_json(extra):
    meta = {"name": "ok", "description": "Does a thing.", **extra}
    md = _md(meta)
    with tempfile.TemporaryDirectory() as tmp:
        _write(Path(tmp), "ok", md)
        (loaded,) = skills.load_skills(Path(tmp))
    reparsed = yaml.safe_load(md.decode()[4 : md.decode().index("\n---\n", 3)])
    assert loaded.frontmatter == reparsed == meta
    wire = json.loads(json.dumps(loaded.manifest(), allow_nan=False))
    assert wire["frontmatter"] == reparsed


# --- 2. _json_fault against an independent oracle ----------------------------

_bad_leaf = st.sampled_from(
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        b"bytes",
        datetime.date(2024, 1, 1),
        frozenset({"a"}),
        "lone \ud800",
    ]
)
_any_key = _text | st.integers() | st.booleans() | st.none() | st.just("\udc00")
_mixed = st.recursive(
    _json_leaf | _bad_leaf,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(_any_key, inner, max_size=3),
    max_leaves=8,
)


def _oracle_ok(value: Any) -> bool:
    try:
        text = json.dumps(value, allow_nan=False, ensure_ascii=False)
        text.encode("utf-8")
    except (TypeError, ValueError):
        return False
    back = json.loads(text)

    def same(a: Any, b: Any) -> bool:  # == plus type: True == 1 must not pass
        if type(a) is not type(b):
            return False
        if isinstance(a, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return len(a) == len(b) and all(map(same, a, b))
        return a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b))

    return same(value, back)


@_SETTINGS
@given(value=_mixed)
@example(value={1: "a"})
@example(value={True: "a"})
@example(value=[float("nan")])
@example(value={"k": [1, "ok", None]})
def test_json_fault_agrees_with_a_strict_round_trip(value):
    fault = skills._json_fault(value, "frontmatter")
    assert (fault is None) == _oracle_ok(value), (value, fault)
    if fault is not None:
        assert fault.startswith("frontmatter")


# --- 3. the manifest describes the exact bytes -------------------------------

_rel = st.lists(
    st.text(alphabet=string.ascii_lowercase + string.digits + "_", min_size=1, max_size=6),
    min_size=1,
    max_size=3,
).map(lambda parts: "/".join(parts))


@_SETTINGS
@given(
    files=st.dictionaries(
        st.tuples(_rel, st.sampled_from([".md", ".txt", ".json"])).map("".join),
        st.text(max_size=200).map(lambda s: s.encode("utf-8")),
        max_size=5,
    ),
)
def test_manifest_is_sha256_and_size_of_the_served_bytes_in_path_order(files):
    # A path may not be both a file and a directory.
    stems = {f.rsplit(".", 1)[0] for f in files}
    assume(not any(p.startswith(s + "/") for s in stems for p in files))
    assume("SKILL.md" not in files)
    md = _md({"name": "ok", "description": "d"})
    with tempfile.TemporaryDirectory() as tmp:
        _write(Path(tmp), "ok", md, files)
        (loaded,) = skills.load_skills(Path(tmp))
    on_disk = {"SKILL.md": md, **files}
    manifest = loaded.manifest()
    assert [r["uri"] for r in manifest["resources"]] == [
        f"skill://ok/{rel}" for rel in sorted(on_disk, key=lambda r: tuple(r.split("/")))
    ]
    for res, f in zip(manifest["resources"], loaded.files, strict=True):
        data = on_disk[res["uri"].removeprefix("skill://ok/")]
        assert f.data == data
        assert res == {
            "uri": f.uri,
            "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
            "size": len(data),
        }
        assert f.data.decode("utf-8").encode("utf-8") == data


# --- 4. the naming rule ------------------------------------------------------


def _oracle_name_ok(name: str) -> bool:
    allowed = set(string.ascii_lowercase + string.digits)
    parts = name.split("-")
    return len(name) <= 64 and all(p and set(p) <= allowed for p in parts)


@_SETTINGS
@given(name=st.text(alphabet=string.ascii_lowercase[:3] + "09-_A.\n é", min_size=1, max_size=70))
@example(name="ok\n")
@example(name="a" * 64)
@example(name="a" * 65)
@example(name="a--b")
def test_a_directory_name_loads_iff_it_meets_the_rule(name):
    assume(name not in (".", ".."))
    md = _md({"name": name, "description": "d"})
    with tempfile.TemporaryDirectory() as tmp:
        d = _write(Path(tmp), name, md)
        if _oracle_name_ok(name):
            assert skills._load_one(d).name == name
        else:
            with pytest.raises(skills.SkillError, match="breaks the naming rule"):
                skills._load_one(d)
