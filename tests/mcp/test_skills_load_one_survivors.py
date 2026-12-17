"""`jobd.mcp.skills._load_one`, every outcome compared whole (#189).

The tests before this matched each refusal by a substring, never put a size
exactly on a limit, never gave a skill a name of exactly 64 characters, and
never shipped a `__pycache__` directory inside a skill. So a limit that
refused a file AT the limit, a name rule that let a long well-formed name
through, and a `__pycache__` skip that stopped the walk instead of skipping
went unseen.

Every expected value is written out here, not read from `jobd.mcp.skills`
(102400 = 100 KiB per file, 409600 = 400 KiB per skill, Claude Code's limits).
Each refusal is checked beside a skill that loads, in the same test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jobd.mcp import skills

_FILE_LIMIT = 102_400
_SKILL_LIMIT = 409_600
_RULE = "^[a-z0-9]+(-[a-z0-9]+)*\\Z"


def _md(name: str) -> bytes:
    return f"---\nname: {name}\ndescription: Does a thing.\n---\n\n# Body\n".encode()


def _skill(root: Path, name: str, files: dict[str, bytes] | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    for rel, data in {"SKILL.md": _md(name), **(files or {})}.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_bytes(data)
    return d


def _refusal(skill_dir: Path) -> str:
    with pytest.raises(skills.SkillError) as err:
        skills._load_one(skill_dir)
    assert type(err.value) is skills.SkillError
    return str(err.value)


def test_a_skill_is_loaded_whole_with_each_file_typed_by_suffix(tmp_path):
    d = _skill(
        tmp_path,
        "alpha",
        {"notes.txt": b"notes\n", "data.json": b'{"k": 1}\n', "ref/deep/a.md": "ü\n".encode()},
    )
    loaded = skills._load_one(d)
    assert loaded == skills.Skill(
        name="alpha",
        frontmatter={"name": "alpha", "description": "Does a thing."},
        files=(
            skills.SkillFile("skill://alpha/SKILL.md", _md("alpha"), "text/markdown"),
            skills.SkillFile("skill://alpha/data.json", b'{"k": 1}\n', "application/json"),
            skills.SkillFile("skill://alpha/notes.txt", b"notes\n", "text/plain"),
            skills.SkillFile("skill://alpha/ref/deep/a.md", "ü\n".encode(), "text/markdown"),
        ),
    )


def test_pycache_directories_are_skipped_and_the_walk_goes_on(tmp_path):
    # `__pycache__` sorts after `SKILL.md` and before `notes.md`, so a skip
    # that ended the walk would lose every file after the first one.
    d = _skill(
        tmp_path,
        "alpha",
        {
            "__pycache__/x.cpython-313.pyc": b"\x00\x01",
            "notes.md": b"notes\n",
            "ref/__pycache__/y.pyc": b"\x00",
            "ref/z.md": b"z\n",
            # Only a path segment that IS `__pycache__` is skipped.
            "ref/my__pycache__.md": b"kept\n",
        },
    )
    assert [(f.uri, f.data) for f in skills._load_one(d).files] == [
        ("skill://alpha/SKILL.md", _md("alpha")),
        ("skill://alpha/notes.md", b"notes\n"),
        ("skill://alpha/ref/my__pycache__.md", b"kept\n"),
        ("skill://alpha/ref/z.md", b"z\n"),
    ]
    # Positive control for the skip: the same .pyc outside `__pycache__` is refused.
    (d / "ref" / "w.pyc").write_bytes(b"\x00")
    assert _refusal(d) == f"{d / 'ref' / 'w.pyc'}: unsupported file type '.pyc'; text files only"


def test_name_length_limit_is_64_and_applies_to_well_formed_names(tmp_path):
    at_limit = "a" * 30 + "-" + "b" * 33  # 64 characters, matches the rule
    assert len(at_limit) == 64
    assert skills._load_one(_skill(tmp_path, at_limit)).name == at_limit

    over = "a" * 30 + "-" + "b" * 34  # 65 characters, matches the rule
    d = _skill(tmp_path, over)
    assert _refusal(d) == f"{d}: skill name {over!r} breaks the naming rule {_RULE}"


@pytest.mark.parametrize("name", ["Bad", "a_b", "a--b", "-a", "a-", "a.md"])
def test_a_name_off_the_rule_is_refused_by_exact_message(tmp_path, name):
    d = _skill(tmp_path, name)
    assert _refusal(d) == f"{d}: skill name {name!r} breaks the naming rule {_RULE}"
    assert skills._load_one(_skill(tmp_path, "a-b-9")).name == "a-b-9"


def test_a_name_with_a_trailing_newline_is_refused(tmp_path):
    # `$` without MULTILINE also matches before a final "\n", so the rule let a
    # directory named "a-b\n" through and it loaded as skill://a-b\n/SKILL.md.
    # Its frontmatter names it the same way, so only the name rule can refuse it.
    name = "a-b\n"
    d = tmp_path / name
    d.mkdir()
    (d / "SKILL.md").write_bytes(b'---\nname: "a-b\\n"\ndescription: Does a thing.\n---\n')
    assert _refusal(d) == f"{d}: skill name {name!r} breaks the naming rule {_RULE}"
    assert skills._load_one(_skill(tmp_path, "a-b")).name == "a-b"


def test_a_missing_skill_md_is_refused_by_exact_message(tmp_path):
    missing = tmp_path / "alpha"
    missing.mkdir()
    (missing / "README.md").write_bytes(_md("alpha"))
    assert _refusal(missing) == f"{missing}: no SKILL.md"

    # A directory named SKILL.md is not a SKILL.md either.
    as_dir = tmp_path / "beta"
    (as_dir / "SKILL.md").mkdir(parents=True)
    assert _refusal(as_dir) == f"{as_dir}: no SKILL.md"

    (missing / "SKILL.md").write_bytes(_md("alpha"))
    assert skills._load_one(missing).name == "alpha"


def test_a_frontmatter_name_that_is_not_the_directory_is_refused_by_exact_message(tmp_path):
    d = _skill(tmp_path, "alpha")
    (d / "SKILL.md").write_bytes(_md("beta"))
    assert _refusal(d) == f"{d / 'SKILL.md'}: frontmatter name 'beta' != directory name 'alpha'"
    (d / "SKILL.md").write_bytes(_md("alpha"))
    assert skills._load_one(d).name == "alpha"


def test_a_file_exactly_at_the_per_file_limit_loads_and_one_byte_more_is_refused(tmp_path):
    d = _skill(tmp_path, "alpha", {"big.md": b"x" * _FILE_LIMIT})
    big = skills._load_one(d).files[1]
    assert (big.uri, len(big.data)) == ("skill://alpha/big.md", _FILE_LIMIT)

    (d / "big.md").write_bytes(b"x" * (_FILE_LIMIT + 1))
    assert _refusal(d) == f"{d / 'big.md'}: 102401 bytes > 102400 per-file limit"


def test_a_skill_exactly_at_the_per_skill_limit_loads_and_one_byte_more_is_refused(tmp_path):
    md = len(_md("alpha"))
    files = {f"r{i}.md": b"y" * _FILE_LIMIT for i in range(3)}
    files["s.md"] = b"z" * (_SKILL_LIMIT - 3 * _FILE_LIMIT - md)
    d = _skill(tmp_path, "alpha", files)
    loaded = skills._load_one(d)
    assert sum(len(f.data) for f in loaded.files) == _SKILL_LIMIT
    assert len(loaded.files) == 5

    (d / "s.md").write_bytes(b"z" * (_SKILL_LIMIT - 3 * _FILE_LIMIT - md + 1))
    assert _refusal(d) == f"{d}: 409601 bytes > 409600 per-skill limit"
