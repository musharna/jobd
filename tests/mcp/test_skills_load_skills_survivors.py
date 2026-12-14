"""`jobd.mcp.skills.load_skills`, every outcome compared whole (#189).

The tests before this gave the loader a root holding only skill directories,
and matched no refusal of the root itself. So a root's stray file or its own
`__pycache__` (Python writes one beside any module it imports from there) and
both "nothing to serve" refusals went unseen.

Every expected value is written out here, not read from `jobd.mcp.skills`.
Each refusal is checked beside a root that loads, in the same test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jobd.mcp import skills


def _skill(root: Path, name: str) -> None:
    d = root / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Is {name}.\n---\n")


def _refusal(root: Path) -> str:
    with pytest.raises(skills.SkillError) as err:
        skills.load_skills(root)
    assert type(err.value) is skills.SkillError
    return str(err.value)


def test_the_root_pycache_and_stray_files_are_passed_over(tmp_path):
    _skill(tmp_path, "beta")
    _skill(tmp_path, "alpha")
    # Each would be refused if loaded: `__pycache__` breaks the naming rule,
    # and a file is not a skill directory.
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "SKILL.md").write_text("not a skill\n")
    (tmp_path / "README.md").write_text("notes\n")
    loaded = skills.load_skills(tmp_path)
    assert [(s.name, s.frontmatter["description"]) for s in loaded] == [
        ("alpha", "Is alpha."),
        ("beta", "Is beta."),
    ]


def test_a_missing_root_is_refused_by_exact_message(tmp_path):
    gone = tmp_path / "gone"
    assert _refusal(gone) == f"skills root {gone} is missing (was it left out of the wheel?)"
    a_file = tmp_path / "file"
    a_file.write_text("")
    assert _refusal(a_file) == f"skills root {a_file} is missing (was it left out of the wheel?)"

    _skill(gone, "alpha")
    assert [s.name for s in skills.load_skills(gone)] == ["alpha"]


def test_a_root_with_no_skill_directory_is_refused_by_exact_message(tmp_path):
    assert _refusal(tmp_path) == f"skills root {tmp_path} holds no skills"
    # Neither the root's `__pycache__` nor a stray file counts as a skill.
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "README.md").write_text("notes\n")
    assert _refusal(tmp_path) == f"skills root {tmp_path} holds no skills"

    _skill(tmp_path, "alpha")
    assert [s.name for s in skills.load_skills(tmp_path)] == ["alpha"]


def test_the_default_root_is_the_skills_shipped_in_the_package():
    shipped = Path(skills.__file__).parent / "skill_files"
    assert skills.load_skills() == skills.load_skills(shipped)
    assert "submit-jobs" in [s.name for s in skills.load_skills()]
