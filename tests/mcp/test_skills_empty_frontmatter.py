"""An empty frontmatter block is reported as empty, not as unclosed (#189).

`---\\n---\\n` opens and closes the frontmatter with nothing between. The
closing `---` line begins right after the opening line's newline, so the
`\\n---\\n` that marks it starts at index 3, the opening line's own newline.
The search started at 4 and missed it, and the loader told the skill's author
"frontmatter has no closing '---' line" about a file that has one.

Every message below is written out here, not read from `jobd.mcp.skills`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jobd.mcp import skills


def _write(root: Path, text: str) -> Path:
    d = root / "ok-skill"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(text, encoding="utf-8")
    return d / "SKILL.md"


_FILLED = "---\nname: ok-skill\ndescription: Does a thing.\n---\n"


@pytest.mark.parametrize(
    "text",
    [
        "---\n---\n",
        "---\n---\n# Body\n",
        # Passed before the fix too, by accident: the search found the body's
        # rule instead, and the YAML between happened to be empty.
        "---\n---\n# Body\n\n---\n\nMore body.\n",
    ],
)
def test_an_empty_frontmatter_block_is_named_empty_not_unclosed(tmp_path, text):
    bad = _write(tmp_path / "bad", text)
    with pytest.raises(skills.SkillError) as err:
        skills.load_skills(tmp_path / "bad")
    assert str(err.value) == f"{bad}: frontmatter must be a YAML mapping, got NoneType"

    # Positive control: the same layout with the frontmatter filled in loads.
    _write(tmp_path / "good", text.replace("---\n---\n", _FILLED, 1))
    (loaded,) = skills.load_skills(tmp_path / "good")
    assert loaded.frontmatter == {"name": "ok-skill", "description": "Does a thing."}


def test_a_file_that_never_closes_its_frontmatter_is_still_named_unclosed(tmp_path):
    # The case the "no closing" message is for, beside one that closes.
    bad = _write(tmp_path / "bad", "---\nname: ok-skill\ndescription: Does a thing.\n# Body\n")
    with pytest.raises(skills.SkillError) as err:
        skills.load_skills(tmp_path / "bad")
    assert str(err.value) == f"{bad}: frontmatter has no closing '---' line"

    _write(tmp_path / "good", _FILLED + "# Body\n")
    assert skills.load_skills(tmp_path / "good")[0].name == "ok-skill"
