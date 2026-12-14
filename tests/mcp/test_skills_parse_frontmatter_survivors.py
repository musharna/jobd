"""`jobd.mcp.skills._parse_frontmatter`, every outcome compared whole (#189).

The tests before this read the frontmatter of one shape of file (a mapping
right after the opening line, a body with no `---` in it) and matched each
refusal by a substring. So a search for the closing line that took the LAST
`---` in the file, one that started a character late, a refusal that named
the wrong type, and a check that let a non-string or blank value through
(or crashed on it with an AttributeError) all went unseen.

Every expected value is written out here, not read from `jobd.mcp.skills`.
Each refusal is checked beside a file that parses, in the same test.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from jobd.mcp import skills

_PATH = Path("some-skill") / "SKILL.md"


def _parse(text: str) -> dict:
    return skills._parse_frontmatter(_PATH, text.encode("utf-8"))


def _refusal(text: str) -> str:
    with pytest.raises(skills.SkillError) as err:
        _parse(text)
    assert type(err.value) is skills.SkillError
    return str(err.value)


_OK = "---\nname: some-skill\ndescription: Does a thing.\n---\n"


def test_a_markdown_rule_in_the_body_does_not_end_the_frontmatter():
    # A `---` line in the body is a horizontal rule; the FIRST closing line
    # after the opening one ends the frontmatter, not the last.
    text = _OK + "\n# Body\n\n---\n\nnot: frontmatter\n\n---\n\nEnd.\n"
    assert _parse(text) == {"name": "some-skill", "description": "Does a thing."}


def test_the_mapping_is_returned_whole_with_its_extra_keys():
    text = (
        "---\nname: some-skill\ndescription: Does a thing — ü.\n"
        "license: MIT\nmetadata:\n  tags: [a, b]\n---\n# Body\n"
    )
    assert _parse(text) == {
        "name": "some-skill",
        "description": "Does a thing — ü.",
        "license": "MIT",
        "metadata": {"tags": ["a", "b"]},
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("# no frontmatter\n" + _OK, "SKILL.md must start with a '---' frontmatter line"),
        (" ---\nname: x\n---\n", "SKILL.md must start with a '---' frontmatter line"),
        (
            "---\nname: some-skill\ndescription: d\n# Body\n",
            "frontmatter has no closing '---' line",
        ),
        # The closing line is `---` alone: `----` and `--- x` do not close it.
        ("---\nname: some-skill\n----\n", "frontmatter has no closing '---' line"),
        # Nothing between the two lines: YAML reads an empty (or blank) block as None.
        ("---\n---\n# Body\n", "frontmatter must be a YAML mapping, got NoneType"),
        ("---\n\n---\n# Body\n", "frontmatter must be a YAML mapping, got NoneType"),
        ("---\n- name\n- description\n---\n", "frontmatter must be a YAML mapping, got list"),
        ("---\njust a string\n---\n", "frontmatter must be a YAML mapping, got str"),
        ("---\ndescription: d\n---\n", "frontmatter needs a non-empty string 'name'"),
        ("---\nname: 5\ndescription: d\n---\n", "frontmatter needs a non-empty string 'name'"),
        ("---\nname: '  '\ndescription: d\n---\n", "frontmatter needs a non-empty string 'name'"),
        ("---\nname: ''\ndescription: d\n---\n", "frontmatter needs a non-empty string 'name'"),
        ("---\nname: x\n---\n", "frontmatter needs a non-empty string 'description'"),
        (
            "---\nname: x\ndescription: [d]\n---\n",
            "frontmatter needs a non-empty string 'description'",
        ),
        (
            '---\nname: x\ndescription: "\\t\\n "\n---\n',
            "frontmatter needs a non-empty string 'description'",
        ),
        (
            "---\nname: x\ndescription: null\n---\n",
            "frontmatter needs a non-empty string 'description'",
        ),
    ],
)
def test_each_refusal_names_the_file_and_the_exact_fault(text, message):
    assert _refusal(text) == f"{_PATH}: {message}"
    # Positive control: a well-formed file parses, through the same helper.
    assert _parse(_OK) == {"name": "some-skill", "description": "Does a thing."}
