"""A skill that cannot be served as its manifest says is refused at load.

The module's contract: "A malformed skill fails at server build, not at a
client's first read", and the manifest's frontmatter is what a client gets by
re-parsing the SKILL.md bytes. Four ways past that contract, each reproduced
before the fix:

1. Frontmatter YAML that JSON cannot carry. `x: !!binary /w==` loaded, then
   killed the whole jobd-mcp process on the first `skills/list` (pydantic
   refused to serialize the bytes in the stdio writer). `x: .nan` was sent as
   `null` and `x: 2024-01-01` as the string "2024-01-01", while the bytes the
   client re-parses say NaN and a date, so the client's frontmatter check
   fails far from its cause. A `!!set`, a non-string key and a self-referring
   alias went the same way.
2. A frontmatter key written twice: YAML forbids it, PyYAML keeps the last
   value without a word, and the author's first value vanished.
3. Malformed YAML or a non-UTF-8 file escaped as `yaml.YAMLError` /
   `UnicodeDecodeError`: not `SkillError` (a YAMLError is not even a
   ValueError) and without the file's path, so the build failure did not say
   which file broke it.
4. The name rule used `re.match` with `$`, which also matches before a
   trailing newline: a directory named `ok\\n` with `name: "ok\\n"` loaded and
   served `skill://ok\\n/SKILL.md`. Main fixed the pattern (it now ends in
   `\\Z`) in parallel; the test below keeps the case pinned through a whole
   skill whose frontmatter name matches the directory.

Every expected message is written out here, not read from `jobd.mcp.skills`,
and each refusal sits beside a skill that loads, in the same test.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any, Literal

import pytest
import yaml
from mcp import types
from mcp.client import Client
from mcp.client.stdio import StdioServerParameters
from pydantic import TypeAdapter

from jobd.mcp import skills

_HEAD = "---\nname: ok\ndescription: Does a thing.\n"


def _skill(
    root: Path, text: bytes, name: str = "ok", extra: dict[str, bytes] | None = None
) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_bytes(text)
    for rel, data in (extra or {}).items():
        (d / rel).write_bytes(data)
    return d


def _refusal(root: Path) -> str:
    with pytest.raises(skills.SkillError) as err:
        skills.load_skills(root)
    assert type(err.value) is skills.SkillError
    return str(err.value)


# --- 1. frontmatter JSON cannot carry ---------------------------------------


_QUOTE = ", which JSON cannot carry as YAML reads it (quote it to make it a string)"


@pytest.mark.parametrize(
    ("extra_yaml", "fault"),
    [
        ("x: !!binary /w==", "frontmatter['x'] is a bytes value" + _QUOTE),
        ("x: !!binary aGk=", "frontmatter['x'] is a bytes value" + _QUOTE),
        ("created: 2024-01-01", "frontmatter['created'] is a date value" + _QUOTE),
        ("at: 2024-01-01 10:00:00", "frontmatter['at'] is a datetime value" + _QUOTE),
        ("x: !!set {a: null}", "frontmatter['x'] is a set value" + _QUOTE),
        ("x: .nan", "frontmatter['x'] is nan" + _QUOTE),
        ("x: .inf", "frontmatter['x'] is inf" + _QUOTE),
        ("x: -.inf", "frontmatter['x'] is -inf" + _QUOTE),
        ("1: one", "frontmatter has a int key 1" + _QUOTE),
        ("null: x", "frontmatter has a NoneType key None" + _QUOTE),
        (
            "metadata:\n  tags: [a, 2024-01-01]",
            "frontmatter['metadata']['tags'][1] is a date value" + _QUOTE,
        ),
        ("metadata:\n  true: yes", "frontmatter['metadata'] has a bool key True" + _QUOTE),
        ("x: &a [*a]", "frontmatter['x'][0] refers to itself, which JSON cannot carry"),
        # A mapping that holds itself must reach the same check as a list does
        # (review of #322: a non-generator mapping constructor sent it to
        # PyYAML's "found unconstructable recursive node" instead).
        ("x: &a {y: *a}", "frontmatter['x']['y'] refers to itself, which JSON cannot carry"),
        (
            "x: &a {y: [1, *a]}",
            "frontmatter['x']['y'][1] refers to itself, which JSON cannot carry",
        ),
        ("x: &a [{y: *a}]", "frontmatter['x'][0]['y'] refers to itself, which JSON cannot carry"),
        # A `\ud800` escape is a str to YAML, and pydantic cannot UTF-8 encode it
        # on the wire: the same crash at first `skills/list` as `!!binary`.
        (
            'x: "a\\ud800"',
            "frontmatter['x'] holds a lone surrogate ('a\\ud800'), which UTF-8 cannot carry",
        ),
        (
            'metadata: {"\\udc00": 1}',
            "frontmatter['metadata'] has a key holding a lone surrogate ('\\udc00'),"
            " which UTF-8 cannot carry",
        ),
        (
            'description2: [ok, "\\udfff"]',
            "frontmatter['description2'][1] holds a lone surrogate ('\\udfff'),"
            " which UTF-8 cannot carry",
        ),
    ],
)
def test_frontmatter_json_cannot_carry_is_refused_at_load(tmp_path, extra_yaml, fault):
    bad = _skill(tmp_path / "bad", f"{_HEAD}{extra_yaml}\n---\n# Body\n".encode())
    assert _refusal(tmp_path / "bad") == f"{bad / 'SKILL.md'}: {fault}"
    # Positive control: the same value quoted is a string and loads as written.
    quoted = "x: '!!binary /w=='" if extra_yaml.startswith("x: !!") else "x: '2024-01-01'"
    _skill(tmp_path / "good", f"{_HEAD}{quoted}\n---\n".encode())
    (loaded,) = skills.load_skills(tmp_path / "good")
    assert loaded.frontmatter["x"] in ("!!binary /w==", "2024-01-01")


def test_a_surrogate_pair_escape_is_one_character_and_loads(tmp_path):
    # Control for the lone-surrogate rows: a full pair, and a non-BMP escape,
    # are one valid character each.
    _skill(tmp_path, f'{_HEAD}x: "\\U0001F600"\ny: "\\u00e9"\n---\n'.encode())
    (loaded,) = skills.load_skills(tmp_path)
    assert (loaded.frontmatter["x"], loaded.frontmatter["y"]) == ("\U0001f600", "é")


def test_every_json_type_still_loads_nested_and_unicode(tmp_path):
    _skill(
        tmp_path,
        (
            f"{_HEAD}license: MIT\nversion: 3\nratio: 0.5\nbeta: false\nnote: null\n"
            "metadata:\n  tags: [a, 'ü', 1, 2.5, true, null]\n  nested: {k: [{}, []]}\n"
            "---\n"
        ).encode(),
    )
    (loaded,) = skills.load_skills(tmp_path)
    assert loaded.frontmatter == {
        "name": "ok",
        "description": "Does a thing.",
        "license": "MIT",
        "version": 3,
        "ratio": 0.5,
        "beta": False,
        "note": None,
        "metadata": {"tags": ["a", "ü", 1, 2.5, True, None], "nested": {"k": [{}, []]}},
    }


def test_shared_alias_that_does_not_refer_to_itself_still_loads(tmp_path):
    # The same list reached twice is not a cycle: JSON carries it twice.
    _skill(tmp_path, f"{_HEAD}a: &x [1, 2]\nb: *x\n---\n".encode())
    (loaded,) = skills.load_skills(tmp_path)
    assert (loaded.frontmatter["a"], loaded.frontmatter["b"]) == ([1, 2], [1, 2])
    # The same for a mapping reached twice, and one nested inside another.
    _skill(tmp_path / "maps", f"{_HEAD}a: &x {{k: 1}}\nb: *x\nc: {{d: *x}}\n---\n".encode())
    (maps,) = skills.load_skills(tmp_path / "maps")
    assert (maps.frontmatter["b"], maps.frontmatter["c"]) == ({"k": 1}, {"d": {"k": 1}})


# --- nesting deeper than the YAML loader's recursion --------------------------


def test_frontmatter_nested_past_the_loaders_recursion_is_a_skill_error(tmp_path):
    # PyYAML composes recursively; past a few hundred levels it raised a bare
    # RecursionError with no path (review of #322).
    deep = 2000
    bad = _skill(tmp_path / "bad", f"{_HEAD}x: {'[' * deep}{']' * deep}\n---\n".encode())
    assert _refusal(tmp_path / "bad") == (
        f"{bad / 'SKILL.md'}: frontmatter nests too deeply for the YAML loader"
    )
    # Control: nesting well inside the limit loads.
    _skill(tmp_path / "good", f"{_HEAD}x: {'[' * 50}{']' * 50}\n---\n".encode())
    value = skills.load_skills(tmp_path / "good")[0].frontmatter["x"]
    for _ in range(49):
        (value,) = value
    assert value == []


def test_json_fault_walks_any_depth_without_recursing():
    # The walk keeps its own stack, so a value deeper than Python's recursion
    # limit is checked, not a RecursionError.
    ok: list = []
    bad: list = [float("nan")]
    for _ in range(20_000):
        ok, bad = [ok], [bad]
    assert skills._json_fault(ok, "frontmatter") is None
    assert skills._json_fault(bad, "frontmatter") == (
        "frontmatter" + "[0]" * 20_001 + " is nan" + _QUOTE
    )


# --- 2. a key written twice --------------------------------------------------


@pytest.mark.parametrize(
    ("body", "line", "col", "key"),
    [
        ("description: Other.\n", 4, 1, "description"),
        ("metadata:\n  a: 1\n  a: 2\n", 6, 3, "a"),
    ],
)
def test_a_key_written_twice_is_refused_naming_the_file_line(tmp_path, body, line, col, key):
    bad = _skill(tmp_path / "bad", f"{_HEAD}{body}---\n".encode())
    assert _refusal(tmp_path / "bad") == (
        f"{bad / 'SKILL.md'}: frontmatter is not valid YAML at line {line}, column {col}:"
        f" found duplicate key {key!r}"
    )
    # Positive control: distinct keys, and a merge key overridden by its own
    # mapping (YAML's `<<` allows that), both load.
    _skill(
        tmp_path / "good",
        f"{_HEAD}base: &b {{a: 1, c: 3}}\nmetadata:\n  <<: *b\n  a: 2\n---\n".encode(),
    )
    (loaded,) = skills.load_skills(tmp_path / "good")
    assert loaded.frontmatter["metadata"] == {"a": 2, "c": 3}


# --- 3. malformed YAML and non-UTF-8 bytes -----------------------------------


@pytest.mark.parametrize(
    ("frontmatter", "where", "problem"),
    [
        (
            # The frontmatter ends at the closing line, so the stream ends
            # right after `[unclosed`, on line 3.
            "name: ok\ndescription: [unclosed\n",
            "line 3, column 23",
            "expected ',' or ']', but got '<stream end>'",
        ),
        ("name: ok\ndescription: d\n\tbad: tab\n", "line 4, column 1", None),
        (
            "name: ok\ndescription: d\nx: !!python/object:os.system {}\n",
            "line 4, column 4",
            "could not determine a constructor for the tag"
            " 'tag:yaml.org,2002:python/object:os.system'",
        ),
        # A complex (sequence) key: the duplicate-key check passes it on, and
        # PyYAML's own mapping constructor refuses it.
        ("name: ok\ndescription: d\n? [a, b]\n: 1\n", "line 4, column 3", "found unhashable key"),
    ],
)
def test_malformed_yaml_is_a_skill_error_naming_the_file_line(
    tmp_path, frontmatter, where, problem
):
    bad = _skill(tmp_path / "bad", f"---\n{frontmatter}---\n".encode())
    message = _refusal(tmp_path / "bad")
    prefix = f"{bad / 'SKILL.md'}: frontmatter is not valid YAML at {where}: "
    assert message.startswith(prefix), message
    if problem is not None:
        assert message == prefix + problem
    _skill(tmp_path / "good", f"{_HEAD}---\n".encode())
    assert skills.load_skills(tmp_path / "good")[0].name == "ok"


def test_a_control_character_in_the_frontmatter_is_a_skill_error_naming_the_file(tmp_path):
    # PyYAML's ReaderError: a YAMLError that carries no line mark.
    bad = _skill(tmp_path / "bad", f"{_HEAD}x: a\x07b\n---\n".encode())
    # `x: a\x07b` is line 4 of the file; the \x07 is its 5th character.
    assert _refusal(tmp_path / "bad") == (
        f"{bad / 'SKILL.md'}: frontmatter is not valid YAML at line 4, column 5:"
        " unacceptable character #x0007: special characters are not allowed"
    )
    _skill(tmp_path / "good", f"{_HEAD}x: a\\x07b\n---\n".encode())
    assert skills.load_skills(tmp_path / "good")[0].frontmatter["x"] == "a\\x07b"


def test_a_skill_md_that_is_not_utf8_is_a_skill_error_naming_the_file(tmp_path):
    bad = _skill(tmp_path / "bad", f"{_HEAD}---\n".encode() + b"caf\xe9\n")
    assert _refusal(tmp_path / "bad") == (
        f"{bad / 'SKILL.md'}: not UTF-8 (invalid continuation byte at byte offset 47)"
    )
    _skill(tmp_path / "good", f"{_HEAD}---\ncafé\n".encode())
    assert skills.load_skills(tmp_path / "good")[0].files[0].data.endswith("café\n".encode())


def test_a_supporting_file_that_is_not_utf8_is_a_skill_error_naming_it(tmp_path):
    good_md = f"{_HEAD}---\n".encode()
    bad = _skill(tmp_path / "bad", good_md, extra={"notes.txt": b"ok\n\xff"})
    assert _refusal(tmp_path / "bad") == (
        f"{bad / 'notes.txt'}: not UTF-8 (invalid start byte at byte offset 3)"
    )
    _skill(tmp_path / "good", good_md, extra={"notes.txt": "ok\nü".encode()})
    assert skills.load_skills(tmp_path / "good")[0].files[1].data == "ok\nü".encode()


# --- 4. the name rule and a trailing newline ---------------------------------


def test_a_name_with_a_trailing_newline_breaks_the_naming_rule(tmp_path):
    bad = _skill(tmp_path / "bad", b'---\nname: "ok\\n"\ndescription: d\n---\n', name="ok\n")
    assert _refusal(tmp_path / "bad") == (
        f"{bad}: skill name 'ok\\n' breaks the naming rule ^[a-z0-9]+(-[a-z0-9]+)*\\Z"
    )
    _skill(tmp_path / "good", b"---\nname: ok\ndescription: d\n---\n")
    assert skills.load_skills(tmp_path / "good")[0].name == "ok"


# --- the boundary: what a client re-parses equals what jobd-mcp sends --------

_RAW = TypeAdapter(dict[str, Any])

_SERVE = """
import sys, anyio
from pathlib import Path
from mcp.server import Server
from mcp.server.stdio import stdio_server
from jobd.mcp import skills
server = Server("t")
skills.register(server, skills.load_skills(Path(sys.argv[1])))
async def main():
    async with stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())
anyio.run(main)
"""


class _SkillsList(types.Request[types.PaginatedRequestParams | None, Literal["skills/list"]]):
    method: Literal["skills/list"] = "skills/list"
    params: types.PaginatedRequestParams | None = None


def test_over_real_stdio_the_manifest_frontmatter_is_what_the_bytes_parse_to(tmp_path):
    """The in-memory transport hands Python objects across without JSON, so
    only a real stdio server shows what a client receives. A rich frontmatter
    of every JSON type goes over the wire and must equal a re-parse of the
    bytes `resources/read` returns; the value that used to crash this exact
    path (`!!binary`) is refused before a server could be built from it."""
    bad = _skill(tmp_path / "bad", f"{_HEAD}x: !!binary /w==\n---\n".encode())
    assert _refusal(tmp_path / "bad").startswith(f"{bad / 'SKILL.md'}: frontmatter['x'] is a bytes")

    _skill(
        tmp_path / "good",
        (
            f"{_HEAD}version: 3\nratio: 0.5\nbeta: false\nnote: null\n"
            "when: '2024-01-01'\nmetadata:\n  tags: [a, 'ü — é', 1, true, null]\n---\n# Body\n"
        ).encode(),
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=["-c", _SERVE, str(tmp_path / "good")],
        env={"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path)},
    )

    async def go():
        async with Client(params, mode="2026-07-28") as c:
            listing = await asyncio.wait_for(c.session.send_request(_SkillsList(), _RAW), 60)
            read = await asyncio.wait_for(c.read_resource("skill://ok/SKILL.md"), 60)
            return listing, read

    listing, read = asyncio.run(go())
    (entry,) = listing["skills"]
    text = read.contents[0].text
    reparsed = yaml.safe_load(text[4 : text.index("\n---\n", 3)])
    assert entry["frontmatter"] == reparsed
    assert reparsed["metadata"]["tags"] == ["a", "ü — é", 1, True, None]
    assert reparsed["when"] == "2024-01-01"
