"""Skills over MCP: the `io.modelcontextprotocol/skills` extension, end to end.

Every check runs through `mcp.client.Client` at protocol 2026-07-28 against the
real server object, and does what a client is required to do with the
manifest: re-hash the bytes `resources/read` returned, compare their length,
and re-parse the frontmatter. A manifest computed from anything but the served
bytes fails here the way it would fail in Claude Code.
"""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from typing import Any, Literal

import pytest
import yaml
from mcp import MCPError, types
from mcp.client import Client
from mcp_types.jsonrpc import INVALID_PARAMS
from pydantic import TypeAdapter

from jobd.client import JobdClient
from jobd.mcp import skills
from jobd.mcp.server import build_server

_RAW = TypeAdapter(dict[str, Any])


class _SkillsList(types.Request[types.PaginatedRequestParams | None, Literal["skills/list"]]):
    method: Literal["skills/list"] = "skills/list"
    params: types.PaginatedRequestParams | None = None


class _SkillsGet(types.Request[skills.SkillsGetParams, Literal["skills/get"]]):
    method: Literal["skills/get"] = "skills/get"
    params: skills.SkillsGetParams


def _run(coro):
    return asyncio.run(coro)


def _server():
    return build_server(client=JobdClient(base_url="http://broker.test"))


def _frontmatter(text: str) -> dict[str, Any]:
    assert text.startswith("---\n")
    return yaml.safe_load(text[4 : text.index("\n---\n", 4)])


def test_discover_list_get_read_round_trip_verifies_like_a_client():
    async def go():
        async with Client(_server(), mode="2026-07-28") as c:
            discover = await c.session.send_request(
                types.DiscoverRequest(params=types.RequestParams()), _RAW
            )
            listing = await c.session.send_request(_SkillsList(), _RAW)
            reads = {}
            gets = {}
            for entry in listing["skills"]:
                gets[entry["uri"]] = await c.session.send_request(
                    _SkillsGet(params=skills.SkillsGetParams(uri=entry["uri"])), _RAW
                )
                for res in entry["resources"]:
                    reads[res["uri"]] = await c.read_resource(res["uri"])
            return discover, listing, gets, reads

    discover, listing, gets, reads = _run(go())

    # The spec: a server declaring the extension MUST also declare resources.
    caps = discover["capabilities"]
    assert skills.EXTENSION_ID in caps["extensions"]
    assert "resources" in caps

    assert listing["resultType"] == "complete"
    assert listing["ttlMs"] > 0 and listing["cacheScope"] == "public"
    names = {e["frontmatter"]["name"] for e in listing["skills"]}
    assert "submit-jobs" in names

    for entry in listing["skills"]:
        name = entry["frontmatter"]["name"]
        assert entry["uri"] == f"skill://{name}/SKILL.md"
        listed = {r["uri"] for r in entry["resources"]}
        assert entry["uri"] in listed, "SKILL.md must be in its own resources list"
        for res in entry["resources"]:
            (content,) = reads[res["uri"]].contents
            data = content.text.encode("utf-8")
            assert len(data) == res["size"], res["uri"]
            assert res["digest"] == "sha256:" + hashlib.sha256(data).hexdigest(), res["uri"]
        skill_md = reads[entry["uri"]].contents[0]
        assert skill_md.mime_type == "text/markdown"
        assert _frontmatter(skill_md.text) == entry["frontmatter"]
        # skills/get returns the same manifest the listing did.
        assert gets[entry["uri"]]["skill"] == entry
        assert gets[entry["uri"]]["resultType"] == "complete"


def test_unknown_uris_are_invalid_params_while_known_ones_resolve():
    async def go():
        async with Client(_server(), mode="2026-07-28") as c:
            ok_get = await c.session.send_request(
                _SkillsGet(params=skills.SkillsGetParams(uri="skill://submit-jobs/SKILL.md")), _RAW
            )
            ok_read = await c.read_resource("skill://submit-jobs/SKILL.md")
            with pytest.raises(MCPError) as get_err:
                await c.session.send_request(
                    _SkillsGet(params=skills.SkillsGetParams(uri="skill://nope/SKILL.md")), _RAW
                )
            with pytest.raises(MCPError) as read_err:
                await c.read_resource("skill://submit-jobs/missing.md")
            return ok_get, ok_read, get_err.value, read_err.value

    ok_get, ok_read, get_err, read_err = _run(go())
    assert ok_get["skill"]["frontmatter"]["name"] == "submit-jobs"
    assert ok_read.contents[0].text.startswith("---\n")
    assert get_err.code == INVALID_PARAMS and "skill://nope/SKILL.md" in get_err.message
    assert read_err.code == INVALID_PARAMS and "missing.md" in read_err.message


def test_tools_still_listed_alongside_skills():
    async def go():
        async with Client(_server(), mode="2026-07-28") as c:
            return await c.list_tools()

    assert any(t.name == "jobd_submit" for t in _run(go()).tools)


def _write_skill(root: Path, dirname: str, text: str, extra: dict[str, bytes] | None = None):
    d = root / dirname
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(text)
    for rel, data in (extra or {}).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_bytes(data)


_GOOD = "---\nname: ok-skill\ndescription: Does a thing.\n---\n\n# Body\n"


@pytest.mark.parametrize(
    ("dirname", "text", "extra", "needle"),
    [
        ("other-name", _GOOD, None, "!= directory name"),
        ("ok-skill", "# no frontmatter\n", None, "must start with"),
        ("ok-skill", "---\nname: ok-skill\n---\n", None, "'description'"),
        ("Bad_Name", _GOOD.replace("ok-skill", "Bad_Name"), None, "naming rule"),
        ("ok-skill", _GOOD, {"img.png": b"\x89PNG"}, "unsupported file type"),
        ("ok-skill", _GOOD, {"big.md": b"x" * (skills.MAX_FILE_BYTES + 1)}, "per-file limit"),
    ],
)
def test_loader_rejects_bad_skills_and_accepts_a_good_one(tmp_path, dirname, text, extra, needle):
    good_root = tmp_path / "good"
    _write_skill(good_root, "ok-skill", _GOOD, {"references/a.md": b"ref\n"})
    (loaded,) = skills.load_skills(good_root)
    assert loaded.name == "ok-skill"
    assert [f.uri for f in loaded.files] == [
        "skill://ok-skill/SKILL.md",
        "skill://ok-skill/references/a.md",
    ]

    bad_root = tmp_path / "bad"
    _write_skill(bad_root, dirname, text, extra)
    with pytest.raises(skills.SkillError, match=needle):
        skills.load_skills(bad_root)


def test_skill_total_over_claude_code_limit_is_rejected(tmp_path):
    chunk = b"y" * (skills.MAX_FILE_BYTES - 10)
    n = skills.MAX_SKILL_BYTES // len(chunk) + 1
    _write_skill(tmp_path, "ok-skill", _GOOD, {f"r{i}.md": chunk for i in range(n)})
    with pytest.raises(skills.SkillError, match="per-skill limit"):
        skills.load_skills(tmp_path)
    (tmp_path / "ok-skill" / "r0.md").unlink()
    while (
        sum(len(p.read_bytes()) for p in (tmp_path / "ok-skill").rglob("*.md"))
        > skills.MAX_SKILL_BYTES
    ):
        next((tmp_path / "ok-skill").glob("r*.md")).unlink()
    assert skills.load_skills(tmp_path)[0].name == "ok-skill"
