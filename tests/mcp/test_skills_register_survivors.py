"""What `jobd.mcp.skills.register` serves, compared whole (#189).

The nightly mutation run left 30 of `register`'s mutants alive: no test sent
`resources/list`, the two "not served" refusals were matched by the URI inside
them only, no test read the cache fields of a `resources/read` reply or the key
names of the skills envelope, and no test registered two skills with one name.

So every expected value below is spelled out here, not read from
`jobd.mcp.skills` (a constant read from the code under test agrees with it
whatever it says): the skills are written to `tmp_path` by this file, their
digests are hashed here from the bytes written, and each refusal runs in the
same session as a request that succeeds.

Everything goes through `mcp.client.Client` at protocol 2026-07-28, in-process
against a bare `mcp.server.Server`, so nothing else is started.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
from pathlib import Path
from typing import Any, Literal

import pytest
from mcp import MCPError, types
from mcp.client import Client
from mcp.server import Server
from mcp_types.jsonrpc import INVALID_PARAMS, METHOD_NOT_FOUND
from pydantic import TypeAdapter

from jobd.mcp import skills

_RAW = TypeAdapter(dict[str, Any])

# Written by this file; nothing below is derived from jobd.mcp.skills.
_ALPHA_MD = "---\nname: alpha-skill\ndescription: Alpha does A.\n---\n\n# Alpha — é\n"
_ALPHA_NOTES = "plain notes — ü\n"
_ALPHA_JSON = '{"k": "v"}\n'
_BETA_MD = "---\nname: beta-skill\ndescription: Beta does B.\n---\n\n# Beta\n"

# The skills envelope's cache fields: 5 minutes, the same for every caller.
_TTL_MS = 300_000
_SCOPE = "public"


class _SkillsList(types.Request[types.PaginatedRequestParams | None, Literal["skills/list"]]):
    method: Literal["skills/list"] = "skills/list"
    params: types.PaginatedRequestParams | None = None


class _SkillsGet(types.Request[skills.SkillsGetParams, Literal["skills/get"]]):
    method: Literal["skills/get"] = "skills/get"
    params: skills.SkillsGetParams


class _ResourcesList(types.Request[types.PaginatedRequestParams | None, Literal["resources/list"]]):
    method: Literal["resources/list"] = "resources/list"
    params: types.PaginatedRequestParams | None = None


def _resources_read(uri: str) -> types.ReadResourceRequest:
    return types.ReadResourceRequest(params=types.ReadResourceRequestParams(uri=uri))


def _skills_get(uri: str) -> _SkillsGet:
    return _SkillsGet(params=skills.SkillsGetParams(uri=uri))


def _wire(reply: dict[str, Any]) -> dict[str, Any]:
    """A reply without the SDK's `_meta` (serverInfo), which `register` does not set."""
    return {k: v for k, v in reply.items() if k != "_meta"}


def _sha(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _res(uri: str, text: str) -> dict[str, Any]:
    return {"uri": uri, "digest": _sha(text), "size": len(text.encode("utf-8"))}


ALPHA_MANIFEST = {
    "uri": "skill://alpha-skill/SKILL.md",
    "frontmatter": {"name": "alpha-skill", "description": "Alpha does A."},
    "resources": [
        _res("skill://alpha-skill/SKILL.md", _ALPHA_MD),
        _res("skill://alpha-skill/data.json", _ALPHA_JSON),
        _res("skill://alpha-skill/references/notes.txt", _ALPHA_NOTES),
    ],
}
BETA_MANIFEST = {
    "uri": "skill://beta-skill/SKILL.md",
    "frontmatter": {"name": "beta-skill", "description": "Beta does B."},
    "resources": [_res("skill://beta-skill/SKILL.md", _BETA_MD)],
}


@pytest.fixture
def loaded(tmp_path: Path) -> tuple[skills.Skill, ...]:
    alpha = tmp_path / "alpha-skill"
    (alpha / "references").mkdir(parents=True)
    (alpha / "SKILL.md").write_bytes(_ALPHA_MD.encode("utf-8"))
    (alpha / "data.json").write_bytes(_ALPHA_JSON.encode("utf-8"))
    (alpha / "references" / "notes.txt").write_bytes(_ALPHA_NOTES.encode("utf-8"))
    beta = tmp_path / "beta-skill"
    beta.mkdir()
    (beta / "SKILL.md").write_bytes(_BETA_MD.encode("utf-8"))
    return skills.load_skills(tmp_path)


def _served(loaded: tuple[skills.Skill, ...]) -> Server:
    server = Server("t")
    skills.register(server, loaded)
    return server


def _session(server: Server, requests: list[Any]) -> list[dict[str, Any] | MCPError]:
    """Send each request in one session; a refusal is returned, not raised."""

    async def go():
        out: list[dict[str, Any] | MCPError] = []
        async with Client(server, mode="2026-07-28") as c:
            for req in requests:
                try:
                    out.append(_wire(await c.session.send_request(req, _RAW)))
                except MCPError as e:
                    out.append(e)
        return out

    return asyncio.run(go())


def _ok(reply: object) -> dict[str, Any]:
    assert not isinstance(reply, MCPError), f"refused: {reply!r}"
    assert isinstance(reply, dict)
    return reply


def _refusal(e: object) -> tuple[int, str]:
    assert isinstance(e, MCPError), e
    return (e.code, e.message)


def test_skills_list_and_get_envelopes_compared_whole(loaded):
    listing, get_alpha, get_beta = _session(
        _served(loaded),
        [
            _SkillsList(),
            _skills_get("skill://alpha-skill/SKILL.md"),
            _skills_get("skill://beta-skill/SKILL.md"),
        ],
    )
    assert listing == {
        "resultType": "complete",
        "skills": [ALPHA_MANIFEST, BETA_MANIFEST],
        "ttlMs": _TTL_MS,
        "cacheScope": _SCOPE,
    }
    assert get_alpha == {
        "resultType": "complete",
        "skill": ALPHA_MANIFEST,
        "ttlMs": _TTL_MS,
        "cacheScope": _SCOPE,
    }
    assert get_beta == {
        "resultType": "complete",
        "skill": BETA_MANIFEST,
        "ttlMs": _TTL_MS,
        "cacheScope": _SCOPE,
    }


def test_resources_list_names_each_skill_md_with_its_description(loaded):
    (reply,) = _session(_served(loaded), [_ResourcesList()])
    listing = _ok(reply)
    assert listing["resources"] == [
        {
            "uri": "skill://alpha-skill/SKILL.md",
            "name": "alpha-skill",
            "description": "Alpha does A.",
            "mimeType": "text/markdown",
        },
        {
            "uri": "skill://beta-skill/SKILL.md",
            "name": "beta-skill",
            "description": "Beta does B.",
            "mimeType": "text/markdown",
        },
    ]
    assert listing["resultType"] == "complete"


@pytest.mark.parametrize(
    ("uri", "mime", "text"),
    [
        ("skill://alpha-skill/SKILL.md", "text/markdown", _ALPHA_MD),
        ("skill://alpha-skill/data.json", "application/json", _ALPHA_JSON),
        ("skill://alpha-skill/references/notes.txt", "text/plain", _ALPHA_NOTES),
        ("skill://beta-skill/SKILL.md", "text/markdown", _BETA_MD),
    ],
)
def test_resources_read_reply_compared_whole(loaded, uri, mime, text):
    (reply,) = _session(_served(loaded), [_resources_read(uri)])
    assert reply == {
        "resultType": "complete",
        "contents": [{"uri": uri, "mimeType": mime, "text": text}],
        "ttlMs": _TTL_MS,
        "cacheScope": _SCOPE,
    }


def test_unknown_uris_are_refused_by_exact_message_beside_known_ones(loaded):
    ok_get, no_skill, file_is_not_skill, ok_read, no_file, skill_root = _session(
        _served(loaded),
        [
            _skills_get("skill://beta-skill/SKILL.md"),
            _skills_get("skill://nope/SKILL.md"),
            # A served file that is not a skill's SKILL.md is not a skill.
            _skills_get("skill://alpha-skill/data.json"),
            _resources_read("skill://alpha-skill/references/notes.txt"),
            _resources_read("skill://alpha-skill/missing.md"),
            _resources_read("skill://alpha-skill"),
        ],
    )
    assert _ok(ok_get)["skill"] == BETA_MANIFEST
    assert _ok(ok_read)["contents"][0]["text"] == _ALPHA_NOTES
    assert _refusal(no_skill) == (
        INVALID_PARAMS,
        "No skill is served at 'skill://nope/SKILL.md'",
    )
    assert _refusal(file_is_not_skill) == (
        INVALID_PARAMS,
        "No skill is served at 'skill://alpha-skill/data.json'",
    )
    assert _refusal(no_file) == (
        INVALID_PARAMS,
        "No resource is served at 'skill://alpha-skill/missing.md'",
    )
    assert _refusal(skill_root) == (
        INVALID_PARAMS,
        "No resource is served at 'skill://alpha-skill'",
    )


def test_two_skills_with_one_name_are_refused_and_nothing_is_served(loaded):
    alpha, beta = loaded
    # Same name, different content: the URIs collide, so one would be unreachable.
    twin = dataclasses.replace(alpha, frontmatter={**alpha.frontmatter, "description": "Twin."})

    refused = Server("t")
    with pytest.raises(skills.SkillError) as err:
        skills.register(refused, (alpha, beta, twin))
    assert type(err.value) is skills.SkillError
    assert str(err.value) == "two skills share a name"
    # The refusal comes before anything is registered.
    assert refused.extensions == {}
    (listing,) = _session(refused, [_SkillsList()])
    assert _refusal(listing) == (METHOD_NOT_FOUND, "Method not found")

    # Positive control: the same two distinct skills register and are served.
    ok = _served((alpha, beta))
    assert ok.extensions == {"io.modelcontextprotocol/skills": {}}
    (listing,) = _session(ok, [_SkillsList()])
    assert [s["uri"] for s in _ok(listing)["skills"]] == [
        "skill://alpha-skill/SKILL.md",
        "skill://beta-skill/SKILL.md",
    ]
