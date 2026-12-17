"""Agent Skills served over MCP (the `io.modelcontextprotocol/skills` extension).

Each directory under `skill_files/` is one skill: a `SKILL.md` with YAML
frontmatter plus any supporting files. They ship inside the wheel, so the
guidance a client loads always matches the server version that serves it.

Wire surface (spec: modelcontextprotocol/ext-skills, specification/beta):
`skills/list` and `skills/get` return manifests (URI, frontmatter, and the
sha256 digest + byte size of every file); the bytes themselves come through
`resources/read` on `skill://<name>/<path>` URIs. The client verifies size,
digest and frontmatter against the manifest, so all three are computed from
the exact bytes `resources/read` returns.

A malformed skill fails at server build, not at a client's first read: a
manifest that disagrees with the bytes is a verification failure the client
reports far from its cause.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from mcp import MCPError, types
from mcp.server import Server, ServerRequestContext
from mcp_types.jsonrpc import INVALID_PARAMS

EXTENSION_ID = "io.modelcontextprotocol/skills"
SKILLS_ROOT = Path(__file__).parent / "skill_files"

# The skills only change with a release, so clients may cache for 5 minutes.
# "public": the content is the same for every caller.
_TTL_MS = 300_000
_CACHE_SCOPE: Literal["public"] = "public"

# Agent Skills naming rule: lowercase alphanumerics and single hyphens, <= 64.
_NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*\Z")
_NAME_MAX = 64
# Claude Code refuses a text file over 100 KB or a skill over 400 KB. They are
# stricter than the spec's 16 MiB, and Claude Code is the client this serves.
MAX_FILE_BYTES = 100 * 1024
MAX_SKILL_BYTES = 400 * 1024

_MIME = {".md": "text/markdown", ".txt": "text/plain", ".json": "application/json"}


class SkillError(ValueError):
    """A shipped skill directory violates the format or the size limits."""


@dataclass(frozen=True)
class SkillFile:
    uri: str
    data: bytes
    mime_type: str

    @property
    def digest(self) -> str:
        return "sha256:" + hashlib.sha256(self.data).hexdigest()


@dataclass(frozen=True)
class Skill:
    name: str
    frontmatter: dict[str, Any]
    files: tuple[SkillFile, ...]

    @property
    def uri(self) -> str:
        return f"skill://{self.name}/SKILL.md"

    def manifest(self) -> dict[str, Any]:
        return {
            "uri": self.uri,
            "frontmatter": self.frontmatter,
            "resources": [
                {"uri": f.uri, "digest": f.digest, "size": len(f.data)} for f in self.files
            ],
        }


def _parse_frontmatter(path: Path, data: bytes) -> dict[str, Any]:
    text = data.decode("utf-8")
    if not text.startswith("---\n"):
        raise SkillError(f"{path}: SKILL.md must start with a '---' frontmatter line")
    # From the opening line's own newline (index 3): the closing line of an
    # empty block (`---\n---\n`) shares it, and starting past it misses that line.
    end = text.find("\n---\n", 3)
    if end < 0:
        raise SkillError(f"{path}: frontmatter has no closing '---' line")
    meta = yaml.safe_load(text[4:end])
    if not isinstance(meta, dict):
        raise SkillError(f"{path}: frontmatter must be a YAML mapping, got {type(meta).__name__}")
    for key in ("name", "description"):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            raise SkillError(f"{path}: frontmatter needs a non-empty string {key!r}")
    return meta


def _load_one(skill_dir: Path) -> Skill:
    name = skill_dir.name
    if len(name) > _NAME_MAX or not _NAME_RE.match(name):
        raise SkillError(
            f"{skill_dir}: skill name {name!r} breaks the naming rule {_NAME_RE.pattern}"
        )
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        raise SkillError(f"{skill_dir}: no SKILL.md")
    frontmatter = _parse_frontmatter(skill_md, skill_md.read_bytes())
    if frontmatter["name"] != name:
        # The spec requires the URI's last path segment to equal frontmatter.name.
        raise SkillError(
            f"{skill_md}: frontmatter name {frontmatter['name']!r} != directory name {name!r}"
        )
    files = []
    for path in sorted(p for p in skill_dir.rglob("*") if p.is_file()):
        rel = path.relative_to(skill_dir).as_posix()
        if "__pycache__" in rel.split("/"):
            continue
        mime = _MIME.get(path.suffix)
        if mime is None:
            raise SkillError(f"{path}: unsupported file type {path.suffix!r}; text files only")
        data = path.read_bytes()
        data.decode("utf-8")  # served as text; a non-UTF-8 file must fail here
        if len(data) > MAX_FILE_BYTES:
            raise SkillError(f"{path}: {len(data)} bytes > {MAX_FILE_BYTES} per-file limit")
        files.append(SkillFile(uri=f"skill://{name}/{rel}", data=data, mime_type=mime))
    total = sum(len(f.data) for f in files)
    if total > MAX_SKILL_BYTES:
        raise SkillError(f"{skill_dir}: {total} bytes > {MAX_SKILL_BYTES} per-skill limit")
    return Skill(name=name, frontmatter=frontmatter, files=tuple(files))


def load_skills(root: Path = SKILLS_ROOT) -> tuple[Skill, ...]:
    if not root.is_dir():
        raise SkillError(f"skills root {root} is missing (was it left out of the wheel?)")
    skills = tuple(
        _load_one(d) for d in sorted(root.iterdir()) if d.is_dir() and d.name != "__pycache__"
    )
    if not skills:
        raise SkillError(f"skills root {root} holds no skills")
    return skills


class SkillsGetParams(types.RequestParams):
    uri: str


def _unknown(what: str, uri: str) -> MCPError:
    return MCPError(code=INVALID_PARAMS, message=f"No {what} is served at {uri!r}")


def register(server: Server, skills: tuple[Skill, ...]) -> None:
    """Serve `skills` on `server`: the extension, its two methods, and resources."""
    by_skill_uri = {s.uri: s for s in skills}
    by_file_uri = {f.uri: f for s in skills for f in s.files}
    if len(by_skill_uri) != len(skills):
        raise SkillError("two skills share a name")

    def _envelope(**body: Any) -> dict[str, Any]:
        return {"resultType": "complete", **body, "ttlMs": _TTL_MS, "cacheScope": _CACHE_SCOPE}

    async def _skills_list(
        ctx: ServerRequestContext, params: types.PaginatedRequestParams
    ) -> dict[str, Any]:
        # A handful of skills: one page, so a cursor is never issued.
        return _envelope(skills=[s.manifest() for s in skills])

    async def _skills_get(ctx: ServerRequestContext, params: SkillsGetParams) -> dict[str, Any]:
        skill = by_skill_uri.get(params.uri)
        if skill is None:
            raise _unknown("skill", params.uri)
        return _envelope(skill=skill.manifest())

    async def _resources_list(
        ctx: ServerRequestContext, params: types.PaginatedRequestParams | None
    ) -> types.ListResourcesResult:
        return types.ListResourcesResult(
            resources=[
                types.Resource(
                    uri=s.uri,
                    name=s.name,
                    description=s.frontmatter["description"],
                    mime_type="text/markdown",
                )
                for s in skills
            ]
        )

    async def _resources_read(
        ctx: ServerRequestContext, params: types.ReadResourceRequestParams
    ) -> types.ReadResourceResult:
        f = by_file_uri.get(params.uri)
        if f is None:
            raise _unknown("resource", params.uri)
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=f.uri, mime_type=f.mime_type, text=f.data.decode("utf-8")
                )
            ],
            ttl_ms=_TTL_MS,
            cache_scope=_CACHE_SCOPE,
        )

    server.add_request_handler("skills/list", types.PaginatedRequestParams, _skills_list)
    server.add_request_handler("skills/get", SkillsGetParams, _skills_get)
    server.add_request_handler("resources/list", types.PaginatedRequestParams, _resources_list)
    server.add_request_handler("resources/read", types.ReadResourceRequestParams, _resources_read)
    server.extensions[EXTENSION_ID] = {}
