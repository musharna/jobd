"""server.json version identity.

jobd's ``__version__`` is derived from ``importlib.metadata.version("jobd")``, so it
cannot drift from the installed distribution — no test needed for that. ``CITATION.cff``
is covered by the ``citation`` workflow. ``server.json`` was the remaining gap: it records
the version in three places and nothing compared any of them to ``pyproject.toml``.

The existing release gates (``release.yml``, ``publish-image.yml``) check *tag* against
pyproject, which does not catch a ``server.json`` left behind — during the v0.5.36 release
it had to be bumped by hand, and nothing would have flagged it if that had been missed.
A stale ``server.json`` publishes an entry to the MCP registry that names a version the
artifact is not.
"""

from __future__ import annotations

import json
import tomllib  # stdlib on 3.11+, and jobd requires >=3.11
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_PYPROJECT = tomllib.loads((_ROOT / "pyproject.toml").read_text())
_SERVER_JSON = json.loads((_ROOT / "server.json").read_text())


def test_server_json_identity() -> None:
    assert _SERVER_JSON["name"] == "io.github.musharna/jobd"
    identifiers = {p.get("identifier") for p in _SERVER_JSON.get("packages", [])}
    assert _PYPROJECT["project"]["name"] in identifiers, (
        f"pyproject name {_PYPROJECT['project']['name']!r} not among server.json "
        f"package identifiers {identifiers!r}"
    )


def test_citation_date_released_is_the_changelog_date_of_this_version() -> None:
    """CITATION.cff's `date-released` must be the date CHANGELOG.md gives the version
    pyproject names. The citation workflow compares only the version, so a release
    on a new day that bumped `version:` and kept yesterday's date passed every check
    (v0.5.65, caught by review)."""
    import re

    version = _PYPROJECT["project"]["version"]
    changelog = (_ROOT / "CHANGELOG.md").read_text()
    heading = re.search(
        rf"^## \[{re.escape(version)}\] — (\d{{4}}-\d{{2}}-\d{{2}})$", changelog, re.M
    )
    assert heading, f"CHANGELOG.md has no '## [{version}] — YYYY-MM-DD' heading"
    cff = re.search(
        r'^date-released:\s*"?(\d{4}-\d{2}-\d{2})"?\s*$', (_ROOT / "CITATION.cff").read_text(), re.M
    )
    assert cff, "CITATION.cff has no date-released line"
    assert cff.group(1) == heading.group(1), (
        f"CITATION.cff date-released {cff.group(1)} but CHANGELOG.md dates {version} "
        f"{heading.group(1)}; update date-released in the release commit"
    )
