#!/usr/bin/env python3
"""Roll changelog.d/ fragments into a released section of CHANGELOG.md.

Why fragments: every PR used to insert at the top of ``[Unreleased]``, so any
two PRs in flight conflicted on the same lines at every merge (the v0.5.26
merge train hit this five PRs in a row). Now each PR adds its own file under
``changelog.d/`` — no shared lines, no conflicts — and this script assembles
them at release time.

Fragment contract (enforced here and by tests/test_changelog_fragments.py):
  - filename ``<slug>.<category>.md`` with category one of CATEGORIES
  - content is one or more markdown bullets; the first line starts with "- ",
    and no line is a column-0 markdown heading (it would split the release
    section, or plant a ``## [X.Y.Z]`` that blocks that future release)
  - the file is UTF-8 text
  - ``README.md`` is documentation, not a fragment

Usage:
    python3 scripts/roll-changelog.py 0.5.27 [--date 2026-07-15] [--repo-root .]

Writes ``## [<version>] — <date>`` directly under ``## [Unreleased]`` with the
categories in canonical order, then deletes the consumed fragments. Refuses to
run (exit 2, CHANGELOG untouched) on: no fragments, a bad version string, a
version already present, an unknown category, a malformed fragment, or a stray
non-fragment file in changelog.d/.

CHANGELOG.md and the fragments are read and written as UTF-8 whatever the
locale says, and CHANGELOG.md is replaced atomically: a failed write leaves the
old file and every fragment in place.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import NoReturn

# Canonical section order — matches the hand-rolled sections of past releases.
CATEGORIES = ("fixed", "security", "changed", "added", "deprecated", "removed")

# Used with fullmatch and ASCII digit classes: `$` also matches before a
# trailing newline, and `\d` matches any Unicode decimal digit.
_VERSION_RE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_UNRELEASED = "## [Unreleased]"
# The heading is a line of its own, not the first place the string occurs.
_UNRELEASED_LINE_RE = re.compile(r"^## \[Unreleased\][ \t]*$", re.M)
# A column-0 ATX heading: 1-6 `#` then whitespace or end of line.
_HEADING_LINE_RE = re.compile(r"#{1,6}(?:[ \t].*)?")


def die(msg: str) -> NoReturn:
    print(f"roll-changelog: {msg}", file=sys.stderr)
    raise SystemExit(2)


def _say(msg: str) -> None:
    """Print the summary line without letting a stdout that cannot encode it
    (an ASCII locale) turn a finished roll into a traceback and exit 1."""
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    print(msg.encode(encoding, "backslashreplace").decode(encoding))


def _read_utf8(path: Path, label: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        die(f"{label}: not valid UTF-8 ({exc.reason} at byte {exc.start})")


def _write_atomic(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` (UTF-8) so a failure leaves it as it was.

    ``Path.write_text`` truncates first and writes second, so any error in
    between (an encoding error, a full disk) left a partial CHANGELOG.md.
    """
    mode = path.stat().st_mode & 0o7777
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def collect_fragments(frag_dir: Path) -> dict[str, list[tuple[str, str]]]:
    """Return {category: [(filename, content), ...]} sorted by filename."""
    if not frag_dir.is_dir():
        die(f"{frag_dir} does not exist")
    by_cat: dict[str, list[tuple[str, str]]] = {c: [] for c in CATEGORIES}
    for path in sorted(frag_dir.iterdir()):
        if path.name == "README.md":
            continue
        parts = path.name.split(".")
        if len(parts) != 3 or not parts[0] or parts[2] != "md":
            die(f"{path.name}: not <slug>.<category>.md")
        category = parts[1]
        if category not in CATEGORIES:
            die(f"{path.name}: unknown category {category!r} (want one of {', '.join(CATEGORIES)})")
        if not path.is_file():
            die(f"{path.name}: not a regular file")
        content = _read_utf8(path, path.name).strip()
        if not content.startswith("- "):
            die(f"{path.name}: fragment must start with a markdown bullet ('- ')")
        for lineno, line in enumerate(content.split("\n"), 1):
            if _HEADING_LINE_RE.fullmatch(line):
                die(
                    f"{path.name}: line {lineno} is a markdown heading ({line!r}) — "
                    "fragments hold bullets only; indent it under the bullet"
                )
        by_cat[category].append((path.name, content))
    if not any(by_cat.values()):
        die(f"no fragments in {frag_dir} — nothing to release")
    return by_cat


def build_section(version: str, date: str, by_cat: dict[str, list[tuple[str, str]]]) -> str:
    lines = [f"## [{version}] — {date}", ""]
    for category in CATEGORIES:
        entries = by_cat[category]
        if not entries:
            continue
        lines.append(f"### {category.capitalize()}")
        lines.append("")
        for _name, content in entries:
            lines.append(content)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", help="release version, e.g. 0.5.27")
    parser.add_argument("--date", default=None, help="release date YYYY-MM-DD (default: today)")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="repository root holding CHANGELOG.md and changelog.d/",
    )
    args = parser.parse_args(argv)

    if not _VERSION_RE.fullmatch(args.version):
        die(f"version {args.version!r} is not plain X.Y.Z")
    date = args.date or _dt.date.today().isoformat()
    if not _DATE_RE.fullmatch(date):
        die(f"date {date!r} is not YYYY-MM-DD")
    try:
        _dt.date.fromisoformat(date)
    except ValueError:
        die(f"date {date!r} is not a real calendar date")

    changelog = args.repo_root / "CHANGELOG.md"
    frag_dir = args.repo_root / "changelog.d"
    if not changelog.is_file():
        die(f"{changelog} does not exist")
    text = _read_utf8(changelog, "CHANGELOG.md")
    unreleased = _UNRELEASED_LINE_RE.search(text)
    if unreleased is None:
        die(f"CHANGELOG.md has no '{_UNRELEASED}' heading")
    if f"## [{args.version}]" in text:
        die(f"version {args.version} already has a section in CHANGELOG.md")

    by_cat = collect_fragments(frag_dir)
    section = build_section(args.version, date, by_cat)

    head, tail = text[: unreleased.start()], text[unreleased.end() :].lstrip()
    if tail and not tail.startswith("## ["):
        # There is stray content under [Unreleased]; refuse rather than eat it.
        die("the [Unreleased] section is not empty — move its entries into changelog.d/ first")
    # Keep [Unreleased] as a standing (empty) heading above the new section.
    # `section` ends in exactly one newline and `tail.lstrip()` drops the blank
    # line that used to separate it from the previous release heading, so the
    # new section butted straight up against `## [<prev>]` while every older
    # boundary in the file had a blank line. Re-add the separator here.
    # With no release below (the first roll), there is nothing to separate.
    below = f"\n{tail}" if tail else ""
    _write_atomic(changelog, f"{head}{_UNRELEASED}\n\n{section}{below}")

    consumed = [name for entries in by_cat.values() for name, _ in entries]
    for name in consumed:
        (frag_dir / name).unlink()
    _say(f"rolled {len(consumed)} fragment(s) into [{args.version}] — {date}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
