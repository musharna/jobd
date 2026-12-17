"""Regression tests for scripts/roll-changelog.py (review 2026-12-15).

Each test drives the real script in a subprocess against a fixture repo, the
same way a maintainer runs it mid-release, and pairs every refusal with the
legitimate input beside it succeeding. tests/test_changelog_fragments.py holds
the original contract tests; tests/property/test_roll_changelog_properties.py
holds the generated ones.
"""

from __future__ import annotations

import os
import resource
import signal
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "roll-changelog.py"

_CHANGELOG = (
    "# Changelog\n\n## [Unreleased]\n\n## [0.5.26] — 2026-07-15\n\n### Fixed\n\n- old entry, café\n"
)


def _roll(repo: Path, *argv: str, env: dict[str, str] | None = None, preexec_fn=None):
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *argv, "--repo-root", str(repo)],
        capture_output=True,
        env=env,
        preexec_fn=preexec_fn,
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "CHANGELOG.md").write_bytes(_CHANGELOG.encode())
    frag = tmp_path / "changelog.d"
    frag.mkdir()
    (frag / "README.md").write_text("docs, not a fragment\n")
    (frag / "x.fixed.md").write_bytes("- **A fix.** naïve → ok\n".encode())
    return tmp_path


def _assert_refused_untouched(repo: Path, result, expect: str) -> None:
    assert result.returncode == 2, (result.returncode, result.stderr)
    assert expect in result.stderr.decode()
    assert (repo / "CHANGELOG.md").read_bytes() == _CHANGELOG.encode()
    assert (repo / "changelog.d" / "x.fixed.md").exists(), "refusal must not consume fragments"


# --- version and date validation --------------------------------------------


@pytest.mark.parametrize(
    "version",
    [
        "0.5.26\n",  # `$` matches before a trailing newline: bypassed the duplicate check
        "0.5.27\n",
        "０.５.２７",  # fullwidth digits: `\d` is Unicode-aware
        "0.5.2٧",  # Arabic-Indic seven
    ],
)
def test_version_must_be_ascii_x_y_z_exactly(repo: Path, version: str):
    _assert_refused_untouched(repo, _roll(repo, version, "--date", "2026-07-16"), "not plain X.Y.Z")
    # Positive control: the plain spelling rolls.
    ok = _roll(repo, "0.5.27", "--date", "2026-07-16")
    assert ok.returncode == 0, ok.stderr
    assert "## [0.5.27] — 2026-07-16\n" in (repo / "CHANGELOG.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("date", "expect"),
    [
        ("2026-02-30", "not a real calendar date"),
        ("2026-13-01", "not a real calendar date"),
        ("2026-00-10", "not a real calendar date"),
        ("2026-07-16\n", "not YYYY-MM-DD"),
        ("２026-07-16", "not YYYY-MM-DD"),
    ],
)
def test_date_must_be_a_real_ascii_calendar_date(repo: Path, date: str, expect: str):
    _assert_refused_untouched(repo, _roll(repo, "0.5.27", "--date", date), expect)
    ok = _roll(repo, "0.5.27", "--date", "2028-02-29")  # leap day is real
    assert ok.returncode == 0, ok.stderr
    assert "## [0.5.27] — 2028-02-29\n" in (repo / "CHANGELOG.md").read_text(encoding="utf-8")


# --- encoding: the file is UTF-8 whatever the locale says ---------------------


def _legacy_locale_env() -> dict[str, str]:
    """An ASCII locale with UTF-8 mode and locale coercion both off — what a
    POSIX-locale shell gives Python when coercion is disabled, and the same
    class as Windows' cp1252 default."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LC_", "LANG", "PYTHON"))}
    env.update(LC_ALL="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
    return env


def test_legacy_locale_rolls_a_utf8_changelog(repo: Path):
    env = _legacy_locale_env()
    probe = subprocess.run(
        [sys.executable, "-c", "import locale; print(locale.getencoding())"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert probe.stdout.strip().lower() in {"ascii", "ansi_x3.4-1968"}, (
        "fixture must really put the interpreter in a non-UTF-8 locale"
    )
    result = _roll(repo, "0.5.27", "--date", "2026-07-16", env=env)
    assert result.returncode == 0, result.stderr.decode()
    text = (repo / "CHANGELOG.md").read_bytes().decode("utf-8")  # still valid UTF-8
    assert "## [0.5.27] — 2026-07-16\n\n### Fixed\n\n- **A fix.** naïve → ok\n" in text
    assert "- old entry, café\n" in text
    assert not (repo / "changelog.d" / "x.fixed.md").exists()


def test_legacy_locale_does_not_truncate_an_ascii_changelog(repo: Path):
    """Old code: read OK (ASCII), then `write_text` truncated the file and
    raised encoding the em dash of the new heading — CHANGELOG.md was left at
    zero bytes with the fragments still present."""
    ascii_log = "# Changelog\n\n## [Unreleased]\n\n## [0.5.26] - 2026-07-15\n\n- old\n"
    (repo / "CHANGELOG.md").write_text(ascii_log)
    (repo / "changelog.d" / "x.fixed.md").write_text("- plain ascii fix\n")
    result = _roll(repo, "0.5.27", "--date", "2026-07-16", env=_legacy_locale_env())
    assert result.returncode == 0, result.stderr.decode()
    text = (repo / "CHANGELOG.md").read_bytes().decode("utf-8")
    assert text.startswith("# Changelog\n\n## [Unreleased]\n\n## [0.5.27] — 2026-07-16\n")
    assert text.endswith("## [0.5.26] - 2026-07-15\n\n- old\n")


def test_a_failed_write_leaves_the_changelog_and_fragments_intact(repo: Path):
    """A write that fails part-way (here: a file-size limit below the new
    CHANGELOG's size, standing in for a full disk) must not leave a truncated
    CHANGELOG.md. Old code opened the real file with O_TRUNC and wrote into it."""
    limit = len(_CHANGELOG.encode()) // 2

    def cap_file_size():
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))

    result = _roll(repo, "0.5.27", "--date", "2026-07-16", preexec_fn=cap_file_size)
    assert result.returncode != 0
    assert "File too large" in result.stderr.decode()
    assert (repo / "CHANGELOG.md").read_bytes() == _CHANGELOG.encode()
    assert (repo / "changelog.d" / "x.fixed.md").exists()
    assert sorted(p.name for p in repo.iterdir()) == ["CHANGELOG.md", "changelog.d"], (
        "no temporary file may be left beside CHANGELOG.md"
    )
    # Positive control: the same roll without the cap succeeds, and the
    # replacement keeps the file's permission bits.
    (repo / "CHANGELOG.md").chmod(0o644)
    ok = _roll(repo, "0.5.27", "--date", "2026-07-16")
    assert ok.returncode == 0, ok.stderr
    assert (repo / "CHANGELOG.md").stat().st_mode & 0o777 == 0o644
    assert "## [0.5.27] — 2026-07-16\n" in (repo / "CHANGELOG.md").read_text(encoding="utf-8")


def test_non_utf8_changelog_is_refused_untouched(repo: Path):
    latin1 = _CHANGELOG.replace("—", "-").encode("latin-1")
    (repo / "CHANGELOG.md").write_bytes(latin1)
    result = _roll(repo, "0.5.27")
    assert result.returncode == 2, result.stderr
    assert "CHANGELOG.md: not valid UTF-8" in result.stderr.decode()
    assert (repo / "CHANGELOG.md").read_bytes() == latin1
    assert (repo / "changelog.d" / "x.fixed.md").exists()


# --- fragments ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("make", "expect"),
    [
        (lambda d: (d / "y.fixed.md").write_bytes(b"- caf\xe9\n"), "y.fixed.md: not valid UTF-8"),
        (lambda d: (d / "y.fixed.md").mkdir(), "y.fixed.md: not a regular file"),
        (lambda d: (d / "y.fixed.md").symlink_to(d / "gone"), "y.fixed.md: not a regular file"),
        (lambda d: (d / ".fixed.md").write_text("- e\n"), ".fixed.md: not <slug>.<category>.md"),
        (
            lambda d: (d / "y.fixed.md").write_text("- e\n\n## [0.5.28] — 2026-08-01\n"),
            "y.fixed.md: line 3 is a markdown heading",
        ),
        (
            lambda d: (d / "y.added.md").write_text("- e\n#\n"),
            "y.added.md: line 2 is a markdown heading",
        ),
    ],
    ids=["non-utf8", "directory", "broken-symlink", "empty-slug", "release-heading", "bare-hash"],
)
def test_bad_fragment_is_refused_with_exit_2_and_its_name(repo: Path, make, expect: str):
    """The contract is exit 2 with the CHANGELOG untouched for a malformed or
    stray fragment; old code raised a traceback (exit 1) for the first three
    and silently rolled the last three."""
    make(repo / "changelog.d")
    _assert_refused_untouched(repo, _roll(repo, "0.5.27"), expect)


def test_fragment_may_hold_indented_hashes_and_non_heading_hashes(repo: Path):
    """Positive control for the heading rule: `#` that does not start a
    column-0 ATX heading (an indented continuation, `#123`, a `#`-led word)
    is ordinary bullet text."""
    body = "- Fix #123.\n\n  ## not a heading: indented under the bullet\n#hashtag text\n"
    (repo / "changelog.d" / "y.fixed.md").write_text(body)
    result = _roll(repo, "0.5.27", "--date", "2026-07-16")
    assert result.returncode == 0, result.stderr
    assert body.strip() in (repo / "CHANGELOG.md").read_text(encoding="utf-8")


# --- CHANGELOG shape ----------------------------------------------------------


def test_first_release_rolls_under_a_lone_unreleased_heading(repo: Path):
    """[Unreleased] with no release below it is empty, not 'not empty'."""
    (repo / "CHANGELOG.md").write_text("# Changelog\n\n## [Unreleased]\n", encoding="utf-8")
    result = _roll(repo, "0.1.0", "--date", "2026-07-16")
    assert result.returncode == 0, result.stderr
    assert (repo / "CHANGELOG.md").read_text(encoding="utf-8") == (
        "# Changelog\n\n## [Unreleased]\n\n## [0.1.0] — 2026-07-16\n\n### Fixed\n\n"
        "- **A fix.** naïve → ok\n"
    )


def test_first_release_still_refuses_stray_unreleased_content(repo: Path):
    stray = "# Changelog\n\n## [Unreleased]\n\n- pasted the old way\n"
    (repo / "CHANGELOG.md").write_text(stray, encoding="utf-8")
    result = _roll(repo, "0.1.0")
    assert result.returncode == 2
    assert "move its entries into changelog.d/" in result.stderr.decode()
    assert (repo / "CHANGELOG.md").read_text(encoding="utf-8") == stray


def test_unreleased_mentioned_in_prose_above_the_heading(repo: Path):
    """The heading is the line `## [Unreleased]`, not the first place that
    string occurs: a preamble quoting it in a code span split the file there
    and refused the roll as 'not empty'."""
    preamble = "# Changelog\n\nNew entries go in changelog.d/, never under `## [Unreleased]`.\n\n"
    (repo / "CHANGELOG.md").write_text(preamble + _CHANGELOG.split("\n", 2)[2], encoding="utf-8")
    result = _roll(repo, "0.5.27", "--date", "2026-07-16")
    assert result.returncode == 0, result.stderr
    text = (repo / "CHANGELOG.md").read_text(encoding="utf-8")
    assert text.startswith(preamble + "## [Unreleased]\n\n## [0.5.27] — 2026-07-16\n")
    assert text.endswith("\n\n## [0.5.26] — 2026-07-15\n\n### Fixed\n\n- old entry, café\n")


def test_no_unreleased_heading_line_is_refused(repo: Path):
    text = _CHANGELOG.replace("## [Unreleased]\n", "Not under `## [Unreleased]`.\n")
    (repo / "CHANGELOG.md").write_text(text, encoding="utf-8")
    result = _roll(repo, "0.5.27")
    assert result.returncode == 2
    assert "no '## [Unreleased]' heading" in result.stderr.decode()
    assert (repo / "CHANGELOG.md").read_text(encoding="utf-8") == text
