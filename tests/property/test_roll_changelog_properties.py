"""Property-based tests for scripts/roll-changelog.py.

The script is loaded in-process (it is not a package module) so hypothesis can
drive hundreds of generated repos quickly; tests/test_roll_changelog.py drives
the real subprocess. Invariants:

  1. A roll of any valid fragment set rewrites CHANGELOG.md to exactly
     preamble + empty [Unreleased] + the new section + every prior release,
     byte-for-byte, with each fragment's text once, categories in canonical
     order and filenames sorted within one; it consumes exactly the fragments
     and a second roll of the same version is refused.
  2. A version is accepted iff it is ASCII X.Y.Z with nothing around it; a
     date iff it is a real calendar date spelled YYYY-MM-DD in ASCII.
  3. Any refusal — one bad fragment among good ones, a bad version, a bad
     date — exits 2, names the bad item, and leaves CHANGELOG.md and
     changelog.d/ byte-identical.
  4. The atomic writer leaves either the new text or the old file, never a
     partial one, and never a temporary file beside it.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import importlib.util
import io
import re
import tempfile
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "roll_changelog", _REPO_ROOT / "scripts" / "roll-changelog.py"
)
assert _SPEC is not None and _SPEC.loader is not None
roll = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(roll)

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=80,
    suppress_health_check=[HealthCheck.too_slow],
)

CATEGORIES = ("fixed", "security", "changed", "added", "deprecated", "removed")
_UNRELEASED_EMPTY = re.compile(r"^## \[Unreleased\]\n(.*?)^## \[", re.S | re.M)

# --- strategies ---------------------------------------------------------------

# Text that survives a write/read round trip unchanged: no surrogates (not
# encodable), no \r (universal newlines rewrite it), no \n (lines are built
# explicitly).
_LINE_TEXT = st.text(
    alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters="\r\n"),
    max_size=40,
)
_SLUG = st.from_regex(r"[a-z0-9][a-z0-9_-]{0,15}", fullmatch=True)
_VERSION = st.tuples(*[st.integers(0, 300)] * 3).map(lambda t: ".".join(map(str, t)))


@st.composite
def fragment_body(draw) -> str:
    first = draw(_LINE_TEXT.filter(lambda s: s.strip()))
    # Continuation lines are blank or indented under the bullet: never a
    # column-0 heading, which the contract forbids.
    rest = draw(st.lists(st.one_of(st.just(""), _LINE_TEXT.map(lambda s: "  " + s)), max_size=3))
    return "\n".join([f"- {first}", *rest]) + draw(st.sampled_from(["", "\n", "\n\n"]))


@st.composite
def fragment_set(draw) -> dict[str, str]:
    keys = draw(
        st.lists(st.tuples(_SLUG, st.sampled_from(CATEGORIES)), min_size=1, max_size=8, unique=True)
    )
    return {f"{slug}.{cat}.md": draw(fragment_body()) for slug, cat in keys}


@st.composite
def changelog_parts(draw, new_version: str) -> tuple[str, str]:
    """(preamble, prior releases). The preamble may quote the heading in prose;
    no part names the new version."""
    prose = st.one_of(
        _LINE_TEXT.filter(lambda s: not s.startswith("#") and "## [" not in s),
        st.just("Entries go in changelog.d/, never under `## [Unreleased]`."),
        st.just(""),
    )
    lines = draw(st.lists(prose, max_size=4))
    preamble = "# Changelog\n\n" + "".join(line + "\n" for line in lines)
    if lines:
        preamble += "\n"
    priors = draw(st.lists(_VERSION.filter(lambda v: v != new_version), max_size=3, unique=True))
    tail = "\n".join(
        f"## [{v}] — 2026-01-0{i + 1}\n\n### Fixed\n\n- old {v}, café\n"
        for i, v in enumerate(priors)
    )
    assert f"## [{new_version}]" not in preamble + tail
    return preamble, tail


# A changelog with a release below [Unreleased], so the version and date
# properties do not depend on the first-release path.
_WITH_PRIOR = "# C\n\n## [Unreleased]\n\n## [prior] — 2026-01-01\n\n- old\n"


def _make_repo(root: Path, changelog: str, fragments: dict[str, str]) -> None:
    (root / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    frag = root / "changelog.d"
    frag.mkdir()
    (frag / "README.md").write_text("docs\n", encoding="utf-8")
    for name, body in fragments.items():
        (frag / name).write_text(body, encoding="utf-8")


def _snapshot(root: Path) -> dict[str, bytes | str]:
    out: dict[str, bytes | str] = {}
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if p.is_symlink():
            out[rel] = f"symlink->{p.readlink()}"
        elif p.is_dir():
            out[rel] = "dir"
        else:
            out[rel] = p.read_bytes()
    return out


def _run(root: Path, version: str, date: str | None = None) -> tuple[int, str]:
    """main() in-process. Options use `--opt=value` and the version follows
    `--`, so generated values that start with `-` reach the script's own
    validation instead of argparse's."""
    argv = [f"--repo-root={root}"]
    if date is not None:
        argv.append(f"--date={date}")
    err = io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
        try:
            code = roll.main([*argv, "--", version])
        except SystemExit as exc:
            code = exc.code
    return code, err.getvalue()


def _expected_section(version: str, date: str, fragments: dict[str, str]) -> str:
    """Built independently of build_section: canonical category order,
    filename order within a category, stripped fragment text."""
    blocks = []
    for cat in CATEGORIES:
        names = sorted(n for n in fragments if n.split(".")[1] == cat)
        if names:
            body = "\n".join(fragments[n].strip() for n in names)
            blocks.append(f"### {cat.capitalize()}\n\n{body}")
    return f"## [{version}] — {date}\n\n" + "\n\n".join(blocks) + "\n"


# --- 1. the roll ------------------------------------------------------------


@PROPS
@given(data=st.data(), version=_VERSION, date=st.dates(), fragments=fragment_set())
def test_roll_rewrites_exactly_and_consumes_exactly(data, version, date, fragments):
    preamble, tail = data.draw(changelog_parts(version))
    old = preamble + "## [Unreleased]\n" + (f"\n{tail}" if tail else "")
    iso = date.isoformat()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_repo(root, old, fragments)

        code, err = _run(root, version, iso)
        assert code == 0, err

        new = (root / "CHANGELOG.md").read_text(encoding="utf-8")
        section = _expected_section(version, iso, fragments)
        assert new == preamble + "## [Unreleased]\n\n" + section + (f"\n{tail}" if tail else "")
        match = _UNRELEASED_EMPTY.search(new)
        assert match is not None and match.group(1).strip() == ""
        assert sorted(p.name for p in (root / "changelog.d").iterdir()) == ["README.md"]
        assert sorted(p.name for p in root.iterdir()) == ["CHANGELOG.md", "changelog.d"]

        # The same version again is refused and changes nothing.
        (root / "changelog.d" / "again.fixed.md").write_text("- again\n", encoding="utf-8")
        before = _snapshot(root)
        code, err = _run(root, version, iso)
        assert code == 2 and "already has a section" in err
        assert _snapshot(root) == before


# --- 2. version and date acceptance -----------------------------------------


_ASCII_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")


@PROPS
@given(
    version=st.one_of(
        st.text(max_size=12),
        _VERSION.flatmap(
            lambda v: st.sampled_from(
                [v, v + "\n", "\n" + v, " " + v, "v" + v, v + ".0", v.replace("0", "０")]
            )
        ),
        st.from_regex(r"\d+\.\d+\.\d+", fullmatch=True),  # Unicode digits
    )
)
@example(version="0.5.27\n")
@example(version="٠.٥.٢")
def test_version_accepted_iff_plain_ascii_x_y_z(version):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_repo(root, _WITH_PRIOR, {"x.fixed.md": "- e\n"})
        before = _snapshot(root)
        code, err = _run(root, version, "2026-07-16")
        if _ASCII_VERSION.fullmatch(version):
            assert code == 0, err
            assert f"\n## [{version}] — 2026-07-16\n" in (root / "CHANGELOG.md").read_text("utf-8")
        else:
            assert code == 2 and "not plain X.Y.Z" in err, (version, err)
            assert _snapshot(root) == before


def _is_real_date(s: str) -> bool:
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", s):
        return False
    try:
        dt.date(int(s[:4]), int(s[5:7]), int(s[8:]))
    except ValueError:
        return False
    return True


@PROPS
@given(
    date=st.one_of(
        st.dates().map(dt.date.isoformat),
        st.from_regex(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", fullmatch=True),
        st.from_regex(r"\d{4}-\d{2}-\d{2}", fullmatch=True),
        st.dates().map(lambda d: d.isoformat() + "\n"),
        st.dates().map(lambda d: d.strftime("%Y%m%d")),  # fromisoformat takes this
        st.text(max_size=12),
    )
)
@example(date="2026-02-29")
@example(date="2028-02-29")
@example(date="0000-01-01")
def test_date_accepted_iff_real_ascii_calendar_date(date):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_repo(root, _WITH_PRIOR, {"x.fixed.md": "- e\n"})
        before = _snapshot(root)
        code, err = _run(root, "1.2.3", date)
        if date == "":
            # `--date ""` means the default (today), as `args.date or today`
            # always has; left as is — see the PR's "Needs owner decision".
            assert code == 0, err
        elif _is_real_date(date):
            assert code == 0, err
            assert f"## [1.2.3] — {date}\n" in (root / "CHANGELOG.md").read_text("utf-8")
        else:
            assert code == 2 and "date" in err, (date, err)
            assert _snapshot(root) == before


# --- 3. refusals touch nothing and name the bad item -------------------------


def _bad_unknown_category(d: Path) -> str:
    (d / "zz.bugfix.md").write_text("- e\n")
    return "zz.bugfix.md"


def _bad_four_parts(d: Path) -> str:
    (d / "a.b.fixed.md").write_text("- e\n")
    return "a.b.fixed.md"


def _bad_extension(d: Path) -> str:
    (d / "zz.fixed.txt").write_text("- e\n")
    return "zz.fixed.txt"


def _bad_empty_slug(d: Path) -> str:
    (d / ".added.md").write_text("- e\n")
    return ".added.md"


def _bad_no_bullet(d: Path) -> str:
    (d / "zz.fixed.md").write_text("prose\n")
    return "zz.fixed.md"


def _bad_empty(d: Path) -> str:
    (d / "zz.fixed.md").write_text("   \n")
    return "zz.fixed.md"


def _bad_heading(d: Path) -> str:
    (d / "zz.removed.md").write_text("- e\n\n### Added\n")
    return "zz.removed.md"


def _bad_bytes(d: Path) -> str:
    (d / "zz.fixed.md").write_bytes(b"- \xff\xfe\n")
    return "zz.fixed.md"


def _bad_directory(d: Path) -> str:
    (d / "zz.fixed.md").mkdir()
    return "zz.fixed.md"


def _bad_dangling_symlink(d: Path) -> str:
    (d / "zz.fixed.md").symlink_to(d / "nowhere")
    return "zz.fixed.md"


_BAD = [
    _bad_unknown_category,
    _bad_four_parts,
    _bad_extension,
    _bad_empty_slug,
    _bad_no_bullet,
    _bad_empty,
    _bad_heading,
    _bad_bytes,
    _bad_directory,
    _bad_dangling_symlink,
]


@PROPS
@given(fragments=fragment_set(), bad=st.sampled_from(_BAD))
def test_one_bad_fragment_refuses_the_roll_naming_it_and_touches_nothing(fragments, bad):
    fragments = {n: b for n, b in fragments.items() if not n.startswith("zz.")}
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_repo(root, "# C\n\n## [Unreleased]\n\n## [0.0.1] — 2026-01-01\n\n- old\n", fragments)
        name = bad(root / "changelog.d")
        before = _snapshot(root)
        code, err = _run(root, "9.9.9", "2026-07-16")
        assert code == 2, err
        assert err.startswith(f"roll-changelog: {name}: "), err
        assert _snapshot(root) == before

        # Positive control: remove the bad item and the same set rolls.
        bad_path = root / "changelog.d" / name
        if bad_path.is_dir() and not bad_path.is_symlink():
            bad_path.rmdir()
        else:
            bad_path.unlink()
        code, err = _run(root, "9.9.9", "2026-07-16")
        assert code == 0, err


@pytest.mark.parametrize(
    "changelog",
    [
        "# C\n",  # no heading
        "# C\n\nSee `## [Unreleased]`.\n",  # only a prose mention
        "# C\n\n### [Unreleased]\n",  # wrong level
        "# C\n\n## [Unreleased]\n\nstray\n\n## [0.0.1] — 2026-01-01\n",  # stray content
        "# C\n\n## [Unreleased]\n\n### Fixed\n",  # stray, first release
    ],
)
def test_bad_changelog_shape_refused_untouched(changelog):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_repo(root, changelog, {"x.fixed.md": "- e\n"})
        before = _snapshot(root)
        code, err = _run(root, "1.0.0", "2026-07-16")
        assert code == 2, err
        assert _snapshot(root) == before


def test_missing_changelog_or_fragment_dir_refused():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        code, err = _run(root, "1.0.0", "2026-07-16")
        assert code == 2 and "CHANGELOG.md does not exist" in err
        (root / "CHANGELOG.md").write_text(_WITH_PRIOR)
        code, err = _run(root, "1.0.0", "2026-07-16")
        assert code == 2 and "changelog.d does not exist" in err
        (root / "changelog.d").mkdir()
        (root / "changelog.d" / "x.fixed.md").write_text("- e\n")
        code, err = _run(root, "1.0.0", "2026-07-16")
        assert code == 0, err


def test_default_date_is_today():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_repo(root, _WITH_PRIOR, {"x.fixed.md": "- e\n"})
        before = dt.date.today().isoformat()
        code, err = _run(root, "1.0.0")
        after = dt.date.today().isoformat()
        assert code == 0, err
        text = (root / "CHANGELOG.md").read_text("utf-8")
        assert f"## [1.0.0] — {before}\n" in text or f"## [1.0.0] — {after}\n" in text


# --- 4. the atomic writer -----------------------------------------------------


@PROPS
@given(
    old=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=200),
    new=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=200),
    mode=st.sampled_from([0o600, 0o640, 0o644, 0o664]),
)
def test_atomic_write_replaces_whole_and_keeps_mode(old, new, mode):
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "CHANGELOG.md"
        path.write_bytes(old.encode())
        path.chmod(mode)
        roll._write_atomic(path, new)
        with path.open(encoding="utf-8", newline="") as fh:
            assert fh.read() == new
        assert path.stat().st_mode & 0o777 == mode
        assert [p.name for p in Path(td).iterdir()] == ["CHANGELOG.md"]


@PROPS
@given(
    old=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=200),
    prefix=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=200),
)
def test_atomic_write_failure_leaves_old_file_and_no_temp(old, prefix):
    """A lone surrogate cannot be encoded as UTF-8: the write fails after the
    encodable prefix — the old file must survive whole."""
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "CHANGELOG.md"
        path.write_bytes(old.encode())
        with pytest.raises(UnicodeEncodeError):
            roll._write_atomic(path, prefix + "\udc80")
        assert path.read_bytes() == old.encode()
        assert [p.name for p in Path(td).iterdir()] == ["CHANGELOG.md"]
        # Positive control: the same prefix alone is written.
        roll._write_atomic(path, prefix)
        assert path.read_bytes() == prefix.encode()


# --- standing: the committed fragments pass the real collector ----------------


def test_committed_fragments_pass_the_real_collector():
    """tests/test_changelog_fragments.py re-implements the naming and bullet
    checks; this one runs the script's own collector, so a committed fragment
    that the next release would refuse (not UTF-8, a heading line, a directory)
    fails CI on the PR that adds it, not at release time."""
    frag_dir = _REPO_ROOT / "changelog.d"
    pending = [p for p in frag_dir.iterdir() if p.name != "README.md"]
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        try:
            by_cat = roll.collect_fragments(frag_dir)
        except SystemExit as exc:
            assert not pending and "nothing to release" in err.getvalue(), err.getvalue()
            assert exc.code == 2
            return
    assert sorted(n for entries in by_cat.values() for n, _ in entries) == sorted(
        p.name for p in pending
    )
