"""`jobd.ctest_eta`, every function read for its exact result.

The nightly mutation run (#189) left `jobd.ctest_eta.x_predict_ctest__mutmut_27`
alive (`count > 0` → `count > 1`), and a whole-module sweep found more behind
it. tests/unit/test_ctest_eta.py gave every test a prior-run count of 7 or
more, a joined `-R` regex of many characters, a newest build directory that
also sorted last by name, a cost file with no blank line, no test name with a
space in it and nothing parseable after the `---` separator; so each of those
cases could change unseen.

Each case below is beside the input it must not be confused with, in the same
test: a refusal (None) next to the valid input that is answered.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from jobd.ctest_eta import (
    CtestPrediction,
    _extract_regex,
    _find_cost_file,
    _parse_cost_file,
    predict_ctest,
)

COST_REL = Path("Testing") / "Temporary" / "CTestCostData.txt"


def _cost_file(root: Path, build: str, body: str, mtime: int | None = None) -> Path:
    path = root / build / COST_REL
    path.parent.mkdir(parents=True)
    path.write_text(body)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


class _CountingCmd(list):
    """A cmd that fails once it is indexed more often than a forward scan
    needs, so a loop that stops advancing fails on a count, not a timeout."""

    def __init__(self, items):
        super().__init__(items)
        self.reads = 0

    def __getitem__(self, i):
        self.reads += 1
        if self.reads > 2 * len(self) + 2:
            raise AssertionError(f"cmd read {self.reads} times; the scan is not advancing")
        return super().__getitem__(i)


# ------------------------------------------------------------------ _extract_regex


def _regex(words: list[str]) -> str | None:
    """`_extract_regex` over a cmd that fails a scan that stops advancing."""
    return _extract_regex(_CountingCmd(words))


def test_a_regex_flag_in_the_first_position_is_found():
    """The scan starts at index 0: nothing says cmd[0] is the program."""
    assert _regex(["-Rfoo"]) == "foo"
    assert _regex(["-R", "foo"]) == "foo"
    assert _regex(["foo"]) is None


def test_a_joined_regex_of_one_character_is_found_and_a_bare_flag_is_not_one():
    assert _regex(["ctest", "-Rx"]) == "x"
    assert _regex(["ctest", "-Rxy"]) == "xy"
    # The flag alone, last, carries no regex in either form.
    assert _regex(["ctest", "-R"]) is None


def test_the_split_form_takes_the_next_word_even_when_it_looks_like_a_flag():
    assert _regex(["ctest", "-R", "-Rx"]) == "-Rx"
    assert _regex(["ctest", "-R", "a", "-R", "b"]) == "a"
    assert _regex(["ctest", "-j", "4", "-R", "Foo", "-V"]) == "Foo"


def test_the_scan_reads_each_word_once_and_stops_at_the_end():
    no_flag = _CountingCmd(["ctest", "-j", "4", "--output-on-failure"])
    assert _extract_regex(no_flag) is None
    assert no_flag.reads == 4

    # Positive control: the same scan finds a flag at the end of the list.
    last = _CountingCmd(["ctest", "-j", "4", "-RFoo"])
    assert _extract_regex(last) == "Foo"
    assert last.reads == 4


# ---------------------------------------------------------------- _find_cost_file


def test_the_freshest_cost_file_wins_even_when_its_directory_sorts_first(tmp_path):
    newest = _cost_file(tmp_path, "build-a", "A 1 1.0\n", mtime=3000)
    _cost_file(tmp_path, "build-m", "M 1 1.0\n", mtime=1000)
    _cost_file(tmp_path, "build-z", "Z 1 1.0\n", mtime=2000)

    assert _find_cost_file(str(tmp_path)) == newest


def test_only_a_build_directory_s_cost_file_is_a_candidate(tmp_path):
    _cost_file(tmp_path, "out", "O 1 1.0\n", mtime=9000)
    assert _find_cost_file(str(tmp_path)) is None

    # Positive control: `build` alone matches `build*`, and is picked though
    # the other directory's file is newer.
    picked = _cost_file(tmp_path, "build", "B 1 1.0\n", mtime=1000)
    assert _find_cost_file(str(tmp_path)) == picked


def test_a_cwd_that_does_not_exist_has_no_cost_file(tmp_path):
    assert _find_cost_file(str(tmp_path / "gone")) is None
    picked = _cost_file(tmp_path, "build", "B 1 1.0\n")
    assert _find_cost_file(str(tmp_path)) == picked


# --------------------------------------------------------------- _parse_cost_file


def test_blank_and_whitespace_lines_are_skipped_not_the_end(tmp_path):
    path = tmp_path / "c.txt"
    path.write_text("\n   \nA 1 1.5\n\n\tB 2 2.5  \n")

    assert _parse_cost_file(path) == [("A", 1, 1.5), ("B", 2, 2.5)]


def test_nothing_after_the_separator_is_read_even_a_well_formed_row(tmp_path):
    path = tmp_path / "c.txt"
    path.write_text("A 1 1.5\n---\nB 2 2.5\n")

    assert _parse_cost_file(path) == [("A", 1, 1.5)]


def test_a_line_that_starts_with_the_separator_ends_the_rows(tmp_path):
    path = tmp_path / "c.txt"
    path.write_text("A 1 1.5\n  ---- metadata 3\nB 2 2.5\n")

    assert _parse_cost_file(path) == [("A", 1, 1.5)]


def test_a_name_with_spaces_keeps_one_space_between_its_words(tmp_path):
    path = tmp_path / "c.txt"
    path.write_text("My Test  Name 3 1.5\nPlain 1 0.5\n")

    assert _parse_cost_file(path) == [("My Test Name", 3, 1.5), ("Plain", 1, 0.5)]


def test_count_and_cost_are_the_last_two_words_each_read_whole(tmp_path):
    path = tmp_path / "c.txt"
    path.write_text("A 7 2.25\nB 1.5 2\nC 4 x\nShort 1\nD 12 0.125\n")

    # B's count is not an int, C's cost not a float and Short has no name: each
    # is skipped alone, and the rows after it are still read.
    assert _parse_cost_file(path) == [("A", 7, 2.25), ("D", 12, 0.125)]


def test_an_unreadable_cost_file_gives_no_rows(tmp_path):
    assert _parse_cost_file(tmp_path / "missing.txt") == []
    assert _parse_cost_file(tmp_path) == []  # a directory: IsADirectoryError

    # Positive control: the same call on a readable file returns its rows.
    path = tmp_path / "c.txt"
    path.write_text("A 1 1.5\n")
    assert _parse_cost_file(path) == [("A", 1, 1.5)]


# ----------------------------------------------------------------- predict_ctest


@pytest.fixture
def ctest_on(monkeypatch):
    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")


def test_a_test_run_once_counts_and_one_never_run_does_not(ctest_on, tmp_path):
    _cost_file(tmp_path, "build", "Once.A 1 1.5\nNever.B 0 9.0\nTwice.C 2 2.5\n---\n")

    assert predict_ctest(["ctest", "-R", "Once"], str(tmp_path)) == CtestPrediction(
        sum_cost_s=1.5, n_tests=1
    )
    assert predict_ctest(["ctest", "-R", "Never"], str(tmp_path)) is None
    assert predict_ctest(["ctest", "-R", "[.]"], str(tmp_path)) == CtestPrediction(
        sum_cost_s=4.0, n_tests=2
    )


def test_the_regex_matches_anywhere_in_the_name(ctest_on, tmp_path):
    _cost_file(tmp_path, "build", "Foo.Check 1 0.5\nBar.Check 3 0.25\nBaz.Other 3 8.0\n")

    pred = predict_ctest(["/usr/local/bin/ctest", "-RCheck$"], str(tmp_path))

    assert pred == CtestPrediction(sum_cost_s=0.75, n_tests=2)
    assert pred.basis == "ctest-cost-K=2"


def test_only_the_value_1_turns_the_parser_on(monkeypatch, tmp_path):
    _cost_file(tmp_path, "build", "A 1 1.5\n")
    cmd = ["ctest", "-R", "A"]
    for off in ("true", "yes", "01", " 1", ""):
        monkeypatch.setenv("JOBD_CTEST_PARSE", off)
        assert predict_ctest(cmd, str(tmp_path)) is None, off

    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")
    assert predict_ctest(cmd, str(tmp_path)) == CtestPrediction(sum_cost_s=1.5, n_tests=1)


def test_an_empty_cwd_or_a_program_that_is_not_ctest_is_not_parsed(ctest_on, tmp_path, monkeypatch):
    _cost_file(tmp_path, "build", "A 1 1.5\n")
    # An empty cwd is not the broker's own directory: `Path("")` is ".", so
    # with the process in a build tree it would read that tree's costs.
    monkeypatch.chdir(tmp_path)
    assert predict_ctest(["ctest", "-R", "A"], "") is None
    assert predict_ctest([], str(tmp_path)) is None
    assert predict_ctest(["ctest3", "-R", "A"], str(tmp_path)) is None
    assert predict_ctest(["CTest", "-R", "A"], str(tmp_path)) is None
    assert predict_ctest(["ctest", "-R", "A"], str(tmp_path)) == CtestPrediction(
        sum_cost_s=1.5, n_tests=1
    )


def test_a_non_finite_cost_skips_its_row_and_an_overflowing_sum_gives_no_eta(ctest_on, tmp_path):
    """A cost of `nan`/`inf`/`1e999` is a malformed row, skipped alone (the rows
    after it are still read), and finite costs whose sum is not finite give no
    ETA rather than an `inf` that /submit cannot serialize."""
    root = tmp_path / "bad_row"
    _cost_file(root, "build", "T.a 1 1.5\nT.nan 1 nan\nT.inf 2 -inf\nT.b 1 2.0\n")
    assert predict_ctest(["ctest", "-R", "T"], str(root)) == CtestPrediction(3.5, 2)

    huge = tmp_path / "huge"
    _cost_file(huge, "build", "T.a 1 1e308\nT.b 1 1e308\nU.c 1 1e308\n")
    # Positive control: one of the same costs alone is a finite ETA.
    assert predict_ctest(["ctest", "-R", "U"], str(huge)) == CtestPrediction(1e308, 1)
    assert predict_ctest(["ctest", "-R", "T"], str(huge)) is None
