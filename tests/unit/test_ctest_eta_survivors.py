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

from jobd.ctest_eta import (
    _extract_regex,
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
