"""`cmd_head`: the bucket key the wall-time estimator groups history under.

The nightly mutation run (#189) listed `jobd.estimator.cmd_head`; a local run
over the function left 8 of its 36 mutants alive. Its tests never gave a
command whose first word has no file name (`/`), a non-wrapper with a second
word, a wrapper followed by nothing but flags, a bare trailing `-m`, a flag
before `-m`, a word after the script, or two flags in a row. Each case here
compares the whole key.
"""

from __future__ import annotations

import pytest

from jobd.estimator import CMD_HEAD_MAX, cmd_head


@pytest.mark.parametrize(
    ("cmd", "head"),
    [
        # A first word with no file name keeps the word itself.
        (["/"], "/"),
        (["/", "train.py"], "/"),
        # A wrapper alone, or followed only by flags, is its own key.
        (["python"], "python"),
        (["python", "-u"], "python"),
        # Two flags in a row: see the counted test below.
        # The script is the first word after the flags, not the last one.
        (["python", "-u", "train.py", "data.csv"], "python train.py"),
        # A trailing `-m` with no module after it is a flag like any other.
        (["python", "-m"], "python"),
        (["python", "-u", "-m", "pkg.mod", "x"], "python -m pkg.mod"),
        (["python", "-u", "-c", "print(1)"], "python -c"),
        # The script's directory is dropped, the wrapper's too.
        (["/usr/bin/bash", "/opt/jobs/run.sh", "--fast"], "bash run.sh"),
        # Not a wrapper: the second word is never read.
        (["make", "train.py"], "make"),
    ],
)
def test_each_command_has_its_whole_key(cmd: list[str], head: str) -> None:
    assert cmd_head(cmd) == head


class _Flag(str):
    """A flag token that counts how often `cmd_head` asks whether it is one.

    Two flags in a row are where a loop that fails to advance would spin; a
    count, not a clock, decides that it did. Every command here with two flags
    in a row uses these tokens, so such a loop fails at once instead of
    hanging the run until the suite's timeout.
    """

    reads = 0

    def startswith(self, *args, **kwargs):
        type(self).reads += 1
        assert type(self).reads < 100, "cmd_head re-read the same flag without advancing"
        return super().startswith(*args, **kwargs)


def test_each_flag_is_read_once_and_the_first_word_after_them_is_the_script() -> None:
    _Flag.reads = 0
    cmd = ["python", _Flag("-u"), _Flag("-B"), _Flag("-O"), "train.py", "data.csv"]
    assert cmd_head(cmd) == "python train.py"
    assert _Flag.reads == 3
    # Only flags after the wrapper: each read once, and the wrapper is the key.
    _Flag.reads = 0
    assert cmd_head(["python", _Flag("-u"), _Flag("-B")]) == "python"
    assert _Flag.reads == 2
    # Positive control: with no flags the script is read straight away.
    _Flag.reads = 0
    assert cmd_head(["python", "train.py", _Flag("-u")]) == "python train.py"
    assert _Flag.reads == 0


def test_a_long_program_name_is_cut_at_exactly_the_cap() -> None:
    name = "p" * (CMD_HEAD_MAX + 20)
    assert cmd_head([name]) == "p" * CMD_HEAD_MAX
    assert cmd_head([name, "arg"]) == "p" * CMD_HEAD_MAX
    # Positive control: a name at the cap is kept whole.
    assert cmd_head(["q" * CMD_HEAD_MAX]) == "q" * CMD_HEAD_MAX


def test_a_long_script_name_is_cut_at_exactly_the_cap() -> None:
    script = "s" * 200 + ".py"
    assert cmd_head(["python", script]) == ("python " + script)[:CMD_HEAD_MAX]
    assert len(cmd_head(["python", script])) == CMD_HEAD_MAX


def test_a_long_module_name_is_cut_at_exactly_the_cap() -> None:
    module = "m" * 200
    assert cmd_head(["python", "-m", module]) == ("python -m " + module)[:CMD_HEAD_MAX]
    assert len(cmd_head(["python", "-m", module])) == CMD_HEAD_MAX
