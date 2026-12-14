"""`_heredoc`: the quoted-heredoc write every file `job fleet add` pushes goes through.

The whole-script tests of `_bootstrap_script` call it only with bodies that end in
one newline and never with a body that holds the delimiter, so the nightly run
(#189) left three of its 13 mutants alive:

- `rstrip("\\n")` → `rstrip(None)` (also strips trailing spaces and tabs) and
  → `rstrip("XX\\nXX")` (also strips trailing `X`s): no body ended in either;
- the collision refusal's message → `None`: no test reached the refusal.

Here the result is compared whole, for bodies whose last characters are the ones
each mutant would eat, and one is run under a real bash to show the file it
writes is the body byte for byte (less the trailing newlines the heredoc's own
line ending puts back as one). The refusal is checked by type and exact message,
beside a body one character short of the delimiter that is written.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from job_cli.fleet import _heredoc

DELIM = "JOBD_FLEET_EOF_7f3a"
BASH = shutil.which("bash") or "bash"


def test_the_write_is_exactly_these_lines_without_a_mode():
    assert _heredoc("~/a b", "one\ntwo\n") == (f"cat > ~/a b <<'{DELIM}'\none\ntwo\n{DELIM}")


def test_a_mode_appends_exactly_one_chmod_of_the_same_path():
    assert _heredoc("~/.config/jobd/worker.env", "K=v\n", mode="600") == (
        f"cat > ~/.config/jobd/worker.env <<'{DELIM}'\nK=v\n{DELIM}\n"
        "chmod 600 ~/.config/jobd/worker.env"
    )


def test_only_trailing_newlines_are_dropped_not_spaces_tabs_or_xs():
    # `rstrip(None)` would also drop " \t"; `rstrip("XX\nXX")` the final "X".
    body = "\n\nlead kept\nends in X \t\n\n\n"

    assert _heredoc("f", body) == (f"cat > f <<'{DELIM}'\n\n\nlead kept\nends in X \t\n{DELIM}")


def test_a_body_with_no_trailing_newline_is_written_unchanged():
    assert _heredoc("f", "XxX") == f"cat > f <<'{DELIM}'\nXxX\n{DELIM}"


def test_bash_writes_the_body_byte_for_byte(tmp_path: Path):
    """Real execution: the quoted delimiter turns off every expansion, and what
    lands on disk is the body with its trailing newlines folded to one."""
    body = "tok=$SECRET `id` $(id) \\n \"q\" 's'\n  indented X \t\n\n"
    target = tmp_path / "out"

    proc = subprocess.run(
        [BASH, "-s"],
        input=_heredoc(str(target), body, mode="640") + "\n",
        text=True,
        capture_output=True,
        env={"PATH": "/usr/bin:/bin", "SECRET": "leaked"},
    )

    assert (proc.returncode, proc.stdout, proc.stderr) == (0, "", "")
    assert target.read_bytes() == body.rstrip("\n").encode() + b"\n"
    assert target.stat().st_mode & 0o777 == 0o640


def test_a_body_holding_the_delimiter_is_refused_with_this_message():
    # Positive control first: one character short of the delimiter is written.
    near = f"line\n{DELIM[:-1]}\n"
    assert _heredoc("~/x", near) == f"cat > ~/x <<'{DELIM}'\nline\n{DELIM[:-1]}\n{DELIM}"

    with pytest.raises(ValueError) as excinfo:
        _heredoc("~/x", f"line\n{DELIM}\nrest\n", mode="600")

    assert type(excinfo.value) is ValueError
    assert excinfo.value.args == ("heredoc delimiter collision writing ~/x",)
