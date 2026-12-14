"""Exact behaviour of `jobd.procident.parse_stat`.

A whole-module mutation sweep of `jobd.procident` (#189) left 3 of its 18
mutants alive: `len(fields) < 20` turned into `<= 20` and `< 21`, and the
quoted excerpt in the refusal widened from 120 characters to 121. Every line
the tests parsed had 21 fields after the comm, as the kernel prints it, or
far fewer; none had exactly the 20 the parse needs (state is field 3, start
time field 22, so 20 after the `)`). And no refused line was longer than the
excerpt, so its cut was never seen.

Field 22 of a real line is checked against psutil in `tests/test_adopt.py`.
"""

from __future__ import annotations

import pytest

from jobd import procident


def _line(n_after: int, *, comm: str = "x", state: str = "S", start: str = "987654") -> str:
    """`4242 (<comm>) <state> ...` with `n_after` fields after the `)`; the 20th
    of them (field 22, start time) is `start` when there are that many."""
    fields = [state] + [str(n) for n in range(4, 4 + n_after - 1)]
    if n_after >= 20:
        fields[19] = start
    return f"4242 ({comm}) " + " ".join(fields)


@pytest.mark.parametrize(
    ("text", "want"),
    [
        # exactly the 20 fields the parse needs: the edge `< 20` stands on
        (_line(20), procident.ProcStat(start_ticks=987654, state="S")),
        # one more, and the kernel's full 52-field shape
        (_line(21, state="R", start="5"), procident.ProcStat(start_ticks=5, state="R")),
        (_line(50, state="Z", start="0") + "\n", procident.ProcStat(start_ticks=0, state="Z")),
        # comm with spaces and a `)` that looks like the state: the LAST `)` ends it
        (_line(20, comm="a) Z 1 (b", start="31"), procident.ProcStat(start_ticks=31, state="S")),
        # no space after the `)`: fields are split on whitespace, not offset
        (
            "4242 (x)D " + " ".join(["0"] * 18 + ["44"]),
            procident.ProcStat(start_ticks=44, state="D"),
        ),
    ],
)
def test_parses_exactly(text, want):
    got = procident.parse_stat(text)
    assert got == want
    assert type(got.start_ticks) is int


@pytest.mark.parametrize(
    "text",
    [
        _line(19),  # one short of the start time
        _line(1),
        "4242 x S " + " ".join(["0"] * 30),  # no `)` at all
        "",
    ],
)
def test_refuses_a_line_too_short_or_without_a_comm(text):
    # positive control: one field more than the shortest refused line parses
    assert procident.parse_stat(_line(20)) == procident.ProcStat(start_ticks=987654, state="S")

    with pytest.raises(ValueError) as exc:
        procident.parse_stat(text)
    assert type(exc.value) is ValueError
    assert exc.value.args == (f"unparseable /proc stat line: {text!r}",)


def test_refusal_quotes_the_first_120_characters_only():
    long_comm = "c" * 200
    text = f"4242 ({long_comm}) S 1 2 3"  # 216 characters, too few fields
    assert len(text) > 121
    # positive control: the same comm with enough fields parses
    assert procident.parse_stat(_line(20, comm=long_comm)).start_ticks == 987654

    with pytest.raises(ValueError) as exc:
        procident.parse_stat(text)
    excerpt = "4242 (" + "c" * 114
    assert len(excerpt) == 120
    assert str(exc.value) == f"unparseable /proc stat line: {excerpt!r}"
