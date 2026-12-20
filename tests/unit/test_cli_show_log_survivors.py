"""`_show_log`: one log event of `job wait` / `job logs -f`, or the notice that hides a replay.

The nightly mutation run (#189) left 4 of its 22 mutants alive: its tests
read that the replay was hidden once, so that the notice is said once however
many replayed events follow (`hide_log` set to a true value), and its colour,
were each observed by nothing.
"""

from __future__ import annotations

from job_cli.cli import _show_log, _WaitState
from tests.unit.cli_rig import captured, yellow

NOTICE = yellow(
    "job 5: this broker cannot resume the log; output after the reconnect is not shown "
    "(`job logs 5` has it)"
)


def test_a_replay_is_hidden_with_one_yellow_notice_however_many_events_follow() -> None:
    st = _WaitState(offset=10, shown=True, resumed=True)
    with captured() as written:
        _show_log(5, st, None, ["old line 1"])
        assert st.hide_log is True
        _show_log(5, st, None, ["old line 2", "old line 3"])
        _show_log(5, st, None, ["old line 4"])
        assert written() == ("", NOTICE + "\n")
    assert st == _WaitState(offset=10, shown=True, resumed=True, hide_log=True)


def test_an_event_with_an_id_is_shown_and_moves_the_offset() -> None:
    st = _WaitState(offset=10, shown=True, resumed=True)
    with captured() as written:
        # An event's data lines join with LF; nothing is added after them.
        _show_log(5, st, "27", ["new line", "another", ""])
        assert written() == ("new line\nanother\n", "")
    assert st == _WaitState(offset=27, shown=True, resumed=True)


def test_a_first_connection_shows_events_without_ids() -> None:
    st = _WaitState()
    with captured() as written:
        _show_log(5, st, None, ["a", ""])
        _show_log(5, st, None, ["b", ""])
        assert written() == ("a\nb\n", "")
    assert st == _WaitState(shown=True)
