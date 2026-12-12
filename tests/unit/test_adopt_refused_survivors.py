"""Exact behaviour of `jobd.worker.adopt.AdoptRefused.__init__`.

Both of its mutants were already killed, through the refusals in
`tests/test_adopt.py`; this pins the two parts the worker reads directly.

The worker turns this exception into the job's failure: `_watch_adopted_job`
posts `e.reason` as the termination reason, and the message is what a user
reads. So both are compared whole here, not checked for "some exception".
"""

from __future__ import annotations

import pytest

from jobd.worker import adopt


def test_the_reason_and_the_message_are_kept_exactly():
    e = adopt.AdoptRefused(adopt.REFUSE_GONE, "no process with pid 4242 on this host")
    assert e.reason == "adopt_pid_gone"
    assert e.args == ("adopt_pid_gone: no process with pid 4242 on this host",)
    assert str(e) == "adopt_pid_gone: no process with pid 4242 on this host"
    assert isinstance(e, Exception)


def test_it_is_raised_and_caught_as_itself_with_both_parts():
    with pytest.raises(adopt.AdoptRefused) as ei:
        raise adopt.AdoptRefused(adopt.REFUSE_UID, "pid 1 belongs to uid 0")
    assert (ei.value.reason, str(ei.value)) == (
        "adopt_uid_mismatch",
        "adopt_uid_mismatch: pid 1 belongs to uid 0",
    )
