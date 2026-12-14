"""The broker's cwd_unreachable line, and what happens when it cannot be written.

When `/refuse-admission` fails a job `cwd_unreachable`, the broker appends one
line to the job's log saying why, so `job logs` explains the failure. An
OSError from that append was caught with `pass`: the line was lost and nothing
said so (found by the 2026-12-14 fail-loud audit). The failure itself is
already committed and in events.jsonl, so the request still succeeds; the lost
line is now logged as a warning naming the job, the file and the error.

Real broker app in this process, real SQLite file, real log files.
"""

from __future__ import annotations

import logging

from tests.unit.test_refuse_admission_survivors import CWD, _assigned, _worker

LINE = "[broker] cwd '/home/u/p' exists on no eligible worker (excluded: ['desktop']); failing cwd_unreachable\n"  # fmt: skip


def _jobd_warnings(caplog) -> list[str]:
    return [
        r.getMessage() for r in caplog.records if r.name == "jobd" and r.levelno == logging.WARNING
    ]


def test_the_line_is_written_to_the_jobs_log(client, tmp_path, caplog):
    """The control: a writable log gets the line, and nothing is warned."""
    _worker(client, "desktop")
    jid = _assigned(client)
    with caplog.at_level(logging.WARNING, logger="jobd"):
        info = client.post(f"/jobs/{jid}/refuse-admission", json=CWD).json()
    assert (info["state"], info["termination_reason"]) == ("failed", "cwd_unreachable")
    assert (tmp_path / "logs" / f"{jid}.log").read_text() == LINE
    assert _jobd_warnings(caplog) == []


def test_a_line_that_cannot_be_written_is_warned_about_and_the_failure_stands(
    client, tmp_path, caplog
):
    _worker(client, "desktop")
    jid = _assigned(client)
    log_path = tmp_path / "logs" / f"{jid}.log"
    log_path.mkdir(parents=True)  # a directory where the log file goes: open() raises

    with caplog.at_level(logging.WARNING, logger="jobd"):
        r = client.post(f"/jobs/{jid}/refuse-admission", json=CWD)

    assert r.status_code == 200, r.text
    assert (r.json()["state"], r.json()["termination_reason"]) == ("failed", "cwd_unreachable")
    warnings = _jobd_warnings(caplog)
    assert len(warnings) == 1, f"the lost line was not reported: {warnings}"
    assert warnings[0].startswith(
        f"job {jid}: could not append the cwd_unreachable line to {str(log_path)!r}: "
        "IsADirectoryError: "
    ), warnings[0]
