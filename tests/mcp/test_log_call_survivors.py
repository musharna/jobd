"""What `_log_call` writes to the MCP call log, read back byte for byte (#189).

The nightly mutation run left 8 of its 46 mutants alive. Every test that read
the log set `JOBD_MCP_LOG_DIR` to a directory that already existed and timed
each call at exactly 250 ms, so no test read the default directory under
`~/.claude/state/jobd-mcp`, created a log directory whose parents were
missing, or logged a duration that `round(ms, 1)` changes.

Every expected line below is spelled out here, not built with
`jobd.mcp.server`'s own code. `HOME` is pointed at `tmp_path`, so nothing is
written outside the test's own directory.
"""

from __future__ import annotations

import jobd.mcp.server as server_mod
from jobd.mcp.server import _log_call

LINE_7 = '{"ts": 1800000000.0, "tool": "jobd_status", "job_id": 7, "ms": 12.3}\n'
LINE_8 = (
    '{"ts": 1800000000.0, "tool": "jobd_cancel", "job_id": 8, "ms": 0.1, '
    '"error_kind": "not_found"}\n'
)


class _FixedTime:
    """Stands in for `jobd.mcp.server.time`; only `time()` is read by `_log_call`."""

    @staticmethod
    def time() -> float:
        return 1_800_000_000.0


def _fixed_clock(monkeypatch) -> None:
    monkeypatch.setattr(server_mod, "time", _FixedTime)


def test_without_the_env_var_the_log_goes_under_home_and_its_parents_are_made(
    tmp_path, monkeypatch
):
    _fixed_clock(monkeypatch)
    monkeypatch.delenv("JOBD_MCP_LOG_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert not (tmp_path / ".claude").exists()

    assert _log_call("jobd_status", {"job_id": 7}, None, 12.3456) is None
    assert _log_call("jobd_cancel", {"job_id": 8}, "not_found", 0.05) is None

    log = tmp_path / ".claude" / "state" / "jobd-mcp" / "calls.jsonl"
    assert log.read_text() == LINE_7 + LINE_8
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == [
        ".claude",
        ".claude/state",
        ".claude/state/jobd-mcp",
        ".claude/state/jobd-mcp/calls.jsonl",
    ]


def test_an_empty_env_var_falls_back_to_the_default_directory(tmp_path, monkeypatch):
    _fixed_clock(monkeypatch)
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", "")
    monkeypatch.setenv("HOME", str(tmp_path))

    _log_call("jobd_status", {"job_id": 7}, None, 12.3456)

    assert (tmp_path / ".claude/state/jobd-mcp/calls.jsonl").read_text() == LINE_7


def test_the_env_var_names_the_directory_and_its_missing_parents_are_made(tmp_path, monkeypatch):
    _fixed_clock(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(tmp_path / "a" / "b" / "c"))

    _log_call("jobd_status", {"job_id": 7}, None, 12.3456)

    assert (tmp_path / "a/b/c/calls.jsonl").read_text() == LINE_7
    assert not (tmp_path / "home").exists()


def test_the_duration_is_rounded_to_one_decimal(tmp_path, monkeypatch):
    _fixed_clock(monkeypatch)
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(tmp_path))

    for ms in (12.3456, 12.35001, 0.04, 999.96):
        _log_call("jobd_workers", None, None, ms)

    lines = (tmp_path / "calls.jsonl").read_text()
    assert lines == (
        '{"ts": 1800000000.0, "tool": "jobd_workers", "job_id": null, "ms": 12.3}\n'
        '{"ts": 1800000000.0, "tool": "jobd_workers", "job_id": null, "ms": 12.4}\n'
        '{"ts": 1800000000.0, "tool": "jobd_workers", "job_id": null, "ms": 0.0}\n'
        '{"ts": 1800000000.0, "tool": "jobd_workers", "job_id": null, "ms": 1000.0}\n'
    )


def test_an_unwritable_log_directory_is_swallowed_and_a_writable_one_is_not(tmp_path, monkeypatch):
    """Telemetry never outranks the payload (audit 2026-07-15 Q-2)."""
    _fixed_clock(monkeypatch)
    # Positive control: a usable directory gets the line.
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(tmp_path / "ok"))
    _log_call("jobd_status", {"job_id": 7}, None, 12.3456)
    assert (tmp_path / "ok" / "calls.jsonl").read_text() == LINE_7

    # A regular file where the directory should be: mkdir raises FileExistsError.
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory\n")
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(blocker))
    assert _log_call("jobd_status", {"job_id": 7}, None, 12.3456) is None
    assert blocker.read_text() == "not a directory\n"
