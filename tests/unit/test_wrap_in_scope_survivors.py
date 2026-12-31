"""`_wrap_in_scope`: a scope's memory limits come from the worker's environment.

A whole-module mutation sweep of `job_worker` (#189) left 4 of its 44 mutants
alive: no test set `JOBD_WORKER_MEM_MAX` or `JOBD_WORKER_SWAP_MAX`, so reading
any other name (which always yields the 14G/4G defaults) passed. Here the
whole argv is compared with each set and with neither.
"""

from __future__ import annotations

from types import SimpleNamespace

import jobd.worker.job_worker as jw


def _argv(scope: str, mem: str, swap: str, *extra: str) -> list[str]:
    return [
        "/usr/bin/systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--same-dir",
        *extra,
        f"--unit={scope}",
        "-p",
        f"MemoryMax={mem}",
        "-p",
        f"MemorySwapMax={swap}",
        "--",
        "python",
        "train.py",
    ]


def test_the_limits_are_the_environments_else_14g_and_4g(monkeypatch):
    # jw's own name for the module, not shutil.which itself (process-wide).
    monkeypatch.setattr(jw, "shutil", SimpleNamespace(which=lambda name: f"/usr/bin/{name}"))
    monkeypatch.setattr(jw, "_systemd_run_options", lambda _path: frozenset())
    monkeypatch.delenv("JOBD_WORKER_MEM_MAX", raising=False)
    monkeypatch.delenv("JOBD_WORKER_SWAP_MAX", raising=False)
    scope = jw.scope_unit_name(9)

    assert jw._wrap_in_scope(["python", "train.py"], {}, 9) == (_argv(scope, "14G", "4G"), scope)

    monkeypatch.setenv("JOBD_WORKER_MEM_MAX", "30G")
    monkeypatch.setenv("JOBD_WORKER_SWAP_MAX", "0")
    assert jw._wrap_in_scope(["python", "train.py"], {}, 9) == (_argv(scope, "30G", "0"), scope)


HELP = "  -d --same-dir   Inherit working directory\\n%s  -p --property=NAME=VALUE\\n"
EXPAND = "     --expand-environment=BOOL    Control expansion of environment variables\\n"


def _fake_systemd_run(path, script: str) -> str:
    path.write_text(f"#!/bin/sh\n{script}\n")
    path.chmod(0o755)
    return str(path)


def test_expansion_is_turned_off_where_systemd_run_has_the_option(monkeypatch, tmp_path, caplog):
    """From systemd 258 a scope's `${VAR}` and `$$` are replaced unless told not to;
    before 254 the option that says so is an error."""

    def extra(script: str, name: str) -> list[str]:
        path = _fake_systemd_run(tmp_path / name, script)
        monkeypatch.setattr(jw, "shutil", SimpleNamespace(which=lambda _name: path))
        argv, _unit = jw._wrap_in_scope(["true"], {}, 9)
        assert argv[:5] == [path, "--user", "--scope", "--quiet", "--same-dir"]
        return argv[5 : argv.index(f"--unit={jw.scope_unit_name(9)}")]

    assert extra(f"printf '{HELP % EXPAND}'", "new") == ["--expand-environment=no"]
    assert extra(f"printf '{HELP % ''}'", "old") == []
    assert caplog.text == ""
    # One that cannot be asked still launches the job, and the log says so.
    assert extra("exit 1", "broken") == []
    assert f"cannot list the options of {tmp_path / 'broken'}: " in caplog.text


def test_systemd_run_is_asked_once(tmp_path):
    path = _fake_systemd_run(tmp_path / "counted", f"echo >> {tmp_path / 'asked'}; echo --scope")
    assert [jw._no_expansion(path) for _ in range(3)] == [[], [], []]
    assert (tmp_path / "asked").read_text() == "\n"
