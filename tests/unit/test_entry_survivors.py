"""What `jobd-worker` and `jobd-mcp` import and say, run in this process.

The nightly mutation run left all 28 mutants of `jobd._entry.worker` and
`jobd._entry.mcp` with no test: tests/test_entry_points.py drives both commands
in a fresh interpreter (real execution, kept), which mutmut cannot attribute to
either function. So the command name, the extra, the module and the list of
packages each one passes on could change unseen.

Here `importlib.import_module` is replaced on the module with a recorder, so no
worker starts and no MCP server reads stdin: each test says exactly which module
was asked for and compares the whole message a missing package produces.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jobd import _entry

CASES = [
    ("worker", "jobd-worker", "worker", "jobd.worker.job_worker", ("psutil", "pynvml")),
    ("mcp", "jobd-mcp", "mcp", "jobd.mcp.server", ("mcp", "jsonschema")),
]


def _missing(name):
    def _import(module):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    return _import


@pytest.mark.parametrize(("func", "command", "extra", "module", "needs"), CASES)
def test_the_command_runs_its_modules_main_and_returns_what_it_returns(
    monkeypatch, func, command, extra, module, needs
):
    asked = []

    def _import(name):
        asked.append(name)
        return SimpleNamespace(main=lambda: f"ran {name}")

    monkeypatch.setattr(_entry.importlib, "import_module", _import)
    assert getattr(_entry, func)() == f"ran {module}"
    assert asked == [module]


@pytest.mark.parametrize(("func", "command", "extra", "module", "needs"), CASES)
def test_each_package_the_extra_brings_names_the_extra_when_missing(
    monkeypatch, func, command, extra, module, needs
):
    for package in needs:
        monkeypatch.setattr(_entry.importlib, "import_module", _missing(package))
        with pytest.raises(SystemExit) as stopped:
            getattr(_entry, func)()
        assert stopped.value.code == (
            f"{command} needs the '{extra}' extra, which is not installed "
            f"(missing module: {package}).\n"
            f"Install it with: pip install 'jobd[{extra}]'"
        )
        assert stopped.value.__cause__ is None
        assert stopped.value.__suppress_context__ is True
    # Positive control: with the module importable the same command runs its main.
    monkeypatch.setattr(
        _entry.importlib, "import_module", lambda name: SimpleNamespace(main=lambda: name)
    )
    assert getattr(_entry, func)() == module


@pytest.mark.parametrize(("func", "command", "extra", "module", "needs"), CASES)
def test_a_package_of_the_other_extra_keeps_its_own_error(
    monkeypatch, func, command, extra, module, needs
):
    other = next(n for c in CASES if c[0] != func for n in c[4])
    monkeypatch.setattr(_entry.importlib, "import_module", _missing(other))
    with pytest.raises(ModuleNotFoundError) as kept:
        getattr(_entry, func)()
    assert kept.value.name == other
    # Positive control: the command's own package in the same place names the extra.
    monkeypatch.setattr(_entry.importlib, "import_module", _missing(needs[0]))
    with pytest.raises(SystemExit, match=f"needs the '{extra}' extra"):
        getattr(_entry, func)()
