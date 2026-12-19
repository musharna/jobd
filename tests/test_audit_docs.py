"""Documentation drift audit: what README.md, docs/ and the CLI's own help text
state, run against the real code.

Each test reads the claim out of the document itself (so an edit to the doc
re-aims the test) and drives the code path that implements it. A test that
pins a known mismatch is ``xfail(strict=True)`` with the mismatch as its
reason; its positive control runs first, so the xfail can only be explained by
the stated drift, not by a broken rig.

Nothing here starts a broker, worker, systemd scope or GPU process: the broker
is an in-process FastAPI app, ``jobd.main.run`` is driven with ``uvicorn.run``
replaced, and the worker's env parsing is exercised by importing its module in
a child interpreter.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import socket
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path
from typing import Any

import pytest
import typer
from fastapi.testclient import TestClient
from sqlalchemy.pool import NullPool

from job_cli.cli import app as cli_app
from jobd import main as jobd_main
from jobd.app import build_app

REPO = Path(__file__).resolve().parent.parent
README = REPO / "README.md"
CONFIG_DOC = REPO / "docs" / "configuration.md"
CLI_DOC = REPO / "docs" / "cli.md"
DOCS = sorted((REPO / "docs").glob("*.md"))

ROOT_CMD = typer.main.get_command(cli_app)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _fenced_lines(text: str) -> list[tuple[int, str]]:
    """(lineno, line) for every line inside a ``` fence."""
    out: list[tuple[int, str]] = []
    inside = False
    for n, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("```"):
            inside = not inside
            continue
        if inside:
            out.append((n, line))
    return out


_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_JOB_CMD = re.compile(r"(?<![\w/.-])job ([a-z][a-z-]*(?: [^#|\n]*)?)")


def _doc_job_commands(path: Path) -> list[tuple[str, str]]:
    """Every `job ...` command written as code in a markdown file: fenced
    lines plus inline code spans. Returns (where, command-text-after-'job ')."""
    text = path.read_text()
    found: list[tuple[str, str]] = []
    for n, line in _fenced_lines(text):
        # A fenced line may hold "A / B" alternatives or a trailing comment.
        for part in re.split(r"\s+/\s+|\s+#\s", line):
            for m in _JOB_CMD.finditer(part):
                found.append((f"{path.name}:{n}", m.group(1).rstrip("\\ ").strip()))
    for n, line in enumerate(text.splitlines(), 1):
        for span in _INLINE_CODE.findall(line):
            for m in _JOB_CMD.finditer(span):
                found.append((f"{path.name}:{n}", m.group(1).strip()))
    return found


def _is_group(cmd: Any) -> bool:
    # Typer 0.2x vendors click (typer._click), so its classes are not
    # click.Group subclasses; a group is whatever carries subcommands.
    return hasattr(cmd, "commands")


def _resolve(tokens: list[str]) -> tuple[list[str], Any, list[str]]:
    """Walk `tokens` down the real click tree: (path, leaf command, rest)."""
    cmd: Any = ROOT_CMD
    path: list[str] = []
    while tokens and _is_group(cmd) and tokens[0] in cmd.commands:
        cmd = cmd.commands[tokens[0]]
        path.append(tokens.pop(0))
    return path, (None if _is_group(cmd) else cmd), tokens


def _option_names(cmd: Any) -> set[str]:
    return {o for p in cmd.params for o in (*p.opts, *p.secondary_opts) if o.startswith("-")}


def _unknown_options(cmd: Any, rest: list[str]) -> list[str]:
    known = _option_names(cmd)
    bad = []
    for tok in rest:
        if tok == "--":
            break
        is_option = tok.startswith("-") and not re.fullmatch(r"-\d+(\.\d+)?", tok)
        if is_option and tok.split("=", 1)[0] not in known:
            bad.append(tok)
    return bad


def _md_table(doc: Path, heading: str) -> dict[str, list[str]]:
    """`| `VAR` | cell | cell |` rows under `## heading`, keyed by VAR."""
    text = doc.read_text()
    start = text.index(f"## {heading}")
    nxt = text.find("\n## ", start + 1)
    section = text[start : nxt if nxt != -1 else None]
    rows: dict[str, list[str]] = {}
    for line in section.splitlines():
        m = re.match(r"\|\s*`(JOBD_[A-Z_]+)`\s*\|(.*)\|\s*$", line)
        if m:
            rows[m.group(1)] = [c.strip() for c in m.group(2).split("|")]
    return rows


def _scrub_jobd_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in list(os.environ):
        if k.startswith("JOBD_") and k not in ("JOBD_ALLOW_NO_AUTH", "JOBD_DISABLE_TAILNET_ACL"):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)


def _child_env(**overrides: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("JOBD_")}
    env.pop("XDG_DATA_HOME", None)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), str(REPO)])
    env.update(overrides)
    return env


def _run_worker_probe(code: str, **env: str) -> subprocess.CompletedProcess[str]:
    """Import the worker module in a fresh interpreter (its env reads happen at
    import) and run `code`. No worker is started: `main` is never called."""
    prog = "import jobd.worker.job_worker as w\n" + textwrap.dedent(code)
    return subprocess.run(
        [sys.executable, "-c", prog],
        capture_output=True,
        text=True,
        env=_child_env(**env),
        timeout=120,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. Every `job ...` command shown in the docs names real subcommands and flags
# ---------------------------------------------------------------------------

_DOC_SOURCES = [
    README,
    *DOCS,
    REPO / "CONTRIBUTING.md",
    REPO / "examples/claude-code-hooks/README.md",
]


def test_every_documented_job_flag_exists_on_the_real_cli():
    seen: list[str] = []
    problems: list[str] = []
    for doc in _DOC_SOURCES:
        for where, text in _doc_job_commands(doc):
            try:
                tokens = shlex.split(text)
            except ValueError:
                tokens = text.split()
            path, leaf, rest = _resolve(tokens)
            if not path or leaf is None:
                continue
            seen.append(f"{where}: job {' '.join(path)}")
            problems += [
                f"{where}: job {' '.join(path)} has no option {t!r}"
                for t in _unknown_options(leaf, rest)
            ]
    # Positive control: the extractor really reaches the docs (README's CLI
    # block alone lists a dozen commands), and the checker flags a bogus option.
    assert len(seen) >= 60, seen
    assert any(s.startswith("README.md:") and s.endswith("job adopt") for s in seen)
    _, logs_cmd, _ = _resolve(["logs"])
    assert logs_cmd is not None
    assert _unknown_options(logs_cmd, ["--lines", "5"]) == ["--lines"]
    assert _unknown_options(logs_cmd, ["-n", "5", "-f"]) == []
    assert problems == []


def test_readme_cli_summary_lists_only_real_subcommands():
    text = README.read_text()
    block = text[text.index("## CLI") :]
    block = block[block.index("```") + 3 :]
    block = block[: block.index("```")]
    verbs: list[list[str]] = []
    for line in block.strip().splitlines():
        code = line.split("#", 1)[0]
        for alt in code.split(" / "):
            toks = alt.split()
            assert toks[0] == "job", line
            verbs.append(toks[1:])
    resolved = []
    for toks in verbs:
        path, leaf, _ = _resolve(list(toks))
        resolved.append(" ".join(path))
        assert path, f"README CLI line names no real subcommand: {toks}"
    # `job projects list | set NAME PRI | nudge NAME DELTA`: every alternative
    # is a real subcommand of `projects`.
    projects = ROOT_CMD.commands["projects"]
    assert _is_group(projects)
    assert {"list", "set", "nudge"} <= set(projects.commands)
    assert resolved == [
        "submit", "list", "status", "logs", "wait", "cancel", "preempt",
        "adopt", "workers", "projects list", "audit",
    ]  # fmt: skip


def test_readme_logs_n_is_bytes_and_audit_since_defaults_to_24h():
    """README: `job logs ID [-n BYTES]` and `job audit [--since 24h]`."""
    logs_cmd = ROOT_CMD.commands["logs"]
    tail = next(p for p in logs_cmd.params if "-n" in p.opts)
    assert tail.name == "tail"
    assert "bytes" in (tail.help or "").lower()
    audit = ROOT_CMD.commands["audit"]
    since = next(p for p in audit.params if "--since" in p.opts)
    assert since.default == "24h"
    # Negative control: `-n` on `job list` is a job-count limit, not bytes.
    lst = next(p for p in ROOT_CMD.commands["list"].params if "-n" in p.opts)
    assert lst.name == "limit"


def _epilog_examples() -> list[list[str]]:
    epilog = ROOT_CMD.epilog or ""
    lines = epilog[epilog.index("Examples:") :].splitlines()[1:]
    return [shlex.split(ln.strip())[1:] for ln in lines if ln.strip().startswith("job ")]


def _parse_ok(argv: list[str]) -> str | None:
    """None if `job <argv>` parses on the real CLI, else the usage error."""
    path, leaf, rest = _resolve(list(argv))
    assert leaf is not None, argv
    try:
        leaf.make_context("job " + " ".join(path), rest)
    except Exception as e:
        # typer's vendored click UsageError; anything else is a rig bug.
        if type(e).__name__ in {
            "UsageError",
            "BadParameter",
            "MissingParameter",
            "NoSuchOption",
            "BadOptionUsage",
            "BadArgumentUsage",
        }:
            return e.format_message()  # type: ignore[attr-defined]
        raise
    return None


@pytest.mark.xfail(
    strict=True,
    reason="`job --help` Examples show `job submit` without the required --project; "
    "both exit 2 'Missing option --project'",
)
def test_job_help_epilog_examples_parse():
    examples = _epilog_examples()
    assert len(examples) == 5
    # Positive control: the non-submit examples parse as written.
    for argv in examples:
        if argv[0] != "submit":
            assert _parse_ok(argv) is None, argv
    # ...and a submit WITH -p parses, so the rig is not what fails below.
    assert _parse_ok(["submit", "-p", "x", "--", "python", "train.py"]) is None
    errors = {" ".join(a): _parse_ok(a) for a in examples if a[0] == "submit"}
    assert errors == {k: None for k in errors}


def test_job_help_epilog_examples_seen_to_fail_for_the_stated_reason():
    """Companion to the xfail above: the failure is exactly the missing -p."""
    submits = [a for a in _epilog_examples() if a[0] == "submit"]
    assert [" ".join(a) for a in submits] == [
        "submit -- python train.py --epochs 10",
        "submit --gpu --host laptop -- bash run.sh",
    ]
    for argv in submits:
        err = _parse_ok(argv)
        assert err is not None and "--project" in err, err
        assert _parse_ok([argv[0], "-p", "demo", *argv[1:]]) is None


# One shell env assignment (`JOBD_URL=http://x`). The name cannot contain `=`,
# so a token splits one way only: an earlier `(?:\S+=\S+\s+)*job` pattern let
# both `\S+` take `=` and backtracked exponentially (CodeQL py/redos).
_ENV_ASSIGN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


def _fenced_job_argv(line: str) -> list[str] | None:
    """The argv after `job` in one fenced shell line, after any leading
    `NAME=value` assignments; None if the line is not a `job` command."""
    try:
        toks = shlex.split(line.strip().rstrip("\\"))
    except ValueError:
        return None
    while toks and _ENV_ASSIGN.match(toks[0]):
        toks.pop(0)
    if len(toks) < 2 or toks[0] != "job":
        return None
    return toks[1:]


@pytest.mark.timeout(60)
def test_fenced_job_argv_strips_env_prefixes_in_linear_time():
    # Positive control: the shapes the docs use.
    assert _fenced_job_argv("job list --state running") == ["list", "--state", "running"]
    assert _fenced_job_argv("JOBD_URL=http://h:1 A=b job logs -f 3 \\") == ["logs", "-f", "3"]
    assert _fenced_job_argv("JOBD_ALLOW_NO_AUTH=1 jobd") is None
    assert _fenced_job_argv("job") is None
    assert _fenced_job_argv("x=y=z job wait 1") == ["wait", "1"]
    # 40 repetitions: the old pattern needs ~2**40 steps (about 35 hours at the
    # rate measured for 20); the tokenizer needs one pass. The timeout is the
    # failure mode for the old code, not a performance budget.
    assert _fenced_job_argv("!==! " * 40) is None
    assert _fenced_job_argv("A=! " * 40 + "job ping") == ["ping"]


def test_fenced_job_commands_in_docs_parse_on_the_real_cli():
    """Concrete `job` lines in fenced code (no ID/PROJ placeholders) parse as
    written: required options present, values of the right type."""
    placeholder = re.compile(r"[<>\[\]…]|\.\.\.|^[A-Z][A-Z_]*$")
    checked: list[str] = []
    errors: list[str] = []
    for doc in _DOC_SOURCES:
        for n, line in _fenced_lines(doc.read_text()):
            code = line.split(" # ", 1)[0].split("# →", 1)[0].strip()
            if code.startswith("#") or code.startswith("..."):
                continue
            for alt in re.split(r"\s+/\s+", code):
                found = _fenced_job_argv(alt)
                if found is None:
                    continue
                toks = found
                # After `--` is the workload's argv, free text ({i} included).
                opts = toks[: toks.index("--")] if "--" in toks else toks
                if any(placeholder.search(t) for t in opts):
                    continue
                path, leaf, rest = _resolve(list(toks))
                if leaf is None:
                    continue
                checked.append(f"{doc.name}:{n}")
                err = _parse_ok(toks)
                if err:
                    errors.append(f"{doc.name}:{n}: job {' '.join(toks)} -> {err}")
    # Positive control: the README quickstart submit is among those checked,
    # and a known-bad line is caught by the same check.
    readme_quick = README.read_text().splitlines()
    qline = next(i for i, ln in enumerate(readme_quick, 1) if "job submit --project demo" in ln)
    assert f"README.md:{qline}" in checked
    assert _parse_ok(["status", "--watch"]) is not None
    assert len(checked) >= 15, checked
    sweep = CLI_DOC.read_text().splitlines()
    sweep_line = next(i for i, ln in enumerate(sweep, 1) if "--sweep lr=0.1,0.01 --sweep" in ln)
    assert f"cli.md:{sweep_line}" in checked  # the array examples are checked too
    assert errors == []


# ---------------------------------------------------------------------------
# 2. docs/configuration.md defaults vs. the values the code actually uses
# ---------------------------------------------------------------------------


def test_broker_table_defaults_match_the_code(monkeypatch, tmp_path):
    _scrub_jobd_env(monkeypatch)
    rows = _md_table(CONFIG_DOC, "Broker (`jobd`)")
    from jobd import events, metrics
    from jobd.broker import state as broker_state
    from jobd.broker import sweeper

    doc_default = {k: v[0] for k, v in rows.items()}
    observed = {
        "JOBD_JOB_RETENTION_DAYS": (sweeper.job_retention_days(), "`0` (keep forever)"),
        "JOBD_LOG_RETENTION_DAYS": (sweeper.log_retention_days(), "`60`"),
        "JOBD_ENV_SCRUB_HOURS": (sweeper.env_scrub_hours(), "`1`"),
        "JOBD_VERSION_DRIFT_WARN_HOURS": (sweeper.version_drift_warn_hours(), "`24`"),
        "JOBD_STALE_WORKER_THRESHOLD_S": (sweeper.stale_worker_threshold_s(), "`60`"),
        "JOBD_ORPHAN_SETTLE_S": (broker_state.orphan_settle_s(), "`1800`"),
        "JOBD_EVENTS_MAX_BYTES": (events.max_bytes(), "50 MB"),
        "JOBD_METRICS_CACHE_TTL_S": (
            metrics._JobdCollector(session_local=None)._cache_ttl_s,  # type: ignore[arg-type]
            "`5`",
        ),
    }
    expected_values = {
        "JOBD_JOB_RETENTION_DAYS": 0,
        "JOBD_LOG_RETENTION_DAYS": 60,
        "JOBD_ENV_SCRUB_HOURS": 1.0,
        "JOBD_VERSION_DRIFT_WARN_HOURS": 24.0,
        "JOBD_STALE_WORKER_THRESHOLD_S": 60,
        "JOBD_ORPHAN_SETTLE_S": 1800.0,
        "JOBD_EVENTS_MAX_BYTES": 50 * 1024 * 1024,
        "JOBD_METRICS_CACHE_TTL_S": 5.0,
    }
    for var, (value, cell) in observed.items():
        assert doc_default[var] == cell, var
        assert value == expected_values[var], var
    # Negative controls: an override is honoured, so the reads above are live.
    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", "7")
    monkeypatch.setenv("JOBD_EVENTS_MAX_BYTES", "garbage")  # documented fail-soft
    assert sweeper.log_retention_days() == 7
    assert events.max_bytes() == 50 * 1024 * 1024
    monkeypatch.setenv("JOBD_EVENTS_MAX_BYTES", "1234")
    assert events.max_bytes() == 1234


def test_broker_bind_config_and_db_defaults_reach_uvicorn(monkeypatch, tmp_path):
    """README "binds 127.0.0.1:8765 by default"; configuration.md JOBD_HOST,
    JOBD_PORT, JOBD_CONFIG_DIR, JOBD_DB_URL defaults. `jobd.main.run` is driven
    for real with only `uvicorn.run` and `build_app` captured."""
    _scrub_jobd_env(monkeypatch)
    monkeypatch.setenv("JOBD_ALLOW_NO_AUTH", "1")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["jobd"])
    rows = _md_table(CONFIG_DOC, "Broker (`jobd`)")
    assert rows["JOBD_HOST"][0] == "`127.0.0.1`"
    assert rows["JOBD_PORT"][0] == "`8765`"
    assert rows["JOBD_CONFIG_DIR"][0] == "`/app/config`"
    assert rows["JOBD_DB_URL"][0] == "`sqlite:///$XDG_DATA_HOME/jobd/jobd.db`"
    assert "binds 127.0.0.1:8765 by default" in README.read_text()

    captured: dict = {}
    # run() calls logging.basicConfig; keep it from adding a root handler that
    # outlives this test.
    monkeypatch.setattr(jobd_main.logging, "basicConfig", lambda **kw: None)
    monkeypatch.setattr(jobd_main, "build_app", lambda **kw: captured.setdefault("app", kw))
    monkeypatch.setattr(
        jobd_main.uvicorn, "run", lambda app, **kw: captured.setdefault("uvicorn", kw)
    )
    jobd_main.run()
    assert captured["uvicorn"] == {"host": "127.0.0.1", "port": 8765, "proxy_headers": False}
    assert captured["app"]["projects_path"] == "/app/config/projects.yaml"
    assert captured["app"]["profiles_path"] == "/app/config/profiles.yaml"
    assert captured["app"]["classifier_path"] == "/app/config/classifier.yaml"
    # "With XDG_DATA_HOME unset, ~/.local/share/jobd/jobd.db; the directory is created on boot."
    db = tmp_path / ".local" / "share" / "jobd" / "jobd.db"
    assert captured["app"]["db_url"] == f"sqlite:///{db}"
    assert db.parent.is_dir()

    # Positive control: overrides are honoured by the same path.
    captured.clear()
    monkeypatch.setenv("JOBD_PORT", "9999")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    jobd_main.run()
    assert captured["uvicorn"]["port"] == 9999
    assert captured["app"]["db_url"] == f"sqlite:///{tmp_path / 'xdg' / 'jobd' / 'jobd.db'}"


@pytest.mark.parametrize(
    "url",
    ["sqlite://", "sqlite:///", "sqlite:///:memory:", "sqlite:///file:x?mode=memory&uri=true"],
)
def test_in_memory_db_urls_named_in_the_doc_are_refused(url, tmp_path):
    row = _md_table(CONFIG_DOC, "Broker (`jobd`)")["JOBD_DB_URL"][1]
    for spelling in ("`sqlite://`", "`sqlite:///`", "`sqlite:///:memory:`", "`mode=memory`"):
        assert spelling in row
    kw = dict(
        projects_path=tmp_path / "p.yaml",
        profiles_path=tmp_path / "pr.yaml",
        classifier_path=tmp_path / "c.yaml",
        logs_path=tmp_path / "logs",
    )
    with pytest.raises(ValueError, match="in-memory SQLite database"):
        build_app(db_url=url, **kw)
    # Positive control: a file-backed URL boots.
    assert build_app(db_url=f"sqlite:///{tmp_path}/ok.db", **kw) is not None


def test_db_pool_and_logs_dir_defaults(monkeypatch, tmp_path):
    _scrub_jobd_env(monkeypatch)
    rows = _md_table(CONFIG_DOC, "Broker (`jobd`)")
    assert rows["JOBD_DB_POOL_SIZE"][0] == "`20`"
    assert rows["JOBD_DB_MAX_OVERFLOW"][0] == "`60`"
    assert rows["JOBD_LOGS_DIR"][0] == "`./logs`"
    import jobd.app as jobd_app

    seen: list[dict] = []
    real = jobd_app.create_engine

    def spy(url, **kw):
        # Only the broker's pooled engine: build_app also opens a NullPool
        # engine of its own on SQLite, to check the database is shared.
        if kw.get("poolclass") is not NullPool:
            seen.append(kw)
        return real(url, **kw)

    monkeypatch.setattr(jobd_app, "create_engine", spy)
    monkeypatch.chdir(tmp_path)
    build_app(
        db_url=f"sqlite:///{tmp_path}/a.db",
        projects_path=tmp_path / "p.yaml",
        profiles_path=tmp_path / "pr.yaml",
        classifier_path=tmp_path / "c.yaml",
    )
    [first] = seen
    assert (first["pool_size"], first["max_overflow"]) == (20, 60)
    assert (tmp_path / "logs").is_dir()
    # Positive control: the overrides reach the engine.
    monkeypatch.setenv("JOBD_DB_POOL_SIZE", "3")
    monkeypatch.setenv("JOBD_LOGS_DIR", str(tmp_path / "elsewhere"))
    build_app(
        db_url=f"sqlite:///{tmp_path}/b.db",
        projects_path=tmp_path / "p.yaml",
        profiles_path=tmp_path / "pr.yaml",
        classifier_path=tmp_path / "c.yaml",
    )
    assert seen[-1]["pool_size"] == 3
    assert (tmp_path / "elsewhere").is_dir()


def _sweep_paragraph_vars() -> list[str]:
    text = CONFIG_DOC.read_text()
    para = next(p for p in text.split("\n\n") if p.startswith("The sweep's numeric variables"))
    listed = para[: para.index("stop the broker")]
    return re.findall(r"`(JOBD_[A-Z_]+)`", listed)


def test_broker_sweep_numbers_stop_startup_naming_the_variable(monkeypatch):
    from jobd.broker import sweeper

    _scrub_jobd_env(monkeypatch)
    names = _sweep_paragraph_vars()
    assert names == [
        "JOBD_JOB_RETENTION_DAYS", "JOBD_LOG_RETENTION_DAYS", "JOBD_ENV_SCRUB_HOURS",
        "JOBD_VERSION_DRIFT_WARN_HOURS", "JOBD_STALE_WORKER_THRESHOLD_S", "JOBD_ORPHAN_SETTLE_S",
    ]  # fmt: skip
    sweeper.check_env()  # positive control: all unset passes
    for name in names:
        monkeypatch.setenv(name, "  ")  # "unset or blank means the default"
        sweeper.check_env()
        monkeypatch.setenv(name, "30d")
        with pytest.raises(ValueError) as ei:
            sweeper.check_env()
        assert str(ei.value).startswith(f"{name}='30d' is not "), str(ei.value)
        monkeypatch.delenv(name)


_WORKER_NUMERIC = {
    # var -> (doc default cell, expression for the value the worker uses, value)
    "JOBD_WORKER_MAX_CONCURRENT_JOBS": ("`1`", "w._max_concurrent_jobs()", 1),
    "JOBD_WORKER_IDLE_TIMEOUT_S": (
        "unset (unbounded)",
        "w._env_int('JOBD_WORKER_IDLE_TIMEOUT_S')",
        None,
    ),
    "JOBD_WORKER_MAX_WALL_S": ("unset (unbounded)", "w._env_int('JOBD_WORKER_MAX_WALL_S')", None),
    "JOBD_WORKER_FIRST_OUTPUT_TIMEOUT_S": (
        "unset (disabled)",
        "w._env_int('JOBD_WORKER_FIRST_OUTPUT_TIMEOUT_S')",
        None,
    ),
    "JOBD_WORKER_DRAIN_GRACE_S": ("`60`", "w._drain_grace_s()", 60.0),
    "JOBD_WORKER_WATCHDOG_KILL_GRACE_S": ("`60`", "w.WATCHDOG_KILL_GRACE_S", 60.0),
}

_PROBE = """
import json
try:
    w._check_startup_config()
    out = {{"ok": True, "value": {expr}}}
except ValueError as e:
    out = {{"ok": False, "error": str(e)}}
print(json.dumps(out))
"""


def _worker_probe(expr: str, **env: str) -> dict:
    proc = _run_worker_probe(_PROBE.format(expr=expr), **env)
    if proc.returncode != 0:
        return {"ok": False, "crash": proc.stderr.strip().splitlines()[-1]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_worker_table_numeric_defaults_match_the_code(tmp_path):
    rows = _md_table(CONFIG_DOC, "Worker (`jobd-worker`)")
    exprs = {var: expr for var, (_, expr, _) in _WORKER_NUMERIC.items()}
    pairs = ", ".join(f"{v!r}: {e}" for v, e in exprs.items())
    code = f"import json\nprint(json.dumps({{{pairs}}}))"
    proc = _run_worker_probe(code, HOME=str(tmp_path))
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    for var, (cell, _, value) in _WORKER_NUMERIC.items():
        assert rows[var][0] == cell, var
        assert got[var] == value, var
    # Positive control: an override is read by the same expressions.
    proc = _run_worker_probe(
        "print(w._max_concurrent_jobs(), w.WATCHDOG_KILL_GRACE_S)",
        HOME=str(tmp_path),
        JOBD_WORKER_MAX_CONCURRENT_JOBS="3",
        JOBD_WORKER_WATCHDOG_KILL_GRACE_S="5",
    )
    assert proc.stdout.split() == ["3", "5.0"], proc.stderr


_CHECKED_KNOBS = [v for v in _WORKER_NUMERIC if v != "JOBD_WORKER_WATCHDOG_KILL_GRACE_S"]


@pytest.mark.parametrize("var", _CHECKED_KNOBS)
def test_worker_numeric_knob_blank_is_default_and_unit_stops_startup(var, tmp_path):
    """configuration.md, Worker: "A numeric variable below that is set to
    something that is not a bare number stops the worker at start-up with the
    variable and its value; unset or blank means the default.\""""
    text = CONFIG_DOC.read_text()
    assert "stops the worker at start-up with the variable and its value" in text
    assert "unset or blank means the default" in text
    _, expr, default = _WORKER_NUMERIC[var]
    blank = _worker_probe(expr, HOME=str(tmp_path), **{var: ""})
    assert blank == {"ok": True, "value": default}
    bad = _worker_probe(expr, HOME=str(tmp_path), **{var: "4h"})
    assert bad["ok"] is False and bad["error"].startswith(f"{var}='4h' is not "), bad


@pytest.mark.parametrize("value", ["", "60s"])
def test_watchdog_kill_grace_follows_the_worker_numeric_contract(value, tmp_path):
    var = "JOBD_WORKER_WATCHDOG_KILL_GRACE_S"
    # Positive control: unset and a bare number both work.
    assert _worker_probe("w.WATCHDOG_KILL_GRACE_S", HOME=str(tmp_path)) == {
        "ok": True,
        "value": 60.0,
    }
    assert _worker_probe("w.WATCHDOG_KILL_GRACE_S", HOME=str(tmp_path), **{var: "7"}) == {
        "ok": True,
        "value": 7.0,
    }
    got = _worker_probe("w.WATCHDOG_KILL_GRACE_S", HOME=str(tmp_path), **{var: value})
    if value == "":
        assert got == {"ok": True, "value": 60.0}
    else:
        # This knob is read when the module is imported (#307), so it stops the
        # worker there, before _check_startup_config runs: the probe reports
        # the import's own ValueError as a crash, which must name the variable
        # and its value as the start-up check's errors do.
        assert got.get("ok") is False, got
        assert got.get("crash", "").startswith(f"ValueError: {var}='60s' is not "), got


def test_watchdog_kill_grace_is_refused_by_the_import_naming_it(tmp_path):
    """Pins the mechanism the test above reads: the import itself stops on a
    value that is not a number, and its message names the variable and the
    value. (Before #307 it died with a bare 'could not convert string to
    float' that named neither, and blank died the same way.)"""
    var = "JOBD_WORKER_WATCHDOG_KILL_GRACE_S"
    proc = _run_worker_probe("print('imported')", HOME=str(tmp_path), **{var: "60s"})
    assert proc.returncode == 1
    last = proc.stderr.strip().splitlines()[-1]
    assert last.startswith(f"ValueError: {var}='60s' is not a number"), last
    assert "could not convert string to float" not in proc.stderr
    # Positive control: blank and a bare number both import.
    blank = _run_worker_probe("print(w.WATCHDOG_KILL_GRACE_S)", HOME=str(tmp_path), **{var: ""})
    assert (blank.returncode, blank.stdout.strip()) == (0, "60.0"), blank.stderr
    ok = _run_worker_probe("print('imported')", HOME=str(tmp_path), **{var: "5"})
    assert (ok.returncode, ok.stdout.strip()) == (0, "imported")


def test_worker_string_defaults_match_the_code(monkeypatch, tmp_path):
    """JOBD_URL, JOBD_WORKER_HOST, JOBD_WORKER_MEM_MAX/SWAP_MAX,
    JOBD_WORKER_CONFIG, JOBD_LOG_LEVEL rows of the Worker table."""
    import logging
    import shutil

    import jobd.worker.job_worker as w
    from jobd.worker import capabilities

    _scrub_jobd_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    rows = _md_table(CONFIG_DOC, "Worker (`jobd-worker`)")
    assert rows["JOBD_URL"][0] == "`http://127.0.0.1:8765`"
    assert w._DEFAULT_JOBD_URL == "http://127.0.0.1:8765"

    assert rows["JOBD_WORKER_HOST"][0] == "machine hostname"
    assert w.hostname() == socket.gethostname()

    assert rows["JOBD_WORKER_MEM_MAX"][0] == "`14G`"
    assert rows["JOBD_WORKER_SWAP_MAX"][0] == "`4G`"
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    full, unit = w._wrap_in_scope(["true"], {}, 7)
    assert unit is not None
    assert full[full.index("-p") + 1] == "MemoryMax=14G"
    assert "MemorySwapMax=4G" in full
    assert full[-2:] == ["--", "true"]

    assert rows["JOBD_WORKER_CONFIG"][0] == "`~/.config/jobd/worker.yaml`"
    assert capabilities._config_path() is None  # missing default file: no overrides
    cfg = tmp_path / ".config" / "jobd" / "worker.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("tags: [x]\n")
    assert capabilities._config_path() == cfg

    # "unknown names fall back to INFO with a warning". _setup_logging is
    # idempotent on handlers, so each call starts from none (restored after).
    assert rows["JOBD_LOG_LEVEL"][0] == "`INFO`"
    # _setup_logging also turns propagation off; put it back too, or every later
    # caplog test on the worker logger sees nothing.
    monkeypatch.setattr(w.log, "level", w.log.level)
    monkeypatch.setattr(w.log, "propagate", w.log.propagate)
    for raw, want in (("DEUBG", logging.INFO), ("debug", logging.DEBUG), (None, logging.INFO)):
        if raw is None:
            monkeypatch.delenv("JOBD_LOG_LEVEL", raising=False)
        else:
            monkeypatch.setenv("JOBD_LOG_LEVEL", raw)
        monkeypatch.setattr(w.log, "handlers", [])
        w._setup_logging()
        assert w.log.level == want, raw

    # Positive control for the host/memory overrides.
    monkeypatch.setenv("JOBD_WORKER_HOST", "box-a")
    monkeypatch.setenv("JOBD_WORKER_MEM_MAX", "2G")
    assert w.hostname() == "box-a"
    assert "MemoryMax=2G" in w._wrap_in_scope(["true"], {}, 8)[0]


def test_checkpoint_root_default_is_the_documented_path_when_xdg_unset(monkeypatch, tmp_path):
    import jobd.worker.job_worker as w

    _scrub_jobd_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    row = _md_table(CONFIG_DOC, "Worker (`jobd-worker`)")["JOBD_WORKER_CHECKPOINT_ROOT"]
    assert row[0] == "`~/.local/share/jobd/checkpoints`"
    d = w._ensure_checkpoint_dir(41)
    assert d == tmp_path / ".local" / "share" / "jobd" / "checkpoints" / "41"
    # "created 0700 before launch" (Provided TO workloads table)
    assert d.stat().st_mode & 0o777 == 0o700
    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(tmp_path / "ck"))
    assert w._ensure_checkpoint_dir(41) == tmp_path / "ck" / "41"


@pytest.mark.xfail(
    strict=True,
    reason="configuration.md gives JOBD_WORKER_CHECKPOINT_ROOT's default as "
    "~/.local/share/jobd/checkpoints, but job_worker.py:1417 roots it at "
    "$XDG_DATA_HOME/jobd/checkpoints when XDG_DATA_HOME is set",
)
def test_checkpoint_root_default_with_xdg_data_home_set(monkeypatch, tmp_path):
    import jobd.worker.job_worker as w

    _scrub_jobd_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    # Positive control: unset XDG lands on the documented path.
    documented = tmp_path / ".local" / "share" / "jobd" / "checkpoints"
    assert w._ensure_checkpoint_dir(5) == documented / "5"
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert w._ensure_checkpoint_dir(6) == documented / "6"


def test_cli_and_mcp_table_defaults(monkeypatch, tmp_path):
    from jobd.client import JobdClient
    from jobd.mcp import server

    _scrub_jobd_env(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    rows = _md_table(CONFIG_DOC, "CLI (`job`) and MCP server (`jobd-mcp`)")
    assert rows["JOBD_URL"][0] == "`http://127.0.0.1:8765`"
    assert JobdClient().base_url == "http://127.0.0.1:8765"
    # `job --help` states the same default.
    assert "JOBD_URL        broker base URL (default: http://127.0.0.1:8765)" in (
        ROOT_CMD.epilog or ""
    )
    assert rows["JOBD_MCP_LOG_DIR"][0] == "`~/.claude/state/jobd-mcp`"
    server._log_call("jobd_status", {"job_id": 3}, None, 1.0)
    log = tmp_path / ".claude" / "state" / "jobd-mcp" / "calls.jsonl"
    entry = json.loads(log.read_text().splitlines()[-1])
    assert (entry["tool"], entry["job_id"]) == ("jobd_status", 3)
    # "logging failures never fail the tool call": an unwritable dir is swallowed.
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("JOBD_MCP_LOG_DIR", str(blocker / "sub"))
    server._log_call("jobd_status", {}, None, 1.0)
    # Positive control: an explicit URL wins.
    monkeypatch.setenv("JOBD_URL", "http://h:1/")
    assert JobdClient().base_url == "http://h:1"


def test_checkpoint_grace_env_reaches_the_workload_and_the_client_helper(monkeypatch):
    """configuration.md: the worker sets JOBD_CHECKPOINT_GRACE_S so
    `jobd.client.install_preemption_handler` can compute time_remaining()."""
    import inspect

    import jobd.worker.job_worker as w
    from jobd import client

    rows = CONFIG_DOC.read_text()
    assert "`jobd.client.install_preemption_handler`" in rows
    assert callable(client.install_preemption_handler)
    src = inspect.getsource(w)
    assert 'env["JOBD_CHECKPOINT_GRACE_S"]' in src
    assert 'env["JOBD_CHECKPOINT_DIR"]' in src


# ---------------------------------------------------------------------------
# 3. README install / entry points / security
# ---------------------------------------------------------------------------


def test_readme_install_extras_and_commands_exist():
    meta = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    text = README.read_text()
    for extra in re.findall(r'pip install "jobd\[(\w+)\]"', text):
        assert extra in meta["optional-dependencies"], extra
    assert re.findall(r'pip install "jobd\[(\w+)\]"', text) == ["mcp", "worker", "worker"]
    assert meta["requires-python"] == ">=3.11"
    assert "Requires Python ≥ 3.11" in text
    for script in ("jobd", "job", "jobd-mcp", "jobd-worker"):
        assert script in meta["scripts"], script
    # The MCP client JSON snippet in README launches `jobd-mcp` with these env keys.
    block = text[text.index('{\n  "mcpServers"') :]
    block = block[: block.index("\n```")]
    cfg = json.loads(block)["mcpServers"]["jobd"]
    assert cfg["command"] == "jobd-mcp"
    assert set(cfg["env"]) == {"JOBD_URL", "JOBD_API_TOKEN"}
    # Negative control: an extra that does not exist is not in the table.
    assert "gpu" not in meta["optional-dependencies"]


def _acl_app(tmp_path):
    return build_app(
        db_url=f"sqlite:///{tmp_path}/acl.db",
        projects_path=tmp_path / "p.yaml",
        profiles_path=tmp_path / "pr.yaml",
        classifier_path=tmp_path / "c.yaml",
        logs_path=tmp_path / "logs",
    )


def test_readme_security_controls(monkeypatch, tmp_path):
    """README Security: outside loopback and 100.64.0.0/10 gets 403;
    JOBD_DISABLE_TAILNET_ACL=1 turns that off; a wrong token is 401;
    /livez is exempt from both."""
    monkeypatch.delenv("JOBD_ALLOW_NO_AUTH", raising=False)
    monkeypatch.delenv("JOBD_DISABLE_TAILNET_ACL", raising=False)
    monkeypatch.setenv("JOBD_API_TOKEN", "s3cret")
    text = README.read_text()
    assert "requests from outside loopback and `100.64.0.0/10` get `403`" in text
    assert "or every call returns 401" in text
    app = _acl_app(tmp_path)
    good = {"Authorization": "Bearer s3cret"}

    def get(peer: str, path: str = "/jobs", headers: dict | None = None) -> int:
        return TestClient(app, client=(peer, 40000)).get(path, headers=headers).status_code

    assert get("100.64.0.1", headers=good) == 200  # positive control: tailnet + token
    assert get("127.0.0.1", headers=good) == 200
    assert get("100.127.255.254", headers=good) == 200  # top of /10
    assert get("100.128.0.1", headers=good) == 403  # just past it
    assert get("8.8.8.8", headers=good) == 403
    assert get("100.64.0.1", headers={"Authorization": "Bearer nope"}) == 401
    assert get("100.64.0.1") == 401
    assert get("8.8.8.8", "/livez") == 200
    monkeypatch.setenv("JOBD_DISABLE_TAILNET_ACL", "1")
    assert get("8.8.8.8", headers=good) == 200
    assert get("8.8.8.8") == 401


def test_readme_no_auth_is_loopback_only_by_refusal(monkeypatch, caplog):
    """README: JOBD_ALLOW_NO_AUTH=1 is for a loopback broker; the quickstart
    `JOBD_ALLOW_NO_AUTH=1 jobd` starts. Without a token and without the opt-in,
    the broker refuses to start."""
    from jobd.auth import assert_auth_configured

    for k in ("JOBD_API_TOKEN", "JOBD_HOST", "JOBD_DISABLE_TAILNET_ACL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("JOBD_ALLOW_NO_AUTH", "1")
    assert_auth_configured()  # quickstart path
    monkeypatch.setenv("JOBD_HOST", "100.64.0.9")
    with caplog.at_level("WARNING", logger="jobd.auth"):
        assert_auth_configured()
    assert "UNAUTHENTICATED" in caplog.text
    monkeypatch.delenv("JOBD_ALLOW_NO_AUTH")
    with pytest.raises(RuntimeError, match="JOBD_API_TOKEN env var is required"):
        assert_auth_configured()
    monkeypatch.setenv("JOBD_API_TOKEN", "t")
    assert_auth_configured()


# ---------------------------------------------------------------------------
# 4. docs/projects-yaml.md and the comments in the shipped config/*.yaml
# ---------------------------------------------------------------------------

PROJECTS_DOC = REPO / "docs" / "projects-yaml.md"
CORPUS = REPO / "tests" / "data" / "project_cwd_corpus.csv"


def _corpus_counts() -> tuple[int, int, int]:
    import csv

    with CORPUS.open() as f:
        rows = list(csv.DictReader(f))
    return len(rows), sum(int(r["n"]) for r in rows), len({(r["project"], r["cwd"]) for r in rows})


def test_corpus_distinct_pair_count_matches_the_docs():
    text = PROJECTS_DOC.read_text()
    m = re.search(r"([\d,]+) real submits, (\d+) distinct\s+`\(project, cwd\)` pairs", text)
    assert m, "claim moved"
    submits, pairs = int(m.group(1).replace(",", "")), int(m.group(2))
    rows, jobs, distinct = _corpus_counts()
    assert jobs == submits == 3608  # positive control: the submit total holds
    assert rows == 249
    assert distinct == pairs


def test_corpus_pair_count_in_the_config_and_replay_comments_matches_the_corpus():
    """The two comments that repeat the docs' claim. They gave the row count
    (249) as the distinct-pair count; the corpus repeats p001's and p002's
    pairs on separate rows, so rows and pairs differ (they were a strict xfail
    until the claim was corrected)."""
    rows, jobs, distinct = _corpus_counts()
    assert (rows, distinct) == (249, 246)  # the mechanism: rows are not pairs
    config = (REPO / "config" / "projects.yaml").read_text()
    m = re.search(r"\(([\d,]+) real submits, (\d+) distinct project/cwd pairs\)", config)
    assert m, "config claim moved"
    assert int(m.group(1).replace(",", "")) == jobs  # positive control
    assert int(m.group(2)) == distinct
    replay = (REPO / "tests" / "test_corpus_replay.py").read_text()
    m = re.search(r"BREADTH \((\d+)\s+distinct pairs, ([\d,]+) jobs\)", replay)
    assert m, "replay claim moved"
    assert int(m.group(2).replace(",", "")) == jobs  # positive control
    assert int(m.group(1)) == distinct


def _projects_app(tmp_path: Path, projects_yaml: str):
    (tmp_path / "projects.yaml").write_text(projects_yaml)
    return build_app(
        db_url=f"sqlite:///{tmp_path}/p.db",
        projects_path=tmp_path / "projects.yaml",
        profiles_path=REPO / "config" / "profiles.yaml",
        classifier_path=REPO / "config" / "classifier.yaml",
        logs_path=tmp_path / "logs",
    )


def _resolve_body(client: TestClient, project: str) -> dict:
    r = client.post("/resolve", json={"project": project, "cmd": ["true"], "cwd": "/tmp"})
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.xfail(
    strict=True,
    reason="projects-yaml.md:618-621 says defaults.priority applies when top-level priority is "
    "absent; config.py:251 drops such an entry silently, losing its whole defaults block",
)
def test_defaults_priority_applies_when_top_level_priority_is_absent(tmp_path):
    text = PROJECTS_DOC.read_text()
    assert "`defaults.priority` only applies\n  when the top-level is absent." in text
    client = TestClient(
        _projects_app(
            tmp_path,
            "projects:\n"
            "  full: {priority: 70, defaults: {max_wall_s: 100}}\n"
            "  bare: {defaults: {priority: 90, max_wall_s: 200}}\n",
        )
    )
    full = _resolve_body(client, "full")
    # Positive control: an entry with a top-level priority gets its defaults.
    assert full["effective_priority"]["value"] == 70
    assert full["effective_max_wall_s"]["value"] == 100
    bare = _resolve_body(client, "bare")
    assert bare["effective_priority"]["value"] == 90
    assert bare["effective_max_wall_s"]["value"] == 200


def test_entry_without_top_level_priority_seen_dropped(tmp_path):
    from jobd.config import load_projects

    p = tmp_path / "projects.yaml"
    p.write_text("projects:\n  bare: {defaults: {priority: 90, max_wall_s: 200}}\n")
    loaded = load_projects(p)
    assert sorted(loaded) == ["_default"]
    client = TestClient(_projects_app(tmp_path, p.read_text()))
    body = _resolve_body(client, "bare")
    assert body["effective_priority"]["value"] == 40
    assert body["effective_max_wall_s"]["value"] is None


@pytest.mark.xfail(
    strict=True,
    reason="config/classifier.yaml:1-2 says a submit without --profile is matched against the "
    "classifier to suggest a profile; /submit never consults it (only POST /classify does)",
)
def test_classifier_is_consulted_on_a_submit_without_profile(tmp_path):
    head = (REPO / "config" / "classifier.yaml").read_text().splitlines()[:2]
    assert "When a command is submitted without an" in head[0]
    assert "the broker matches it against these rules to suggest one" in head[1]
    client = TestClient(_projects_app(tmp_path, "projects:\n  demo: {priority: 50}\n"))
    cmd = ["accelerate", "launch", "train.py"]
    # Positive control: the shipped rules do classify this command.
    cls = client.post("/classify", json={"cmd": " ".join(cmd)})
    assert cls.status_code == 200, cls.text
    suggested = cls.json()["suggest_profile"]
    assert suggested == "gpu-train-large"
    r = client.post("/submit", json={"project": "demo", "cmd": cmd, "cwd": "/tmp", "dry_run": True})
    assert r.status_code == 200, r.text
    assert suggested in json.dumps(r.json())


# ---------------------------------------------------------------------------
# 5. MCP README, agent cookbook, events.md, preemption.md, client docstrings
# ---------------------------------------------------------------------------

MCP_README = REPO / "src" / "jobd" / "mcp" / "README.md"
COOKBOOK = REPO / "docs" / "agent-cookbook.md"
EVENTS_DOC = REPO / "docs" / "events.md"
PREEMPTION_DOC = REPO / "docs" / "preemption.md"


def _mcp_readme_tools() -> tuple[int, list[str]]:
    text = MCP_README.read_text()
    m = re.search(r"^## Tools \((\d+)\)$", text, re.M)
    assert m, "heading moved"
    table = text[m.end() :].split("\n\n", 2)[1]  # the block after the heading
    assert table.startswith("| Tool"), table[:40]
    return int(m.group(1)), re.findall(r"^\| `(jobd_\w+)`", table, re.M)


@pytest.mark.xfail(
    strict=True,
    reason="src/jobd/mcp/README.md:22 says 'Tools (8)' and its table omits jobd_events; "
    "the server registers 9 tools",
)
def test_mcp_readme_tool_table_matches_the_registered_tools():
    from jobd.mcp.server import _TOOLS

    registered = [t[0] for t in _TOOLS]
    count, listed = _mcp_readme_tools()
    # Positive control: everything the table lists is a real tool, and the
    # heading agrees with the table it heads.
    assert set(listed) <= set(registered)
    assert count == len(listed)
    assert sorted(listed) == sorted(registered)


def test_mcp_readme_tool_table_seen_to_fail_for_the_stated_reason():
    from jobd.mcp.server import _TOOLS

    count, listed = _mcp_readme_tools()
    assert (count, len(listed), len(_TOOLS)) == (8, 8, 9)
    assert sorted({t[0] for t in _TOOLS} - set(listed)) == ["jobd_events"]


def test_mcp_readme_tool_table_limits_match_the_code():
    """`wait` clamp 270 s, logs default 8 KiB / max 1 MiB, cancel poll ~2 s."""
    import jobd.worker.job_worker as w
    from jobd.mcp import schemas, tools

    text = MCP_README.read_text()
    assert "server clamps to 270 s" in text
    assert "default 8 KiB; max 1 MiB" in text
    assert "SIGTERM via worker signal poll (~2 s)" in text
    assert tools.MAX_WAIT_S == 270
    tail = schemas.LOGS_INPUT["properties"]["tail_bytes"]
    assert (tail["default"], tail["maximum"]) == (8192, 1024 * 1024)
    assert w.SIGNAL_POLL_INTERVAL_S == 2.0


_HEARTBEAT = {
    "host": "box", "free_vram_gb": 0, "unregistered_vram_gb": 0, "free_ram_gb": 8,
    "idle_cpus": 4, "gpu": False, "mount_roots": ["/tmp"], "tags": [],
}  # fmt: skip


@pytest.mark.xfail(
    strict=True,
    reason="agent-cookbook.md:108-109 calls jobd_worker_delete 'the one destructive tool'; "
    "server.py marks jobd_cancel, jobd_preempt and jobd_worker_delete destructive",
)
def test_cookbook_worker_delete_is_the_one_destructive_tool():
    from jobd.mcp.server import _ANNOTATIONS

    assert "it is the one destructive tool in the set" in COOKBOOK.read_text()
    destructive = sorted(n for n, a in _ANNOTATIONS.items() if a.destructive_hint)
    # Positive control: jobd_worker_delete is destructive and read-only tools are not.
    assert "jobd_worker_delete" in destructive
    assert not _ANNOTATIONS["jobd_status"].destructive_hint
    assert destructive == ["jobd_worker_delete"]


@pytest.mark.xfail(
    strict=True,
    reason="agent-cookbook.md:108 says jobd_worker_delete 'drains a live host's registration'; "
    "DELETE /workers/{host} refuses an online worker with 409",
)
def test_cookbook_worker_delete_drains_a_live_host(client):
    assert "it drains a live host's registration" in COOKBOOK.read_text()
    hb = _HEARTBEAT
    assert client.post("/heartbeat", json=hb).status_code == 200
    assert [w["host"] for w in client.get("/workers").json()] == ["box"]
    # Positive control: an unknown host is a plain 404, so the route is live.
    assert client.delete("/workers/nope").status_code == 404
    r = client.delete("/workers/box")
    assert r.status_code == 200, (r.status_code, r.text)
    assert client.get("/workers").json() == []


@pytest.mark.xfail(
    strict=True,
    reason="agent-cookbook.md:75 says to watch an array with 'jobd_list filtered to the array'; "
    "the jobd_list schema has no array filter and rejects one",
)
def test_cookbook_jobd_list_can_filter_to_an_array():
    from jobd.mcp import schemas

    assert "`jobd_list` filtered to the array" in COOKBOOK.read_text()
    props = schemas.LIST_INPUT["properties"]
    # Positive control: the schema is the real one (project filter present) and
    # the CLI equivalent does exist.
    assert "project" in props
    assert "--array" in _option_names(ROOT_CMD.commands["list"])
    assert schemas.LIST_INPUT.get("additionalProperties") is False
    assert [k for k in props if "array" in k] != []


@pytest.mark.xfail(
    strict=True,
    reason="agent-cookbook.md:84 says jobd_status shows 'unmatcheable: ...' warnings; the "
    "sweeper stamps 'no matching worker — ...' (constants.py:107)",
)
def test_cookbook_unmatcheable_warning_prefix(client):
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import update

    from jobd.db import Job

    assert "`unmatcheable: ...`" in COOKBOOK.read_text()
    assert "`blocked: ...`" in COOKBOOK.read_text()
    hb = _HEARTBEAT
    assert client.post("/heartbeat", json=hb).status_code == 200
    body = {"project": "project-a", "cmd": ["true"], "cwd": "/tmp",
            "requires": {"needs": ["no-such-tag"]}}  # fmt: skip
    r = client.post("/submit", json=body)
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    with client.app.state.engine.begin() as conn:
        conn.execute(
            update(Job)
            .where(Job.id == jid)
            .values(submitted_at=datetime.now(UTC) - timedelta(minutes=2))
        )
    client.app.state.sweep_once()
    warning = client.get(f"/jobs/{jid}").json()["warning"]
    # Positive control: the sweep did stamp a warning for the unmatchable job.
    assert warning and "advertise required capabilities" in warning, warning
    assert warning.startswith("unmatcheable: "), warning


@pytest.mark.xfail(
    strict=True,
    reason="events.md:7 says the jobd_events `event` enum is derived from KNOWN_EVENTS; "
    "schemas.py declares a free string with no enum, so unknown names are accepted",
)
def test_events_doc_jobd_events_enum_is_derived_from_known_events():
    from jobd.mcp import schemas
    from jobd.models import KNOWN_EVENTS

    assert "(whose `event` enum is derived from the same constant)" in EVENTS_DOC.read_text()
    prop = schemas.EVENTS_INPUT["properties"]["event"]
    assert prop["type"] == "string"  # positive control: the property exists
    assert len(KNOWN_EVENTS) > 20
    assert sorted(prop.get("enum", [])) == sorted(KNOWN_EVENTS)


@pytest.mark.xfail(
    strict=True,
    reason="events.md:49 says the cwd_identity_applied payload carries `project`; "
    "submit.py:367 puts project on the event row, the payload has only "
    "project_label and matched_root",
)
def test_events_doc_cwd_identity_payload_fields(tmp_path):
    root = tmp_path / "rooted"
    (root / "sub").mkdir(parents=True)
    app = _projects_app(tmp_path, f"projects:\n  beta: {{priority: 60, roots: [{root}]}}\n")
    client = TestClient(app)
    r = client.post("/submit", json={"project": "Typed-Name", "cmd": ["true"],
                                     "cwd": str(root / "sub")})  # fmt: skip
    assert r.status_code == 200, r.text
    rows = [json.loads(ln) for ln in (tmp_path / "logs" / "events.jsonl").read_text().splitlines()]
    ev = [e for e in rows if e.get("event") == "cwd_identity_applied"]
    assert len(ev) == 1
    # Positive control: the identity did come from the root.
    assert ev[0]["project"] == "beta"
    assert ev[0]["payload"]["project_label"] == "Typed-Name"
    assert ev[0]["payload"]["matched_root"] == str(root)
    assert ev[0]["payload"].get("project") == "beta"


def test_preemption_doc_grace_cap_is_300():
    from jobd.config import load_projects

    text = PREEMPTION_DOC.read_text()
    assert "Resolution order: CLI flag > project default > worker default (60s)." in text
    assert "Server caps at 300s" in text
    cmd = ROOT_CMD.commands["submit"]
    grace = next(p for p in cmd.params if "--checkpoint-grace" in p.opts)
    assert "(1..300, default 60)" in (grace.help or "")
    p = REPO / "config" / "projects.yaml"
    assert load_projects(p) is not None  # the shipped file loads
    from jobd.config import _parse_defaults

    assert _parse_defaults({"checkpoint_grace_s": 300}).checkpoint_grace_s == 300
    assert _parse_defaults({"checkpoint_grace_s": 301}).checkpoint_grace_s is None


@pytest.mark.xfail(
    strict=True,
    reason="preemption.md:109 calls the 300s grace cap 'the sweeper interval'; "
    "SWEEP_INTERVAL_SECONDS is 30",
)
def test_preemption_doc_sweeper_interval_is_300s():
    from jobd.broker.constants import SWEEP_INTERVAL_SECONDS

    assert "Server caps at 300s (the sweeper interval)" in PREEMPTION_DOC.read_text()
    assert isinstance(SWEEP_INTERVAL_SECONDS, int)  # positive control: the constant is real
    assert SWEEP_INTERVAL_SECONDS == 300


_TIME_REMAINING_PROBE = """
from jobd import client
before = client.time_remaining()
client.install_preemption_handler(lambda r: None)
after = client.time_remaining()
print(before, after)
"""


def _time_remaining(grace: str | None) -> list[str]:
    env = _child_env(**({"JOBD_CHECKPOINT_GRACE_S": grace} if grace is not None else {}))
    proc = subprocess.run(
        [sys.executable, "-c", _TIME_REMAINING_PROBE],
        capture_output=True, text=True, env=env, timeout=60, check=False,
    )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.split()


@pytest.mark.xfail(
    strict=True,
    reason="client.py:476 says time_remaining() before SIGTERM returns the full grace value; "
    "until install_preemption_handler runs it returns a hard-coded 60.0 whatever "
    "JOBD_CHECKPOINT_GRACE_S is",
)
def test_time_remaining_before_sigterm_is_the_full_grace():
    from jobd import client

    assert "Before SIGTERM lands: returns the full grace value" in (
        client.time_remaining.__doc__ or ""
    )
    # Positive control: with no grace in the env both read the 60 s default,
    # and after install the worker-set grace is honoured.
    assert _time_remaining(None) == ["60.0", "60.0"]
    assert _time_remaining("12")[1] == "12.0"
    assert _time_remaining("12") == ["12.0", "12.0"]


# ---------------------------------------------------------------------------
# 6. docs/cli.md, adoption.md, ARCHITECTURE.md, CONTRIBUTING.md, `job fleet`
#    The `job` CLI is driven in-process against a real in-process broker.
# ---------------------------------------------------------------------------


@pytest.fixture
def cli(client, monkeypatch):
    """Run `job ...` against the in-process broker `client`."""
    from typer.testing import CliRunner

    import job_cli.cli as cli_mod
    from jobd.client import JobdClient

    class _Shared(JobdClient):
        def __exit__(self, *exc):  # keep the shared TestClient open
            return None

    def _make() -> JobdClient:
        c = _Shared(base_url="http://testserver")
        c._client = client
        return c

    monkeypatch.setattr(cli_mod, "_client", _make)

    def run(*args: str):
        return CliRunner().invoke(cli_mod.app, list(args))

    return run


def _set_job(client: TestClient, job_id: int, **vals) -> None:
    from sqlalchemy import update

    from jobd.db import Job

    with client.app.state.engine.begin() as conn:
        conn.execute(update(Job).where(Job.id == job_id).values(**vals))


def _array(client: TestClient, n: int) -> tuple[int, list[int]]:
    r = client.post("/submit", json={"project": "project-a", "cmd": ["echo", "{i}"],
                                     "cwd": "/tmp", "count": n})  # fmt: skip
    assert r.status_code == 200, r.text
    body = r.json()
    return body["array_id"], body["job_ids"]


def test_cli_doc_array_substitution_sweep_and_caps(client, cli):
    text = CLI_DOC.read_text()
    assert "Submitted array A42: 8 jobs (ids 42..49)" in text
    assert "the product is capped at 1000 members, and `i` is reserved as an axis key" in text
    r = cli("submit", "-p", "train", "--count", "3", "--no-eta", "--",
            "python", "train.py", "--fold", "{i}", '{"a":1}')  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "Submitted array A1: 3 jobs (ids 1..3)" in r.output
    cmds = [client.get(f"/jobs/{i}").json()["cmd"] for i in (1, 2, 3)]
    assert cmds == [["python", "train.py", "--fold", str(i), '{"a":1}'] for i in range(3)]
    r = cli("submit", "-p", "train", "--no-eta", "--sweep", "lr=0.1,0.01",
            "--sweep", "seed=1,2,3", "--", "run", "{lr}", "{seed}", "{i}")  # fmt: skip
    assert r.exit_code == 0, r.output
    assert "Submitted array A4: 6 jobs (ids 4..9)" in r.output
    # caps and the reserved key, at the broker
    base = {"project": "p", "cmd": ["x"], "cwd": "/tmp"}
    assert client.post("/submit", json={**base, "count": 1000, "dry_run": True}).status_code == 200
    assert client.post("/submit", json={**base, "count": 1001}).status_code == 422
    big = [{"key": "a", "values": [str(v) for v in range(11)]},
           {"key": "b", "values": [str(v) for v in range(91)]}]  # fmt: skip
    r = client.post("/submit", json={**base, "sweep": big})
    assert (r.status_code, "cap is 1000" in r.text) == (422, True)
    r = client.post("/submit", json={**base, "sweep": [{"key": "i", "values": ["1"]}]})
    assert (r.status_code, "reserved" in r.text) == (422, True)
    r = cli("submit", "-p", "x", "--count", "2", "--sweep", "a=1", "--", "x")
    assert r.exit_code == 2 and "mutually exclusive" in r.output


def test_cli_doc_wait_window_and_signal_exit_code(client, cli):
    import job_cli.cli as cli_mod

    text = CLI_DOC.read_text()
    assert "it reconnects for up to 10 minutes" in text
    assert "(128+N for a signal, e.g. 143 for SIGTERM)" in text
    assert cli_mod.WAIT_RECONNECT_S == 10 * 60
    jid = client.post("/submit", json={"project": "p", "cmd": ["x"], "cwd": "/tmp"}).json()["id"]
    _set_job(client, jid, state="failed", exit_code=-15)
    assert cli("status", str(jid)).exit_code == 143
    _set_job(client, jid, state="completed", exit_code=0)
    assert cli("status", str(jid)).exit_code == 0  # positive control


def test_cli_doc_array_status_exit_codes_when_all_terminal(client, cli):
    aid, (a, b) = _array(client, 2)
    _set_job(client, a, state="completed", exit_code=0)
    _set_job(client, b, state="completed", exit_code=0)
    assert cli("status", f"A{aid}").exit_code == 0
    _set_job(client, b, state="failed", exit_code=3)
    assert cli("status", f"A{aid}").exit_code == 1
    assert cli("status", "A999").exit_code == 1  # "no such array"


@pytest.mark.xfail(
    strict=True,
    reason="docs/cli.md:35: `job status A<id>` exits non-zero if any member ended non-completed; "
    "cli.py:1080 exits 0 whenever any member is still running, even after another failed",
)
def test_cli_doc_array_status_nonzero_once_a_member_failed(client, cli):
    assert "`job status A42` exits non-zero if any member ended in a non-completed" in (
        CLI_DOC.read_text()
    )
    aid, (a, b) = _array(client, 2)
    # Positive control: completed + running is still 0 (nothing has failed).
    _set_job(client, a, state="completed", exit_code=0)
    _set_job(client, b, state="running")
    assert cli("status", f"A{aid}").exit_code == 0
    _set_job(client, a, state="failed", exit_code=3)
    r = cli("status", f"A{aid}")
    assert "failed" in r.output
    assert r.exit_code != 0


@pytest.mark.xfail(
    strict=True,
    reason="docs/adoption.md:23 says the broker refuses adoption with 409 unless the worker is "
    "online and tagged; broker/adopt.py:55 answers 404 for an unregistered host",
)
def test_adoption_doc_refusal_status(client):
    assert (
        "**Broker** refuses (409) unless that worker is online and advertises the\n   `jobd-adopt` tag"
        in ((REPO / "docs" / "adoption.md").read_text())
    )
    body = {"pid": 4242, "start_ticks": 1, "project": "p", "cmd": ["x"], "cwd": "/tmp"}
    assert client.post("/heartbeat", json=_HEARTBEAT).status_code == 200
    # Positive control: an online worker without the tag is refused with 409.
    assert client.post("/adopt", json={**body, "host": "box"}).status_code == 409
    assert client.post("/adopt", json={**body, "host": "nohost"}).status_code == 409


@pytest.mark.xfail(
    strict=True,
    reason="ARCHITECTURE.md:110 says `session.refresh(parent)` in broker/submit.py is the H-1 "
    "fix and must not be removed; submit.py:332 replaced it with "
    "session.get(..., populate_existing=True) because refresh() 500s on a pruned parent",
)
def test_architecture_doc_names_the_live_h1_fix():
    import inspect

    from jobd.broker import submit

    doc = (REPO / "docs" / "ARCHITECTURE.md").read_text()
    assert "`session.refresh(parent)` is the entire fix (`broker/submit.py`)" in doc
    src = inspect.getsource(submit)
    # Positive control: the module the doc points at holds the H-1 re-read.
    assert "populate_existing=True" in src
    assert "_serialization_warning" in src  # the name the doc says must stay
    assert "session.refresh(parent)" in src


@pytest.mark.xfail(
    strict=True,
    reason="CONTRIBUTING.md:31,51,111 say mypy is non-blocking in CI; ci.yml:100 runs it as a "
    "gating step (no continue-on-error) and its comment says it gates the build",
)
def test_contributing_mypy_is_non_blocking_in_ci():
    import yaml

    text = (REPO / "CONTRIBUTING.md").read_text()
    assert "mypy is reported but non-blocking" in text
    ci = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text())
    steps = [(name, s) for name, job in ci["jobs"].items() for s in job.get("steps", [])]
    mypy = [(name, s) for name, s in steps if "mypy" in str(s.get("run", ""))]
    # Positive control: CI does run mypy.
    assert len(mypy) == 1
    job_name, step = mypy[0]
    assert ci["jobs"][job_name].get("continue-on-error") or step.get("continue-on-error")


@pytest.mark.xfail(
    strict=True,
    reason="fleet.py:338 labels any version mismatch '⚠ behind broker', so `job fleet status` "
    "calls a worker AHEAD of the broker 'behind'",
)
def test_fleet_status_does_not_call_a_newer_worker_behind(client, cli):
    from jobd import __version__

    for host, version in (("old", "0.0.1"), ("new", "999.0.0"), ("same", __version__)):
        hb = {**_HEARTBEAT, "host": host, "version": version}
        assert client.post("/heartbeat", json=hb).status_code == 200
    r = cli("fleet", "status")
    assert r.exit_code == 0, r.output
    lines = {ln.split(":", 1)[0]: ln for ln in r.output.splitlines()}
    # Positive control: an older worker is flagged behind, a matching one is not.
    assert "behind broker" in lines["old"]
    assert "⚠" not in lines["same"]
    assert "behind" not in lines["new"], lines["new"]


# ---------------------------------------------------------------------------
# 7. gpu_holder_probe's docstring contract (found by main's property test)
# ---------------------------------------------------------------------------

_FUSER_HEADER = " " * 21 + "USER        PID ACCESS COMMAND\n/dev/nvidia0:\n"


def _fuser_pids_for_user(user: str, *, holder: int | None = None, live=None) -> set[int]:
    """`_fuser_nvidia_pids` on psmisc's stream-apart layout: stderr holds the
    table (one row, for `user`, with an empty PID cell), stdout the PIDs."""
    from tests.unit.test_fuser_nvidia_pids_survivors import _probe

    stderr = _FUSER_HEADER + " " * 21 + user + "      f.... python3\n"
    stdout = f" {holder:5d}" if holder is not None else ""
    with pytest.MonkeyPatch.context() as mp:
        return _probe(mp, stdout=stdout, stderr=stderr, live=live).pids


def test_gpu_probe_reads_only_the_pid_column_for_ordinary_user_names():
    from jobd import gpu_holder_probe

    doc = gpu_holder_probe._fuser_nvidia_pids.__doc__ or ""
    assert "Only a number in fuser's PID column is a PID" in doc
    # A digit-bearing user name is not read as a PID; the real holder is.
    assert _fuser_pids_for_user("1user") == set()
    assert _fuser_pids_for_user("u\ufffd1") == set()  # undecodable byte, as decoded
    assert _fuser_pids_for_user("1user", holder=4242) == {4242}


# Characters str.splitlines() breaks at besides \n and \r (cause A), and
# Unicode whitespace that is NOT a line boundary, which `\s` in a str pattern
# still matches (cause B). All of them reach the probe from a user name: fuser
# prints names as they are and the probe decodes UTF-8 with errors="replace".
_LINE_BOUNDARIES = ["\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]
_INLINE_WHITESPACE = ["\x1f", "\xa0", "\u3000"]


@pytest.mark.parametrize("sep", _LINE_BOUNDARIES)
def test_gpu_probe_user_name_ending_in_a_line_boundary_costs_no_pid(sep):
    # Positive control: the same name without the separator costs nothing, and
    # the separator with no digits before it costs nothing.
    assert _fuser_pids_for_user("1x") == set()
    assert _fuser_pids_for_user("x" + sep) == set()
    # PID 1 exists on every Linux host, so the /proc filter keeps the artifact.
    assert _fuser_pids_for_user("1" + sep, live={1}) == set()


@pytest.mark.parametrize("sep", _INLINE_WHITESPACE)
def test_gpu_probe_user_name_with_unicode_whitespace_costs_no_pid(sep):
    assert _fuser_pids_for_user("u1") == set()  # positive control
    assert _fuser_pids_for_user("u" + sep + "x", live={1}) == set()
    assert _fuser_pids_for_user("u" + sep + "1", holder=4242, live={1, 4242}) == {4242}


@pytest.mark.parametrize("sep", _LINE_BOUNDARIES)
def test_gpu_probe_user_name_with_digits_after_a_line_boundary_costs_no_pid(sep):
    """Held before the fix only because splitlines() cut 'u<sep>1' before the
    regex saw it. Splitting on '\\n' alone hands the whole line to a Unicode
    `\\s`, and this fails: the two causes are fixed together (a '\\n' split
    and re.ASCII on the patterns)."""
    assert _fuser_pids_for_user("u" + sep + "1", live={1}) == set()
    assert _fuser_pids_for_user("u" + sep + "1", holder=4242, live={1, 4242}) == {4242}


def test_gpu_probe_is_proof_against_the_unicode_line_and_space_mechanisms():
    """The mechanisms behind the two fixed defects still hold in Python, and the
    probe no longer falls for either (they were strict xfails until it did)."""
    import re as _re

    from jobd.gpu_holder_probe import _FUSER_PID_RE

    # Cause A: splitlines() breaks at \x1c; the probe ends lines at '\n' only.
    assert "a\x1cb".splitlines() == ["a", "b"]
    assert _fuser_pids_for_user("1\x1c", live={1}) == set()
    # Cause B: a str pattern's `\s` takes \x1f; the probe's patterns are ASCII,
    # so digits after it are no PID cell.
    assert _re.match(r"u\s77", "u\x1f77")
    assert _FUSER_PID_RE.flags & _re.ASCII
    assert _FUSER_PID_RE.match(" " * 21 + "u\x1f77      f.... python3") is None
    assert _fuser_pids_for_user("u\x1f77", holder=4242, live={77, 4242}) == {4242}
    # Positive control: an ASCII row still gives its PID cell.
    m = _FUSER_PID_RE.match(" " * 21 + "u       77 f.... python3")
    assert m is not None and m.group(1) == "77"
