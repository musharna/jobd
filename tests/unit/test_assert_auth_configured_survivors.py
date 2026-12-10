"""`assert_auth_configured`: what it refuses, what it only warns about, and the
exact words it uses for each.

The nightly mutation run (#189) left 59 of this function's 95 mutants alive.
Its tests (tests/test_auth.py, tests/test_auth_hardening.py) check each outcome
by a keyword: `match="JOBD_API_TOKEN"`, `"UNAUTHENTICATED" in message`. Each of
the four messages is built from several string pieces, and a piece wrapped in
`XX...XX` or put in upper case still holds the keyword: 45 of the 59 were such
pieces. Four changed the host a warning names (`%s` given None, or nothing),
six the logger a warning comes from (`getLogger(None)` is the root logger, and
the keyword is still there), and one turned the `and` of the second warning's
condition into `or`: no test asserted it stays silent when only one half holds.

Here each outcome is compared whole: the refusal's exact message, and every log
record as (logger, level, message) with nothing else logged. Each refusal sits
in the same test as the input one variable away that starts (the ways out the
message itself names), and each warning beside the input that stays silent.

Three mutants stay alive because nothing can tell them apart from the original:
`os.environ.get("JOBD_ALLOW_NO_AUTH", "")` with its default as None, with none,
or as "XXXX". Only the exact value "1" opts out of a token, and none of those
defaults is "1".

Unit tests only: nothing here starts a broker, a worker, a systemd scope or a
GPU process. The two `fresh interpreter` tests import `jobd.auth` and call this
one function in a new Python process, to see the environment and the logging
a real startup uses rather than monkeypatched ones; they never reach uvicorn.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from jobd.auth import assert_auth_configured

# The tree this file sits in: the checkout, or mutmut's mutants/ copy of it.
ROOT = Path(__file__).resolve().parents[2]

# Every variable the function reads. A test sets exactly the ones it names.
READ = ("JOBD_HOST", "JOBD_ALLOW_NO_AUTH", "JOBD_DISABLE_TAILNET_ACL", "JOBD_API_TOKEN")

# Hosts the function must treat as reachable beyond this machine: a tailnet
# address, the wildcard, a LAN address and a name.
BEYOND_LOOPBACK = ["100.64.0.5", "0.0.0.0", "192.168.1.10", "broker.example.com"]

# The four messages, verbatim. They are spelled out here, not imported from
# jobd.auth: a message read from the code under test agrees with it whatever it
# says, which is how a piece spelled `XXdrop JOBD_DISABLE_TAILNET_ACLXX` passed.
REFUSED_EXPOSED = (
    "JOBD_ALLOW_NO_AUTH=1 + JOBD_DISABLE_TAILNET_ACL=1 + non-loopback "
    "JOBD_HOST={host} would expose an UNAUTHENTICATED broker to the "
    "network with no access control at all — anyone who can reach it "
    "can run arbitrary commands on your workers. Refusing to start. "
    "Set JOBD_API_TOKEN, drop JOBD_DISABLE_TAILNET_ACL, or bind "
    "JOBD_HOST to 127.0.0.1."
)
WARNED_NO_AUTH = (
    "JOBD_ALLOW_NO_AUTH=1 with non-loopback JOBD_HOST={host} — the broker is "
    "UNAUTHENTICATED and reachable beyond localhost. Anyone who can reach "
    "it can run arbitrary commands on your workers. Set JOBD_API_TOKEN "
    "instead, or bind JOBD_HOST to 127.0.0.1 for a loopback-only broker."
)
WARNED_NO_ACL = (
    "JOBD_DISABLE_TAILNET_ACL=1 with non-loopback JOBD_HOST={host} — the broker's "
    "source-IP ACL is OFF; only the bearer token gates access. Anyone who can "
    "reach the host and holds the token can run arbitrary commands on your "
    "workers. Drop JOBD_DISABLE_TAILNET_ACL or bind JOBD_HOST to 127.0.0.1."
)
REFUSED_NO_TOKEN = (
    "JOBD_API_TOKEN env var is required to start the broker. "
    "Set it to a shared secret known to all clients (CLI + workers + "
    "MCP server), OR set JOBD_ALLOW_NO_AUTH=1 to opt into an "
    "unauthenticated broker (NOT recommended outside tests)."
)


@pytest.fixture
def env(monkeypatch):
    """`env(JOBD_HOST="...", ...)` makes those variables, and no other that the
    function reads, the process's environment. The suite's autouse fixture sets
    JOBD_ALLOW_NO_AUTH and JOBD_DISABLE_TAILNET_ACL for every test, and a
    developer's shell may export JOBD_HOST; neither may leak into a case."""

    def configure(**given: str) -> None:
        unknown = sorted(set(given) - set(READ))
        assert not unknown, f"assert_auth_configured does not read {unknown}"
        for name in READ:
            monkeypatch.delenv(name, raising=False)
        for name, value in given.items():
            monkeypatch.setenv(name, value)

    configure()
    return configure


@pytest.fixture(autouse=True)
def _warnings_captured(caplog):
    with caplog.at_level(logging.WARNING, logger="jobd.auth"):
        yield


Record = tuple[str, int, str]


def _records(caplog) -> list[Record]:
    """Every record logged, from any logger, as (logger, level, formatted message)."""
    return [(r.name, r.levelno, r.getMessage()) for r in caplog.records]


def _warned(template: str, host: str) -> Record:
    return ("jobd.auth", logging.WARNING, template.format(host=host))


def _accepted(caplog) -> list[Record]:
    """Call once; it must return None. -> what it logged."""
    caplog.clear()
    assert assert_auth_configured() is None
    return _records(caplog)


def _refused(caplog) -> tuple[str, list[Record]]:
    """Call once; it must raise RuntimeError. -> (the message, what it logged)."""
    caplog.clear()
    with pytest.raises(RuntimeError) as refusal:
        assert_auth_configured()
    return str(refusal.value), _records(caplog)


# --- no auth + no ACL + a host beyond loopback: refused ----------------------------


@pytest.mark.parametrize("host", BEYOND_LOOPBACK)
def test_no_auth_without_an_acl_beyond_loopback_is_refused_and_each_named_way_out_starts(
    env, caplog, host
):
    env(JOBD_ALLOW_NO_AUTH="1", JOBD_DISABLE_TAILNET_ACL="1", JOBD_HOST=host)
    # In these words, and refused alone: it does not also log the warning it
    # would have logged had it been allowed to start.
    assert _refused(caplog) == (REFUSED_EXPOSED.format(host=host), [])

    # A token does not lift it: JOBD_ALLOW_NO_AUTH wins (docs/security.md), so
    # the broker would still be unauthenticated.
    env(
        JOBD_ALLOW_NO_AUTH="1",
        JOBD_DISABLE_TAILNET_ACL="1",
        JOBD_HOST=host,
        JOBD_API_TOKEN="s3cret",
    )
    assert _refused(caplog) == (REFUSED_EXPOSED.format(host=host), [])

    # The ways out that message names. Each starts, so each is the legitimate
    # input beside the refused one. "Set JOBD_API_TOKEN" is a way out only with
    # the opt-out dropped as well, which is why the token alone did not lift it.
    env(JOBD_ALLOW_NO_AUTH="1", JOBD_HOST=host)  # "drop JOBD_DISABLE_TAILNET_ACL"
    assert _accepted(caplog) == [_warned(WARNED_NO_AUTH, host)]
    env(JOBD_ALLOW_NO_AUTH="1", JOBD_DISABLE_TAILNET_ACL="1", JOBD_HOST="127.0.0.1")  # "bind"
    assert _accepted(caplog) == []
    env(JOBD_API_TOKEN="s3cret", JOBD_DISABLE_TAILNET_ACL="1", JOBD_HOST=host)  # a token
    assert _accepted(caplog) == [_warned(WARNED_NO_ACL, host)]


# --- no auth + a host beyond loopback, ACL still on: warned ------------------------


@pytest.mark.parametrize("host", BEYOND_LOOPBACK)
def test_no_auth_beyond_loopback_warns_once_in_these_words_and_loopback_stays_silent(
    env, caplog, host
):
    env(JOBD_ALLOW_NO_AUTH="1", JOBD_HOST=host)
    assert _accepted(caplog) == [_warned(WARNED_NO_AUTH, host)]

    # A token set beside the opt-out changes nothing: the broker is still open.
    env(JOBD_ALLOW_NO_AUTH="1", JOBD_HOST=host, JOBD_API_TOKEN="s3cret")
    assert _accepted(caplog) == [_warned(WARNED_NO_AUTH, host)]

    # The same opt-out on loopback has nothing to say.
    env(JOBD_ALLOW_NO_AUTH="1", JOBD_HOST="127.0.0.1")
    assert _accepted(caplog) == []


# --- a token + the ACL off + a host beyond loopback: warned ------------------------


@pytest.mark.parametrize("host", BEYOND_LOOPBACK)
def test_acl_off_beyond_loopback_warns_and_each_condition_alone_is_silent(env, caplog, host):
    env(JOBD_API_TOKEN="s3cret", JOBD_DISABLE_TAILNET_ACL="1", JOBD_HOST=host)
    assert _accepted(caplog) == [_warned(WARNED_NO_ACL, host)]

    # Either condition alone says nothing: the ACL on with a host beyond
    # loopback, or the ACL off on loopback.
    env(JOBD_API_TOKEN="s3cret", JOBD_HOST=host)
    assert _accepted(caplog) == []
    env(JOBD_API_TOKEN="s3cret", JOBD_DISABLE_TAILNET_ACL="1", JOBD_HOST="127.0.0.1")
    assert _accepted(caplog) == []


@pytest.mark.parametrize("host", BEYOND_LOOPBACK)
def test_acl_off_beyond_loopback_with_no_token_warns_and_then_refuses(env, caplog, host):
    # The warning is written before the refusal, so an operator who fixes only
    # the token has been told about the ACL as well.
    env(JOBD_DISABLE_TAILNET_ACL="1", JOBD_HOST=host)
    assert _refused(caplog) == (REFUSED_NO_TOKEN, [_warned(WARNED_NO_ACL, host)])

    env(JOBD_DISABLE_TAILNET_ACL="1", JOBD_HOST=host, JOBD_API_TOKEN="s3cret")
    assert _accepted(caplog) == [_warned(WARNED_NO_ACL, host)]


# --- an unset JOBD_HOST is the loopback default ------------------------------------


def test_an_unset_host_is_loopback_on_every_path_that_reads_it(env, caplog):
    # No JOBD_HOST: none of the three paths that look at the host objects to it,
    # which is what the 127.0.0.1 default is for.
    env(JOBD_ALLOW_NO_AUTH="1", JOBD_DISABLE_TAILNET_ACL="1")
    assert _accepted(caplog) == []
    env(JOBD_ALLOW_NO_AUTH="1")
    assert _accepted(caplog) == []
    env(JOBD_API_TOKEN="s3cret", JOBD_DISABLE_TAILNET_ACL="1")
    assert _accepted(caplog) == []

    # And it is the host that makes the difference: the same three inputs with a
    # host beyond loopback are refused, warned and warned.
    env(JOBD_ALLOW_NO_AUTH="1", JOBD_DISABLE_TAILNET_ACL="1", JOBD_HOST="100.64.0.5")
    assert _refused(caplog) == (REFUSED_EXPOSED.format(host="100.64.0.5"), [])
    env(JOBD_ALLOW_NO_AUTH="1", JOBD_HOST="100.64.0.5")
    assert _accepted(caplog) == [_warned(WARNED_NO_AUTH, "100.64.0.5")]
    env(JOBD_API_TOKEN="s3cret", JOBD_DISABLE_TAILNET_ACL="1", JOBD_HOST="100.64.0.5")
    assert _accepted(caplog) == [_warned(WARNED_NO_ACL, "100.64.0.5")]


# --- no token, no opt-out: refused -------------------------------------------------


def test_no_token_and_no_opt_out_is_refused_in_these_words_and_a_token_starts(env, caplog):
    env()
    assert _refused(caplog) == (REFUSED_NO_TOKEN, [])

    env(JOBD_API_TOKEN="s3cret")
    assert _accepted(caplog) == []


@pytest.mark.parametrize("blank", ["", " ", "   ", "\t", "\n", " \t\r\n "])
def test_a_blank_token_is_no_token_and_a_padded_token_is_a_token(env, caplog, blank):
    env(JOBD_API_TOKEN=blank)
    assert _refused(caplog) == (REFUSED_NO_TOKEN, [])

    # Whitespace around a real token is not part of it (a .env line's newline).
    env(JOBD_API_TOKEN=f"{blank}s3cret{blank}")
    assert _accepted(caplog) == []


@pytest.mark.parametrize("not_one", ["", "0", "true", "yes", "on", "TRUE", "11", " 1", "1 "])
def test_only_exactly_1_opts_out_of_a_token(env, caplog, not_one):
    env(JOBD_ALLOW_NO_AUTH=not_one)
    assert _refused(caplog) == (REFUSED_NO_TOKEN, [])

    env(JOBD_ALLOW_NO_AUTH="1")
    assert _accepted(caplog) == []


# --- a fresh interpreter: the real environment, the real logging -------------------

_STARTUP = """\
import logging

from jobd.auth import assert_auth_configured

logging.basicConfig(level=logging.INFO)  # what jobd.main.run() does first
assert_auth_configured()
"""

_LOG_LINE = re.compile(r"^(DEBUG|INFO|WARNING|ERROR|CRITICAL):")


def _fresh_interpreter(**jobd_env: str) -> subprocess.CompletedProcess[str]:
    """Run the startup check in a new Python process whose JOBD_* variables are
    exactly `jobd_env`. The rest of the environment is this process's, so the
    child finds the same interpreter, and under mutmut the same `MUTANT_UNDER_TEST`;
    PYTHONPATH puts the tree this file sits in first, so under mutmut that is the
    mutants/ copy and not the installed checkout."""
    child = {k: v for k, v in os.environ.items() if not k.startswith("JOBD_")}
    child.update(jobd_env)
    child["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "src"), *([child["PYTHONPATH"]] if child.get("PYTHONPATH") else [])]
    )
    child["PYTHONIOENCODING"] = "utf-8"  # the messages hold an em dash
    return subprocess.run(
        [sys.executable, "-c", _STARTUP],
        env=child,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
        check=False,
    )


def _log_lines(stderr: str) -> list[str]:
    """The lines logging.basicConfig wrote, leaving out any warning a library
    prints on import."""
    return [line for line in stderr.splitlines() if _LOG_LINE.match(line)]


def test_a_fresh_interpreter_dies_with_the_refusal_and_starts_with_a_token():
    refused = _fresh_interpreter()
    assert refused.returncode == 1
    assert refused.stdout == ""
    assert refused.stderr.splitlines()[-1] == f"RuntimeError: {REFUSED_NO_TOKEN}"

    started = _fresh_interpreter(JOBD_API_TOKEN="s3cret")
    assert (started.returncode, started.stdout, _log_lines(started.stderr)) == (0, "", [])

    host = "100.64.0.5"
    exposed = _fresh_interpreter(
        JOBD_ALLOW_NO_AUTH="1", JOBD_DISABLE_TAILNET_ACL="1", JOBD_HOST=host
    )
    assert exposed.returncode == 1
    assert exposed.stderr.splitlines()[-1] == f"RuntimeError: {REFUSED_EXPOSED.format(host=host)}"


def test_a_fresh_interpreter_logs_the_warning_the_way_main_run_formats_it():
    host = "100.64.0.5"
    warned = _fresh_interpreter(JOBD_ALLOW_NO_AUTH="1", JOBD_HOST=host)
    assert warned.returncode == 0
    assert warned.stdout == ""
    assert _log_lines(warned.stderr) == [f"WARNING:jobd.auth:{WARNED_NO_AUTH.format(host=host)}"]

    acl = _fresh_interpreter(JOBD_API_TOKEN="s3cret", JOBD_DISABLE_TAILNET_ACL="1", JOBD_HOST=host)
    assert acl.returncode == 0
    assert _log_lines(acl.stderr) == [f"WARNING:jobd.auth:{WARNED_NO_ACL.format(host=host)}"]

    # Loopback logs nothing.
    quiet = _fresh_interpreter(JOBD_ALLOW_NO_AUTH="1", JOBD_HOST="127.0.0.1")
    assert (quiet.returncode, _log_lines(quiet.stderr)) == (0, [])
