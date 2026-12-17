"""Edge inputs on which `jobd.auth` decided wrongly, found by the 2026-12-15 module review.

Three defects, each pinned by a test seen to fail on the code before its fix:

1. `_is_loopback_host` called `""` and any string starting with `"127."` loopback. An
   empty `JOBD_HOST` is a bind to EVERY interface (asyncio's `create_server`, which
   uvicorn calls with the host unchanged, reads `""` as "all"), and `127.evil.example`
   is a hostname that resolves wherever its DNS says. Either one let
   `JOBD_ALLOW_NO_AUTH=1 JOBD_DISABLE_TAILNET_ACL=1` start an unauthenticated broker with
   no source-IP check on a network interface, the one combination the broker exists to
   refuse. A blank `JOBD_HOST` no longer reaches uvicorn at all: `jobd.auth.bind_host`
   reads it as the loopback default, for the bind and for this check alike.
2. Both walls decided the exemption on `request.url.path`, which Starlette rebuilds by
   pasting the percent-DECODED path into a URL string and re-parsing it, so a `%3F` (`?`)
   or `%23` (`#`) in the path cut it short: `/livez%3Fx` was judged as `/livez` (exempt
   from the token and the ACL) while the router matched `/livez?x`. Any route whose first
   segment is a path parameter was then reachable with no token from any source.
3. A `JOBD_API_TOKEN` holding bytes that are not UTF-8 (a latin-1 `.env` file) arrives in
   `os.environ` as lone surrogates: the broker booted, then every non-exempt request
   died in `str.encode` with an unhandled `UnicodeEncodeError`.

Unit tests: apps are in-process. The two checks that drive uvicorn itself bind a toy app
(never the broker) on an ephemeral port inside the test and shut it down before returning.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import os
import subprocess
import sys

import pytest
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from jobd.app import build_app
from jobd.auth import (
    _check_token,
    _is_loopback_host,
    assert_auth_configured,
    bind_host,
    install_tailnet_acl,
    install_token_gate,
    require_token,
)

TOKEN = "test-token-not-a-real-secret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
OUTSIDER = ("203.0.113.9", 5000)  # TEST-NET-3: neither tailnet nor loopback


# --- 1. JOBD_HOST values that bind beyond loopback -------------------------------------

LOOPBACK_HOSTS = [
    "127.0.0.1",
    "127.8.9.10",  # all of 127.0.0.0/8 is loopback
    "localhost",
    "LOCALHOST",
    " localhost ",
    "::1",
    "0:0:0:0:0:0:0:1",  # ::1 written out
]

NOT_LOOPBACK_HOSTS = [
    "",  # asyncio binds every interface for ""
    "   ",
    "127.attacker.example",  # a hostname: resolves wherever its DNS says
    "127.0.0.1.attacker.example",
    "localhost.attacker.example",
    "0.0.0.0",
    "::",
    "100.64.0.5",
]


@pytest.mark.parametrize("host", NOT_LOOPBACK_HOSTS)
def test_a_host_that_binds_beyond_loopback_is_not_loopback(host):
    assert _is_loopback_host(host) is False
    # Positive control, in the same test: every spelling of loopback still is.
    for ok in LOOPBACK_HOSTS:
        assert _is_loopback_host(ok) is True, ok


@pytest.mark.parametrize("host", ["0.0.0.0", "127.attacker.example"])  # nosec B104 - refused
def test_no_auth_and_no_acl_on_such_a_host_refuses_to_start(host, monkeypatch):
    monkeypatch.delenv("JOBD_API_TOKEN", raising=False)
    monkeypatch.setenv("JOBD_ALLOW_NO_AUTH", "1")
    monkeypatch.setenv("JOBD_DISABLE_TAILNET_ACL", "1")
    monkeypatch.setenv("JOBD_HOST", host)
    with pytest.raises(RuntimeError, match="UNAUTHENTICATED broker"):
        assert_auth_configured()

    # Positive control: the same flags on a real loopback bind still start.
    monkeypatch.setenv("JOBD_HOST", "127.0.0.1")
    assert_auth_configured()


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_a_blank_host_is_judged_as_the_loopback_the_broker_binds(blank, monkeypatch):
    """A blank JOBD_HOST is never handed to uvicorn: `jobd.main.run` binds the
    loopback default instead (`bind_host`). The check judges that same address, so it
    lets the no-auth, no-ACL combination start on it, and the bind is loopback."""
    monkeypatch.delenv("JOBD_API_TOKEN", raising=False)
    monkeypatch.setenv("JOBD_ALLOW_NO_AUTH", "1")
    monkeypatch.setenv("JOBD_DISABLE_TAILNET_ACL", "1")
    monkeypatch.setenv("JOBD_HOST", blank)
    assert bind_host() == "127.0.0.1"
    assert _is_loopback_host(bind_host()) is True
    assert_auth_configured()

    # Negative control: a host that does bind every interface is still refused.
    monkeypatch.setenv("JOBD_HOST", "0.0.0.0")  # nosec B104 - asserted refused, never bound
    with pytest.raises(RuntimeError, match="UNAUTHENTICATED broker"):
        assert_auth_configured()


def test_no_auth_on_an_every_interface_host_warns(monkeypatch, caplog):
    monkeypatch.delenv("JOBD_API_TOKEN", raising=False)
    monkeypatch.delenv("JOBD_DISABLE_TAILNET_ACL", raising=False)
    monkeypatch.setenv("JOBD_ALLOW_NO_AUTH", "1")
    monkeypatch.setenv("JOBD_HOST", "0.0.0.0")  # nosec B104 - only judged, never bound
    with caplog.at_level("WARNING", logger="jobd.auth"):
        assert_auth_configured()
    assert any("UNAUTHENTICATED" in r.getMessage() for r in caplog.records), caplog.records

    # Positive controls: loopback, and a blank host (bound as loopback), stay quiet.
    for quiet in ("localhost", ""):
        caplog.clear()
        monkeypatch.setenv("JOBD_HOST", quiet)
        with caplog.at_level("WARNING", logger="jobd.auth"):
            assert_auth_configured()
        assert not caplog.records, quiet


@contextlib.asynccontextmanager
async def _uvicorn(app, host: str):
    """Run `app` under a real uvicorn Server on `host`, port 0; yield its listening sockets."""
    config = uvicorn.Config(app, host=host, port=0, lifespan="off", log_level="error")
    server = uvicorn.Server(config)
    config.load()
    server.lifespan = config.lifespan_class(config)
    await server.startup()
    try:
        yield [s for srv in server.servers for s in (srv.sockets or [])]
    finally:
        server.should_exit = True
        await server.shutdown()


async def test_uvicorn_given_an_empty_host_listens_on_every_interface():
    """The boundary the classification above stands on, driven for real: uvicorn hands
    JOBD_HOST to asyncio unchanged, and asyncio reads "" as every interface."""
    async with _uvicorn(FastAPI(), "") as socks:
        bound = {ipaddress.ip_address(s.getsockname()[0]) for s in socks}
    assert bound and all(a.is_unspecified for a in bound), bound
    assert _is_loopback_host("") is False

    async with _uvicorn(FastAPI(), "127.0.0.1") as socks:
        bound = {ipaddress.ip_address(s.getsockname()[0]) for s in socks}
    assert bound and all(a.is_loopback for a in bound), bound
    assert _is_loopback_host("127.0.0.1") is True


# --- 2. the exemption decided on a path the router never sees --------------------------

# Paths whose percent-decoded form carries `?` or `#` right after an exempt name.
SMUGGLED = ["/livez%3Fx", "/readyz%3F", "/livez%23", "/metrics%3Fa", "/metrics%23frag"]


def _toy_app() -> FastAPI:
    """Both walls, installed as jobd installs them, in front of a route whose first
    segment is a path parameter: the shape that turns the mismatch into a bypass."""
    app = FastAPI()

    @app.get("/{name}")
    def anything(name: str):
        return {"name": name}

    install_token_gate(app)
    install_tailnet_acl(app)
    return app


@pytest.fixture
def walls_on(monkeypatch):
    monkeypatch.delenv("JOBD_ALLOW_NO_AUTH", raising=False)
    monkeypatch.delenv("JOBD_DISABLE_TAILNET_ACL", raising=False)
    monkeypatch.setenv("JOBD_API_TOKEN", TOKEN)


@pytest.mark.parametrize("path", SMUGGLED)
def test_an_encoded_query_or_fragment_does_not_open_either_wall(path, walls_on, monkeypatch):
    outsider = TestClient(_toy_app(), client=OUTSIDER)
    insider = TestClient(_toy_app())  # "testclient": allowed by the ACL

    r = outsider.get(path)
    assert r.status_code == 403, r.text  # the source-IP wall
    r = insider.get(path)
    assert r.status_code == 401, r.text  # the token wall

    # Positive controls: the real probe name still clears both walls from outside, and
    # the smuggled path is served to a caller that holds the token.
    assert outsider.get("/livez").json() == {"name": "livez"}
    assert insider.get(path, headers=AUTH).status_code == 200

    # And with the ACL off, the token wall alone still holds.
    monkeypatch.setenv("JOBD_DISABLE_TAILNET_ACL", "1")
    assert TestClient(_toy_app(), client=OUTSIDER).get(path).status_code == 401


def _request(path: str) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "root_path": "",
            "query_string": b"",
            "headers": [(b"host", b"broker")],
            "server": ("broker", 8765),
        }
    )


async def test_require_token_decides_on_the_routed_path(walls_on):
    with pytest.raises(HTTPException) as exc:
        await require_token(_request("/livez?x"), authorization=None)
    assert exc.value.status_code == 401

    await require_token(_request("/livez"), authorization=None)  # still exempt
    await require_token(_request("/livez?x"), authorization=f"Bearer {TOKEN}")


@pytest.fixture
def broker(tmp_path, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml, walls_on):
    return build_app(
        db_url=f"sqlite:///{tmp_path}/auth-edge.db",
        projects_path=sample_projects_yaml,
        profiles_path=sample_profiles_yaml,
        classifier_path=sample_classifier_yaml,
        logs_path=tmp_path / "logs",
    )


def test_the_broker_refuses_a_smuggled_path_at_the_walls(broker):
    """No broker route has a parameter for its first segment today, so the mismatch was a
    404 here rather than a bypass. It still has to be the walls that answer."""
    with TestClient(broker, client=OUTSIDER) as outsider:
        assert outsider.get("/livez%3Fx").status_code == 403
        assert outsider.get("/livez").status_code == 200
    with TestClient(broker) as insider:
        assert insider.get("/readyz%3F").status_code == 401
        assert insider.get("/readyz").status_code == 200


async def test_a_smuggled_path_through_real_uvicorn_meets_the_token_wall(walls_on):
    """The decoding is uvicorn's, so drive uvicorn: a raw request line goes over a real
    loopback socket and is parsed by the server jobd runs under."""

    async def get(port: int, target: str, auth: bool) -> int:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        head = f"GET {target} HTTP/1.1\r\nHost: broker\r\nConnection: close\r\n"
        if auth:
            head += f"Authorization: Bearer {TOKEN}\r\n"
        writer.write((head + "\r\n").encode())
        await writer.drain()
        status_line = await reader.readline()
        writer.close()
        await writer.wait_closed()
        return int(status_line.split()[1])

    async with _uvicorn(_toy_app(), "127.0.0.1") as socks:
        port = socks[0].getsockname()[1]
        assert await get(port, "/livez%3Fx", auth=False) == 401
        assert await get(port, "/livez", auth=False) == 200
        assert await get(port, "/livez%3Fx", auth=True) == 200


# --- 3. a JOBD_API_TOKEN that is not UTF-8 ---------------------------------------------

NOT_UTF8 = "t\udcf6ken"  # os.environ's spelling of the latin-1 bytes b"t\xf6ken"


def test_a_token_that_is_not_utf8_refuses_to_start(monkeypatch):
    monkeypatch.delenv("JOBD_ALLOW_NO_AUTH", raising=False)
    monkeypatch.setenv("JOBD_API_TOKEN", NOT_UTF8)
    with pytest.raises(RuntimeError, match="not valid UTF-8"):
        assert_auth_configured()

    monkeypatch.setenv("JOBD_API_TOKEN", "t\xf6ken")  # the same token, saved as UTF-8
    assert_auth_configured()


def test_a_token_that_is_not_utf8_fails_closed_per_request(monkeypatch):
    """If the broker is started some other way, each request is still refused with the
    same shape as an unset token: a 500 that names the cause, not a traceback."""
    monkeypatch.delenv("JOBD_ALLOW_NO_AUTH", raising=False)
    monkeypatch.setenv("JOBD_API_TOKEN", NOT_UTF8)
    for header in (None, "Bearer tken", f"Bearer {NOT_UTF8}"):
        with pytest.raises(HTTPException) as exc:
            _check_token(header)
        assert exc.value.status_code == 500
        assert "not valid UTF-8" in exc.value.detail

    monkeypatch.setenv("JOBD_API_TOKEN", TOKEN)
    _check_token(f"Bearer {TOKEN}")


def test_a_token_that_is_not_utf8_is_a_json_500_through_the_gate(monkeypatch):
    monkeypatch.delenv("JOBD_ALLOW_NO_AUTH", raising=False)
    monkeypatch.setenv("JOBD_API_TOKEN", NOT_UTF8)
    app = FastAPI()

    @app.get("/workers")
    def workers():
        return []

    install_token_gate(app)
    r = TestClient(app).get("/workers", headers=AUTH)
    assert r.status_code == 500
    assert "not valid UTF-8" in r.json()["detail"]

    monkeypatch.setenv("JOBD_API_TOKEN", TOKEN)
    assert TestClient(app).get("/workers", headers=AUTH).json() == []


@pytest.mark.skipif(os.name != "posix", reason="bytes environments are POSIX-only")
def test_a_latin1_env_file_token_stops_a_fresh_interpreter_at_boot():
    """The real boundary: the process environment handed over as raw bytes, decoded by a
    fresh interpreter exactly as the broker's would be."""
    code = "from jobd.auth import assert_auth_configured; assert_auth_configured()"
    base = {k: v for k, v in os.environb.items() if k != b"JOBD_ALLOW_NO_AUTH"}

    bad = subprocess.run(
        [sys.executable, "-c", code],
        env={**base, b"JOBD_API_TOKEN": b"t\xf6ken"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert bad.returncode != 0
    assert "not valid UTF-8" in bad.stderr, bad.stderr

    good = subprocess.run(
        [sys.executable, "-c", code],
        env={**base, b"JOBD_API_TOKEN": "t\xf6ken".encode()},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert good.returncode == 0, good.stderr
