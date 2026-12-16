# src/jobd/auth.py
"""Auth + network-ACL helpers for the jobd broker.

Two stacked checks at the broker boundary:
  1. Tailnet-IP source ACL (middleware) — request.client.host must be in
     100.64.0.0/10 or loopback. Defense-in-depth against a stray
     `0.0.0.0` port-publish in docker-compose.yml.
  2. Bearer token dependency — Authorization: Bearer <JOBD_API_TOKEN> must
     match. See `require_token` (Task 2).

Both checks fail-loud: broker refuses to boot if JOBD_API_TOKEN is unset
unless JOBD_ALLOW_NO_AUTH=1 is set explicitly (test/dev escape).
"""

from __future__ import annotations

import hmac
import ipaddress
import logging
import os

from fastapi import FastAPI, Header, HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

# Tailscale's CGNAT range — every device on a tailnet has a 100.64.0.0/10 IP.
_TAILNET = ipaddress.ip_network("100.64.0.0/10")

# TestClient sets request.client.host to the literal "testclient" — treat as
# loopback for unit-test convenience. Production traffic never produces this.
_TEST_CLIENT_HOST = "testclient"


def _acl_disabled() -> bool:
    return os.environ.get("JOBD_DISABLE_TAILNET_ACL", "") == "1"


# The Prometheus /metrics endpoint is mounted as an unauthenticated sub-app
# (non-sensitive aggregate counts) and must be scrapable by an in-cluster
# Prometheus whose source IP is the docker bridge, not a tailnet address. It is
# still only reachable on the broker's bound (tailnet) interface. See
# jobd.metrics.build_metrics_app.
_ACL_EXEMPT_ROOT = "/metrics"

# Paths reachable by an EXTERNAL MONITOR: exempt from the bearer token AND from the
# tailnet source-IP ACL. ONE list, consulted by both walls, because there are two walls
# and opening only one leaves the endpoint just as unreachable — which is exactly what
# happened on 2026-07-14: /livez and /readyz shipped exempt from the token but NOT from
# the ACL, so the blackbox exporter (a bridge container, source 172.20.0.4) got a 403 and
# the probes were useless for the monitoring they exist to enable. Prometheus could scrape
# /metrics only because /metrics had been exempted from both.
#
# EXACT match, never a prefix: a prefix would make any future route beginning with
# "/livez" public by accident.
#
# Safe by precedent and by content: /metrics is already ACL-exempt and exposes far MORE
# (job counts, worker versions, per-state gauges) than these two, which are mute —
# alive-or-not, ready-or-not, no version, no counts, no job data. The listener is still
# bound to the tailscale IP, so reachability is unchanged; this only stops the ACL from
# rejecting the monitors that can already reach the port.
_PUBLIC_PROBE_PATHS = frozenset({"/livez", "/readyz"})


# Every exemption below is decided on `request.scope["path"]`, the percent-decoded path
# the router matches, and NOT on `request.url.path`. Starlette builds `request.url` by
# pasting that decoded path into a URL string and parsing it again, so a `%3F` (`?`) or
# `%23` (`#`) in the path ended it early: `/livez%3Fx` was read as `/livez`, exempt from
# both walls, while the router matched `/livez?x` against every route (review
# 2026-12-15). Read inline rather than through a helper: the perf ratchet counts calls.
def _acl_exempt(path: str) -> bool:
    if path in _PUBLIC_PROBE_PATHS:
        return True
    return path == _ACL_EXEMPT_ROOT or path.startswith(_ACL_EXEMPT_ROOT + "/")


def _is_allowed_source(host: str) -> bool:
    """Return True if `host` (request.client.host string) should be allowed."""
    if host == _TEST_CLIENT_HOST:
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if addr.is_loopback:
        return True
    # ipaddress can't put an IPv6 addr in an IPv4 network — narrow the test.
    return isinstance(addr, ipaddress.IPv4Address) and addr in _TAILNET


class TailnetACLMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if _acl_disabled():
            return await call_next(request)
        if _acl_exempt(request.scope["path"]):
            return await call_next(request)
        client = request.client
        host = client.host if client else ""
        if not _is_allowed_source(host):
            return JSONResponse(
                status_code=403,
                content={
                    "detail": (
                        f"source IP {host!r} not in tailnet (100.64.0.0/10) "
                        "and not loopback; set JOBD_DISABLE_TAILNET_ACL=1 to bypass"
                    )
                },
            )
        return await call_next(request)


def install_tailnet_acl(app: FastAPI) -> None:
    app.add_middleware(TailnetACLMiddleware)


def _token_required() -> bool:
    return os.environ.get("JOBD_ALLOW_NO_AUTH", "") != "1"


_NOT_UTF8 = "is not valid UTF-8 on broker (a .env file saved as latin-1?)"


def _expected_token() -> bytes:
    """JOBD_API_TOKEN, stripped, as the UTF-8 bytes a client's token is compared with.

    b"" when unset or blank. Raises UnicodeEncodeError when the environment held bytes
    that are not UTF-8: Python decodes those into lone surrogates, which no client can
    send and `str.encode` refuses.
    """
    return os.environ.get("JOBD_API_TOKEN", "").strip().encode("utf-8")


def _check_token(authorization: str | None) -> None:
    """Raise HTTPException(401) if Authorization doesn't match JOBD_API_TOKEN.

    No-op if JOBD_ALLOW_NO_AUTH=1.
    """
    if not _token_required():
        return
    try:
        expected = _expected_token()
    except UnicodeEncodeError:
        # Also caught by assert_auth_configured() at startup. Without this, the encode
        # escaped as an unhandled UnicodeEncodeError on every request.
        raise HTTPException(
            status_code=500,
            detail=f"JOBD_API_TOKEN {_NOT_UTF8}; refusing all requests",
        ) from None
    if not expected:
        # assert_auth_configured() should have caught this at startup; if we
        # got here in production, fail-closed rather than fail-open.
        raise HTTPException(
            status_code=500,
            detail="JOBD_API_TOKEN unset on broker; refusing all requests",
        )
    if authorization is None:
        raise HTTPException(
            status_code=401,
            detail="missing Authorization: Bearer <token> header",
        )
    if not authorization.startswith("Bearer "):
        raise HTTPException(
            status_code=401,
            detail="Authorization header must be 'Bearer <token>'",
        )
    # Strip BOTH sides, not just the expected one (audit 2026-07-25 S-6). The
    # env value was already stripped — .env files and systemd Environment=
    # lines routinely carry a trailing newline — so the two were asymmetric: a
    # client echoing the very byte the operator's file contains got rejected.
    # Whitespace is not a meaningful distinction between high-entropy tokens.
    presented = authorization[len("Bearer ") :].strip()
    # Constant-time compare avoids a timing side-channel on the token byte.
    # Compare BYTES (audit 2026-07-25 S-5): hmac.compare_digest raises
    # TypeError on a str holding non-ASCII, which surfaced as a 500 rather than
    # a 401 — an error-shape difference driven purely by what the caller sent.
    # No token material leaked either way; 401 is simply the honest answer to a
    # token that does not match, whatever bytes it is made of.
    if not hmac.compare_digest(presented.encode("utf-8"), expected):
        raise HTTPException(status_code=401, detail="bad token")


# Alias kept for readability at the call site. The list lives above, next to the ACL,
# because BOTH walls must open for a probe to be reachable — see _PUBLIC_PROBE_PATHS.
#
# Why any exemption at all: a generic HTTP monitor cannot send a bearer token, so every
# jobd route was unmonitorable. Uptime Kuma watches twelve homelab services and jobd — the
# broker the whole fleet depends on — was the only one it did not, precisely because of
# this wall (verified 2026-07-13; the broker log had zero 401s, so nothing was even
# trying). These two probes are deliberately mute: alive-or-not, ready-or-not, and nothing
# else. No version, no counts, no job data. The tailnet ACL still gates the source IP,
# exactly as it does for the (also unauthenticated) /metrics endpoint.
#
# tests/test_auth_exemptions.py enumerates the live route table and asserts every OTHER
# route still demands a token, so this list cannot quietly widen.
_UNAUTHENTICATED_PATHS = _PUBLIC_PROBE_PATHS


async def require_token(request: Request, authorization: str | None = Header(default=None)) -> None:
    """FastAPI dependency. Wire globally via FastAPI(dependencies=[Depends(require_token)]).

    A second check behind BearerTokenMiddleware, which is the one that runs before
    the body is read: by the time FastAPI runs a dependency it has already read and
    parsed the request body.
    """
    if request.scope["path"] in _UNAUTHENTICATED_PATHS:
        return
    _check_token(authorization)


class BearerTokenMiddleware(BaseHTTPMiddleware):
    """Refuse a request without the token BEFORE anything reads its body.

    The token used to be checked only by `require_token`, a FastAPI dependency, and
    FastAPI reads and JSON-parses a route's body before it runs the route's
    dependencies. Every route with a body model therefore took a tokenless caller's
    whole body into memory, parsed it, and only then answered 401. Nothing bounds that
    body, so anyone who could reach the port could make the broker hold as much memory
    as they sent. Here the check runs on the headers alone, so a refused request's body
    is never read.

    Exempt exactly what was reachable without a token before: the two probes and the
    /metrics mount (which no router dependency ever covered) — `_acl_exempt`, the one
    list both walls consult. The answer is the one the dependency gave: same status,
    same `{"detail": ...}` body.
    """

    async def dispatch(self, request: Request, call_next):
        if not _acl_exempt(request.scope["path"]):
            try:
                _check_token(request.headers.get("authorization"))
            except HTTPException as e:
                return JSONResponse(status_code=e.status_code, content={"detail": e.detail})
        return await call_next(request)


def install_token_gate(app: FastAPI) -> None:
    """Install BearerTokenMiddleware. Call BEFORE install_tailnet_acl: the middleware
    added last runs first, and the source-IP ACL must stay the outer wall, so a
    non-tailnet caller is told 403 whatever it sends."""
    app.add_middleware(BearerTokenMiddleware)


def _is_loopback_host(host: str) -> bool:
    """True if `host` only accepts connections from the local machine.

    A loopback IP literal, or the name `localhost`. Nothing else: `""` is a bind to
    EVERY interface (uvicorn hands it to asyncio, which reads it as "all"), and a name
    that merely starts with `127.` resolves wherever its DNS says.
    """
    h = host.strip().lower()
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


DEFAULT_HOST = "127.0.0.1"


def bind_host() -> str:
    """JOBD_HOST as the broker binds it: stripped, and loopback when unset or blank.

    The one reading of JOBD_HOST, shared by `assert_auth_configured` and
    `jobd.main.run`, so the address the check judges is the address uvicorn is
    given. A blank value never reaches uvicorn (asyncio would bind `""` on every
    interface); it is the default, as an unset one is.
    """
    return os.environ.get("JOBD_HOST", "").strip() or DEFAULT_HOST


def assert_auth_configured() -> None:
    """Raise RuntimeError at startup if neither JOBD_API_TOKEN nor JOBD_ALLOW_NO_AUTH=1 is set.

    The host judged is `bind_host()`, the one the broker will listen on.
    """
    host = bind_host()
    if os.environ.get("JOBD_ALLOW_NO_AUTH", "") == "1":
        if not _is_loopback_host(host):
            if _acl_disabled():
                raise RuntimeError(
                    "JOBD_ALLOW_NO_AUTH=1 + JOBD_DISABLE_TAILNET_ACL=1 + non-loopback "
                    f"JOBD_HOST={host} would expose an UNAUTHENTICATED broker to the "
                    "network with no access control at all — anyone who can reach it "
                    "can run arbitrary commands on your workers. Refusing to start. "
                    "Set JOBD_API_TOKEN, drop JOBD_DISABLE_TAILNET_ACL, or bind "
                    "JOBD_HOST to 127.0.0.1."
                )
            logging.getLogger("jobd.auth").warning(
                "JOBD_ALLOW_NO_AUTH=1 with non-loopback JOBD_HOST=%s — the broker is "
                "UNAUTHENTICATED and reachable beyond localhost. Anyone who can reach "
                "it can run arbitrary commands on your workers. Set JOBD_API_TOKEN "
                "instead, or bind JOBD_HOST to 127.0.0.1 for a loopback-only broker.",
                host,
            )
        return
    if _acl_disabled() and not _is_loopback_host(host):
        logging.getLogger("jobd.auth").warning(
            "JOBD_DISABLE_TAILNET_ACL=1 with non-loopback JOBD_HOST=%s — the broker's "
            "source-IP ACL is OFF; only the bearer token gates access. Anyone who can "
            "reach the host and holds the token can run arbitrary commands on your "
            "workers. Drop JOBD_DISABLE_TAILNET_ACL or bind JOBD_HOST to 127.0.0.1.",
            host,
        )
    try:
        expected = _expected_token()
    except UnicodeEncodeError:
        raise RuntimeError(
            f"JOBD_API_TOKEN {_NOT_UTF8}: every request would be refused. "
            "Save the file holding it as UTF-8, or use an ASCII token."
        ) from None
    if not expected:
        raise RuntimeError(
            "JOBD_API_TOKEN env var is required to start the broker. "
            "Set it to a shared secret known to all clients (CLI + workers + "
            "MCP server), OR set JOBD_ALLOW_NO_AUTH=1 to opt into an "
            "unauthenticated broker (NOT recommended outside tests)."
        )
