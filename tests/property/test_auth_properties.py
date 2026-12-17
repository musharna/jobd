"""Property-based tests of `jobd.auth`'s invariants.

What each property says, stated once against an independent oracle (the `ipaddress`
module, `str.strip`, the exemption list) rather than against the code's own branches:

* the source-IP ACL admits exactly loopback and 100.64.0.0/10, and nothing that does not
  parse as an address except the TestClient marker;
* the startup bind check calls loopback exactly the loopback literals and `localhost`;
* the token check accepts exactly the configured token, whitespace aside, and refuses
  everything else with a 401 (never another exception type);
* both walls decide on the path the router matches: whatever the path, a tokenless
  request or an outsider's request is passed on iff that routed path is exempt.

Deterministic (`derandomize=True`, no example database). Unit tests only: the walls run
as in-process middleware against a recording `call_next`; nothing listens on a socket.
"""

from __future__ import annotations

import asyncio
import ipaddress
import os
from unittest import mock

import pytest
from fastapi import HTTPException
from hypothesis import example, given, settings
from hypothesis import strategies as st
from starlette.requests import Request

from jobd.auth import (
    _PUBLIC_PROBE_PATHS,
    BearerTokenMiddleware,
    TailnetACLMiddleware,
    _acl_exempt,
    _check_token,
    _is_allowed_source,
    _is_loopback_host,
)

PROPS = settings(derandomize=True, database=None, deadline=None, max_examples=300)
TAILNET = ipaddress.ip_network("100.64.0.0/10")


def _parses(s: str) -> bool:
    try:
        ipaddress.ip_address(s)
    except ValueError:
        return False
    return True


# --- the source-IP ACL -----------------------------------------------------------------


@PROPS
@given(st.ip_addresses(v=4))
@example(ipaddress.IPv4Address("100.64.0.0"))
@example(ipaddress.IPv4Address("100.127.255.255"))
@example(ipaddress.IPv4Address("100.63.255.255"))
@example(ipaddress.IPv4Address("100.128.0.0"))
def test_an_ipv4_source_is_allowed_iff_loopback_or_tailnet(addr):
    assert _is_allowed_source(str(addr)) is (addr.is_loopback or addr in TAILNET)


@PROPS
@given(st.ip_addresses(v=6))
@example(ipaddress.IPv6Address("::1"))
@example(ipaddress.IPv6Address("::ffff:100.64.0.1"))
def test_an_ipv6_source_is_allowed_iff_loopback(addr):
    assert _is_allowed_source(str(addr)) is addr.is_loopback


@PROPS
@given(st.text())
@example("testclient")
@example("TESTCLIENT")
def test_a_source_that_is_not_an_address_is_refused_unless_it_is_the_testclient(host):
    if host == "testclient":
        assert _is_allowed_source(host) is True
    elif not _parses(host):
        assert _is_allowed_source(host) is False


# --- the startup bind check ------------------------------------------------------------


@PROPS
@given(st.ip_addresses())
def test_an_address_bind_is_loopback_iff_the_address_is(addr):
    assert _is_loopback_host(str(addr)) is addr.is_loopback


@PROPS
@given(st.text())
@example("")
@example("127.attacker.example")
@example(" LocalHost ")
def test_a_bind_called_loopback_is_localhost_or_a_loopback_literal(host):
    h = host.strip().lower()
    expected = h == "localhost" or (_parses(h) and ipaddress.ip_address(h).is_loopback)
    assert _is_loopback_host(host) is expected


# --- the token check -------------------------------------------------------------------

# Anything an environment variable can hold: no NUL, no lone surrogates (st.text's
# codec="utf-8" excludes those).
env_text = st.text(st.characters(codec="utf-8", exclude_characters="\x00"), min_size=1).filter(
    lambda s: s.strip()
)


def _outcome(header: str | None) -> int:
    try:
        _check_token(header)
    except HTTPException as e:
        return e.status_code
    return 200


@PROPS
@given(token=env_text, presented=st.text())
@example(token="tok", presented="tok")
@example(token="tok\n", presented=" tok ")
@example(token="tok", presented="t\xf6k")
def test_a_token_is_accepted_iff_it_matches_whitespace_aside(token, presented):
    with mock.patch.dict(os.environ, {"JOBD_API_TOKEN": token}) as e:
        e.pop("JOBD_ALLOW_NO_AUTH", None)
        got = _outcome("Bearer " + presented)
        assert got == (200 if presented.strip() == token.strip() else 401)
        # The exact configured token is always accepted: the positive control.
        assert _outcome("Bearer " + token) == 200


@PROPS
@given(token=env_text, header=st.one_of(st.none(), st.text()))
def test_a_header_without_the_bearer_scheme_is_a_401(token, header):
    with mock.patch.dict(os.environ, {"JOBD_API_TOKEN": token}) as e:
        e.pop("JOBD_ALLOW_NO_AUTH", None)
        if header is None or not header.startswith("Bearer "):
            assert _outcome(header) == 401
        assert _outcome("Bearer " + token) == 200


# --- both walls decide on the routed path ----------------------------------------------

_names = st.sampled_from(sorted(_PUBLIC_PROBE_PATHS | {"/metrics", "/metrics/", "/workers"}))
paths = st.one_of(
    st.builds(lambda a, b: a + b, _names, st.text(st.sampled_from("?#/%x.az"), max_size=6)),
    st.text(min_size=1).map(lambda s: "/" + s),
)


def _request(path: str, client: tuple[str, int]) -> Request:
    return Request(
        {
            "type": "http",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("utf-8", "surrogatepass"),
            "root_path": "",
            "query_string": b"",
            "headers": [(b"host", b"broker")],
            "server": ("broker", 8765),
            "client": client,
        }
    )


def _passed_on(middleware, request: Request) -> bool:
    passed = []

    async def call_next(req):
        passed.append(req)
        return "served"

    out = asyncio.run(middleware(app=None).dispatch(request, call_next))
    return bool(passed) and out == "served"


@PROPS
@given(paths)
@example("/livez?x")
@example("/metrics#frag")
@example("/livez")
@example("/metrics/x")
def test_both_walls_pass_on_exactly_the_exempt_routed_paths(path):
    with mock.patch.dict(os.environ, {"JOBD_API_TOKEN": "tok"}) as e:
        e.pop("JOBD_ALLOW_NO_AUTH", None)
        e.pop("JOBD_DISABLE_TAILNET_ACL", None)
        exempt = _acl_exempt(path)
        outsider = _request(path, ("203.0.113.9", 5000))
        assert _passed_on(TailnetACLMiddleware, outsider) is exempt
        assert _passed_on(BearerTokenMiddleware, outsider) is exempt


@PROPS
@given(st.text())
def test_an_exemption_is_exact_never_a_prefix_except_under_the_metrics_mount(path):
    expected = path in _PUBLIC_PROBE_PATHS or path == "/metrics" or path.startswith("/metrics/")
    assert _acl_exempt(path) is expected


@pytest.mark.parametrize("probe", sorted(_PUBLIC_PROBE_PATHS))
def test_a_probe_name_with_anything_appended_is_not_exempt(probe):
    for suffix in ("?", "#", "/", "x", "%3F", "/../workers"):
        assert _acl_exempt(probe + suffix) is False
    assert _acl_exempt(probe) is True
