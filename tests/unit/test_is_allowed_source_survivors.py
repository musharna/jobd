"""`jobd.auth._is_allowed_source`: a host that is not an IP address is refused.

The nightly mutation run (#189) left `x__is_allowed_source__mutmut_5` alive: the
`except ValueError: return False` turned into `return True`, so every host string that
`ipaddress.ip_address` cannot parse would pass the tailnet ACL. Its tests fed it only
strings that parse (`8.8.8.8`, `100.64.0.1`, `::1`) plus the TestClient's `testclient`,
which returns before the parse, so the branch was never taken.

`request.client.host` from uvicorn is an IP literal, but the middleware also hands this
function `""` when the ASGI scope has no client, and nothing upstream promises the
string is well formed. Each refusal below sits beside the inputs one step away that are
allowed: the same address written correctly, the exact TestClient marker, loopback.
"""

from __future__ import annotations

import pytest

from jobd.auth import _is_allowed_source

# Strings `ipaddress.ip_address` refuses with ValueError, each next to an allowed host.
NOT_AN_ADDRESS = [
    "",  # what dispatch() passes when the request has no client
    "localhost",  # a name, not an address: the ACL never resolves names
    "broker.example.com",
    "100.64.0.1:8080",  # a tailnet address with a port glued on
    "100.64.0.1 ",
    " 100.64.0.1",
    "100.64.0.01",  # a leading zero: refused by ipaddress since 3.9.5
    "100.64.1",  # inet_aton shorthand that some resolvers expand to 100.64.0.1
    "127.1",  # shorthand for 127.0.0.1
    "[::1]",  # loopback in URL brackets
    "TESTCLIENT",  # the TestClient marker matches exactly, not case-blind
    "testclient ",
]


@pytest.mark.parametrize("host", NOT_AN_ADDRESS)
def test_a_host_that_does_not_parse_as_an_address_is_refused(host):
    assert _is_allowed_source(host) is False

    # Positive control, in the same test: the hosts the ACL exists to let through.
    assert _is_allowed_source("100.64.0.1") is True
    assert _is_allowed_source("127.0.0.1") is True
    assert _is_allowed_source("::1") is True
    assert _is_allowed_source("testclient") is True


@pytest.mark.parametrize(
    ("host", "allowed"),
    [
        ("100.64.0.0", True),  # first address of 100.64.0.0/10
        ("100.127.255.255", True),  # last address of it
        ("100.63.255.255", False),  # one below
        ("100.128.0.0", False),  # one above
        ("127.255.255.254", True),  # all of 127.0.0.0/8 is loopback
        ("::ffff:100.64.0.1", False),  # an IPv6 address is never in the IPv4 tailnet range
        ("fd7a:115c:a1e0::1", False),  # Tailscale's IPv6 range is not on the list
        ("0.0.0.0", False),
    ],
)
def test_the_tailnet_and_loopback_ranges_end_exactly_where_they_should(host, allowed):
    assert _is_allowed_source(host) is allowed
