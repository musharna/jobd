"""`jobd.auth.TailnetACLMiddleware.dispatch`: who it passes on, what it hands on, and the
exact words of its 403.

The nightly mutation run (#189) left 8 of its 21 mutants alive:

* `call_next(request)` turned into `call_next(None)` on each of its three ways through
  (ACL off, exempt path, allowed source): mutants 1, 3 and 21. Starlette 1.3.1's own
  `call_next` ignores its argument and forwards the scope it closed over, so no request
  sent through the real stack can tell them apart; the contract that `dispatch` hands
  on the request it was given is checked here against a `call_next` that records what
  it receives.
* `host = client.host if client else ""` with the condition made always true (7), which
  dies with AttributeError on a request that has no client, and with the fallback
  `"XXXX"` (8), which only shows in the 403's wording. The TestClient always sets a
  client, so no test sent a request without one: here a raw ASGI scope with no
  `client` key goes through the real middleware stack of a FastAPI app.
* The second half of the 403's detail wrapped in `XX` or re-cased (18, 19, 20): its tests
  looked for `"not in tailnet"`, the first half. The detail is compared whole here.

Unit tests only: the app is an in-process FastAPI app with one route, called as an ASGI
callable. Nothing listens on a socket.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI, Request
from starlette.datastructures import URL

from jobd.auth import TailnetACLMiddleware, install_tailnet_acl

# The 403 detail, verbatim, for a source `host`. Spelled out rather than imported, so a
# change to the wording has to change this line too.
REFUSAL = (
    "source IP {host!r} not in tailnet (100.64.0.0/10) "
    "and not loopback; set JOBD_DISABLE_TAILNET_ACL=1 to bypass"
)


@pytest.fixture(autouse=True)
def _acl_on(monkeypatch):
    """tests/conftest.py turns the ACL off for every test; these are about it being on."""
    monkeypatch.delenv("JOBD_DISABLE_TAILNET_ACL", raising=False)


# --- the real stack: a FastAPI app, called as ASGI, with or without a client --------


def _app() -> FastAPI:
    app = FastAPI()
    install_tailnet_acl(app)

    @app.get("/ping")
    def ping(request: Request):
        return {"path": request.url.path}

    return app


async def _asgi_get(app, path: str, client: tuple[str, int] | None) -> tuple[int, bytes]:
    """GET `path` through `app`'s full ASGI stack. `client=None` leaves the scope without a
    `client` key, which the ASGI spec allows (a server on a unix socket may send none) and
    for which Starlette's `request.client` is None. -> (status, body)."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"host", b"broker")],
        "server": ("broker", 8765),
    }
    if client is not None:
        scope["client"] = client
    sent: list[dict] = []
    request_sent = False

    async def receive():
        nonlocal request_sent
        if not request_sent:
            request_sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return start["status"], body


async def test_a_request_with_no_client_is_refused_with_an_empty_host_and_a_tailnet_one_passes():
    app = _app()

    status, body = await _asgi_get(app, "/ping", client=None)
    expected = REFUSAL.format(host="")
    assert (status, body) == (403, ('{"detail":"' + expected + '"}').encode())

    # Positive control, same app: a tailnet source reaches the route, which sees its path.
    assert await _asgi_get(app, "/ping", client=("100.64.0.7", 50123)) == (200, b'{"path":"/ping"}')


async def test_a_source_outside_the_tailnet_reads_the_whole_refusal_and_loopback_passes():
    app = _app()

    status, body = await _asgi_get(app, "/ping", client=("172.20.0.4", 40000))
    expected = REFUSAL.format(host="172.20.0.4")
    assert (status, body) == (403, ('{"detail":"' + expected + '"}').encode())
    assert expected == (
        "source IP '172.20.0.4' not in tailnet (100.64.0.0/10) and not loopback; "
        "set JOBD_DISABLE_TAILNET_ACL=1 to bypass"
    )

    assert await _asgi_get(app, "/ping", client=("127.0.0.1", 40001)) == (200, b'{"path":"/ping"}')


async def test_turning_the_acl_off_lets_the_refused_sources_through(monkeypatch):
    app = _app()
    assert (await _asgi_get(app, "/ping", client=None))[0] == 403

    monkeypatch.setenv("JOBD_DISABLE_TAILNET_ACL", "1")
    assert await _asgi_get(app, "/ping", client=None) == (200, b'{"path":"/ping"}')
    assert await _asgi_get(app, "/ping", client=("172.20.0.4", 1)) == (200, b'{"path":"/ping"}')


# --- the contract with call_next: the request it was given, and its answer back ------


class _Client:
    def __init__(self, host: str):
        self.host = host


class _Req:
    """The attributes `dispatch` reads: the routed path and the client."""

    def __init__(self, path: str, host: str | None):
        self.url = URL(f"http://broker{path}")
        self.scope = {"path": path}
        self.client = None if host is None else _Client(host)


class _Recorder:
    """A `call_next` that records each request it is handed and answers with a marker."""

    def __init__(self):
        self.received: list[object] = []
        self.answer = object()

    async def __call__(self, request):
        self.received.append(request)
        return self.answer


async def _dispatch(request: _Req) -> tuple[object, _Recorder]:
    nxt = _Recorder()
    out = await TailnetACLMiddleware(app=None).dispatch(request, nxt)  # type: ignore[arg-type]
    return out, nxt


@pytest.mark.parametrize(
    ("way_through", "path", "host"),
    [
        ("acl-off", "/workers", "172.20.0.4"),
        ("exempt-path", "/livez", "172.20.0.4"),
        ("exempt-path", "/metrics", "172.20.0.4"),
        ("allowed-source", "/workers", "100.64.0.7"),
        ("allowed-source", "/workers", "::1"),
    ],
)
async def test_each_way_through_hands_call_next_the_same_request_and_returns_its_answer(
    monkeypatch, way_through, path, host
):
    if way_through == "acl-off":
        monkeypatch.setenv("JOBD_DISABLE_TAILNET_ACL", "1")

    request = _Req(path, host)
    out, nxt = await _dispatch(request)
    assert nxt.received == [request]
    assert nxt.received[0] is request
    assert out is nxt.answer

    # Negative control, same test: with the ACL on, a bridge source on a real route is
    # stopped before call_next, and gets the refusal instead of the route's answer.
    monkeypatch.delenv("JOBD_DISABLE_TAILNET_ACL", raising=False)
    refused, nxt = await _dispatch(_Req("/workers", "172.20.0.4"))
    assert nxt.received == []
    assert refused.status_code == 403
    assert refused.body == ('{"detail":"' + REFUSAL.format(host="172.20.0.4") + '"}').encode()
