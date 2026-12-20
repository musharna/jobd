"""`_broker_version`: the version `job fleet` reads from the broker's /health.

`fleet add` pins a new worker to it and `fleet status` measures drift against
it. Its tests reached it only through a broker that always had a version, so the
nightly run (#189) left the refusal's message unread: mutants 10-13 (the
message → `None`, `XX...XX`, `x.y.z`, upper-cased) survived.

Each test here calls it with a real `JobdClient` whose transport is
`cli_rig.Broker` (every request recorded whole, an unscripted one fails the
test), and compares the result or the refusal exactly. The last test drives a
real HTTP server on loopback, so the request really crosses a socket.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import typer

from job_cli.fleet import _broker_version
from jobd.client import BrokerUnreachable, JobdClient

from .cli_rig import Broker, Request, ok

MESSAGE = "broker /health returned no version; pass --version X.Y.Z explicitly"
HEALTH = Request("GET", "/health")


def _ask(payload, status: int = 200) -> tuple[str | BaseException, list[Request]]:
    broker = Broker(routes={("GET", "/health"): ok(payload, status)})
    with broker.client() as c:
        try:
            got: str | BaseException = _broker_version(c)
        except (typer.BadParameter, BrokerUnreachable) as e:
            got = e
    return got, broker.requests


def test_the_version_is_returned_as_given_after_one_get_of_health():
    assert _ask({"status": "ok", "version": "0.5.28"}) == ("0.5.28", [HEALTH])


def test_a_non_string_version_is_returned_as_its_str():
    assert _ask({"version": 7}) == ("7", [HEALTH])


@pytest.mark.parametrize(
    "payload",
    [{"status": "ok"}, {"version": ""}, {"version": None}, {"version": 0}, {"VERSION": "1.2.3"}],
    ids=["absent", "empty", "null", "zero", "other-key"],
)
def test_no_version_is_refused_with_this_message(payload):
    # Positive control on the same rig: a version is read.
    assert _ask({"version": "1.2.3"}) == ("1.2.3", [HEALTH])

    got, requests = _ask(payload)

    assert type(got) is typer.BadParameter
    assert got.args == (MESSAGE,)
    assert got.message == MESSAGE
    assert requests == [HEALTH]


def test_a_redirect_is_raised_not_read_as_a_version():
    """JobdClient refuses a 3xx itself (BrokerUnreachable, kind `redirect`)
    rather than handing its body on to be read as a version."""
    assert _ask({"version": "1.2.3"}, status=200) == ("1.2.3", [HEALTH])

    got, requests = _ask({"version": "6.6.6"}, status=302)

    assert type(got) is BrokerUnreachable
    assert got.kind == "redirect"
    assert str(got).startswith("HTTP 302 redirect to ")
    assert requests == [HEALTH]


# --- real execution: a broker on loopback ---------------------------------------


class _Health(BaseHTTPRequestHandler):
    replies: dict[str, bytes] = {}
    paths: list[str] = []

    def do_GET(self) -> None:  # noqa: N802 - the stdlib's name
        type(self).paths.append(self.path)
        body = type(self).replies.get(self.path)
        if body is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def loopback() -> Iterator[tuple[str, type[_Health]]]:
    handler = type("Handler", (_Health,), {"replies": {}, "paths": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", handler
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_over_a_real_socket(loopback, monkeypatch):
    url, handler = loopback
    monkeypatch.delenv("JOBD_API_TOKEN", raising=False)

    handler.replies["/health"] = json.dumps({"status": "ok", "version": "0.9.1"}).encode()
    with JobdClient(base_url=url) as c:
        assert _broker_version(c) == "0.9.1"

    handler.replies["/health"] = json.dumps({"status": "ok"}).encode()
    with JobdClient(base_url=url) as c, pytest.raises(typer.BadParameter) as excinfo:
        _broker_version(c)
    assert excinfo.value.args == (MESSAGE,)

    assert handler.paths == ["/health", "/health"]
