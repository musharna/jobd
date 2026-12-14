"""A caller without the token must be refused before the broker reads its body.

The bearer check was a FastAPI dependency, and FastAPI reads and JSON-parses a
route's request body BEFORE it runs the route's dependencies. So every route
with a body model (/submit, /heartbeat, /next-job, /events, /adopt, ...) took
the whole body from a tokenless caller into memory, parsed it, and only then
answered 401. Nothing bounds that body, so anyone who can reach the port could
make the broker hold as much memory as they cared to send.

Each test below pairs the refusal with the legitimate path through the same
app: the token still opens every route, and the probes and /metrics stay open
without one.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from jobd.app import build_app

TOKEN = "test-token-not-a-real-secret"
AUTH = (b"authorization", f"Bearer {TOKEN}".encode())
VALID_SUBMIT = {"cmd": ["true"], "cwd": "/tmp", "project": "p"}


@pytest.fixture
def authed_app(
    tmp_path, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml, monkeypatch
):
    """Both walls ON, as in production: the token, and the source-IP ACL."""
    monkeypatch.delenv("JOBD_ALLOW_NO_AUTH", raising=False)
    monkeypatch.delenv("JOBD_DISABLE_TAILNET_ACL", raising=False)
    monkeypatch.setenv("JOBD_API_TOKEN", TOKEN)
    return build_app(
        db_url=f"sqlite:///{tmp_path}/auth-body.db",
        projects_path=sample_projects_yaml,
        profiles_path=sample_profiles_yaml,
        classifier_path=sample_classifier_yaml,
        logs_path=tmp_path / "logs",
    )


def _post(app, path: str, chunks: list[bytes], headers=(), client_host="127.0.0.1"):
    """Drive one POST through the ASGI app; return (status, body, bytes the app read).

    spec_version 2.4: the server is responsible for disconnects, so Starlette
    never calls `receive` on its own to listen for one. Every body byte counted
    here was asked for by the app itself.
    """
    pending = list(chunks)
    pulled = 0
    sent: list[dict] = []

    async def receive():
        nonlocal pulled
        if not pending:
            return {"type": "http.disconnect"}
        chunk = pending.pop(0)
        pulled += len(chunk)
        return {"type": "http.request", "body": chunk, "more_body": bool(pending)}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), *headers],
        "client": (client_host, 40000),
        "server": ("127.0.0.1", 8765),
    }
    asyncio.run(app(scope, receive, send))
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, body, pulled


def _big_json_body(mib: int) -> list[bytes]:
    """A syntactically valid JSON array, `mib` MiB long, in 1 MiB chunks."""
    piece = b"0," * (512 * 1024)
    return [b"[" + piece, *([piece] * (mib - 1)), b"0]"]


@pytest.mark.parametrize("path", ["/submit", "/heartbeat", "/next-job", "/events", "/adopt"])
@pytest.mark.parametrize(
    "auth_header",
    [(), ((b"authorization", b"Bearer wrong-token"),)],
    ids=["no-token", "wrong-token"],
)
def test_a_refused_caller_s_body_is_never_read(authed_app, path, auth_header):
    status, body, pulled = _post(authed_app, path, _big_json_body(16), headers=auth_header)

    assert status == 401, body
    assert pulled == 0, (
        f"{path}: the broker read {pulled} body bytes from a caller it then refused; "
        "the token must be checked before the body is read"
    )

    # Positive control, same app: the token opens the route and the body is read whole.
    payload = json.dumps(VALID_SUBMIT).encode()
    status, body, pulled = _post(authed_app, "/submit", [payload[:10], payload[10:]], [AUTH])
    assert status == 200, body
    assert pulled == len(payload)
    assert json.loads(body)["cmd"] == ["true"]


def test_the_refusal_says_what_the_dependency_used_to_say(authed_app):
    """Same status and body as before the gate moved, so clients see no change."""
    assert _post(authed_app, "/submit", [b"{}"])[:2] == (
        401,
        b'{"detail":"missing Authorization: Bearer <token> header"}',
    )
    assert _post(authed_app, "/submit", [b"{}"], [(b"authorization", b"Basic x")])[:2] == (
        401,
        b'{"detail":"Authorization header must be \'Bearer <token>\'"}',
    )
    assert _post(authed_app, "/submit", [b"{}"], [(b"authorization", b"Bearer no")])[:2] == (
        401,
        b'{"detail":"bad token"}',
    )


def test_the_source_ip_acl_still_answers_first(authed_app):
    """A non-tailnet caller with no token is told 403 by the ACL, as before: the
    token gate sits inside the ACL, not in front of it. And it reads no body."""
    status, body, pulled = _post(authed_app, "/submit", _big_json_body(2), client_host="8.8.8.8")
    assert status == 403, body
    assert pulled == 0
    status, _, _ = _post(authed_app, "/submit", [json.dumps(VALID_SUBMIT).encode()], [AUTH])
    assert status == 200


def test_the_public_probes_and_metrics_stay_public(authed_app):
    client = TestClient(authed_app)
    assert client.get("/livez").status_code == 200
    assert client.get("/readyz").status_code == 200
    assert client.get("/metrics").status_code == 200
    # ...and nothing else became public along the way.
    assert client.get("/health").status_code == 401
    assert client.get("/workers").status_code == 401
    assert client.get("/workers", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200


@contextlib.contextmanager
def _serving(app):
    """Serve `app` with real uvicorn on an ephemeral loopback port, in this process."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", proxy_headers=False))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 30
        while not server.started:
            assert thread.is_alive(), "uvicorn exited during startup"
            assert time.monotonic() < deadline, "uvicorn did not start within 30 s"
            time.sleep(0.01)
        yield port
    finally:
        server.should_exit = True
        thread.join(timeout=30)
        sock.close()


def test_a_real_server_refuses_before_the_body_is_sent(authed_app):
    """The real HTTP path. The client declares a 1 GiB body and sends one byte of
    it. A broker that reads the body before checking the token can only wait
    for the rest; one that checks first answers 401 now."""
    with _serving(authed_app) as port:
        with socket.create_connection(("127.0.0.1", port), timeout=30) as conn:
            conn.sendall(
                b"POST /submit HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\nContent-Length: 1073741824\r\n\r\n["
            )
            try:
                head = conn.recv(4096)
            except TimeoutError:
                pytest.fail(
                    "no answer in 30 s while the declared body was still unsent: "
                    "the broker is waiting to read the body of a caller with no token"
                )
        assert head.startswith(b"HTTP/1.1 401 "), head[:200]

        # Positive control through the same server: a token-holder's submit lands.
        r = httpx.post(
            f"http://127.0.0.1:{port}/submit",
            json=VALID_SUBMIT,
            headers={"Authorization": f"Bearer {TOKEN}"},
            timeout=30,
        )
        assert r.status_code == 200, r.text
        assert r.json()["state"] == "queued"
