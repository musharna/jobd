"""Every function of `jobd.client`, read back exactly.

The nightly mutation run (#189) listed survivors in `JobdClient.events`,
`JobdClient.list_jobs` and `_cause_chain`; mutmut 3.8.1 run here over the whole
module found more (the per-function counts are in the PR). The tests that reached
the client asserted one field of a reply, or that "some" refusal was raised, so a
request sent with the wrong parameters, an error carrying the wrong status, a
default changed by one or a status boundary moved by one went unobserved.

Every request here is captured whole (method, path, query, body) and compared
with `==`; every error is compared by type, message and every attribute; every
boundary is hit exactly and passed by one step. Each refusal sits in the same test
as an input the same function accepts.

The broker is a respx route for the unit tests. The last section drives a real
`JobdClient` against a real HTTP server on loopback: the boundary check that the
URLs, query strings, bodies and headers the unit tests compare are what goes on
the wire.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
import respx

import jobd.client as client_mod
from jobd.client import (
    _UNREACHABLE_HINTS,
    BrokerRefusal,
    BrokerServerError,
    BrokerUnreachable,
    JobdClient,
    _cause_chain,
)

URL = "http://broker.test"


class Broker:
    """A respx route on `URL` that records each request and answers with `reply`."""

    def __init__(self, router: respx.MockRouter) -> None:
        self.reply = httpx.Response(200, json={"ok": True})
        self.requests: list[httpx.Request] = []
        router.route(host="broker.test").mock(side_effect=self._answer)

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.reply

    @property
    def last(self) -> dict:
        """The one request sent, as plain data."""
        assert len(self.requests) == 1
        r = self.requests[0]
        return {
            "method": r.method,
            "path": r.url.raw_path.decode().split("?")[0],
            "query": list(r.url.params.multi_items()),
            "body": r.content,
        }


@pytest.fixture
def broker() -> Iterator[Broker]:
    with respx.mock(assert_all_called=False) as router:
        yield Broker(router)


@pytest.fixture
def client(monkeypatch) -> Iterator[JobdClient]:
    monkeypatch.delenv("JOBD_API_TOKEN", raising=False)
    with JobdClient(URL) as c:
        yield c


def _req(method: str, path: str, *, query=(), body: bytes = b"") -> dict:
    return {"method": method, "path": path, "query": list(query), "body": body}


def _json(obj) -> bytes:
    """The body httpx sends for `json=obj`."""
    return httpx.Request("POST", URL, json=obj).content


# ---------------------------------------------------------------------------
# The three error types: what each carries, its defaults included.
# ---------------------------------------------------------------------------


def test_broker_unreachable_carries_its_message_kind_and_hint() -> None:
    bare = BrokerUnreachable("no route")
    assert (str(bare), bare.args, bare.kind, bare.hint) == (
        "no route",
        ("no route",),
        "network",
        "",
    )
    named = BrokerUnreachable("dropped", kind="timeout", hint="a firewall")
    assert (str(named), named.args, named.kind, named.hint) == (
        "dropped",
        ("dropped",),
        "timeout",
        "a firewall",
    )


def test_broker_server_error_carries_its_message_and_status() -> None:
    e = BrokerServerError("broker 503: down", status_code=503)
    assert (str(e), e.args, e.status_code) == ("broker 503: down", ("broker 503: down",), 503)


def test_broker_refusal_carries_its_message_status_and_detail() -> None:
    e = BrokerRefusal("broker 409", status_code=409, detail="job 7 is running")
    assert (str(e), e.args, e.status_code, e.detail) == (
        "broker 409",
        ("broker 409",),
        409,
        "job 7 is running",
    )


# ---------------------------------------------------------------------------
# _cause_chain: which links it follows, in what order, and where it stops.
# ---------------------------------------------------------------------------


def _linked(n: int, *, via: str) -> list[BaseException]:
    """n exceptions, each linked to the next by `__cause__` or `__context__`."""
    chain: list[BaseException] = [OSError(f"e{i}") for i in range(n)]
    for a, b in zip(chain, chain[1:], strict=False):
        setattr(a, via, b)
    return chain


@pytest.mark.parametrize("via", ["__cause__", "__context__"])
def test_the_chain_follows_either_link_in_order(via: str) -> None:
    chain = _linked(3, via=via)
    assert list(_cause_chain(chain[0])) == chain


def test_a_cause_is_followed_before_a_context() -> None:
    top, cause, context = OSError("top"), OSError("cause"), OSError("context")
    top.__cause__, top.__context__ = cause, context
    assert list(_cause_chain(top)) == [top, cause]
    # With no cause, the context is the next link.
    top.__cause__ = None
    assert list(_cause_chain(top)) == [top, context]


def test_the_walk_stops_at_eight_links_by_default_and_at_the_depth_given() -> None:
    chain = _linked(10, via="__cause__")
    assert list(_cause_chain(chain[0])) == chain[:8]
    assert list(_cause_chain(chain[0], depth=3)) == chain[:3]
    assert list(_cause_chain(chain[0], depth=1)) == chain[:1]
    assert list(_cause_chain(chain[0], depth=0)) == []
    # A chain shorter than the depth is walked to its end.
    assert list(_cause_chain(chain[7])) == chain[7:]


def test_a_cycle_is_walked_once() -> None:
    a, b = OSError("a"), OSError("b")
    a.__context__, b.__context__ = b, a
    assert list(_cause_chain(a)) == [a, b]
    # A self-loop yields the one exception.
    c = OSError("c")
    c.__cause__ = c
    assert list(_cause_chain(c)) == [c]


# ---------------------------------------------------------------------------
# JobdClient.__init__: the URL it resolves, the token, the header, the timeouts.
# ---------------------------------------------------------------------------


def _timeouts(c: JobdClient) -> tuple:
    t = c._client.timeout
    return (t.connect, t.read, t.write, t.pool)


def test_the_url_given_wins_over_jobd_url_and_loses_its_trailing_slashes(monkeypatch) -> None:
    monkeypatch.setenv("JOBD_URL", "http://from-env.example:1")
    with JobdClient("http://given.example:2//") as c:
        assert c.base_url == "http://given.example:2"
    # Only slashes go: a URL ending in another character keeps it.
    with JobdClient("http://BOX/") as c:
        assert c.base_url == "http://BOX"


def test_jobd_url_is_read_when_no_url_is_given(monkeypatch) -> None:
    monkeypatch.setenv("JOBD_URL", "http://from-env.example:1/")
    with JobdClient() as c:
        assert c.base_url == "http://from-env.example:1"
    # An empty url argument reads the environment too.
    with JobdClient("") as c:
        assert c.base_url == "http://from-env.example:1"


def test_with_neither_the_client_dials_the_local_default(monkeypatch) -> None:
    monkeypatch.delenv("JOBD_URL", raising=False)
    with JobdClient() as c:
        assert c.base_url == "http://127.0.0.1:8765"
    monkeypatch.setenv("JOBD_URL", "")
    with JobdClient() as c:
        assert c.base_url == "http://127.0.0.1:8765"


def test_the_token_is_stripped_and_sent_as_a_bearer_header(monkeypatch) -> None:
    monkeypatch.setenv("JOBD_API_TOKEN", "  s3cret\n")
    with JobdClient(URL) as c:
        assert c.token == "s3cret"
        assert c._client.headers.get("Authorization") == "Bearer s3cret"


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_no_token_means_no_header_and_an_empty_token(monkeypatch, raw) -> None:
    if raw is None:
        monkeypatch.delenv("JOBD_API_TOKEN", raising=False)
    else:
        monkeypatch.setenv("JOBD_API_TOKEN", raw)
    with JobdClient(URL) as c:
        assert c.token == ""
        assert "Authorization" not in c._client.headers
    # Positive control: a real token in the same environment is sent.
    monkeypatch.setenv("JOBD_API_TOKEN", "tok")
    with JobdClient(URL) as c:
        assert c._client.headers.get("Authorization") == "Bearer tok"


def test_the_default_timeouts_are_five_to_connect_and_thirty_for_the_rest(client) -> None:
    assert _timeouts(client) == (5.0, 30.0, 30.0, 30.0)


def test_a_timeout_pair_sets_connect_then_the_other_three() -> None:
    with JobdClient(URL, timeout=(1.5, 7.25)) as c:
        assert _timeouts(c) == (1.5, 7.25, 7.25, 7.25)


def test_exit_closes_the_http_client(client) -> None:
    assert client._client.is_closed is False
    client.__exit__(None, None, None)
    assert client._client.is_closed is True
    with JobdClient(URL) as c:
        assert c.__enter__() is c


# ---------------------------------------------------------------------------
# _request: what it sends, and which status becomes which error.
# ---------------------------------------------------------------------------


def test_a_request_goes_to_the_base_url_plus_path_with_its_arguments(broker, client) -> None:
    r = client._request("PUT", "/a/b", params={"k": "v"}, json={"x": 1})
    assert type(r) is httpx.Response
    assert r.json() == {"ok": True}
    assert broker.last == _req("PUT", "/a/b", query=[("k", "v")], body=_json({"x": 1}))
    assert str(broker.requests[0].url) == "http://broker.test/a/b?k=v"


@pytest.mark.parametrize("status", [200, 204, 299, 600])
def test_a_status_outside_300_to_599_is_returned(broker, client, status) -> None:
    broker.reply = httpx.Response(status, text="body")
    r = client._request("GET", "/x")
    assert (r.status_code, r.text) == (status, "body")


_REDIRECT_HINT = (
    "JOBD_URL answered with a redirect, so something there (typically a proxy sending "
    "http to https) says the broker is at another address. jobd does not follow "
    "redirects; set JOBD_URL to the scheme, host and port of the redirect target"
)


@pytest.mark.parametrize("status", [300, 301, 307, 399])
def test_a_3xx_is_unreachable_naming_the_redirect_target(broker, client, status) -> None:
    """A redirect used to be returned as a success, and its HTML body reached
    r.json(): every caller tracebacked on JSONDecodeError."""
    broker.reply = httpx.Response(
        status, headers={"location": "https://b.test/x"}, text="<html>moved</html>"
    )
    with pytest.raises(BrokerUnreachable) as e:
        client._request("GET", "/x")
    assert type(e.value) is BrokerUnreachable
    assert (str(e.value), e.value.kind, e.value.hint) == (
        f"HTTP {status} redirect to https://b.test/x (JOBD_URL={URL})",
        "redirect",
        _REDIRECT_HINT,
    )
    # With no Location, the message says so rather than naming nothing.
    broker.reply = httpx.Response(status)
    with pytest.raises(BrokerUnreachable) as e:
        client._request("GET", "/x")
    assert str(e.value) == f"HTTP {status} redirect to (no Location) (JOBD_URL={URL})"
    # Positive control: the same request answered 200 returns.
    broker.reply = httpx.Response(200, json=[])
    assert client._request("GET", "/x").json() == []


@pytest.mark.parametrize("status", [500, 503, 599])
def test_a_5xx_is_a_server_error_quoting_500_characters_of_the_body(broker, client, status) -> None:
    broker.reply = httpx.Response(status, text="a" * 500 + "TAIL")
    with pytest.raises(BrokerServerError) as e:
        client._request("GET", "/x")
    assert type(e.value) is BrokerServerError
    assert str(e.value) == f"broker {status}: " + "a" * 500
    assert e.value.status_code == status
    # Positive control: the same request answered 200 returns.
    broker.reply = httpx.Response(200, text="fine")
    assert client._request("GET", "/x").text == "fine"


@pytest.mark.parametrize("status", [400, 404, 499])
def test_a_4xx_is_a_refusal_carrying_the_detail_field(broker, client, status) -> None:
    broker.reply = httpx.Response(status, json={"detail": "no such job", "other": 1})
    with pytest.raises(BrokerRefusal) as e:
        client._request("GET", "/x")
    assert type(e.value) is BrokerRefusal
    assert (str(e.value), e.value.status_code, e.value.detail) == (
        f"broker {status}",
        status,
        "no such job",
    )
    broker.reply = httpx.Response(200, json={"detail": "not an error"})
    assert client._request("GET", "/x").json() == {"detail": "not an error"}


@pytest.mark.parametrize(
    ("reply", "detail"),
    [
        # JSON with no `detail`: the whole body text.
        (httpx.Response(422, json={"error": "bad"}), '{"error":"bad"}'),
        # Not JSON: the body text.
        (httpx.Response(422, text="plain refusal"), "plain refusal"),
        # JSON that is not an object (no .get): the body text.
        (httpx.Response(422, json=["a", "b"]), '["a","b"]'),
        # A null or empty detail, and an empty body: "" rather than None.
        (httpx.Response(422, json={"detail": None}), ""),
        (httpx.Response(422, json={"detail": ""}), ""),
        (httpx.Response(422), ""),
    ],
)
def test_a_refusal_without_a_usable_detail_falls_back_to_the_body(
    broker, client, reply, detail
) -> None:
    broker.reply = reply
    with pytest.raises(BrokerRefusal) as e:
        client._request("GET", "/x")
    assert (str(e.value), e.value.status_code, e.value.detail) == ("broker 422", 422, detail)


def test_a_transport_failure_is_unreachable_raised_from_the_httpx_error(client) -> None:
    err = httpx.ConnectError("[Errno 111] Connection refused")
    with respx.mock(assert_all_called=False) as router:
        router.route(host="broker.test", path="/down").mock(side_effect=err)
        router.route(host="broker.test", path="/up").mock(return_value=httpx.Response(200))
        with pytest.raises(BrokerUnreachable) as e:
            client._request("GET", "/down")
        assert e.value.__cause__ is err
        assert (str(e.value), e.value.kind, e.value.hint) == (
            "ConnectError: [Errno 111] Connection refused (JOBD_URL=http://broker.test)",
            "refused",
            _UNREACHABLE_HINTS["refused"],
        )
        assert client._request("GET", "/up").status_code == 200


# ---------------------------------------------------------------------------
# _unreachable: the message names the error type, its text and the URL.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("err", "kind"),
    [
        (httpx.ConnectTimeout("timed out"), "timeout"),
        (httpx.ReadTimeout("read"), "read_timeout"),
        (httpx.RemoteProtocolError("closed"), "protocol"),
        (httpx.ConnectError("odd"), "network"),
    ],
)
def test_unreachable_names_the_error_the_url_and_the_hint_for_its_kind(client, err, kind) -> None:
    e = client._unreachable(err)
    assert type(e) is BrokerUnreachable
    assert str(e) == f"{type(err).__name__}: {err} (JOBD_URL=http://broker.test)"
    assert (e.kind, e.hint) == (kind, _UNREACHABLE_HINTS[kind])


def test_a_kind_with_no_hint_gets_an_empty_hint(client, monkeypatch) -> None:
    monkeypatch.setattr(client_mod, "classify_connect_failure", lambda _e: "unlisted")
    e = client._unreachable(httpx.ConnectError("x"))
    assert (e.kind, e.hint) == ("unlisted", "")
    # A listed kind still gets its hint.
    monkeypatch.setattr(client_mod, "classify_connect_failure", lambda _e: "dns")
    assert client._unreachable(httpx.ConnectError("x")).hint == _UNREACHABLE_HINTS["dns"]


# ---------------------------------------------------------------------------
# The one-call endpoints: each sends exactly one request and returns its JSON.
# ---------------------------------------------------------------------------

REPLY = {"job_id": 7, "state": "queued"}


@pytest.mark.parametrize(
    ("call", "sent"),
    [
        (
            lambda c: c.submit({"command": "x"}),
            _req("POST", "/submit", body=_json({"command": "x"})),
        ),
        (lambda c: c.adopt({"pid": 12}), _req("POST", "/adopt", body=_json({"pid": 12}))),
        (lambda c: c.status(7), _req("GET", "/jobs/7")),
        (lambda c: c.preempt(7), _req("POST", "/jobs/7/preempt")),
        (lambda c: c.checkpoint_complete(7), _req("POST", "/jobs/7/checkpoint-complete")),
        (lambda c: c.workers(), _req("GET", "/workers")),
    ],
    ids=["submit", "adopt", "status", "preempt", "checkpoint_complete", "workers"],
)
def test_each_endpoint_sends_its_request_and_returns_the_reply(broker, client, call, sent) -> None:
    broker.reply = httpx.Response(200, json=REPLY)
    assert call(client) == REPLY
    assert broker.last == sent


def test_cancel_sends_the_reason_only_when_there_is_one(broker, client) -> None:
    broker.reply = httpx.Response(200, json=REPLY)
    assert client.cancel(7, reason="superseded") == REPLY
    assert broker.last == _req("POST", "/jobs/7/cancel", body=_json({"reason": "superseded"}))
    for reason in (None, ""):
        broker.requests.clear()
        assert client.cancel(7, reason=reason) == REPLY
        assert broker.last == _req("POST", "/jobs/7/cancel")
    broker.requests.clear()
    assert client.cancel(7) == REPLY
    assert broker.last == _req("POST", "/jobs/7/cancel")


def test_logs_asks_for_8192_bytes_unless_told(broker, client) -> None:
    broker.reply = httpx.Response(200, json={"tail": "hi"})
    assert client.logs(7) == {"tail": "hi"}
    assert broker.last == _req("GET", "/jobs/7/output", query=[("tail", "8192")])
    broker.requests.clear()
    assert client.logs(7, tail_bytes=10) == {"tail": "hi"}
    assert broker.last == _req("GET", "/jobs/7/output", query=[("tail", "10")])


def test_delete_worker_encodes_every_reserved_character_of_the_host(broker, client) -> None:
    broker.reply = httpx.Response(200, json={"deleted": "x"})
    assert client.delete_worker("a/b#c?d e") == {"deleted": "x"}
    assert broker.last == _req("DELETE", "/workers/a%2Fb%23c%3Fd%20e")
    broker.requests.clear()
    client.delete_worker("plain-host")
    assert broker.last == _req("DELETE", "/workers/plain-host")


# ---------------------------------------------------------------------------
# get / post / delete: passthroughs that return the response itself.
# ---------------------------------------------------------------------------


def test_get_passes_its_params_and_returns_the_response(broker, client) -> None:
    r = client.get("/p", params={"a": "1"})
    assert (type(r), r.json()) == (httpx.Response, {"ok": True})
    assert broker.last == _req("GET", "/p", query=[("a", "1")])
    broker.requests.clear()
    client.get("/p")
    assert broker.last == _req("GET", "/p")


def test_post_passes_its_body_and_params_and_returns_the_response(broker, client) -> None:
    r = client.post("/p", json={"b": 2}, params={"a": "1"})
    assert (type(r), r.json()) == (httpx.Response, {"ok": True})
    assert broker.last == _req("POST", "/p", query=[("a", "1")], body=_json({"b": 2}))
    broker.requests.clear()
    client.post("/p")
    assert broker.last == _req("POST", "/p")


def test_delete_sends_a_delete_and_returns_the_response(broker, client) -> None:
    r = client.delete("/p/1")
    assert (type(r), r.json()) == (httpx.Response, {"ok": True})
    assert broker.last == _req("DELETE", "/p/1")


def test_the_passthroughs_translate_errors_like_every_other_call(broker, client) -> None:
    broker.reply = httpx.Response(409, json={"detail": "busy"})
    for call in (lambda: client.get("/p"), lambda: client.post("/p"), lambda: client.delete("/p")):
        with pytest.raises(BrokerRefusal) as e:
            call()
        assert (e.value.status_code, e.value.detail) == (409, "busy")
    broker.reply = httpx.Response(200, json={})
    assert client.get("/p").status_code == 200


# ---------------------------------------------------------------------------
# list_jobs: each filter is sent under its own name, and only when it is set.
# ---------------------------------------------------------------------------


def test_list_jobs_with_no_filter_sends_no_params(broker, client) -> None:
    broker.reply = httpx.Response(200, json={"jobs": [], "counts": {}})
    assert client.list_jobs() == {"jobs": [], "counts": {}}
    assert broker.last == _req("GET", "/jobs")


def test_list_jobs_sends_every_filter_it_is_given(broker, client) -> None:
    broker.reply = httpx.Response(200, json={"jobs": [1]})
    assert client.list_jobs(state="queued", project="p", limit=5) == {"jobs": [1]}
    assert broker.last == _req(
        "GET", "/jobs", query=[("state_filter", "queued"), ("project", "p"), ("limit", "5")]
    )


def test_list_jobs_skips_empty_filters_but_sends_a_zero_limit(broker, client) -> None:
    client.list_jobs(state="", project="", limit=0)
    assert broker.last == _req("GET", "/jobs", query=[("limit", "0")])


# ---------------------------------------------------------------------------
# list_jobs_with_total: the page, and the size of the whole filtered set.
# ---------------------------------------------------------------------------


def test_with_total_sends_every_filter_and_the_offset(broker, client) -> None:
    broker.reply = httpx.Response(200, json=[{"job_id": 1}], headers={"X-Total-Count": "40"})
    assert client.list_jobs_with_total(state="done", project="p", limit=1, offset=3) == (
        [{"job_id": 1}],
        40,
    )
    assert broker.last == _req(
        "GET",
        "/jobs",
        query=[("state_filter", "done"), ("project", "p"), ("limit", "1"), ("offset", "3")],
    )


def test_with_total_sends_no_param_for_an_unset_or_empty_filter(broker, client) -> None:
    broker.reply = httpx.Response(200, json=[], headers={"X-Total-Count": "0"})
    assert client.list_jobs_with_total() == ([], 0)
    assert broker.last == _req("GET", "/jobs")
    broker.requests.clear()
    assert client.list_jobs_with_total(state="", project="", limit=0, offset=0) == ([], 0)
    assert broker.last == _req("GET", "/jobs", query=[("limit", "0")])


def test_with_total_reads_the_rows_of_an_object_reply(broker, client) -> None:
    broker.reply = httpx.Response(
        200, json={"jobs": [{"job_id": 2}]}, headers={"X-Total-Count": "9"}
    )
    assert client.list_jobs_with_total() == ([{"job_id": 2}], 9)
    # An object with no `jobs` is an empty page.
    broker.reply = httpx.Response(200, json={"counts": {}}, headers={"X-Total-Count": "0"})
    assert client.list_jobs_with_total() == ([], 0)


@pytest.mark.parametrize("header", [None, "", "many"])
def test_with_total_counts_the_page_when_the_header_is_missing_or_bad(
    broker, client, header
) -> None:
    headers = {} if header is None else {"X-Total-Count": header}
    broker.reply = httpx.Response(200, json=[{"a": 1}, {"b": 2}, {"c": 3}], headers=headers)
    assert client.list_jobs_with_total() == ([{"a": 1}, {"b": 2}, {"c": 3}], 3)
    # Positive control: a readable header is the total, not the page size.
    broker.reply = httpx.Response(200, json=[{"a": 1}], headers={"X-Total-Count": "12"})
    assert client.list_jobs_with_total() == ([{"a": 1}], 12)


# ---------------------------------------------------------------------------
# events: the limit always, every other filter when it is not None.
# ---------------------------------------------------------------------------


def test_events_sends_a_limit_of_200_and_wraps_the_reply(broker, client) -> None:
    broker.reply = httpx.Response(200, json=[{"event": "submitted"}])
    assert client.events() == {"events": [{"event": "submitted"}]}
    assert broker.last == _req("GET", "/events", query=[("limit", "200")])


def test_events_sends_every_filter_under_its_own_name(broker, client) -> None:
    broker.reply = httpx.Response(200, json=[])
    assert client.events(
        since="1h", project="p", event="started", job_id=7, source="mcp", limit=5
    ) == {"events": []}
    assert broker.last == _req(
        "GET",
        "/events",
        query=[
            ("limit", "5"),
            ("since", "1h"),
            ("project", "p"),
            ("event", "started"),
            ("job_id", "7"),
            ("source", "mcp"),
        ],
    )


def test_events_sends_an_empty_or_zero_filter_and_skips_only_none(broker, client) -> None:
    broker.reply = httpx.Response(200, json=[])
    client.events(since="", project="", event="", job_id=0, source="", limit=0)
    assert broker.last == _req(
        "GET",
        "/events",
        query=[
            ("limit", "0"),
            ("since", ""),
            ("project", ""),
            ("event", ""),
            ("job_id", "0"),
            ("source", ""),
        ],
    )
    # One filter set among Nones: only it is sent.
    broker.requests.clear()
    client.events(event="cancelled")
    assert broker.last == _req("GET", "/events", query=[("limit", "200"), ("event", "cancelled")])


# ---------------------------------------------------------------------------
# time_remaining: the grace before SIGTERM, then the grace minus the elapsed.
# ---------------------------------------------------------------------------


@pytest.fixture
def preempt(monkeypatch):
    """`_preempt_state` restored after the test; the clock pinned at 100.0."""
    for k in ("sigterm_at", "grace_s", "fn"):
        monkeypatch.setitem(client_mod._preempt_state, k, None)
    clock = {"now": 100.0}

    class _Clock:
        @staticmethod
        def monotonic() -> float:
            return clock["now"]

    monkeypatch.setattr(client_mod, "_time", _Clock)
    return clock


def test_before_sigterm_the_whole_grace_remains(preempt) -> None:
    client_mod._preempt_state["grace_s"] = 90
    out = client_mod.time_remaining()
    assert (type(out), out) == (float, 90.0)


def test_with_no_grace_recorded_it_is_sixty_seconds(preempt, monkeypatch) -> None:
    monkeypatch.delenv("JOBD_CHECKPOINT_GRACE_S", raising=False)
    out = client_mod.time_remaining()
    assert (type(out), out) == (float, 60.0)
    # After SIGTERM the 60 s decays too.
    client_mod._preempt_state["sigterm_at"] = 99.5
    assert client_mod.time_remaining() == 59.5


@pytest.mark.parametrize(
    ("raw", "grace"), [("12", 12.0), ("0.5", 0.5), ("", 60.0), ("soon", 60.0), ("nan", 60.0)]
)
def test_before_install_the_grace_is_read_from_the_environment(
    preempt, monkeypatch, raw, grace
) -> None:
    """It returned a hard-coded 60.0 until install_preemption_handler ran,
    whatever the worker set JOBD_CHECKPOINT_GRACE_S to."""
    monkeypatch.setenv("JOBD_CHECKPOINT_GRACE_S", raw)
    out = client_mod.time_remaining()
    assert (type(out), out) == (float, grace)
    # A grace recorded by an install wins over the environment.
    client_mod._preempt_state["grace_s"] = 30.0
    assert client_mod.time_remaining() == 30.0


def test_after_sigterm_the_elapsed_time_is_taken_off(preempt) -> None:
    client_mod._preempt_state.update(grace_s=30.0, sigterm_at=92.5)
    assert client_mod.time_remaining() == 22.5
    # A grace stored as an int, and a stamp as an int, are read as floats.
    client_mod._preempt_state.update(grace_s=30, sigterm_at=90)
    out = client_mod.time_remaining()
    assert (type(out), out) == (float, 20.0)


def test_it_floors_at_zero_and_reaches_zero_exactly_at_the_grace(preempt) -> None:
    client_mod._preempt_state.update(grace_s=30.0, sigterm_at=70.0)
    assert client_mod.time_remaining() == 0.0
    client_mod._preempt_state["sigterm_at"] = 50.0
    out = client_mod.time_remaining()
    assert (type(out), out) == (float, 0.0)
    # One step inside the grace is still positive.
    client_mod._preempt_state["sigterm_at"] = 70.25
    assert client_mod.time_remaining() == 0.25


# ---------------------------------------------------------------------------
# The real thing: a JobdClient against an HTTP server on loopback.
# ---------------------------------------------------------------------------


class _Recorder(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def _handle(self) -> None:
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        self.seen.append(
            {
                "method": self.command,
                "target": self.path,
                "body": body,
                "auth": self.headers.get("Authorization"),
            }
        )
        if self.path.startswith("/moved"):
            self.send_response(301)
            self.send_header("Location", "https://elsewhere.test/moved")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path.startswith("/refuse"):
            status, payload = 409, {"detail": "busy"}
        elif self.path.startswith("/fail"):
            status, payload = 503, {"detail": "down"}
        else:
            status, payload = 200, [{"job_id": 1}]
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Total-Count", "41")
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_DELETE = _handle

    def log_message(self, *_a) -> None:
        pass


@pytest.fixture
def real_broker() -> Iterator[tuple[str, list[dict]]]:
    seen: list[dict] = []
    handler = type("Recorder", (_Recorder,), {"seen": seen})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", seen
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=5)


def test_a_real_broker_sees_the_requests_the_unit_tests_compare(real_broker, monkeypatch) -> None:
    url, seen = real_broker
    monkeypatch.setenv("JOBD_API_TOKEN", " tok ")
    with JobdClient(url + "/") as c:
        assert c.list_jobs_with_total(state="queued", limit=2, offset=4) == ([{"job_id": 1}], 41)
        assert c.events(project="p q", job_id=3) == {"events": [{"job_id": 1}]}
        assert c.cancel(9, reason="r") == [{"job_id": 1}]
        assert c.delete_worker("h/1#x") == [{"job_id": 1}]
        with pytest.raises(BrokerRefusal) as refused:
            c.get("/refuse")
        with pytest.raises(BrokerServerError) as failed:
            c.post("/fail", json={"a": 1})
    assert (refused.value.status_code, refused.value.detail) == (409, "busy")
    assert (failed.value.status_code, str(failed.value)) == (503, 'broker 503: {"detail": "down"}')
    assert seen == [
        {
            "method": "GET",
            "target": "/jobs?state_filter=queued&limit=2&offset=4",
            "body": b"",
            "auth": "Bearer tok",
        },
        {
            "method": "GET",
            "target": "/events?limit=200&project=p+q&job_id=3",
            "body": b"",
            "auth": "Bearer tok",
        },
        {
            "method": "POST",
            "target": "/jobs/9/cancel",
            "body": _json({"reason": "r"}),
            "auth": "Bearer tok",
        },
        {"method": "DELETE", "target": "/workers/h%2F1%23x", "body": b"", "auth": "Bearer tok"},
        {"method": "GET", "target": "/refuse", "body": b"", "auth": "Bearer tok"},
        {"method": "POST", "target": "/fail", "body": _json({"a": 1}), "auth": "Bearer tok"},
    ]


def test_a_real_redirect_is_unreachable_and_not_followed(real_broker, monkeypatch) -> None:
    url, seen = real_broker
    monkeypatch.delenv("JOBD_API_TOKEN", raising=False)
    with JobdClient(url) as c:
        with pytest.raises(BrokerUnreachable) as e:
            c.post("/moved", json={"a": 1})
        # Positive control: the same server's 200 is returned.
        assert c.get("/ok").json() == [{"job_id": 1}]
    assert (str(e.value), e.value.kind) == (
        f"HTTP 301 redirect to https://elsewhere.test/moved (JOBD_URL={url})",
        "redirect",
    )
    # One request each: the redirect was not followed (or resent as a GET).
    assert [(s["method"], s["target"]) for s in seen] == [("POST", "/moved"), ("GET", "/ok")]
