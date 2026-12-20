"""Property-based tests of `jobd.client`'s main invariants.

- Every request the client sends for caller data reaches the route that data
  names: a worker host is exactly one path segment that decodes back to it.
- Every broker answer maps to exactly one outcome: a 2xx is returned, a 3xx is a
  BrokerUnreachable of kind `redirect`, a 4xx is a BrokerRefusal and a 5xx a
  BrokerServerError, each carrying the status, and a refusal's `detail` is never
  None.
- Every transport failure is a BrokerUnreachable whose `kind` is a known key and
  whose `hint` is that key's hint; classifying never raises, whatever the cause
  chain (cycles included) or message.
- `list_jobs_with_total` reports the header's count when it is an integer and
  the page's length otherwise, and never drops rows.
- `time_remaining()` is never negative and never NaN, whatever the grace
  variable holds, and it never grows as time passes.

Deterministic (`derandomize=True`, no example database) and bounded, as the
repo's other property modules are. Nothing here opens a socket: the transport is
httpx.MockTransport.
"""

from __future__ import annotations

import contextlib
import math
import os
import signal
from types import SimpleNamespace
from unittest import mock
from urllib.parse import parse_qsl, unquote

import httpx
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from jobd import client as client_mod
from jobd.client import (
    _UNREACHABLE_HINTS,
    BrokerRefusal,
    BrokerServerError,
    BrokerUnreachable,
    JobdClient,
    classify_connect_failure,
    install_preemption_handler,
    time_remaining,
)

PROPS = settings(derandomize=True, database=None, deadline=None, max_examples=150)

BASE = "http://broker.test"


def _client_on(handler) -> JobdClient:
    """A JobdClient whose transport is `handler` (httpx.MockTransport), keeping
    the client's own headers and timeouts. Not respx: respx re-raises a side
    effect's exception `from` its own SideEffectError, which replaces the
    `__cause__` the classifier reads."""
    c = JobdClient(base_url=BASE)
    real = c._client
    c._client = httpx.Client(
        transport=httpx.MockTransport(handler), headers=real.headers, timeout=real.timeout
    )
    real.close()
    return c


def _capture(responder):
    """A client whose every request is recorded and answered by `responder`."""
    seen: list[httpx.Request] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return responder(request)

    return _client_on(answer), seen


# --- path segments ----------------------------------------------------------


@PROPS
@given(host=st.text(min_size=1, max_size=40))
@example(host="..")
@example(host=".")
@example(host="a/../b")
@example(host="h#frag")
@example(host="h?x=1")
@example(host="%2e%2e")
def test_delete_worker_sends_the_host_as_one_segment_that_decodes_back(host):
    c, seen = _capture(lambda _r: httpx.Response(200, json={"ok": True}))
    assert c.delete_worker(host) == {"ok": True}
    (request,) = seen
    assert request.method == "DELETE"
    raw = request.url.raw_path.decode("ascii")
    assert raw.startswith("/workers/")
    segment = raw[len("/workers/") :]
    # One segment, no query or fragment, nothing a URL normaliser would remove.
    assert "/" not in segment and "?" not in segment and "#" not in segment
    assert segment not in ("", ".", "..")
    assert unquote(segment) == host


# --- status-code partition --------------------------------------------------

_JSON_SCALARS = st.one_of(
    st.none(), st.booleans(), st.integers(), st.text(max_size=20), st.floats(allow_nan=False)
)
_BODIES = st.one_of(
    st.just(b""),
    st.binary(max_size=40),
    st.builds(
        lambda d: httpx.Response(200, json=d).content,
        st.dictionaries(st.text(), _JSON_SCALARS, max_size=3),
    ),
    st.builds(lambda d: httpx.Response(200, json={"detail": d}).content, _JSON_SCALARS),
    st.builds(lambda d: httpx.Response(200, json=d).content, st.lists(_JSON_SCALARS, max_size=3)),
)


@PROPS
@given(status=st.integers(200, 599), body=_BODIES)
@example(status=404, body=b'{"detail": null}')
@example(status=422, body=b'{"detail": [{"loc": ["body"], "msg": "x"}]}')
@example(status=400, body=b"not json")
@example(status=503, body=b"\xff\xfe")
def test_every_status_maps_to_exactly_one_outcome(status, body):
    c, _ = _capture(lambda _r: httpx.Response(status, content=body))
    if status >= 500:
        with pytest.raises(BrokerServerError) as e5:
            c.get("/x")
        assert e5.value.status_code == status
        assert str(e5.value).startswith(f"broker {status}: ")
    elif status >= 400:
        with pytest.raises(BrokerRefusal) as e4:
            c.get("/x")
        assert e4.value.status_code == status
        assert str(e4.value) == f"broker {status}"
        assert e4.value.detail is not None
        parsed = _json_or(body)
        if isinstance(parsed, dict) and "detail" in parsed:
            assert e4.value.detail == (parsed["detail"] or "")
        else:
            assert e4.value.detail == httpx.Response(status, content=body).text
    elif status >= 300:
        with pytest.raises(BrokerUnreachable) as e3:
            c.get("/x")
        assert e3.value.kind == "redirect"
        assert str(e3.value).startswith(f"HTTP {status} redirect to ")
    else:
        assert c.get("/x").status_code == status


def _json_or(body: bytes):
    try:
        return httpx.Response(200, content=body).json()
    except ValueError:
        return None


# --- transport failures -----------------------------------------------------

_TRANSPORT_ERRORS = st.sampled_from(
    [
        httpx.ConnectError,
        httpx.ConnectTimeout,
        httpx.ReadTimeout,
        httpx.WriteTimeout,
        httpx.PoolTimeout,
        httpx.ReadError,
        httpx.WriteError,
        httpx.RemoteProtocolError,
        httpx.LocalProtocolError,
        httpx.ProxyError,
        httpx.UnsupportedProtocol,
        httpx.CloseError,
    ]
)
_CAUSES = st.sampled_from(
    [
        None,
        ConnectionRefusedError(111, "Connection refused"),
        TimeoutError("timed out"),
        OSError(113, "No route to host"),
        ConnectionResetError(104, "reset"),
        RuntimeError("anything"),
    ]
)


@PROPS
@given(err=_TRANSPORT_ERRORS, message=st.text(max_size=60), cause=_CAUSES, cyclic=st.booleans())
def test_every_transport_failure_is_unreachable_with_a_known_kind_and_its_hint(
    err, message, cause, cyclic
):
    exc = err(message)
    if cause is not None:
        exc.__cause__ = cause
        if cyclic:
            cause.__context__ = exc  # a cycle: the walk must still end
    kind = classify_connect_failure(exc)
    assert kind in _UNREACHABLE_HINTS

    def boom(_request):
        raise exc

    with pytest.raises(BrokerUnreachable) as caught:
        _client_on(boom).status(1)
    assert caught.value.kind == kind
    assert caught.value.hint == _UNREACHABLE_HINTS[kind]
    assert caught.value.__cause__ is exc
    assert f"(JOBD_URL={BASE})" in str(caught.value)
    if cause is not None:
        cause.__context__ = None


# --- list_jobs_with_total ---------------------------------------------------

_ROWS = st.lists(st.fixed_dictionaries({"id": st.integers(1, 10**6)}), max_size=5)
_HEADER = st.one_of(
    st.none(),
    st.integers(-5, 10**9).map(str),
    st.text(alphabet=st.characters(min_codepoint=0x20, max_codepoint=0x7E), max_size=8),
)


@PROPS
@given(rows=_ROWS, header=_HEADER, wrapped=st.booleans())
@example(rows=[{"id": 1}], header="", wrapped=False)
@example(rows=[{"id": 1}, {"id": 2}], header=" 7 ", wrapped=True)
def test_total_is_the_header_when_it_is_an_integer_and_the_page_length_otherwise(
    rows, header, wrapped
):
    headers = {} if header is None else {"X-Total-Count": header}
    payload = {"jobs": rows} if wrapped else rows
    c, _ = _capture(lambda _r: httpx.Response(200, json=payload, headers=headers))
    got_rows, total = c.list_jobs_with_total()
    assert got_rows == rows
    try:
        expected = int(header or "")
    except ValueError:
        expected = len(rows)
    assert total == expected


@PROPS
@given(
    state=st.one_of(st.none(), st.text(max_size=8)),
    project=st.one_of(st.none(), st.text(max_size=8)),
    limit=st.one_of(st.none(), st.integers(0, 10**6)),
    offset=st.integers(0, 10**6),
)
def test_list_filters_send_only_what_was_given(state, project, limit, offset):
    c, seen = _capture(lambda _r: httpx.Response(200, json=[]))
    c.list_jobs_with_total(state=state, project=project, limit=limit, offset=offset)
    (request,) = seen
    sent = dict(parse_qsl(request.url.query.decode(), keep_blank_values=True))
    expected = {}
    if state:
        expected["state_filter"] = state
    if project:
        expected["project"] = project
    if limit is not None:
        expected["limit"] = str(limit)
    if offset:
        expected["offset"] = str(offset)
    assert sent == expected


# --- time_remaining ---------------------------------------------------------


class _Exit(BaseException):
    pass


@contextlib.contextmanager
def _handler_rig(raw: str | None):
    """The handler installed in this process with JOBD_CHECKPOINT_GRACE_S=`raw`,
    `jobd.client`'s clock, os.write and os._exit replaced, and SIGTERM's
    disposition and the module state put back afterwards."""
    now = SimpleNamespace(t=500.0)
    env = {} if raw is None else {"JOBD_CHECKPOINT_GRACE_S": raw}
    fake_os = SimpleNamespace(
        environ=env,
        getpid=os.getpid,
        write=lambda _fd, data, /: len(data),
        _exit=lambda _code, /: (_ for _ in ()).throw(_Exit()),
    )
    before = signal.getsignal(signal.SIGTERM)
    with (
        mock.patch.object(
            client_mod, "_preempt_state", {"sigterm_at": None, "grace_s": None, "fn": None}
        ),
        mock.patch.object(client_mod, "os", fake_os),
        mock.patch.object(client_mod, "_time", SimpleNamespace(monotonic=lambda: now.t)),
    ):
        try:
            yield now
        finally:
            if before is not None:
                signal.signal(signal.SIGTERM, before)


_GRACE_RAW = st.one_of(
    st.none(),
    st.floats(allow_nan=True, allow_infinity=True).map(repr),
    st.integers(-(10**6), 10**6).map(str),
    st.sampled_from(["", "nan", "-nan", "NaN", "inf", "-inf", "1e309", "-1e309", " 30 ", "x"]),
    st.text(max_size=6),
)


@PROPS
@given(raw=_GRACE_RAW, steps=st.lists(st.floats(0, 1e6), max_size=4))
def test_time_remaining_is_never_negative_nor_nan_and_never_grows(raw, steps):
    with _handler_rig(raw) as now:
        readings: list[float] = []

        def checkpoint(remaining):
            readings.append(remaining)
            for step in steps:
                now.t += step
                readings.append(time_remaining())

        install_preemption_handler(checkpoint)
        before = time_remaining()
        with pytest.raises(_Exit):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    assert readings[0] == before
    for value in readings:
        assert not math.isnan(value)
        assert value >= 0.0
    assert all(a >= b for a, b in zip(readings, readings[1:], strict=False))
