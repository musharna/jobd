"""Every kind `classify_connect_failure` names, on every path that names one.

The nightly mutation run (#189) left 35 of the function's 53 mutants alive, and
mutmut 3.8.1 on the function alone left the same 35 here. What reached it was
end to end (a real refused port, an unresolvable name, a server that goes quiet,
one `ConnectTimeout`, a fake broker raising `ConnectError("connection
refused")`), and each of those ends on one return, so the rest of the function
had no observer:

* `protocol` (mutants 5, 6): a `RemoteProtocolError` was raised in one test, but
  only `BrokerUnreachable` was asserted, never its `kind`.
* the cause-chain walk (mutants 7, 12-15): no test classified a TLS failure, the
  one real timeout test skips on every host whose loopback refuses, and every
  chain a test built carried the same answer in its message, so a walk over
  nothing (`_cause_chain(None)`, mutant 7) classified them all the same.
* the message fallback (mutants 21-28, 34-53): only "connection refused" ever
  got that far (the real DNS failure is answered by its `gaierror` before the
  text is read), so the three DNS phrases, the two TLS words, the two timeout
  phrases and the closing `network` were never read by any test.

Every assertion compares the kind exactly. The rows are built so that one tier
at a time holds the evidence: a cause-chain row carries a message that says
nothing, so only the chain can name the kind; a message row has no chain, so
only the text can; and the precedence tests put contradicting evidence in two
tiers at once and compare which one won.

The chain rows are built the way httpx and httpcore build a real one, in both
ways the OS error can be linked (see `_connect_error`), and the TLS test at the
end checks that layering against a real handshake failure. That test and the
`protocol` one drive `JobdClient` against a loopback socket: they are the
boundary check for the two kinds the older real tests do not produce.
"""

from __future__ import annotations

import contextlib
import errno
import socket
import ssl
import threading
from collections.abc import Callable, Iterator

import httpcore
import httpx
import pytest

from jobd.client import _UNREACHABLE_HINTS, BrokerUnreachable, JobdClient, classify_connect_failure

# A message with none of the words the text tier looks for: a row built on it can
# be named only by its type or its cause chain.
SILENT = "boom"

# The two contradicting pieces of evidence the precedence tests use. The message
# alone would be read as `refused`; the cause alone as `dns`.
SAYS_REFUSED = "[Errno 111] Connection refused"
SAYS_DNS = "[Errno -2] Name or service not known"


def _raised_from(top: Exception, cause: BaseException) -> Exception:
    """`top` as `raise top from cause` leaves it."""
    try:
        raise top from cause
    except Exception as caught:
        return caught


def _connect_error(message: str, root: BaseException, *, link: str) -> Exception:
    """httpx.ConnectError <- httpcore.ConnectError <- root, as httpx raises it.

    httpx raises its error `from` httpcore's, so that hop is always `__cause__`.
    The hop to the OS error is `__cause__` where httpcore's `map_exceptions`
    leaves it (`link="cause"`), and only `__context__` once its connection pool
    has re-raised the error `from None` (`link="context"`, which is what the
    pinned httpcore 1.0.9 shows a caller: the OS error is hidden from a
    traceback and reachable only by following `__context__`). The classifier
    must find the root either way.
    """
    try:
        try:
            raise root
        except Exception:
            if link == "cause":
                raise httpcore.ConnectError(message) from root
            raise httpcore.ConnectError(message) from None
    except httpcore.ConnectError as mapped:
        try:
            raise httpx.ConnectError(message) from mapped
        except httpx.ConnectError as outer:
            return outer


def _walk(exc: BaseException | None, depth: int = 8) -> Iterator[BaseException]:
    """The chain by `__cause__`, else `__context__`: what a test can read a real one with.

    Written out here on purpose, not imported as `jobd.client._cause_chain`: it is
    the oracle for the layering httpx raises (the TLS test asserts it), and an
    oracle that is the walker under test would follow the walker's changes
    instead of catching them."""
    while exc is not None and depth > 0:
        yield exc
        exc = exc.__cause__ or exc.__context__
        depth -= 1


LINKS = pytest.mark.parametrize("link", ["cause", "context"])


# --------------------------------------------------------------------------
# Tier 1: the exception's own type. Exact, and read before anything else.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "exc_type"),
    [
        pytest.param("timeout", httpx.ConnectTimeout, id="ConnectTimeout"),
        pytest.param("read_timeout", httpx.ReadTimeout, id="ReadTimeout"),
        pytest.param("read_timeout", httpx.WriteTimeout, id="WriteTimeout"),
        pytest.param("read_timeout", httpx.PoolTimeout, id="PoolTimeout"),
        pytest.param("protocol", httpx.RemoteProtocolError, id="RemoteProtocolError"),
        pytest.param("protocol", httpx.LocalProtocolError, id="LocalProtocolError"),
    ],
)
def test_the_type_decides_before_the_cause_or_the_message_is_read(kind, exc_type):
    """The message says `refused` and the cause says `dns`; the type wins over both."""
    contradicted = _raised_from(exc_type(SAYS_REFUSED), socket.gaierror(socket.EAI_NONAME, "x"))
    assert classify_connect_failure(contradicted) == kind

    # Positive control: the same message and cause behind a type that names no
    # kind are read by the later tiers (the chain, which outranks the message),
    # so the evidence above is really there and only the type overrode it.
    unlabelled = _raised_from(
        httpx.ConnectError(SAYS_REFUSED), socket.gaierror(socket.EAI_NONAME, "x")
    )
    assert classify_connect_failure(unlabelled) == "dns"


# --------------------------------------------------------------------------
# Tier 2: the cause chain. The message says nothing, so only the chain can answer.
# --------------------------------------------------------------------------

# (kind, factory for the exception at the end of the chain). A factory, so that
# no test inherits another's traceback.
CHAIN_ROOTS = [
    pytest.param("dns", lambda: socket.gaierror(socket.EAI_NONAME, "unknown host"), id="gaierror"),
    pytest.param(
        "refused",
        lambda: ConnectionRefusedError(errno.ECONNREFUSED, "nobody home"),
        id="ConnectionRefusedError",
    ),
    pytest.param("tls", lambda: ssl.SSLError(1, "handshake failure"), id="SSLError"),
    pytest.param(
        "tls", lambda: ssl.SSLCertVerificationError(1, "bad chain"), id="SSLCertVerificationError"
    ),
    pytest.param("tls", lambda: ssl.SSLEOFError(8, "peer hung up"), id="SSLEOFError"),
    pytest.param("timeout", lambda: TimeoutError("no answer"), id="TimeoutError"),
    # What the OS raises for ETIMEDOUT: OSError(errno, ...) is built as a TimeoutError.
    pytest.param("timeout", lambda: OSError(errno.ETIMEDOUT, "no answer"), id="ETIMEDOUT"),
]


@LINKS
@pytest.mark.parametrize(("kind", "make_root"), CHAIN_ROOTS)
def test_the_cause_chain_names_the_kind_when_the_message_cannot(kind, make_root, link):
    # The root alone: the walk starts at the exception it was handed.
    assert classify_connect_failure(make_root()) == kind
    # Behind two httpx/httpcore layers whose message is silent: only the walk can
    # find it. (That SILENT names nothing on its own is pinned once, with a positive
    # control, by test_a_message_that_names_nothing_is_network_not_a_guess.)
    assert classify_connect_failure(_connect_error(SILENT, make_root(), link=link)) == kind


@LINKS
def test_a_chain_without_one_of_the_four_errors_names_nothing(link):
    # `ConnectionResetError` is a ConnectionError, as `ConnectionRefusedError`
    # is; a chain that matched the family would call a reset "refused".
    for root in (
        ConnectionResetError(errno.ECONNRESET, "reset"),
        OSError(errno.ENETUNREACH, "unreachable"),
        RuntimeError("not a network error"),
    ):
        got = classify_connect_failure(_connect_error(SILENT, root, link=link))
        assert got == "network", f"{root!r} was read as {got!r}"

    # Positive control: the refusal beside them in the same family is named.
    refusal = ConnectionRefusedError(errno.ECONNREFUSED, "nobody home")
    assert classify_connect_failure(_connect_error(SILENT, refusal, link=link)) == "refused"


@LINKS
def test_the_cause_chain_outranks_the_message_which_is_the_last_resort(link):
    refusal = ConnectionRefusedError(errno.ECONNREFUSED, "nobody home")
    chain_says_refused = _connect_error(SAYS_DNS, refusal, link=link)
    assert classify_connect_failure(chain_says_refused) == "refused"

    # Positive control: with nothing in the chain the same message is what answers.
    assert classify_connect_failure(httpx.ConnectError(SAYS_DNS)) == "dns"


# --------------------------------------------------------------------------
# Tier 3: the message text. No chain, so only the words can answer.
# --------------------------------------------------------------------------

# (id, kind, message). Each row holds exactly one of the words its kind is
# decided by, in the case the OS or OpenSSL really prints it, so a changed or
# dropped word shows in one row only.
TEXT_ROWS = [
    ("dns-name-or-service-not-known", "dns", SAYS_DNS),
    ("dns-name-resolution", "dns", "[Errno -3] Temporary failure in name resolution"),
    ("dns-getaddrinfo", "dns", "[Errno 11001] getaddrinfo failed"),
    ("refused", "refused", SAYS_REFUSED),
    ("tls-certificate-alone", "tls", "certificate has expired"),
    ("tls-ssl-alone", "tls", "[SSL: WRONG_VERSION_NUMBER] wrong version number (_ssl.c:1035)"),
    ("timeout-timed-out-alone", "timeout", "[Errno 110] Connection timed out"),
    ("timeout-timeout-alone", "timeout", "connect timeout exceeded"),
]

# Messages that name none of the four kinds: the classifier must not guess at
# them. SILENT is first because every chain row above is built on it, so it is
# here, once, that it is shown to name nothing when no chain stands behind it;
# the rest are what the OS or the event loop really produces.
NAMELESS = [
    SILENT,
    "All connection attempts failed",
    "[Errno 101] Network is unreachable",
    "[Errno 104] Connection reset by peer",
    "",
]


@pytest.mark.parametrize(
    ("kind", "message"),
    [pytest.param(kind, message, id=row_id) for row_id, kind, message in TEXT_ROWS],
)
def test_the_message_names_the_kind_by_its_own_words_in_any_case(kind, message):
    assert classify_connect_failure(httpx.ConnectError(message)) == kind
    # The text is lower-cased first: the same words in capitals read the same.
    assert classify_connect_failure(httpx.ConnectError(message.upper())) == kind


def test_a_message_that_names_nothing_is_network_not_a_guess():
    for message in NAMELESS:
        got = classify_connect_failure(httpx.ConnectError(message))
        assert got == "network", f"{message!r} was read as {got!r}"

    # Positive control: the same exception type with a message that does name a
    # kind is answered, so the `network` above is the classifier declining.
    assert classify_connect_failure(httpx.ConnectError(SAYS_REFUSED)) == "refused"


# --------------------------------------------------------------------------
# The contract the docstring states: the answer is a key of `_UNREACHABLE_HINTS`.
# --------------------------------------------------------------------------


def test_every_kind_it_names_has_a_hint_and_every_hint_has_a_way_to_be_named():
    named = {
        classify_connect_failure(httpx.ConnectTimeout(SILENT)),
        classify_connect_failure(httpx.ReadTimeout(SILENT)),
        classify_connect_failure(httpx.RemoteProtocolError(SILENT)),
        classify_connect_failure(socket.gaierror(socket.EAI_NONAME, "x")),
        classify_connect_failure(ConnectionRefusedError()),
        classify_connect_failure(ssl.SSLError()),
        classify_connect_failure(TimeoutError()),
        classify_connect_failure(httpx.ConnectError(SILENT)),
    }
    # A kind that is not a key gets no hint at all (`_unreachable` falls back to
    # ""), and a key nothing returns is advice no one is ever given.
    assert named == set(_UNREACHABLE_HINTS)
    assert named == {"timeout", "read_timeout", "protocol", "dns", "refused", "tls", "network"}


# --------------------------------------------------------------------------
# Real execution: the boundary for the kinds the older real tests do not produce.
# --------------------------------------------------------------------------

_OK = (
    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
    b"Content-Length: 2\r\nConnection: close\r\n\r\n{}"
)
_PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")


@contextlib.contextmanager
def _serve_once(answer: Callable[[socket.socket], None]) -> Iterator[int]:
    """Listen on a loopback port and hand the first connection to `answer`.

    Yields the port. The listening socket stays open until the block ends, so
    nothing else can take the port in between."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(5.0)

    def serve() -> None:
        try:
            conn, _ = srv.accept()
        except OSError:
            return  # nobody connected before the test ended
        with conn:
            conn.settimeout(5.0)
            with contextlib.suppress(OSError):
                answer(conn)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield srv.getsockname()[1]
    finally:
        thread.join(timeout=5.0)
        srv.close()


def _hang_up_after_the_request(conn: socket.socket) -> None:
    """Read the whole request, then close without a byte of answer. Reading it all
    first makes the close a clean EOF; unread data would make it a reset."""
    seen = b""
    while b"\r\n\r\n" not in seen:
        chunk = conn.recv(65536)
        if not chunk:
            return
        seen += chunk


def _answer_whatever_arrives(conn: socket.socket) -> None:
    """Reply with a valid plain-HTTP 200 to the first bytes, whatever they are.

    To a client speaking HTTP that is an answer; to one starting a TLS handshake
    it is plaintext where a ServerHello belongs."""
    conn.recv(65536)
    conn.sendall(_OK)
    conn.shutdown(socket.SHUT_WR)
    while conn.recv(65536):  # let the client finish and close first: no reset
        pass


def test_a_server_that_hangs_up_without_answering_is_protocol(monkeypatch):
    """REAL socket: the broker crashes, or a proxy drops the request, mid-call."""
    for var in _PROXY_VARS:
        monkeypatch.delenv(var, raising=False)

    with _serve_once(_hang_up_after_the_request) as port:
        with JobdClient(base_url=f"http://127.0.0.1:{port}", timeout=(2.0, 2.0)) as client:
            with pytest.raises(BrokerUnreachable) as ei:
                client.get("/health")
    assert ei.value.kind == "protocol", f"got kind={ei.value.kind!r} for a server that hung up"
    assert isinstance(ei.value.__cause__, httpx.RemoteProtocolError)

    # Positive control, same client and loopback: a server that answers is not
    # an outage, so the failure above came from the hang-up.
    with _serve_once(_answer_whatever_arrives) as port:
        with JobdClient(base_url=f"http://127.0.0.1:{port}", timeout=(2.0, 2.0)) as client:
            assert client.get("/health").status_code == 200


def test_https_to_a_server_that_does_not_speak_tls_is_tls(monkeypatch):
    """REAL socket and OpenSSL: the wrong scheme in JOBD_URL (https:// to a plain broker)."""
    for var in _PROXY_VARS:
        monkeypatch.delenv(var, raising=False)

    with _serve_once(_answer_whatever_arrives) as port:
        with JobdClient(base_url=f"https://127.0.0.1:{port}", timeout=(2.0, 2.0)) as client:
            with pytest.raises(BrokerUnreachable) as ei:
                client.get("/health")
    assert ei.value.kind == "tls", f"got kind={ei.value.kind!r} for https to a plaintext server"

    # The chain rows above assume this layering: two httpx/httpcore layers, then
    # the OpenSSL error. If httpx stops raising it, they no longer stand for it.
    chain = [type(c) for c in _walk(ei.value.__cause__)]
    assert len(chain) == 3, f"the chain httpx raises changed: {chain}"
    assert chain[:2] == [httpx.ConnectError, httpcore.ConnectError], chain
    assert issubclass(chain[2], ssl.SSLError), chain

    # Positive control: the same server, spoken to in plain HTTP, answers.
    with _serve_once(_answer_whatever_arrives) as port:
        with JobdClient(base_url=f"http://127.0.0.1:{port}", timeout=(2.0, 2.0)) as client:
            assert client.get("/health").status_code == 200
