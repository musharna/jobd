"""Exact refusals of `jobd.auth._check_token`, the bearer-token check behind every route.

Its tests checked a status code, or one word of a detail (`"missing" in detail.lower()`),
and none ran with `JOBD_API_TOKEN` unset or sent a header that is not `Bearer ...`, so the
nightly mutation run left 25 of its 59 mutants alive (#189): the status and the wording of
the 401 a non-Bearer header gets, the wording of the other three refusals, and the default
the token is read with could each change unnoticed. (Reading the unset variable with no
default died with an AttributeError instead of the 500, and a default of "XXXX" let
`Bearer XXXX` in.)

Every outcome below is compared whole: `None` for a header that is accepted, else the
`(status_code, detail)` it is refused with. A test of a refusal also shows, in the same
test, the header that is accepted, so a function that refuses everything cannot pass; a
test of what is accepted also names a header that is still refused, so one that accepts
everything cannot.

Two of the 25 mutants are equivalent and no test can kill them: `.encode("UTF-8")` for
`.encode("utf-8")`, on either side of the comparison. Python looks a codec up by its
normalized name, so the bytes, and everything after them, are the same.
"""

from __future__ import annotations

import hmac

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from jobd.app import build_app
from jobd.auth import _check_token

TOKEN = "Tok3n-for-the-unit-tests"
TOKEN_BYTES = b"Tok3n-for-the-unit-tests"
RIGHT = f"Bearer {TOKEN}"

# What a caller reads for each of the four refusals: (status code, detail).
UNSET = (500, "JOBD_API_TOKEN unset on broker; refusing all requests")
MISSING = (401, "missing Authorization: Bearer <token> header")
NOT_BEARER = (401, "Authorization header must be 'Bearer <token>'")
BAD_TOKEN = (401, "bad token")


@pytest.fixture(autouse=True)
def _auth_on_with_a_token(monkeypatch):
    """tests/conftest.py opens the broker for every test; these are about it being shut."""
    monkeypatch.delenv("JOBD_ALLOW_NO_AUTH", raising=False)
    monkeypatch.setenv("JOBD_API_TOKEN", TOKEN)


def _outcome(authorization):
    """`None` if `_check_token` accepts `authorization`, else the `(status_code, detail)` it
    refuses with.

    `HTTPException` by name: any other exception (an AttributeError from reading an unset
    variable, a TypeError from a bad call) escapes and fails the test as itself.
    """
    try:
        _check_token(authorization)
    except HTTPException as refused:
        return refused.status_code, refused.detail
    return None


@pytest.mark.parametrize(
    ("header", "once_the_token_is_set"),
    [
        (None, MISSING),
        (RIGHT, None),
        ("Bearer XXXX", BAD_TOKEN),
        ("Bearer ", BAD_TOKEN),
        ("Basic Zm9vOmJhcg==", NOT_BEARER),
    ],
    ids=["no-header", "the-right-token", "xxxx", "empty-bearer", "not-bearer"],
)
def test_an_unset_token_refuses_every_header_with_the_500(
    monkeypatch, header, once_the_token_is_set
):
    """With no token configured nothing authenticates, and the caller is told the broker is
    at fault (500), not itself (401): the 500 comes from the environment, which the second
    half shows by setting it. `Bearer XXXX` is there because a default of "XXXX" for the
    unset variable would accept it."""
    monkeypatch.delenv("JOBD_API_TOKEN")
    assert _outcome(header) == UNSET

    monkeypatch.setenv("JOBD_API_TOKEN", TOKEN)
    assert _outcome(header) == once_the_token_is_set
    assert _outcome(RIGHT) is None


@pytest.mark.parametrize(
    "blank",
    ["", " ", "   ", "\n", " \t\r\n "],
    ids=["empty", "space", "spaces", "newline", "mixed-whitespace"],
)
def test_a_blank_token_is_refused_like_an_unset_one(monkeypatch, blank):
    """A token that is nothing but whitespace is not a token. `Bearer ` presents an empty
    one, which would equal it if the guard were not there, and an absent header is still
    answered with the broker's own fault, not the caller's."""
    monkeypatch.setenv("JOBD_API_TOKEN", blank)
    assert _outcome("Bearer ") == UNSET
    assert _outcome(None) == UNSET
    assert _outcome(RIGHT) == UNSET

    monkeypatch.setenv("JOBD_API_TOKEN", TOKEN)
    assert _outcome(RIGHT) is None
    assert _outcome("Bearer ") == BAD_TOKEN
    assert _outcome(None) == MISSING


def test_a_missing_header_is_a_401_that_says_so():
    assert _outcome(None) == MISSING
    assert _outcome(RIGHT) is None


@pytest.mark.parametrize(
    "header",
    [
        "",
        "Bearer",
        f"Bearer{TOKEN}",
        "Basic Zm9vOmJhcg==",
        f"Token {TOKEN}",
        TOKEN,
    ],
    ids=["empty", "scheme-alone", "no-space", "basic", "token-scheme", "no-scheme"],
)
def test_a_header_that_is_not_bearer_is_a_401_that_names_the_scheme(header):
    """Present, but not `Bearer <token>`: neither "missing" nor "bad token"."""
    assert _outcome(header) == NOT_BEARER
    assert _outcome(RIGHT) is None


@pytest.mark.parametrize(
    "presented",
    [
        "wrong",
        TOKEN[:-1],
        TOKEN + "x",
        TOKEN[:-1] + "X",
        TOKEN.swapcase(),
        f"{TOKEN} x",
        "",
        "t\xf6k\xe9n",
    ],
    ids=[
        "wrong",
        "prefix-of-the-token",
        "token-plus-a-character",
        "same-length-last-character-differs",
        "other-case",
        "token-then-a-word",
        "empty",
        "non-ascii",
    ],
)
def test_a_token_that_does_not_match_is_a_401_that_says_bad_token(presented):
    assert _outcome(f"Bearer {presented}") == BAD_TOKEN
    assert _outcome(RIGHT) is None


@pytest.mark.parametrize(
    "header",
    [
        RIGHT,
        f"Bearer  {TOKEN}",
        f"Bearer {TOKEN} ",
        f"Bearer \t{TOKEN}\r\n",
    ],
    ids=["exact", "two-spaces-after-the-scheme", "trailing-space", "tab-before-crlf-after"],
)
def test_whitespace_around_the_presented_token_is_ignored(header):
    """Audit 2026-07-25 S-6: the presented token is trimmed on both ends, as the configured
    one is. Only the ends: a space inside the token makes it a different token."""
    assert _outcome(header) is None
    assert _outcome("Bearer Tok3n-for-the unit-tests") == BAD_TOKEN


@pytest.mark.parametrize(
    "configured",
    [f" {TOKEN}", f"{TOKEN}\n", f"\t{TOKEN} \r\n"],
    ids=["leading-space", "trailing-newline", "tab-before-crlf-after"],
)
def test_whitespace_around_the_configured_token_is_ignored(monkeypatch, configured):
    """An .env file or a systemd Environment= line brings its own newline along."""
    monkeypatch.setenv("JOBD_API_TOKEN", configured)
    assert _outcome(RIGHT) is None
    assert _outcome("Bearer wrong") == BAD_TOKEN


def test_the_token_is_compared_with_hmac_compare_digest_on_trimmed_utf8_bytes(monkeypatch):
    """Audit 2026-07-25 S-5: both sides are encoded to bytes before the constant-time
    compare, so a header holding non-ASCII is a 401 instead of a TypeError. The spy calls
    through, so the outcomes are the real ones."""
    seen = []
    real = hmac.compare_digest

    def spy(presented, expected):
        seen.append((presented, expected))
        return real(presented, expected)

    monkeypatch.setattr(hmac, "compare_digest", spy)
    monkeypatch.setenv("JOBD_API_TOKEN", f"  {TOKEN}\n")

    assert _outcome(f"Bearer \t{TOKEN} ") is None
    assert seen == [(TOKEN_BYTES, TOKEN_BYTES)]

    seen.clear()
    assert _outcome("Bearer t\xf6k\xe9n") == BAD_TOKEN
    assert seen == [(b"t\xc3\xb6k\xc3\xa9n", TOKEN_BYTES)]


def test_each_refusal_reaches_an_http_client_as_its_status_and_json_detail(
    monkeypatch, tmp_path, sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml
):
    """The boundary, driven for real: a broker app built by `build_app`, a request through
    its ASGI stack, and what an HTTP client reads back. The detail is what `job` prints
    after `broker refused (401): `, so its wording is part of the contract."""
    app = build_app(
        db_url=f"sqlite:///{tmp_path}/auth.db",
        projects_path=sample_projects_yaml,
        profiles_path=sample_profiles_yaml,
        classifier_path=sample_classifier_yaml,
        logs_path=tmp_path / "logs",
    )
    client = TestClient(app)

    def answer(authorization):
        headers = {} if authorization is None else {"Authorization": authorization}
        r = client.get("/workers", headers=headers)
        return r.status_code, r.json()

    assert answer(None) == (MISSING[0], {"detail": MISSING[1]})
    assert answer("Basic Zm9vOmJhcg==") == (NOT_BEARER[0], {"detail": NOT_BEARER[1]})
    assert answer("Bearer wrong") == (BAD_TOKEN[0], {"detail": BAD_TOKEN[1]})

    # Positive control: the token the app was built with opens the same route.
    assert answer(RIGHT)[0] == 200

    # The variable is gone after the app was built, the case `assert_auth_configured()`
    # guards against at boot: the broker fails closed, with the right header too.
    monkeypatch.delenv("JOBD_API_TOKEN")
    assert answer(RIGHT) == (UNSET[0], {"detail": UNSET[1]})
