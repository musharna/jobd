"""What `map_broker_refusal` returns, compared whole (#189).

The nightly mutation run left 12 of its 31 mutants alive. Its tests checked a
kind and the message for details that are non-empty strings, or that "host"
appeared somewhere in a hint. So no test read the whole fallback result for a
status no rule maps (its keys, its kind, the 120-character cut in its hint),
the message for an empty or missing detail, the JSON a non-string detail (a real
FastAPI 422 list) is turned into, or the text of the unknown-resource refusal.

Every expected value below is spelled out here, not read from
`jobd.mcp.errors` (a value read from the code under test agrees with it whatever
it says). Each refusal runs beside a call that maps in the same test.
"""

from __future__ import annotations

import pytest

from jobd.client import BrokerRefusal
from jobd.mcp.errors import map_broker_refusal

BAD_REQUEST_HINT = (
    "The broker rejected the request as invalid. The message says why; fix the "
    "arguments rather than retrying them unchanged."
)
INVALID_ARGUMENTS_HINT = (
    "The broker rejected the request body as malformed — a tool argument has the "
    "wrong type or an unknown field. Re-read the tool's input schema; the message "
    "names the offending field. Retrying the same arguments will not fix it."
)
WORKER_NOT_FOUND_HINT = "No worker is registered under that host. List them with jobd_workers."


def _refusal(status: int, detail) -> BrokerRefusal:
    return BrokerRefusal(f"broker {status}", status_code=status, detail=detail)


def test_an_unknown_resource_is_refused_by_name_and_a_known_one_maps():
    # Positive control: a resource that is in RESOURCES maps.
    assert map_broker_refusal(_refusal(404, "no such worker"), resource="worker") == {
        "kind": "not_found",
        "message": "no such worker",
        "hint": WORKER_NOT_FOUND_HINT,
    }
    with pytest.raises(ValueError) as ei:
        map_broker_refusal(_refusal(404, "no such worker"), resource="host")
    assert str(ei.value) == "unknown resource 'host'; expected one of ('job', 'worker')"


@pytest.mark.parametrize("detail", ["", None])
def test_an_empty_or_missing_detail_is_an_empty_message(detail):
    """`e.detail or ""`: the message is "", never a placeholder.

    A 400 is used because its catch-all rule matches any text, so the message
    is exactly what the empty detail became.
    """
    assert map_broker_refusal(_refusal(400, "token is invalid")) == {
        "kind": "invalid_submit",
        "message": "token is invalid",
        "hint": "Broker rejected the request. Read the message for the missing/invalid field.",
    }
    assert map_broker_refusal(_refusal(400, detail)) == {
        "kind": "bad_request",
        "message": "",
        "hint": BAD_REQUEST_HINT,
    }


def test_a_non_string_detail_is_mapped_as_its_json():
    """A real FastAPI 422 carries a list of error dicts; the message is its JSON."""
    detail = [{"loc": ["body", "job_id"], "msg": "field required", "type": "missing"}]
    assert map_broker_refusal(_refusal(422, detail)) == {
        "kind": "invalid_arguments",
        "message": '[{"loc": ["body", "job_id"], "msg": "field required", "type": "missing"}]',
        "hint": INVALID_ARGUMENTS_HINT,
    }
    # The same JSON reaches the unmapped fallback, cut to 120 characters there.
    assert map_broker_refusal(_refusal(405, {"detail": "Method Not Allowed"})) == {
        "kind": "unknown",
        "message": '{"detail": "Method Not Allowed"}',
        "hint": 'Unmapped broker 405: {"detail": "Method Not Allowed"}',
    }


def test_an_unmapped_status_gets_the_whole_fallback_with_a_120_char_hint():
    # Positive control: a mapped status with the same detail gets its own kind.
    detail = "a" * 100 + "b" * 20 + "c" * 30  # 150 characters; the cut falls at 120
    assert map_broker_refusal(_refusal(400, detail)) == {
        "kind": "bad_request",
        "message": detail,
        "hint": BAD_REQUEST_HINT,
    }
    assert map_broker_refusal(_refusal(413, detail)) == {
        "kind": "unknown",
        "message": detail,
        "hint": "Unmapped broker 413: " + "a" * 100 + "b" * 20,
    }


def test_a_short_unmapped_detail_is_kept_whole_in_the_hint():
    assert map_broker_refusal(_refusal(429, "slow down")) == {
        "kind": "unknown",
        "message": "slow down",
        "hint": "Unmapped broker 429: slow down",
    }
