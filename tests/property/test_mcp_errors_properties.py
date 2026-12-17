"""Property-based invariants of jobd.mcp.errors.map_broker_refusal.

Deterministic (`derandomize=True`, no example database) and bounded. The
expected values are spelled out here, not read from the module under test,
except where a property is about the module's own tables (the deny-list).

Invariants:

* the result is exactly {kind, message, hint}, all strings, kind documented;
* message is the detail (str), "" (falsy), or the detail's JSON (anything else);
* every status the broker emits maps to a real kind, whatever the detail;
* every other status is kind="unknown" with the 120-character hint;
* resource never changes the kind, only the hint;
* a detail-specific kind needs its phrase at the START of the detail, so caller
  text the broker echoes (`invalid since=...`) cannot pick it;
* an unknown resource is refused, a known one is not.
"""

from __future__ import annotations

import json

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from jobd.client import BrokerRefusal
from jobd.mcp.errors import _DELIBERATELY_UNMAPPED, map_broker_refusal

PROPS = settings(derandomize=True, database=None, deadline=None, max_examples=200)

# The kinds src/jobd/mcp/README.md documents for broker 4xx refusals.
DOCUMENTED_KINDS = {
    "invalid_submit",
    "unknown_parent",
    "parent_failed",
    "cwd_outside_mount_roots",
    "bad_request",
    "not_found",
    "conflict",
    "auth_failed",
    "forbidden",
    "invalid_arguments",
    "unknown",
}
MAPPED_STATUSES = (400, 401, 403, 404, 409, 422)
STATUS_KIND = {
    401: "auth_failed",
    403: "forbidden",
    404: "not_found",
    409: "conflict",
    422: "invalid_arguments",
}
DETAIL_SPECIFIC = {"cwd_outside_mount_roots", "unknown_parent", "parent_failed"}
RESOURCES = ("job", "worker")

json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.text(max_size=20),
    lambda kids: (
        st.lists(kids, max_size=3) | st.dictionaries(st.text(max_size=8), kids, max_size=3)
    ),
    max_leaves=8,
)
# What JobdClient._request can put in `detail`: `r.json().get("detail", r.text)`
# or `r.text`, then `or ""` — any JSON value, or a string.
details = st.text() | json_values


def _map(status, detail, resource="job"):
    return map_broker_refusal(
        BrokerRefusal(f"broker {status}", status_code=status, detail=detail), resource=resource
    )


def _expected_message(detail) -> str:
    if not detail:
        return ""
    if isinstance(detail, str):
        return detail
    return json.dumps(detail)


@PROPS
@given(
    status=st.integers(min_value=400, max_value=499),
    detail=details,
    resource=st.sampled_from(RESOURCES),
)
@example(status=422, detail=[{"loc": ["body", "cmd"], "msg": "Field required"}], resource="job")
@example(status=400, detail="", resource="worker")
@example(status=404, detail=None, resource="worker")
def test_result_shape_and_message(status, detail, resource):
    out = _map(status, detail, resource)
    assert set(out) == {"kind", "message", "hint"}
    assert all(isinstance(v, str) for v in out.values())
    assert out["kind"] in DOCUMENTED_KINDS
    assert out["hint"]
    assert out["message"] == _expected_message(detail)


@PROPS
@given(status=st.sampled_from(MAPPED_STATUSES), detail=details, resource=st.sampled_from(RESOURCES))
def test_every_broker_status_maps_to_a_real_kind(status, detail, resource):
    kind = _map(status, detail, resource)["kind"]
    assert kind != "unknown"
    if status in STATUS_KIND:
        assert kind == STATUS_KIND[status]
    else:
        assert kind in DETAIL_SPECIFIC | {"invalid_submit", "bad_request"}


@PROPS
@given(
    status=st.integers(min_value=-1000, max_value=1000).filter(lambda s: s not in MAPPED_STATUSES),
    detail=details,
)
@example(status=413, detail="x" * 500)
@example(status=200, detail="ok")
def test_every_other_status_is_unknown_with_a_120_char_hint(status, detail):
    out = _map(status, detail)
    message = _expected_message(detail)
    assert out == {
        "kind": "unknown",
        "message": message,
        "hint": f"Unmapped broker {status}: {message[:120]}",
    }


def test_the_deny_list_names_only_statuses_that_fall_through():
    for status in _DELIBERATELY_UNMAPPED:
        assert status not in MAPPED_STATUSES
        assert _map(status, "x")["kind"] == "unknown"
    # Positive control: a mapped status does not fall through.
    assert _map(404, "x")["kind"] == "not_found"


@PROPS
@given(status=st.integers(min_value=400, max_value=499), detail=details)
def test_resource_changes_the_hint_never_the_kind(status, detail):
    job, worker = _map(status, detail, "job"), _map(status, detail, "worker")
    assert job["kind"] == worker["kind"]
    assert job["message"] == worker["message"]


@PROPS
@given(
    echoed=st.sampled_from(
        [
            "cwd x is under /mnt/c/",
            "cwd '/a' is under no mount_root of host_pin='h'",
            "cwd '/a' is under no known worker's mount_roots",
            "depends_on refers to missing job: 3",
            "depends_on parent 3 is already failed",
        ]
    ),
    before=st.text(min_size=1).filter(
        lambda s: s.strip() and not s.lower().startswith(("cwd ", "depends_on "))
    ),
    after=st.text(),
)
def test_a_specific_phrase_only_counts_at_the_start(echoed, before, after):
    """Caller text the broker echoes back cannot pick a detail-specific kind;
    the same phrase at the start of the detail does."""
    assert _map(400, before + echoed + after)["kind"] not in DETAIL_SPECIFIC
    assert _map(400, echoed + after)["kind"] in DETAIL_SPECIFIC


@PROPS
@given(n=st.integers(min_value=0, max_value=2**63 - 1), tail=st.text())
def test_depends_on_refusals_map_for_any_job_id_and_tail(n, tail):
    assert _map(400, f"depends_on refers to missing job: {n}{tail}")["kind"] == "unknown_parent"
    assert _map(400, f"depends_on parent {n} is already {tail}")["kind"] == "parent_failed"


@PROPS
@given(
    n=st.integers(min_value=0, max_value=2**63 - 1),
    state=st.sampled_from(["queued", "completed", "failed", "cancelled", "preempted"]),
)
def test_preempt_409s_get_their_own_hints_not_the_terminal_guess(n, state):
    generic = "State conflict — the job may already be terminal."
    not_preemptible = _map(
        409, f"job {n} is not preemptible (submit with --preemptible or set project default)"
    )
    wrong_state = _map(409, f"job {n} is {state} — preempt only applies to running/assigned jobs")
    assert not_preemptible["kind"] == wrong_state["kind"] == "conflict"
    assert not_preemptible["hint"] != generic
    assert wrong_state["hint"] != generic
    # Positive control: other job 409s keep the generic hint.
    assert _map(409, f"job {n} is {state}")["hint"] == generic


@PROPS
@given(resource=st.text().filter(lambda r: r not in RESOURCES))
def test_an_unknown_resource_is_refused_and_a_known_one_is_not(resource):
    for good in RESOURCES:
        assert _map(404, "no such job: 1", good)["kind"] == "not_found"
    with pytest.raises(ValueError, match=r"^unknown resource "):
        _map(404, "no such job: 1", resource)
