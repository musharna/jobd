"""map_broker_refusal reads the broker's detail, and the detail ECHOES caller text.

Review 2026-12-15 of jobd/mcp/errors.py found three ways the mapper told an
agent the wrong thing about a refusal the real broker emits:

1. The cwd and depends_on rules were unanchored `regex.search`es, so a phrase an
   agent typed into any echoed field won the match. `jobd_events since="cwd x is
   under /mnt/c/"` came back as kind=cwd_outside_mount_roots with a hint to pass
   host= to jobd_submit. The same unanchored `cwd .* is under` also scans to the
   end of the detail from every "cwd " in it, so a long echoed value made the
   mapper quadratic (a 128 KB detail took 17 s by hand-measurement, 512 KB about
   4.5 min), stalling the MCP server on one call.
2. jobd_submit with an unknown `profile` gets a 404 "unknown profile: X"; the
   404 rule's job hint sent the agent to jobd_list to look for a missing JOB id.
3. jobd_preempt on a job submitted without preemptible gets a 409 whose hint
   said "the job may already be terminal" — the job is running, and retrying
   will never work.

Every detail below comes from driving the real broker app in-process (the
`client` fixture), so a broker rewording fails here, not in production. Each
test that checks a refusal also checks the legitimate detail still maps.
"""

from __future__ import annotations

import pytest

from jobd.client import BrokerRefusal
from jobd.mcp.errors import map_broker_refusal

_SUBMIT = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a"}

JOB_NOT_FOUND_HINT = "Job id does not exist. List recent jobs with jobd_list."
JOB_CONFLICT_HINT = "State conflict — the job may already be terminal."


def _refusal(resp) -> BrokerRefusal:
    """Exactly what JobdClient._request raises for this response."""
    assert 400 <= resp.status_code < 500, f"expected a refusal, got {resp.status_code}: {resp.text}"
    try:
        detail = resp.json().get("detail", resp.text)
    except Exception:
        detail = resp.text
    return BrokerRefusal(
        f"broker {resp.status_code}", status_code=resp.status_code, detail=detail or ""
    )


def _heartbeat(client, host="w1", **extra):
    resp = client.post(
        "/heartbeat",
        json={
            "host": host,
            "free_vram_gb": 0,
            "unregistered_vram_gb": 0,
            "free_ram_gb": 8,
            "idle_cpus": 4,
            "arch": "x86_64",
            "os": "linux",
            "gpu": False,
            "tags": [],
            **extra,
        },
    )
    assert resp.status_code == 200, resp.text


def _next_job(client, host="w1"):
    resp = client.post(
        "/next-job",
        json={
            "host": host,
            "free_vram_gb": 0,
            "unregistered_vram_gb": 0,
            "free_ram_gb": 8,
            "idle_cpus": 4,
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


# --- 1. echoed caller text must not pick the kind ----------------------------


@pytest.mark.parametrize(
    "since",
    [
        "cwd x is under /mnt/c/",
        "cwd x is under no mount_root",
        "cwd x is under no known worker",
        "depends_on refers to missing job: 1",
        "depends_on parent 1 is already failed",
    ],
)
def test_a_phrase_echoed_inside_a_since_refusal_does_not_pick_the_kind(client, since):
    """The broker echoes `since` back in its 400. Before the fix each of these
    mapped to the rule whose phrase the agent typed (cwd_outside_mount_roots,
    unknown_parent, parent_failed) and handed a jobd_events caller a hint about
    jobd_submit arguments it never sent."""
    resp = client.get("/events", params={"since": since})
    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert detail.startswith("invalid since="), detail
    assert map_broker_refusal(_refusal(resp)) == {
        "kind": "invalid_submit",
        "message": detail,
        "hint": "Broker rejected the request. Read the message for the missing/invalid field.",
    }


def test_the_real_cwd_and_depends_on_refusals_still_map_to_their_kinds(client):
    """Positive control for the anchoring: every detail the specific rules
    exist for, emitted by the real broker, still maps to its own kind."""
    # depends_on refers to a missing job.
    resp = client.post("/submit", json={**_SUBMIT, "depends_on": [999999]})
    assert map_broker_refusal(_refusal(resp))["kind"] == "unknown_parent"

    # depends_on a parent already in a failed-side terminal.
    parent = client.post("/submit", json=_SUBMIT).json()["id"]
    assert client.post(f"/jobs/{parent}/cancel").status_code == 200
    resp = client.post("/submit", json={**_SUBMIT, "depends_on": [parent]})
    assert map_broker_refusal(_refusal(resp))["kind"] == "parent_failed"

    # cwd under no known worker's mount_roots (host_pin=any branch).
    _heartbeat(client, "w1", mount_roots=["/home", "/tmp"])
    resp = client.post("/submit", json={**_SUBMIT, "cwd": "/scratch/run7"})
    out = map_broker_refusal(_refusal(resp))
    assert out["kind"] == "cwd_outside_mount_roots", out
    assert "No worker advertises a mount root" in out["hint"]

    # cwd under no mount_root of the pinned host.
    resp = client.post("/submit", json={**_SUBMIT, "cwd": "/scratch/run7", "host": "w1"})
    out = map_broker_refusal(_refusal(resp))
    assert out["kind"] == "cwd_outside_mount_roots", out
    assert "No worker advertises a mount root" in out["hint"]

    # cwd under /mnt/c/ with a pin that can route to more than one host.
    _heartbeat(client, "w2", mount_roots=["/home", "/tmp", "/mnt/c", "/mnt/d"])
    _heartbeat(client, "w3", mount_roots=["/home", "/tmp", "/mnt/c", "/mnt/d"])
    for cwd in ("/mnt/c/Users/x", "/mnt/d/x"):
        resp = client.post("/submit", json={**_SUBMIT, "cwd": cwd})
        out = map_broker_refusal(_refusal(resp))
        assert out["kind"] == "cwd_outside_mount_roots", out
        assert "move cwd off that drive" in out["hint"]


def test_a_cwd_refusal_with_cwd_repeated_in_its_own_path_still_maps(client):
    """The quadratic case, through the real broker: a cwd holding "cwd " many
    times. The anchored rule tries one start position, so this maps in one
    pass; the unanchored one rescanned to the end from each of the 5000."""
    _heartbeat(client, "w1", mount_roots=["/home", "/tmp"])
    cwd = "/scratch/" + "cwd " * 5000
    resp = client.post("/submit", json={**_SUBMIT, "cwd": cwd})
    out = map_broker_refusal(_refusal(resp))
    assert out["kind"] == "cwd_outside_mount_roots", out
    assert out["message"] == resp.json()["detail"]


# --- 2. the unknown-profile 404 is about a profile, not a job id --------------


def test_an_unknown_profile_404_is_explained_as_a_profile_not_a_job_id(client):
    resp = client.post("/submit", json={**_SUBMIT, "profile": "no-such-profile"})
    assert resp.status_code == 404, resp.text
    assert resp.json()["detail"] == "unknown profile: no-such-profile"
    out = map_broker_refusal(_refusal(resp))
    assert out["kind"] == "not_found"
    assert out["hint"] != JOB_NOT_FOUND_HINT, "a missing PROFILE was explained as a missing job id"
    assert "profile" in out["hint"].lower()
    assert "jobd_list" not in out["hint"]

    # Positive control: a missing job id keeps the job hint.
    resp = client.get("/jobs/999999")
    assert map_broker_refusal(_refusal(resp)) == {
        "kind": "not_found",
        "message": "no such job: 999999",
        "hint": JOB_NOT_FOUND_HINT,
    }


# --- 3. the preempt 409s say what is actually wrong ---------------------------


def test_a_not_preemptible_409_does_not_say_the_job_may_be_terminal(client):
    _heartbeat(client)
    job = client.post(
        "/submit", json={**_SUBMIT, "cmd": ["sleep", "999"], "preemptible": False}
    ).json()
    assert _next_job(client)["id"] == job["id"]
    assert client.post(f"/jobs/{job['id']}/started").status_code == 200

    resp = client.post(f"/jobs/{job['id']}/preempt")
    assert resp.status_code == 409, resp.text
    assert "is not preemptible" in resp.json()["detail"]
    out = map_broker_refusal(_refusal(resp))
    assert out["kind"] == "conflict"
    assert out["hint"] != JOB_CONFLICT_HINT, "a running, non-preemptible job was called terminal"
    assert "preemptible" in out["hint"]
    assert "jobd_cancel" in out["hint"]

    # Positive control: the same job, preemptible, is preempted.
    _heartbeat(client)
    ok = client.post(
        "/submit", json={**_SUBMIT, "cmd": ["sleep", "999"], "preemptible": True}
    ).json()
    assert _next_job(client)["id"] == ok["id"]
    assert client.post(f"/jobs/{ok['id']}/started").status_code == 200
    assert client.post(f"/jobs/{ok['id']}/preempt").status_code == 200


def test_a_preempt_of_a_queued_job_names_queued_as_well_as_finished(client):
    """`job N is queued — preempt only applies to running/assigned jobs`: the
    old hint said only "may already be terminal", which a queued job is not."""
    job = client.post("/submit", json=_SUBMIT).json()
    resp = client.post(f"/jobs/{job['id']}/preempt")
    assert resp.status_code == 409, resp.text
    assert "preempt only applies to running/assigned jobs" in resp.json()["detail"]
    out = map_broker_refusal(_refusal(resp))
    assert out["kind"] == "conflict"
    assert "queued" in out["hint"]
    assert "jobd_cancel" in out["hint"]

    # Positive control: a 409 the rule is not about keeps the generic job hint,
    # and the worker 409 keeps the worker hint.
    generic = map_broker_refusal(BrokerRefusal("x", status_code=409, detail="something else"))
    assert generic["hint"] == JOB_CONFLICT_HINT
    _heartbeat(client, "w9")
    resp = client.delete("/workers/w9")
    assert resp.status_code == 409, resp.text
    out = map_broker_refusal(_refusal(resp), resource="worker")
    assert out["kind"] == "conflict"
    assert out["hint"].startswith("The worker is still online.")
