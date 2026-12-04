"""Dry-run submit: validate + plan-route without inserting a job row.

Design convention — preview/dry-run mode:

> Any tool whose default behavior mutates user-visible state must support
> a preview mode. The preview path must exercise the same logic as the
> live path (no stub returns).

For `/submit` that means: profile resolution, project-defaults resolution,
cwd sanity check, depends_on existence check, requires resolution,
preflight/contention warnings — all run; only the `session.add` /
`session.commit` and the `job_submitted` event are skipped.
"""

from __future__ import annotations


def test_submit_dry_run_does_not_queue(client):
    """Core contract: dry_run=true returns the would-be plan; no Job row created."""
    r = client.post(
        "/submit",
        json={
            "cmd": ["bash", "-c", "echo hi"],
            "cwd": "/tmp",
            "project": "project-a",
            "dry_run": True,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["state"] == "dry-run"
    # Plan surfaces what the live submit path would have decided.
    assert "would_route_to" in body
    assert "would_use_worker" in body
    assert "validation" in body
    # Project resolution still ran: project-a base priority is 55.
    assert body["validation"]["effective_priority"] == 55

    # Confirm no actual queue entry was created.
    list_resp = client.get("/jobs?project=project-a")
    assert list_resp.status_code == 200
    assert list_resp.json() == []


def test_submit_dry_run_runs_cwd_validation(client):
    """Dry-run must enforce the same cwd sanity gate as a live submit —
    /mnt/c/... without a single-host --host is rejected at preview time too."""
    r = client.post(
        "/submit",
        json={
            "cmd": ["bash", "-c", "echo hi"],
            "cwd": "/mnt/c/work",
            "project": "project-a",
            "dry_run": True,
        },
    )
    assert r.status_code == 400
    assert "/mnt/c/" in r.json()["detail"]


def test_submit_dry_run_runs_depends_on_validation(client):
    """Dry-run must reject depends_on pointing at a missing job."""
    r = client.post(
        "/submit",
        json={
            "cmd": ["bash", "-c", "echo hi"],
            "cwd": "/tmp",
            "project": "project-a",
            "depends_on": [9999],
            "dry_run": True,
        },
    )
    assert r.status_code == 400
    assert "depends_on" in r.json()["detail"]


def test_submit_default_dry_run_false_still_queues(client):
    """Regression guard: omitting dry_run keeps the live behavior — Job is queued."""
    r = client.post(
        "/submit",
        json={
            "cmd": ["bash", "-c", "echo hi"],
            "cwd": "/tmp",
            "project": "project-a",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["state"] == "queued"
    assert body["id"] > 0


def _idle_32gb_card(client):
    client.post("/heartbeat", json={
        "host": "desktop", "free_vram_gb": 31.5, "unregistered_vram_gb": 0, "free_ram_gb": 8,
        "idle_cpus": 4, "arch": "x86_64", "os": "linux", "gpu": True,
        "tags": ["cuda", "cuda-24gb", "cuda-32gb"], "host_aliases": [],
    })  # fmt: skip


def test_dry_run_warns_when_no_eligible_card_can_hold_the_vram_request(client):
    """would_route_to checks tags and host only. A bare cuda-32gb on an idle
    32 GB card routed "fine" and would have sat queued: the tag asks for 32 GB
    free and the card never has it. The dry run must say so, and report the
    request the matcher will apply."""
    _idle_32gb_card(client)
    base = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a", "dry_run": True,
            "requires": {"gpu": True, "needs": ["cuda-32gb"]}}  # fmt: skip
    tag_only = client.post("/submit", json=base).json()
    assert tag_only["would_route_to"] == ["desktop"]
    assert tag_only["validation"]["effective_vram_request_gb"] == 32
    assert any("VRAM request 32 GB" in w for w in tag_only["validation"]["warnings"])
    # Positive control: the real need on the same card plans clean.
    sized = client.post("/submit", json={**base, "vram_gb": 20}).json()
    assert sized["validation"]["effective_vram_request_gb"] == 20
    assert not any("VRAM request" in w for w in sized["validation"]["warnings"])
