"""Exact output of `_render_status`, the block `job status <id>` prints.

Its tests checked three substrings (`state=`, `project=`, `worker=`) and the
ETA lines at the end, so the nightly mutation run left 56 of its 78 mutants
alive (#189): the timestamps, the exit code, the command, the retry line and
the warning could each be dropped, replaced by a placeholder or read from the
wrong key, and nothing noticed. Every assertion here compares the whole block.

Each value renders differently from its fallback (a timestamp from "-",
`preemptible=True` from the default False, `attempt=2` from the default 0),
and the command has several words, so a different separator shows.
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

import job_cli.cli as cli_mod
from job_cli.cli import _render_status
from jobd.client import JobdClient

SUBMITTED = "2026-01-01T12:00:00+00:00"
STARTED = "2026-01-01T12:01:00+00:00"
FINISHED = "2026-01-01T12:02:00+00:00"
HELD_UNTIL = "2026-01-01T12:12:00+00:00"


def _job(**over) -> dict:
    """A finished job with the keys `_render_status` reads, as GET /jobs/{id} sends them."""
    j = {
        "id": 42,
        "state": "failed",
        "project": "proj-a",
        "priority": 55,
        "host_pin": "desktop",
        "worker": "gpu-box",
        "preemptible": True,
        "submitted_at": SUBMITTED,
        "started_at": STARTED,
        "finished_at": FINISHED,
        "exit_code": 3,
        "cmd": ["python", "train.py", "--epochs", "10"],
        "attempt": 0,
        "max_retries": 0,
        "not_before": None,
        "warning": None,
    }
    j.update(over)
    return j


FINISHED_JOB = [
    "job 42  state=failed  project=proj-a  priority=55",
    "  host_pin=desktop  worker=gpu-box  preemptible=True",
    f"  submitted={SUBMITTED}",
    f"  started  ={STARTED}",
    f"  finished ={FINISHED}",
    "  exit_code=3",
    "  cmd: python train.py --epochs 10",
]

# A job back in the queue: no worker, start, finish or exit code yet.
QUEUED = {
    "state": "queued",
    "worker": None,
    "preemptible": False,
    "started_at": None,
    "finished_at": None,
    "exit_code": None,
}
QUEUED_JOB = [
    "job 42  state=queued  project=proj-a  priority=55",
    "  host_pin=desktop  worker=-  preemptible=False",
    f"  submitted={SUBMITTED}",
    "  started  =-",
    "  finished =-",
    "  exit_code=None",
    "  cmd: python train.py --epochs 10",
]


def _block(*tail: str, head: list[str] = FINISHED_JOB) -> str:
    return "\n".join([*head, *tail])


# --- the fixed lines ---------------------------------------------------------


def test_a_finished_job_shows_every_field_it_has():
    assert _render_status(_job()) == _block()


def test_a_job_that_never_started_shows_dashes_and_no_exit_code():
    assert _render_status(_job(**QUEUED)) == _block(head=QUEUED_JOB)


def test_a_payload_without_the_optional_keys_renders_their_fallbacks():
    # Only the keys `_render_status` indexes; every .get() falls back.
    j = {
        "id": 7,
        "state": "queued",
        "project": "p",
        "priority": 0,
        "host_pin": "any",
        "cmd": ["true"],
    }
    assert _render_status(j) == "\n".join(
        [
            "job 7  state=queued  project=p  priority=0",
            "  host_pin=any  worker=-  preemptible=False",
            "  submitted=-",
            "  started  =-",
            "  finished =-",
            "  exit_code=None",
            "  cmd: true",
        ]
    )


def test_the_command_shows_at_most_its_first_100_characters():
    fits = ["echo", "x" * 95]  # "echo " + 95 = 100 characters: shown whole
    over = ["echo", "x" * 96]  # 101: the last one is cut
    shown = "  cmd: echo " + "x" * 95
    assert _render_status(_job(cmd=fits)) == "\n".join([*FINISHED_JOB[:-1], shown])
    assert _render_status(_job(cmd=over)) == "\n".join([*FINISHED_JOB[:-1], shown])


# --- the retry line ------------------------------------------------------------


def test_a_job_that_used_its_retries_says_how_many():
    assert _render_status(_job(attempt=2, max_retries=2)) == _block("  retries  =2/2 used")
    # The line follows the opt-in (max_retries), not the attempts counted.
    assert _render_status(_job(attempt=2, max_retries=0)) == _block()


def test_a_job_waiting_out_its_retry_delay_says_until_when():
    j = _job(**QUEUED, attempt=1, max_retries=2, not_before=HELD_UNTIL)
    assert _render_status(j) == _block(
        f"  retries  =1/2 used  next attempt not before {HELD_UNTIL}", head=QUEUED_JOB
    )


def test_a_payload_without_attempt_counts_no_retries_used():
    j = _job(max_retries=2)
    del j["attempt"]
    assert _render_status(j) == _block("  retries  =0/2 used")


# --- the warning, and the order of the optional lines --------------------------


@pytest.mark.parametrize("warning", [None, ""])
def test_the_warning_line_appears_only_for_a_warning(warning):
    assert _render_status(_job(**QUEUED, warning=warning)) == _block(head=QUEUED_JOB)
    assert _render_status(_job(**QUEUED, warning="will queue behind job 9")) == _block(
        "  ⚠ will queue behind job 9", head=QUEUED_JOB
    )


def test_the_retry_line_then_the_warning_then_the_eta_lines():
    j = _job(
        **QUEUED,
        attempt=1,
        max_retries=2,
        not_before=HELD_UNTIL,
        warning="will queue behind job 9",
        eta_p50_s=600,
        eta_p90_s=1200,
        eta_basis="history-N=8",
    )
    assert _render_status(j) == _block(
        f"  retries  =1/2 used  next attempt not before {HELD_UNTIL}",
        "  ⚠ will queue behind job 9",
        "  eta: projected wall ~10m (p90 ~20m)",
        "  eta_basis: history-N=8",
        head=QUEUED_JOB,
    )


# --- the real broker's payload, through the real command ----------------------

_HB = {"free_vram_gb": 0, "unregistered_vram_gb": 0, "free_ram_gb": 8, "idle_cpus": 4}


@pytest.fixture
def cli_on_broker(client, monkeypatch):
    """Point the CLI's JobdClient at the in-process broker (as in test_cli_exit_status.py)."""

    class _SharedClient(JobdClient):
        def __exit__(self, *a) -> None:  # the TestClient outlives each command
            pass

    def _make() -> JobdClient:
        c = _SharedClient(base_url="http://testserver")
        c._client = client  # TestClient is an httpx.Client
        return c

    monkeypatch.setattr(cli_mod, "_client", _make)
    return client


def _fail_first_attempt(client, **submit) -> int:
    """Submit, let worker w1 claim and start it, and report exit 1."""
    job_id = client.post(
        "/submit", json={"cmd": ["false"], "cwd": "/tmp", "project": "project-a", **submit}
    ).json()["id"]
    caps = {"arch": "x86_64", "os": "linux", "gpu": False, "tags": [], "host_aliases": []}
    client.post("/heartbeat", json={"host": "w1", **_HB, **caps})
    assert client.post("/next-job", json={"host": "w1", **_HB}).json()["id"] == job_id
    hdr = {"X-Jobd-Worker": "w1"}
    assert client.post(f"/jobs/{job_id}/started", headers=hdr).status_code == 200
    r = client.post(f"/jobs/{job_id}/complete", json={"exit_code": 1}, headers=hdr)
    assert r.status_code == 200, r.text
    return job_id


def test_job_status_renders_the_brokers_payload_for_a_held_retry(cli_on_broker):
    job_id = _fail_first_attempt(cli_on_broker, max_retries=2, retry_delay_s=600)
    j = cli_on_broker.get(f"/jobs/{job_id}").json()
    assert (j["state"], j["attempt"], j["max_retries"]) == ("queued", 1, 2)
    assert j["not_before"]  # held for retry_delay_s
    assert j["eta_basis"] == "insufficient-history-N=0"  # no completed run of `false` yet
    r = CliRunner().invoke(cli_mod.app, ["status", str(job_id)])
    assert r.exit_code == 0, r.output
    assert r.stdout == "\n".join(
        [
            f"job {job_id}  state=queued  project=project-a  priority=55",
            "  host_pin=any  worker=-  preemptible=False",
            f"  submitted={j['submitted_at']}",
            "  started  =-",
            "  finished =-",
            "  exit_code=None",
            "  cmd: false",
            f"  retries  =1/2 used  next attempt not before {j['not_before']}",
            "  eta: insufficient history (insufficient-history-N=0)",
            "",
        ]
    )
