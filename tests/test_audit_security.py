"""Security audit (2026-12-15): path handling, URL construction, file permissions
and secret exposure, driven through the real broker app, the real JobdClient and
the real worker helpers.

Every known bug here is a strict xfail whose `raises=` pins the failure to the
stated reason, and each test also asserts that the valid path still works. A fix
turns the xfail into an XPASS, which fails the run, so the marker must then be
removed.
"""

from __future__ import annotations

import os
import sqlite3
import stat

import pytest

from jobd.client import BrokerRefusal, JobdClient
from jobd.matcher import WorkerSnapshot, cwd_routability
from jobd.worker import job_worker

_HB = {
    "free_vram_gb": 0.0,
    "unregistered_vram_gb": 0.0,
    "free_ram_gb": 8.0,
    "idle_cpus": 2,
    "arch": "x86_64",
    "os": "linux",
    "gpu": False,
}


def _heartbeat(client, host: str, mount_roots: list[str] | None = None):
    body = {"host": host, **_HB}
    if mount_roots is not None:
        body["mount_roots"] = mount_roots
    return client.post("/heartbeat", json=body)


def _mark_all_workers_offline(tmp_path) -> None:
    # DELETE /workers/{host} refuses an online worker (409); the sweeper is what
    # normally flips the state, and it does not run under a lifespan-less
    # TestClient. Write the row the way the sweeper would leave it.
    con = sqlite3.connect(tmp_path / "jobd.db")
    try:
        con.execute("UPDATE workers SET state = 'offline'")
        con.commit()
    finally:
        con.close()


def _jobd_client_over(test_client) -> JobdClient:
    # The real JobdClient (its URL building and error mapping), with the broker
    # app in-process instead of a socket: TestClient is an httpx.Client.
    c = JobdClient("http://testserver")
    c._client = test_client
    return c


# --- worker host names that the delete route cannot address -------------------


@pytest.mark.parametrize(
    "host",
    [
        pytest.param(
            "..",
            marks=pytest.mark.xfail(
                strict=True,
                raises=BrokerRefusal,
                reason=(
                    "JobdClient.delete_worker('..') builds /workers/.., which httpx "
                    "dot-segment-normalizes to DELETE / (404); the registered worker "
                    "'..' cannot be deleted"
                ),
            ),
        ),
        pytest.param(
            ".",
            marks=pytest.mark.xfail(
                strict=True,
                raises=BrokerRefusal,
                reason=(
                    "JobdClient.delete_worker('.') builds /workers/., which httpx "
                    "normalizes to DELETE /workers (405); the worker '.' cannot be deleted"
                ),
            ),
        ),
        pytest.param(
            "rack/1",
            marks=pytest.mark.xfail(
                strict=True,
                raises=BrokerRefusal,
                reason=(
                    "POST /heartbeat registers a host containing '/', but Starlette "
                    "decodes %2F before routing, so DELETE /workers/{host} never "
                    "matches it (404 Not Found): the worker is undeletable"
                ),
            ),
        ),
    ],
)
def test_every_host_heartbeat_accepts_is_deletable_by_jobd_client(client, tmp_path, host):
    """A host name the broker registers must be one its own delete route can
    reach. Either fix satisfies this test: refuse the name at /heartbeat (422),
    or make DELETE address it."""
    c = _jobd_client_over(client)
    # Positive control: an ordinary name round-trips register -> delete.
    assert _heartbeat(client, "rack-1").status_code == 200
    r = _heartbeat(client, host)
    if r.status_code == 422:
        return  # refused at the door: never registered, nothing to delete
    assert r.status_code == 200
    _mark_all_workers_offline(tmp_path)
    assert c.delete_worker("rack-1") == {"ok": True, "deleted": "rack-1"}
    assert c.delete_worker(host) == {"ok": True, "deleted": host}
    assert [w["host"] for w in client.get("/workers").json()] == []


def test_delete_worker_encodes_host_so_it_cannot_reach_another_worker(client, tmp_path):
    """A '/' in the host stays inside one path segment: deleting `y/../x` must
    not normalize to DELETE /workers/x and remove a different worker."""
    c = _jobd_client_over(client)
    assert _heartbeat(client, "x").status_code == 200
    _mark_all_workers_offline(tmp_path)
    with pytest.raises(BrokerRefusal) as ei:
        c.delete_worker("y/../x")
    assert ei.value.status_code == 404
    assert [w["host"] for w in client.get("/workers").json()] == ["x"]
    # Positive control: the plain name deletes.
    assert c.delete_worker("x") == {"ok": True, "deleted": "x"}
    assert client.get("/workers").json() == []


# --- checkpoint directory permissions ----------------------------------------


@pytest.fixture
def _umask_022():
    old = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(old)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "_ensure_checkpoint_dir applies mode=0o700 only when it creates the dir: "
        "mkdir(exist_ok=True) leaves an existing world-writable <root>/<job_id> as it is"
    ),
)
def test_checkpoint_dir_is_private_even_when_it_already_exists(tmp_path, monkeypatch, _umask_022):
    root = tmp_path / "ckpt"
    monkeypatch.setenv("JOBD_WORKER_CHECKPOINT_ROOT", str(root))
    # Positive control: a fresh directory is created owner-only.
    fresh = job_worker._ensure_checkpoint_dir(41)
    assert fresh == root / "41"
    assert stat.S_IMODE(fresh.stat().st_mode) == 0o700
    # The same job id's directory already exists, group/world-writable: left by
    # an earlier run (ids restart after a DB reset) or pre-created by another
    # user under a shared JOBD_WORKER_CHECKPOINT_ROOT.
    stale = root / "42"
    stale.mkdir()
    stale.chmod(0o777)
    got = job_worker._ensure_checkpoint_dir(42)
    assert got == stale
    assert stat.S_IMODE(got.stat().st_mode) == 0o700


# --- mount-root and /mnt/c path checks are textual ---------------------------


def _snap(host: str, roots: list[str]) -> WorkerSnapshot:
    return WorkerSnapshot(
        host=host,
        host_aliases=[],
        free_vram_gb=0.0,
        unregistered_vram_gb=0.0,
        free_ram_gb=8.0,
        idle_cpus=2,
        mount_roots=roots,
    )


@pytest.mark.parametrize(
    "cwd",
    [
        pytest.param(
            "/mnt/cdrom/x",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "matcher._covers uses cwd.startswith(root), so root /mnt/c "
                    "'covers' /mnt/cdrom/x and cwd_routability passes an unroutable cwd"
                ),
            ),
        ),
        pytest.param(
            "/mnt/c/../../opt/x",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason=(
                    "matcher._covers does not collapse '..', so /mnt/c/../../opt/x "
                    "(which is /opt/x) is 'covered' by root /mnt/c"
                ),
            ),
        ),
    ],
)
def test_cwd_routability_compares_mount_roots_by_path_component(cwd):
    workers = [_snap("lap", ["/mnt/c"])]
    # Positive controls: inside the root routes; a plainly outside path is denied.
    assert cwd_routability("/mnt/c/x", "any", workers) is None
    denied = cwd_routability("/opt/x", "any", workers)
    assert denied is not None and denied[0] is True
    verdict = cwd_routability(cwd, "any", workers)
    assert verdict is not None and verdict[0] is True, verdict


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "/submit's /mnt/c guard tests cwd.startswith('/mnt/c/') on the raw string, so "
        "an unpinned job at /home/../mnt/c/proj (= /mnt/c/proj) is queued, not refused"
    ),
)
def test_submit_refuses_unpinned_mnt_c_cwd_however_it_is_spelled(client):
    # Two WSL hosts, each with its own C: drive and the usual roots.
    for host in ("lap", "desk"):
        assert _heartbeat(client, host, ["/home", "/mnt/c"]).status_code == 200

    def submit(cwd: str):
        return client.post("/submit", json={"cmd": ["true"], "cwd": cwd, "project": "project-a"})

    # Positive controls: an ordinary shared path queues; the canonical spelling
    # of a Windows mount is refused with the /mnt/c explanation.
    ok = submit("/home/u/proj")
    assert ok.status_code == 200 and ok.json()["state"] == "queued"
    canon = submit("/mnt/c/proj")
    assert canon.status_code == 400
    assert "Windows mount" in canon.json()["detail"]
    # The same directory spelled with a '..' must get the same answer.
    alias = submit("/home/../mnt/c/proj")
    assert alias.status_code == 400, alias.json()
    assert "Windows mount" in alias.json()["detail"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "/submit's mount-root check (matcher._covers) is a string prefix: root /data "
        "admits cwd /database/x, which no worker advertises, so it queues instead of a 400"
    ),
)
def test_submit_mount_root_check_is_by_path_component_end_to_end(client):
    assert _heartbeat(client, "lap", ["/data"]).status_code == 200

    def submit(cwd: str):
        return client.post("/submit", json={"cmd": ["true"], "cwd": cwd, "project": "project-a"})

    # Positive controls: under the root queues; outside it is a hard 400.
    assert submit("/data/x").status_code == 200
    outside = submit("/opt/x")
    assert outside.status_code == 400
    assert "under no known worker's mount_roots" in outside.json()["detail"]
    sibling = submit("/database/x")
    assert sibling.status_code == 400, sibling.json()


# --- submitted env values on read surfaces -----------------------------------


def test_submitted_env_value_reaches_only_the_claiming_worker(client_logs):
    """The documented contract (docs/security.md): env VALUES are masked on every
    read surface and delivered only by /next-job. Swept across every route that
    accepts or echoes a job, including the dry-run, array, sweep and /resolve
    replies and the events.jsonl file on disk."""
    client, logs_dir = client_logs
    secret = "s3cr3t-value-7f1e"
    base = {"cmd": ["true"], "cwd": "/tmp", "project": "project-a", "env": {"TOK": secret}}
    replies = {
        "submit": client.post("/submit", json=base),
        "dry_run": client.post("/submit", json={**base, "dry_run": True}),
        "array": client.post("/submit", json={**base, "count": 2}),
        "sweep": client.post(
            "/submit",
            json={
                **base,
                "env": {"TOK": secret + "{lr}"},
                "sweep": [{"key": "lr", "values": ["1"]}],
            },
        ),
        "resolve": client.post("/resolve", json=base),
    }
    job_id = replies["submit"].json()["id"]
    assert replies["submit"].json()["env"] == {"TOK": "***"}
    replies["list"] = client.get("/jobs")
    replies["get"] = client.get(f"/jobs/{job_id}")
    replies["events"] = client.get("/events")
    for name, r in replies.items():
        assert r.status_code == 200, (name, r.status_code, r.text)
        assert secret not in r.text, name
    assert secret not in (logs_dir / "events.jsonl").read_text()
    # Positive control: the claiming worker gets the real value (the oldest
    # queued job is the plain submit).
    assert _heartbeat(client, "w1").status_code == 200
    claim = client.post("/next-job", json={"host": "w1", **_HB})
    assert claim.status_code == 200
    assert claim.json()["id"] == job_id
    assert claim.json()["env"] == {"TOK": secret}
    # ...and a read after the claim is still masked.
    after = client.get(f"/jobs/{job_id}")
    assert after.json()["env"] == {"TOK": "***"}
    assert secret not in after.text
