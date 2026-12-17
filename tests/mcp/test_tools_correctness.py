"""Correctness review of jobd.mcp.tools (2026-12-15).

Each regression test was seen to fail on the unfixed module for the stated
reason, and carries a positive control in the same test. Broker-side claims
drive the real FastAPI app behind TestClient (the system boundary); the
wait-loop claims use a fake client on a fake clock, because the race they pin
is the gap between two polls, which a real broker cannot be paused inside.
"""

from __future__ import annotations

from collections import Counter

from jobd.mcp import tools
from jobd.mcp.tools import jobd_list, jobd_submit
from tests.mcp.test_audit_2026_09_22 import _call, _hb, _real_broker_client

_SUBMIT = {"project": "p", "cwd": "/tmp"}


def _rig(app):
    c = _real_broker_client(app)
    _hb(c._client, "box")
    from jobd.mcp.server import build_server

    return c, c._client, build_server(client=c)


def _submit(server, n: int) -> list[int]:
    ids = []
    for i in range(n):
        e, out = _call(server, "jobd_submit", {"command": f"echo {i}", **_SUBMIT})
        assert not e, out
        ids.append(out["job_id"])
    return ids


# --- jobd_list: a job is listed once, whatever the state filter ---------------


def test_list_repeated_state_lists_each_job_once(app):
    """["queued", "queued"] fetched each state once per mention and joined the
    pages, so every queued job came back twice, and with the rows doubled
    `truncated` (total - returned) went negative and vanished. The MCP schema
    now refuses a repeated state (`uniqueItems`, from main); jobd_list itself
    lists each job once for any caller that reaches it without the schema."""
    c, tc, server = _rig(app)
    ids = _submit(server, 3)
    # The rig did what we think: three queued jobs, nothing else.
    assert Counter(r["state"] for r in tc.get("/jobs").json()) == {"queued": 3}

    # Positive control: naming the state once lists each job once.
    e, once = _call(server, "jobd_list", {"state": ["queued"]})
    assert not e, once
    assert [j["job_id"] for j in once["jobs"]] == sorted(ids, reverse=True)
    assert once["counts"] == {"queued": 3}

    # Over MCP the repeat is the caller's error, named as such.
    e, refused = _call(server, "jobd_list", {"state": ["queued", "queued"]})
    assert e and refused["error"]["kind"] == "invalid_arguments", refused

    twice = jobd_list(c, {"state": ["queued", "queued"]})
    assert [j["job_id"] for j in twice["jobs"]] == sorted(ids, reverse=True), twice
    assert twice["counts"] == {"queued": 3}
    assert "truncated" not in twice

    # A repeated state under the limit still truncates by the real total.
    cut = jobd_list(c, {"state": ["queued", "queued"], "limit": 2})
    assert [j["job_id"] for j in cut["jobs"]] == sorted(ids, reverse=True)[:2], cut
    assert cut["truncated"] == 1, cut


def test_list_job_changing_state_between_per_state_reads_is_listed_once(app):
    """One bounded request per state is not a snapshot: a job that moves from
    one requested state to another between two of those requests is on both
    pages. The default call (queued, assigned, running) meets this on every
    dispatch; here a cancel lands between the `queued` and `cancelled` reads.
    The row kept is the later read, i.e. the job's newer state."""
    c, tc, server = _rig(app)
    victim, other = _submit(server, 2)

    real = c.list_jobs_with_total
    fired = []

    def cancel_after_queued_read(**kw):
        out = real(**kw)
        if kw.get("state") == "queued" and not fired:
            fired.append(True)
            r = tc.post(f"/jobs/{victim}/cancel")
            assert r.status_code == 200, r.text
        return out

    c.list_jobs_with_total = cancel_after_queued_read  # type: ignore[method-assign]
    out = jobd_list(c, {"state": ["queued", "cancelled"]})
    assert fired, "the cancel did not run between the reads"
    ids = [j["job_id"] for j in out["jobs"]]
    assert ids == [other, victim], out["jobs"]
    by_id = {j["job_id"]: j["state"] for j in out["jobs"]}
    assert by_id == {victim: "cancelled", other: "queued"}, by_id
    # Nothing was cut: the job read twice is one row, not a truncated one.
    assert "truncated" not in out, out
    # The reads were repeated until two rounds agreed, so the counts are one
    # consistent view, not the cancelled job counted under both states.
    assert out["counts"] == {"queued": 1, "cancelled": 1}, out["counts"]

    # Positive control: with no state change mid-call the same filter lists
    # both jobs once, in their current states.
    c.list_jobs_with_total = real  # type: ignore[method-assign]
    out = jobd_list(c, {"state": ["queued", "cancelled"]})
    assert {j["job_id"]: j["state"] for j in out["jobs"]} == by_id
    assert out["counts"] == {"queued": 1, "cancelled": 1}


def test_list_job_changing_state_against_the_read_order_is_not_lost(app):
    """The same race the other way round (review of #300): with the states read
    as cancelled-then-queued, a job queued at the `cancelled` read and
    cancelled before the `queued` read is on NEITHER page, and a single round
    of reads returned the listing without it and with no sign it was missing.
    A retry (running -> queued) does the same to the default order."""
    c, tc, server = _rig(app)
    victim, other = _submit(server, 2)

    real = c.list_jobs_with_total
    fired = []

    def cancel_after_cancelled_read(**kw):
        out = real(**kw)
        if kw.get("state") == "cancelled" and not fired:
            fired.append(True)
            r = tc.post(f"/jobs/{victim}/cancel")
            assert r.status_code == 200, r.text
        return out

    c.list_jobs_with_total = cancel_after_cancelled_read  # type: ignore[method-assign]
    out = jobd_list(c, {"state": ["cancelled", "queued"]})
    assert fired, "the cancel did not run between the reads"
    by_id = {j["job_id"]: j["state"] for j in out["jobs"]}
    assert by_id == {victim: "cancelled", other: "queued"}, out
    assert out["counts"] == {"cancelled": 1, "queued": 1}, out["counts"]
    assert "truncated" not in out, out

    # Positive control: one state is one read, a snapshot already; nothing
    # repeats it, and the cancelled job is listed.
    calls = []

    def count(**kw):
        calls.append(kw.get("state"))
        return real(**kw)

    c.list_jobs_with_total = count  # type: ignore[method-assign]
    out = jobd_list(c, {"state": ["cancelled"]})
    assert [j["job_id"] for j in out["jobs"]] == [victim]
    assert calls == ["cancelled"], calls


# --- jobd_submit(wait) on an array: timed_out must agree with the states ------


class _FakeArrayClient:
    """submit() returns an array summary; status() replays a scripted sequence
    of states per member (the last one repeats)."""

    def __init__(self, script: dict[int, list[str]]) -> None:
        self.script = {j: list(s) for j, s in script.items()}

    def submit(self, body):
        ids = sorted(self.script)
        return {"array_id": ids[0], "count": len(ids), "job_ids": ids, "warnings": []}

    def status(self, job_id):
        seq = self.script[job_id]
        state = seq.pop(0) if len(seq) > 1 else seq[0]
        return {"id": job_id, "state": state, "exit_code": 0 if state == "completed" else None}


def _array_wait(client, timeout_s: int, monkeypatch) -> dict:
    now = [0.0]
    monkeypatch.setattr(tools.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(tools.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    args = {"command": "echo {i}", **_SUBMIT, "extra": {"count": 2}, "wait": True}
    return jobd_submit(client, {**args, "wait_timeout_s": timeout_s})


def test_array_wait_not_timed_out_when_deadline_read_finds_every_member_done(monkeypatch):
    """At the deadline the loop re-reads every pending member. If that read
    finds them all terminal, the wait did not time out: the reply said
    timed_out=true with all_completed=true and told the agent to keep polling
    jobs that were already finished."""
    # Each member is queued at the first poll and completed at the next read.
    client = _FakeArrayClient({5: ["queued", "completed"], 6: ["queued", "completed"]})
    out = _array_wait(client, 0, monkeypatch)
    assert out["states"] == {"completed": 2}, out
    assert out["all_completed"] is True
    assert "timed_out" not in out, out
    assert "hint" not in out, out

    # Positive control: a member still queued at the deadline read is a timeout.
    client = _FakeArrayClient({5: ["queued", "completed"], 6: ["queued", "queued"]})
    out = _array_wait(client, 0, monkeypatch)
    assert out["states"] == {"completed": 1, "queued": 1}, out
    assert out["timed_out"] is True
    assert out["all_completed"] is False


# --- branches the suite did not reach ------------------------------------------


class _VramClient:
    def __init__(self, reply: dict) -> None:
        self.reply = reply

    def submit(self, body):
        return dict(self.reply)

    def status(self, job_id):
        return {"id": job_id, "state": "completed", "exit_code": 0}

    def logs(self, job_id, *, tail_bytes):
        return {"tail": "ok\n", "size_bytes": 3, "returned_bytes": 3, "truncated": False}


def test_submit_surfaces_vram_history_on_single_and_array_replies(monkeypatch):
    hist = {"project": "p", "peak_gb": 7.5}
    single = {"id": 9, "state": "queued", "project": "p", "vram_history": hist}
    out = jobd_submit(_VramClient(single), {"command": "x", **_SUBMIT})
    assert out["vram_history"] == hist
    # wait=true is a superset of the async reply, history included.
    out = jobd_submit(_VramClient(single), {"command": "x", **_SUBMIT, "wait": True})
    assert out["vram_history"] == hist and out["state"] == "completed"
    assert out["log_tail"] == "ok\n"
    # Positive control: no history, no key.
    out = jobd_submit(_VramClient({"id": 9, "state": "queued"}), {"command": "x", **_SUBMIT})
    assert "vram_history" not in out

    array = {"array_id": 3, "count": 1, "job_ids": [3], "warnings": [], "vram_history": hist}
    args = {"command": "x", **_SUBMIT, "wait": True, "wait_timeout_s": 0}
    out = jobd_submit(_VramClient(array), args)
    assert out["vram_history"] == hist and out["all_completed"] is True
    assert "warnings" not in out  # an empty warnings list is not echoed
    out = jobd_submit(_VramClient({**array, "vram_history": None}), args)
    assert "vram_history" not in out


def test_logs_passes_a_reply_without_tail_through_unchanged():
    class C:
        def logs(self, job_id, *, tail_bytes):
            assert tail_bytes == 100
            return self.reply

    c = C()
    c.reply = {"size_bytes": 0, "pruned": True}
    assert tools.jobd_logs(c, {"job_id": 1, "tail_bytes": 100}) == c.reply
    # Positive control: `tail` is renamed to `log_tail`.
    c.reply = {"tail": "x", "size_bytes": 1}
    assert tools.jobd_logs(c, {"job_id": 1, "tail_bytes": 100}) == {
        "log_tail": "x",
        "size_bytes": 1,
    }


def test_array_wait_with_no_members_returns_at_once(monkeypatch):
    monkeypatch.setattr(tools.time, "sleep", lambda s: (_ for _ in ()).throw(AssertionError))
    assert tools._wait_array_for_terminal(object(), [], 30) == ([], False)
