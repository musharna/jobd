"""Property tests for jobd.broker.routes.jobs: the invariants its log and
listing routes promise, over generated inputs, through the real routes.

One broker per test function (in process, throwaway SQLite, no service, worker
or subprocess); each example writes its own job, so examples do not interfere.
Deterministic (`derandomize=True`, no example database) and bounded.
"""

from __future__ import annotations

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import update

from jobd.broker.routes import jobs as jobs_routes_mod
from jobd.db import Job
from jobd.models import JobState

PROPS = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=60,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
OUTPUT_TAIL_CAP = 1_048_576


def _terminal_job_with_log(client, logs_dir, content: bytes) -> int:
    r = client.post("/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a"})
    assert r.status_code == 200, r.text
    job_id = r.json()["id"]
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / f"{job_id}.log").write_bytes(content)
    with client.app.state.engine.begin() as conn:
        conn.execute(
            update(Job).where(Job.id == job_id).values(state=JobState.COMPLETED.value, exit_code=0)
        )
    return job_id


def _sse(raw: str) -> list[tuple[str | None, str | None, str]]:
    out: list[tuple[str | None, str | None, str]] = []
    event = ev_id = None
    data: list[str] = []
    for line in raw.split("\n"):
        line = line.removesuffix("\r")
        if not line:
            if event is not None or data:
                out.append((event, ev_id, "\n".join(data)))
            event = ev_id = None
            data = []
        elif line.startswith("event: "):
            event = line[7:]
        elif line.startswith("id: "):
            ev_id = line[4:]
        elif line.startswith("data: "):
            data.append(line[6:])
    return out


# ---------------------------------------------------------------------------
# /jobs/{id}/output
# ---------------------------------------------------------------------------

TAILS = st.integers(-(2**63), 2**63 - 1) | st.integers(-4, 40)
TEXT_LOGS = st.text(max_size=40).map(lambda s: s.encode("utf-8"))


@PROPS
@given(content=st.binary(max_size=60) | TEXT_LOGS, tail=TAILS)
def test_output_returns_a_bounded_suffix_of_the_log(client_logs, content, tail):
    client, logs_dir = client_logs
    job_id = _terminal_job_with_log(client, logs_dir, content)
    r = client.get(f"/jobs/{job_id}/output", params={"tail": tail})
    assert r.status_code == 200, r.text
    out = r.json()

    want = max(0, min(tail, OUTPUT_TAIL_CAP))
    got = out["returned_bytes"]
    assert out["size_bytes"] == len(content)
    assert got <= want
    assert got <= len(content)
    # Only a character split by the cut is dropped: at most 3 bytes.
    assert got >= min(want, len(content)) - 3
    returned = content[len(content) - got :] if got else b""
    assert out["tail"] == returned.decode("utf-8", errors="replace")
    assert out["truncated"] is (got < len(content))
    assert out["pruned"] is False


@PROPS
@given(text=st.text(max_size=40), tail=st.integers(0, 200))
def test_output_of_valid_utf8_is_a_suffix_of_the_text_without_replacements(client_logs, text, tail):
    client, logs_dir = client_logs
    job_id = _terminal_job_with_log(client, logs_dir, text.encode("utf-8"))
    out = client.get(f"/jobs/{job_id}/output", params={"tail": tail}).json()
    assert text.endswith(out["tail"])
    assert ("�" in out["tail"]) is ("�" in text[len(text) - len(out["tail"]) :])


# ---------------------------------------------------------------------------
# /wait/{id}
# ---------------------------------------------------------------------------

# SSE cannot carry a bare CR inside `data`: the framing splits on \r, \r\n and
# \n alike, so a log's "\r" comes back as "\n". That is a property of the wire
# format (listed in the PR as an owner decision), so CR is left out here.
WAIT_TEXT = st.text(st.characters(blacklist_characters="\r"), max_size=40)


@PROPS
@given(text=WAIT_TEXT, chunk=st.integers(1, 9))
def test_wait_delivers_the_whole_log_and_resumes_exactly_at_every_id(
    client_logs, monkeypatch, text, chunk
):
    client, logs_dir = client_logs
    monkeypatch.setattr(jobs_routes_mod, "WAIT_STREAM_CHUNK_BYTES", chunk)
    raw = text.encode("utf-8")
    job_id = _terminal_job_with_log(client, logs_dir, raw)

    events = _sse(client.get(f"/wait/{job_id}").text)
    assert events[-1][0] == "terminal"
    logs = [(i, d) for e, i, d in events if e == "log"]
    assert "".join(d for _, d in logs) == text
    ids = [int(i) for i, _ in logs]
    assert ids == sorted(ids)
    for i in ids:
        # Every id is a character boundary, and resuming there yields the rest.
        rest = raw[i:].decode("utf-8")  # raises if i split a character
        resumed = _sse(client.get(f"/wait/{job_id}", params={"offset": i}).text)
        assert "".join(d for e, _, d in resumed if e == "log") == rest
        assert resumed[-1][0] == "terminal"


# ---------------------------------------------------------------------------
# /jobs listing
# ---------------------------------------------------------------------------


@PROPS
@given(n=st.integers(0, 7), limit=st.integers(1, 9), offset=st.integers(0, 10))
def test_list_pages_are_slices_of_the_full_newest_first_listing(client, n, limit, offset):
    project = f"p{n}-{limit}-{offset}"  # isolates this example's rows
    for _ in range(n):
        r = client.post("/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": project})
        assert r.status_code == 200, r.text
    full = client.get("/jobs", params={"project": project})
    ids = [j["id"] for j in full.json()]
    assert ids == sorted(ids, reverse=True)
    assert len(ids) == n and full.headers["X-Total-Count"] == str(n)

    page = client.get("/jobs", params={"project": project, "limit": limit, "offset": offset})
    assert page.status_code == 200, page.text
    assert [j["id"] for j in page.json()] == ids[offset : offset + limit]
    assert page.headers["X-Total-Count"] == str(n)


# ---------------------------------------------------------------------------
# /jobs/{id}/complete
# ---------------------------------------------------------------------------


@PROPS
@given(
    exit_code=st.none() | st.integers(-(2**31), 2**31),
    repeat_exit=st.none() | st.integers(-5, 5),
)
def test_complete_derives_the_state_from_the_exit_code_and_is_final(client, exit_code, repeat_exit):
    r = client.post("/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a"})
    job_id = r.json()["id"]
    with client.app.state.engine.begin() as conn:
        conn.execute(
            update(Job)
            .where(Job.id == job_id)
            .values(state=JobState.RUNNING.value, worker="w1", dispatch_seq=1)
        )
    body = {} if exit_code is None else {"exit_code": exit_code}
    first = client.post(f"/jobs/{job_id}/complete", json=body)
    assert first.status_code == 200, first.text
    expected = "completed" if exit_code in (0, None) else "failed"
    assert first.json()["state"] == expected
    assert first.json()["exit_code"] == exit_code

    # Terminal is terminal: a later report, whatever it says, changes nothing.
    again = client.post(f"/jobs/{job_id}/complete", json={"exit_code": repeat_exit})
    assert again.status_code == 200, again.text
    assert again.json()["state"] == expected
    assert again.json()["exit_code"] == exit_code
