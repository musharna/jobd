"""Property tests for jobd.mcp.tools' main invariants.

The fake broker below honours the real GET /jobs contract the tools rely on
(state_filter, project, limit, offset, newest first, X-Total-Count over the
filtered set); `test_fake_broker_matches_the_real_one` drives the real app with
the same rows and checks the two agree, so the fake cannot drift into a belief.
Expected values are computed from the job set directly, never from the code
under test.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from jobd.mcp import tools
from jobd.mcp.tools import (
    MAX_WAIT_S,
    ArgumentError,
    _build_submit_payload,
    jobd_list,
    jobd_submit,
    parse_when,
)
from jobd.models import TERMINAL_STATES, JobState
from tests.mcp.test_audit_2026_09_22 import _hb, _real_broker_client

PROPS = settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)
ALL_STATES = [s.value for s in JobState]
T0 = datetime(2026, 10, 1, tzinfo=UTC)
NOW = datetime(2026, 12, 15, 12, tzinfo=UTC)


class FakeBroker:
    def __init__(self, rows: list[dict]) -> None:
        self.rows = sorted(rows, key=lambda r: r["id"], reverse=True)
        self.calls: list[dict] = []

    def list_jobs_with_total(self, *, state=None, project=None, limit=None, offset=0):
        self.calls.append({"state": state, "project": project, "limit": limit, "offset": offset})
        out = [
            r
            for r in self.rows
            if (not state or r["state"] == state) and (not project or r["project"] == project)
        ]
        total = len(out)
        out = out[offset:]
        if limit is not None:
            out = out[:limit]
        return [dict(r) for r in out], total


@st.composite
def job_sets(draw, max_jobs: int = 25) -> list[dict]:
    n = draw(st.integers(0, max_jobs))
    ids = draw(st.lists(st.integers(1, 10_000), min_size=n, max_size=n, unique=True))
    rows = []
    for i in ids:
        state = draw(st.sampled_from(ALL_STATES))
        fin = None
        if state in TERMINAL_STATES:
            fin = T0 + timedelta(minutes=draw(st.integers(0, 60 * 24 * 30)))
        rows.append(
            {
                "id": i,
                "state": state,
                "project": draw(st.sampled_from(["a", "b"])),
                "worker": None,
                "submitted_at": (T0 - timedelta(days=60)).isoformat(),
                "started_at": (fin - timedelta(seconds=5)).isoformat() if fin else None,
                "finished_at": fin.isoformat() if fin else None,
            }
        )
    return rows


def _check_page(out: dict, matching: list[dict], limit: int) -> None:
    ids = [j["job_id"] for j in out["jobs"]]
    newest = sorted((r["id"] for r in matching), reverse=True)
    assert len(ids) == len(set(ids)), "a job listed twice"
    assert ids == newest[:limit], (ids, newest)
    assert out.get("truncated", 0) == len(matching) - len(ids)
    assert "truncated" not in out or out["truncated"] > 0
    by_id = {r["id"]: r for r in matching}
    for j in out["jobs"]:
        assert j["state"] == by_id[j["job_id"]]["state"]
        assert set(j) == set(tools._LIST_SUMMARY_FIELDS)


@PROPS
@given(
    rows=job_sets(),
    states=st.none() | st.lists(st.sampled_from(ALL_STATES), max_size=12),
    project=st.none() | st.sampled_from(["a", "b"]),
    limit=st.integers(-5, 260),
)
def test_list_returns_the_newest_matching_jobs_once_with_exact_counts(rows, states, project, limit):
    broker = FakeBroker(rows)
    args: dict = {"limit": limit}
    if states is not None:
        args["state"] = states
    if project is not None:
        args["project"] = project
    out = jobd_list(broker, args)

    named = tools._LIST_DEFAULT_STATES if states is None else (states or ALL_STATES)
    in_project = [r for r in rows if project is None or r["project"] == project]
    matching = [r for r in in_project if r["state"] in named]
    _check_page(out, matching, max(1, min(limit, 200)))
    tally = Counter(r["state"] for r in in_project)
    assert out["counts"] == {s: tally.get(s, 0) for s in dict.fromkeys(named)}
    # Bounded: every broker read carries a limit no larger than the page.
    assert all(c["limit"] is not None and c["limit"] <= 200 for c in broker.calls)


class RacingBroker(FakeBroker):
    """A FakeBroker whose jobs change state between reads: after read k it
    applies every scheduled move for k. Moves go in any direction (a retry or
    a resurrect sends a job back to queued), each job moves at most once. A
    move naming an id the broker does not hold submits it, newest first."""

    def __init__(self, rows: list[dict], moves: dict[int, list[tuple[int, str]]]) -> None:
        super().__init__(rows)
        self.moves = moves
        # (state read, every job's state at that read), one per read.
        self.seen: list[tuple[str | None, dict[int, str]]] = []
        # The ids each read returned, one list per read.
        self.pages: list[list[int]] = []

    def list_jobs_with_total(self, **kw):
        self.seen.append((kw.get("state"), {r["id"]: r["state"] for r in self.rows}))
        out = super().list_jobs_with_total(**kw)
        self.pages.append([r["id"] for r in out[0]])
        for jid, state in self.moves.get(len(self.calls) - 1, []):
            hit = [r for r in self.rows if r["id"] == jid]
            for r in hit:
                r["state"] = state
            if not hit:
                self.rows.append({**_queued(jid), "state": state})
                self.rows.sort(key=lambda r: r["id"], reverse=True)
        return out


@PROPS
@given(
    rows=job_sets(max_jobs=12),
    states=st.lists(st.sampled_from(ALL_STATES), min_size=2, max_size=5, unique=True),
    limit=st.sampled_from([200]) | st.integers(1, 4),
    data=st.data(),
)
def test_list_never_loses_or_doubles_a_job_that_changes_state_mid_call(rows, states, limit, data):
    """Whatever the read order and the direction of a move: a job in a
    requested state before and after the call is listed exactly once, in a
    state it held during the call; no job is listed twice. Seen to fail on a
    single round of per-state reads (a job moved against the read order is on
    neither page) and on the unfixed concatenation (listed twice)."""
    before = {r["id"]: r["state"] for r in rows}
    # Existing jobs move; ids above every existing one are submitted.
    fresh = list(range(10_001, 10_005))
    movers = data.draw(st.lists(st.sampled_from(sorted(before) + fresh), unique=True))
    moves: dict[int, list[tuple[int, str]]] = {}
    for jid in movers:
        after_read = data.draw(st.integers(0, 3 * len(states)))
        moves.setdefault(after_read, []).append((jid, data.draw(st.sampled_from(ALL_STATES))))
    broker = RacingBroker(rows, moves)
    out = jobd_list(broker, {"state": states, "limit": limit})

    after = {r["id"]: r["state"] for r in broker.rows}
    listed = [j["job_id"] for j in out["jobs"]]
    assert len(listed) == len(set(listed)), "a job listed twice"
    for j in out["jobs"]:
        assert j["state"] in states
        assert j["state"] in (before.get(j["job_id"]), after[j["job_id"]]), j
    if limit >= len(broker.rows):  # whole pages (submissions included): nothing cut
        for jid in before:
            if before[jid] in states and after[jid] in states:
                assert jid in listed, (jid, before[jid], after[jid], moves)
    assert listed == sorted(listed, reverse=True)
    assert len(listed) <= limit
    assert len(broker.calls) <= 3 * len(states)
    _reply_is_consistent(out, broker, states)


def _reply_is_consistent(out: dict, broker: RacingBroker, states: list[str]) -> None:
    """`counts` and `truncated` describe exactly the jobs the reply accounts
    for, checked against the fake broker's own history (review of #300,
    rounds 2-4: each round's fix met one of these and broke another).

    - counts[s] is the jobs in `s` at the last read of `s`, plus each row
      shown under `s` that was not in `s` then (shown, so counted), and
      nothing else: a row carried over but not shown adds nothing.
    - len(jobs) + truncated == sum(counts), less each job the final round
      read under two states (its totals count that job twice).
    """
    for s in states:
        at_last_read = [snap for read, snap in broker.seen if read == s][-1]
        in_s = sum(1 for st_ in at_last_read.values() if st_ == s)
        not_in_s = sum(1 for j in out["jobs"] if j["state"] == s and at_last_read[j["job_id"]] != s)
        assert out["counts"][s] == in_s + not_in_s, (s, out, broker.moves)
    final_round = broker.pages[-len(states) :]
    read_twice = sum(map(len, final_round)) - len({i for page in final_round for i in page})
    truncated = out.get("truncated", 0)
    assert "truncated" not in out or truncated > 0
    assert len(out["jobs"]) + truncated == sum(out["counts"].values()) - read_twice, (
        out,
        broker.moves,
    )


@PROPS
@given(
    n=st.integers(3, 10),
    data=st.data(),
)
def test_list_counts_every_shown_row_when_cut_pages_never_settle(n, data):
    """The regime the round-3 and round-4 reviews found untested: a backlog
    over the limit (so the `queued` pages are cut) and rounds that never agree
    (jobs 1 and 2, the oldest, start running between rounds 1-2 and 2-3), plus
    random moves of the other jobs and random submissions at random reads.
    Seen to fail on the round-2 guard (whole pages only) and on the round-3
    floor rule (counts and truncated out of step)."""
    limit = data.draw(st.integers(1, n - 2))
    moves: dict[int, list[tuple[int, str]]] = {1: [(1, "running")], 3: [(2, "running")]}
    for jid in data.draw(st.lists(st.integers(3, n + 4), unique=True)):
        at = data.draw(st.integers(0, 5))
        moves.setdefault(at, []).append((jid, data.draw(st.sampled_from(ALL_STATES))))
    broker = RacingBroker([_queued(i) for i in range(1, n + 1)], moves)
    states = ["queued", "running"]
    out = jobd_list(broker, {"state": states, "limit": limit})
    listed = [j["job_id"] for j in out["jobs"]]
    assert len(listed) == len(set(listed)) and len(listed) <= limit
    assert listed == sorted(listed, reverse=True)
    _reply_is_consistent(out, broker, states)


def _queued(i: int) -> dict:
    return {"id": i, "state": "queued", "project": "a", "worker": None, "finished_at": None}


def test_list_keeps_a_job_the_last_round_missed_when_no_two_rounds_agree():
    """States read running-then-queued, reads 0..5 in three rounds. P and Q
    each start running between two rounds, so no two rounds agree; X starts
    running between the last round's `running` and `queued` reads and is on
    neither of its pages. Only the round before saw X: dropping it lists X
    nowhere though it was running or queued the whole call."""
    broker = RacingBroker(
        [_queued(1), _queued(2), _queued(3)],  # P=1, Q=2, X=3
        {1: [(1, "running")], 3: [(2, "running")], 4: [(3, "running")]},
    )
    out = jobd_list(broker, {"state": ["running", "queued"]})
    assert len(broker.calls) == 6  # three rounds: none agreed
    assert {j["job_id"]: j["state"] for j in out["jobs"]} == {
        1: "running",
        2: "running",
        3: "queued",  # the newest read that saw it
    }, out
    # The counts describe the same rows (review of #300, round 2): the last
    # round alone said queued=0 beside a row listed as queued.
    assert out["counts"] == {"running": 2, "queued": 1}, out["counts"]
    assert "truncated" not in out, out
    # Positive control: nothing moving, two rounds agree and the call stops.
    broker = RacingBroker([_queued(1), _queued(2), _queued(3)], {})
    out = jobd_list(broker, {"state": ["running", "queued"]})
    assert len(broker.calls) == 4
    assert [j["job_id"] for j in out["jobs"]] == [3, 2, 1]


def test_list_counts_a_shown_row_that_left_a_cut_page_and_no_other():
    """Review of #300, round 3. limit=2, six queued jobs, so every `queued`
    page is cut. Rounds never agree (job 1 starts running after round 1; job 6
    completes between rounds 2 and 3). Job 6 is on round 2's queued page and
    not round 3's, and it is still shown (as queued, from round 2). Round 3's
    queued page outranks every older queued job, so had job 6 still been
    queued it would have been on that page: it left, round 3's total does not
    count it, and as a shown row it is counted. The old guard (whole pages
    only) left `counts` and `truncated` one short."""
    rows = [_queued(i) for i in range(1, 7)]
    broker = RacingBroker(rows, {1: [(1, "running")], 3: [(6, "completed")]})
    out = jobd_list(broker, {"state": ["queued", "running"], "limit": 2})
    assert len(broker.calls) == 6  # three rounds, none agreed
    assert [(j["job_id"], j["state"]) for j in out["jobs"]] == [(6, "queued"), (5, "queued")]
    assert out["counts"] == {"queued": 5, "running": 1}, out["counts"]
    # Counted and not shown: 4, 3, 2 (queued) and 1 (running).
    assert out["truncated"] == 4, out
    assert len(out["jobs"]) + out["truncated"] == sum(out["counts"].values())

    # Positive control: round 2's queued rows (6, 5) are missing from round 3
    # only because jobs 7 and 8 were submitted and outrank them. They are not
    # shown, so they add nothing; they are still queued, past the page, and
    # round 3's total already has them.
    rows = [_queued(i) for i in range(1, 7)]
    broker = RacingBroker(rows, {1: [(1, "running")], 3: [(7, "queued"), (8, "queued")]})
    out = jobd_list(broker, {"state": ["queued", "running"], "limit": 2})
    assert len(broker.calls) == 6
    assert [j["job_id"] for j in out["jobs"]] == [8, 7]
    assert out["counts"] == {"queued": 7, "running": 1}, out["counts"]
    assert out["truncated"] == 6, out


def test_list_counts_and_truncated_agree_when_carried_rows_are_not_shown():
    """Review of #300, round 4, the reviewer's trace. limit=2; round 2's
    queued page is [10, 9] of 5. Between rounds 2 and 3 jobs 2, 3, 9 and 10
    complete and 22 and 23 are submitted, so round 3's queued page is
    [23, 22] of 3. Rows 9 and 10 are carried over from round 2 but not shown.
    They had left queued, and are in no total. The round-3 rule did not count
    them, but `max(matched, len(rows))` put them back into `truncated`: 2 shown
    + 3 truncated against counts summing to 4."""
    rows = [_queued(i) for i in (1, 2, 3, 4, 9, 10)]
    done = [(j, "completed") for j in (2, 3, 9, 10)]
    broker = RacingBroker(rows, {1: [(1, "running")], 3: [*done, (22, "queued"), (23, "queued")]})
    out = jobd_list(broker, {"state": ["queued", "running"], "limit": 2})
    assert len(broker.calls) == 6  # three rounds, none agreed
    assert [j["job_id"] for j in out["jobs"]] == [23, 22]
    assert out["counts"] == {"queued": 3, "running": 1}, out["counts"]
    # Counted and not shown: 4 (queued) and 1 (running).
    assert out["truncated"] == 2, out
    assert len(out["jobs"]) + out["truncated"] == sum(out["counts"].values())

    # Positive control: the same backlog with nothing moving after round 1
    # settles on rounds 2 and 3, and the same identity holds.
    broker = RacingBroker([_queued(i) for i in (1, 2, 3, 4, 9, 10)], {1: [(1, "running")]})
    out = jobd_list(broker, {"state": ["queued", "running"], "limit": 2})
    assert len(broker.calls) == 6
    assert [j["job_id"] for j in out["jobs"]] == [10, 9]
    assert out["counts"] == {"queued": 5, "running": 1}
    assert out["truncated"] == 4


def test_list_does_not_list_a_job_that_left_the_filter_once_the_reads_settle():
    """A job queued at the first round's `queued` read and completed before the
    next round left the filter. The first round disagrees with the second, the
    third agrees with the second, and the reply is that settled view: the job
    is not listed as queued and the counts agree with the rows. Stopping at two
    rounds and joining them would list it in a state it no longer has."""
    broker = RacingBroker(
        [_queued(1), _queued(2)],
        {0: [(2, "completed")]},  # after the first read (`queued`, round 1)
    )
    out = jobd_list(broker, {"state": ["queued", "running"]})
    assert len(broker.calls) == 6
    assert [j["job_id"] for j in out["jobs"]] == [1], out
    assert out["counts"] == {"queued": 1, "running": 0}
    assert "truncated" not in out
    # Positive control: the job still queued at the end is listed.
    broker = RacingBroker([_queued(1), _queued(2)], {})
    out = jobd_list(broker, {"state": ["queued", "running"]})
    assert [j["job_id"] for j in out["jobs"]] == [2, 1]


@PROPS
@given(
    rows=job_sets(),
    states=st.none() | st.lists(st.sampled_from(ALL_STATES), max_size=6),
    after_min=st.none() | st.integers(-100, 60 * 24 * 31),
    span_min=st.integers(1, 60 * 24 * 31),
    limit=st.integers(1, 30),
    page=st.integers(1, 7),
)
def test_finished_window_is_half_open_and_counts_cover_it(
    rows, states, after_min, span_min, limit, page
):
    after = T0 + timedelta(minutes=after_min) if after_min is not None else None
    before = (after or T0) + timedelta(minutes=span_min)
    args: dict = {"finished_before": before.isoformat(), "limit": limit}
    if after is not None:
        args["finished_after"] = after.isoformat()
    if states is not None:
        args["state"] = states
    broker = FakeBroker(rows)
    # A small page makes the scan cross page boundaries on small job sets.
    with patch.object(tools, "_WINDOW_PAGE", page):
        out = jobd_list(broker, args)

    wanted = list(dict.fromkeys(states)) if states else sorted(TERMINAL_STATES)
    matching = [
        r
        for r in rows
        if r["state"] in wanted
        and r["finished_at"]
        and (after is None or after <= datetime.fromisoformat(r["finished_at"]))
        and datetime.fromisoformat(r["finished_at"]) < before
    ]
    _check_page(out, matching, limit)
    tally = Counter(r["state"] for r in matching)
    assert out["counts"] == {s: tally.get(s, 0) for s in wanted}
    assert out["window"]["finished_before"] == before.isoformat()
    assert out["window"]["finished_after"] == (after.isoformat() if after else None)


def test_fake_broker_matches_the_real_one(app):
    """The fake's paging, filtering and X-Total-Count agree with the real app
    for every state, project and page split used above."""
    c = _real_broker_client(app)
    tc = c._client
    _hb(tc, "box")
    for i in range(7):
        r = tc.post(
            "/submit",
            json={"cmd": ["true"], "cwd": "/tmp", "project": "ab"[i % 2]},
        )
        assert r.status_code == 200, r.text
    real_rows = tc.get("/jobs").json()
    for j in real_rows[:3]:
        assert tc.post(f"/jobs/{j['id']}/cancel").status_code == 200
    real_rows = tc.get("/jobs").json()
    assert {r["state"] for r in real_rows} == {"queued", "cancelled"}  # rig sanity
    fake = FakeBroker(real_rows)
    for state in (None, "queued", "cancelled", "failed"):
        for project in (None, "a", "b"):
            for limit, offset in ((1, 0), (2, 1), (3, 3), (50, 0), (2, 6)):
                kw = {"state": state, "project": project, "limit": limit, "offset": offset}
                got_real = c.list_jobs_with_total(**kw)
                got_fake = fake.list_jobs_with_total(**kw)
                assert [r["id"] for r in got_real[0]] == [r["id"] for r in got_fake[0]], kw
                assert got_real[1] == got_fake[1], kw


# --- parse_when -----------------------------------------------------------------


@PROPS
@given(st.datetimes(timezones=st.timezones() | st.none()))
def test_parse_when_iso_round_trips_to_the_same_utc_instant(dt):
    try:
        expected = (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).astimezone(UTC)
    except OverflowError:
        expected = None  # the UTC instant is outside datetime's range
    text = dt.isoformat()
    if expected is None:
        try:
            parse_when("x", text, NOW)
        except ArgumentError:
            return
        raise AssertionError(f"{text!r} accepted though its UTC instant is out of range")
    got = parse_when("x", text, NOW)
    assert got == expected
    assert got.utcoffset() == timedelta(0)


@PROPS
@given(st.integers(1, 5000), st.sampled_from("hdw"), st.sampled_from(["", " "]))
def test_parse_when_relative_is_that_long_before_now(n, unit, pad):
    delta = timedelta(**{{"h": "hours", "d": "days", "w": "weeks"}[unit]: n})
    assert parse_when("x", f"{pad}{n}{pad}{unit}{pad}", NOW) == NOW - delta


@PROPS
@given(st.text(max_size=40))
def test_parse_when_returns_aware_utc_or_raises_argument_error(text):
    try:
        got = parse_when("finished_after", text, NOW)
    except ArgumentError as e:
        assert "finished_after" in str(e) and e.hint
        return
    assert got.utcoffset() == timedelta(0)


def test_parse_when_refuses_zero_and_garbage_and_accepts_the_valid_form():
    assert parse_when("w", "2h", NOW) == NOW - timedelta(hours=2)  # positive control
    for bad in ("0h", "2y", "", "yesterday", "99999999999999999999w"):
        try:
            parse_when("w", bad, NOW)
        except ArgumentError:
            continue
        raise AssertionError(f"{bad!r} accepted")


# --- _build_submit_payload --------------------------------------------------------


@PROPS
@given(
    first=st.fixed_dictionaries(
        {},
        optional={
            "needs": st.lists(st.text(max_size=5), max_size=3),
            "gpu": st.booleans(),
            "host": st.text(max_size=5),
            "dry_run": st.booleans(),
        },
    ),
    extra=st.dictionaries(st.sampled_from(["env", "priority", "max_retries"]), st.integers()),
)
def test_build_submit_payload_keeps_every_field_and_stamps_mcp(first, extra):
    args = {"command": "c", "project": "p", "cwd": "/w", **first, "extra": extra, "wait": True}
    out = _build_submit_payload(args)
    assert out == {
        "command": "c",
        "project": "p",
        "cwd": "/w",
        "submitted_via": "mcp",
        **first,
        **extra,
    }


# --- array wait --------------------------------------------------------------------


class ScriptedBroker:
    """An array submit whose members walk through scripted states, one per read
    (the last repeats)."""

    def __init__(self, script: dict[int, list[str]]) -> None:
        self.script = {j: list(s) for j, s in script.items()}
        self.reads = 0

    def submit(self, body):
        ids = sorted(self.script)
        return {"array_id": ids[0], "count": len(ids), "job_ids": ids, "warnings": ["w"]}

    def status(self, job_id):
        self.reads += 1
        seq = self.script[job_id]
        state = seq.pop(0) if len(seq) > 1 else seq[0]
        return {"id": job_id, "state": state, "exit_code": 0 if state == "completed" else None}


@PROPS
@given(
    script=st.dictionaries(
        st.integers(1, 500),
        st.lists(st.sampled_from(["queued", "running", "completed", "failed"]), min_size=1),
        min_size=1,
        max_size=6,
    ),
    timeout=st.integers(0, 400),
)
def test_array_wait_aggregate_agrees_with_its_members(script, timeout):
    now = [0.0]
    broker = ScriptedBroker(script)
    with (
        patch.object(tools.time, "monotonic", lambda: now[0]),
        patch.object(tools.time, "sleep", lambda s: now.__setitem__(0, now[0] + s)),
    ):
        out = jobd_submit(
            broker,
            {"command": "x", "project": "p", "cwd": "/w", "wait": True, "wait_timeout_s": timeout},
        )
    ids = sorted(script)
    assert [m["job_id"] for m in out["members"]] == ids == out["job_ids"]
    states = [m["state"] for m in out["members"]]
    assert out["states"] == dict(Counter(states))
    assert out["all_completed"] == all(s == "completed" for s in states)
    unfinished = any(s not in TERMINAL_STATES for s in states)
    assert out.get("timed_out", False) == unfinished
    assert ("hint" in out) == unfinished
    assert out.get("clamped", False) == (timeout > MAX_WAIT_S)
    assert out["warnings"] == ["w"]
    # Never waits past the (clamped) deadline by more than one poll interval.
    assert now[0] <= min(timeout, MAX_WAIT_S) + tools.POLL_INTERVAL_S


def test_read_states_counts_a_job_read_under_two_states_once():
    """One round: rows keyed by id (the later read wins), the broker's totals
    as counts, and `matched` counting a job read under two states once."""

    class Pages:
        def list_jobs_with_total(self, *, state, project, limit, offset=0):
            return {
                "queued": ([{"id": 9, "state": "queued"}, {"id": 7, "state": "queued"}], 5),
                "running": ([{"id": 7, "state": "running"}, {"id": 3, "state": "running"}], 2),
            }[state]

    rows, counts, matched = tools._read_states(Pages(), ["queued", "running"], None, 2)
    assert {i: r["state"] for i, r in rows.items()} == {9: "queued", 7: "running", 3: "running"}
    assert counts == {"queued": 5, "running": 2}
    assert matched == 6  # 7 jobs counted, one of them (7) twice
