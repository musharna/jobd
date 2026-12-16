"""Fuzz audit of jobd's parsers and decoders of external input.

`tests/property/test_entrypoint_fuzz.py` already drives the broker's HTTP
routes, the MCP tools and the CLI with arbitrary arguments. This module covers
what that net does not reach: the files and replies jobd decodes on its own
(events.jsonl, CTestCostData.txt, `/proc/<pid>/stat`, `cgroup.procs`, the three
YAML config files and the runtime priority overlay, the broker's replies to
the worker and the client) and the strings inside a JSON body that are valid
JSON yet cannot be written back out.

Every property says one of two things: the decoder returns exactly the value
an oracle built from the input says it should, or it refuses with its own
documented error, never an unexpected exception type and never a 5xx. Each
test carries its positive control: the legitimate input beside the hostile
one, read back exactly.

A test marked `xfail(strict=True)` reproduces a bug found by this audit; its
`reason` is the one-line description, and it turns into a failure (XPASS) the
day the bug is fixed, so the marker is removed with the fix.

Deterministic (`derandomize=True`, no example database) and bounded. Nothing
here starts a broker service, a worker, a systemd scope or a GPU process: the
broker is the real app in process on a throwaway SQLite file, and the only
processes started are copies of `sleep` that the tests kill.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import jobd.worker.job_worker as jw
from jobd import auth, cgroup_walk, config, ctest_eta, events, matcher, procident, strict_json
from jobd.app import build_app
from jobd.client import BrokerRefusal, BrokerServerError, JobdClient
from jobd.mcp.errors import map_broker_refusal
from jobd.models import JobRequires
from jobd.worker import adopt

FUZZ = settings(
    derandomize=True,
    database=None,
    deadline=None,
    max_examples=80,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

LINUX = sys.platform.startswith("linux")

# Text without lone surrogates: what a UTF-8 file or body can carry.
TEXT = st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=12)
FINITE = st.floats(allow_nan=False, allow_infinity=False)
JSON_VALUES = st.recursive(
    st.none() | st.booleans() | st.integers(-(2**70), 2**70) | FINITE | TEXT,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(TEXT, inner, max_size=3),
    max_leaves=10,
)


def _broker(tmp: Path, *, classifier: str = "rules: []\n") -> tuple[TestClient, Path]:
    """The real broker app on a throwaway SQLite file, answering 5xx as a status
    (not a raised exception) so a test reads exactly what a caller would see."""
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "projects.yaml").write_text("projects:\n  p: {priority: 50}\n")
    (tmp / "profiles.yaml").write_text("profiles: {}\n")
    (tmp / "classifier.yaml").write_text(classifier)
    app = build_app(
        db_url=f"sqlite:///{tmp}/jobd.db",
        projects_path=tmp / "projects.yaml",
        profiles_path=tmp / "profiles.yaml",
        classifier_path=tmp / "classifier.yaml",
        logs_path=tmp / "logs",
        project_overrides_path=tmp / "project-priorities.yaml",
    )
    return TestClient(app, raise_server_exceptions=False), tmp / "logs"


@pytest.fixture(scope="module")
def shared_broker(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JOBD_ALLOW_NO_AUTH", "1")
        mp.setenv("JOBD_DISABLE_TAILNET_ACL", "1")
        yield _broker(tmp_path_factory.mktemp("audit-fuzz-broker"))


def _post_raw(client: TestClient, path: str, body: str | bytes):
    return client.post(path, content=body, headers={"content-type": "application/json"})


def _has_non_finite(v) -> bool:
    if isinstance(v, float):
        return not math.isfinite(v)
    if isinstance(v, list):
        return any(_has_non_finite(x) for x in v)
    if isinstance(v, dict):
        return any(_has_non_finite(x) for x in v.values())
    return False


# --- strict_json: the decoder every broker route reads its body with ---------


@FUZZ
@given(value=JSON_VALUES, indent=st.none() | st.integers(0, 2))
def test_strict_json_reads_every_finite_document_as_the_standard_library_does(value, indent):
    doc = json.dumps(value, indent=indent)
    assert strict_json.loads(doc) == value
    assert strict_json.loads(doc.encode()) == value
    assert strict_json.decode_str(doc) == value


@FUZZ
@given(value=JSON_VALUES, bad=st.sampled_from([math.nan, math.inf, -math.inf]))
def test_strict_json_refuses_a_non_finite_number_wherever_it_sits(value, bad):
    good = json.dumps({"ok": value})
    assert strict_json.loads(good) == {"ok": value}  # positive control
    doc = json.dumps({"ok": value, "bad": [value, {"x": bad}]})
    assert _has_non_finite(json.loads(doc))  # the standard library reads it
    token = json.dumps(bad)
    for read in (strict_json.loads, strict_json.decode_str):
        with pytest.raises(json.JSONDecodeError) as caught:
            read(doc)
        assert caught.value.msg == f"{token} is not valid JSON"


_REFUSED = object()


@FUZZ
@given(text=st.text(alphabet='[]{}",:-+.0123456789eEtrufalsnNIiyx ', max_size=30))
@example(text="[1, NaN]")
@example(text='{"a": [1, 2.5, "x"]}')
def test_strict_json_on_any_text_agrees_with_the_standard_library_or_refuses(text):
    try:
        expected = json.loads(text)
    except json.JSONDecodeError:
        expected = _REFUSED
    try:
        got = strict_json.loads(text)
    except json.JSONDecodeError:
        got = _REFUSED
    if expected is not _REFUSED and _has_non_finite(expected):
        assert got is _REFUSED
    else:
        assert got == expected or (got is _REFUSED and expected is _REFUSED)
    assert strict_json.loads('{"a": [1, 2.5, "x"]}') == {"a": [1, 2.5, "x"]}


ROUTE_BODIES = {
    "/heartbeat": (
        {
            "host": "@S@",
            "free_vram_gb": 0,
            "unregistered_vram_gb": 0,
            "free_ram_gb": 1,
            "idle_cpus": 1,
        },
        200,
    ),  # fmt: skip
    "/submit": ({"cmd": ["true"], "cwd": "/tmp", "project": "@S@", "dry_run": True}, 200),
    "/events": ({"source": "hook", "event": "@S@", "payload": {}}, 204),
}


@pytest.mark.xfail(
    strict=True,
    reason="strict_json.loads accepts a \\uD800-\\uDFFF escape, so a lone surrogate "
    "reaches SQLite or a 422 echo and every JSON route answers 500",
)
@FUZZ
@given(route=st.sampled_from(sorted(ROUTE_BODIES)), cp=st.integers(0xD800, 0xDFFF))
def test_a_json_string_holding_a_lone_surrogate_is_refused_not_a_server_error(
    shared_broker, route, cp
):
    client, _ = shared_broker
    template, ok_status = ROUTE_BODIES[route]
    good = json.dumps(template).replace("@S@", "h")
    assert _post_raw(client, route, good).status_code == ok_status  # positive control
    bad = json.dumps(template).replace("@S@", f"\\u{cp:04x}")
    assert strict_json.loads(bad) != strict_json.loads(good)  # the escape is read
    r = _post_raw(client, route, bad)
    assert 400 <= r.status_code < 500, (route, hex(cp), r.status_code, r.text[:200])


# --- events.jsonl: the reverse reader and GET /events ------------------------


LINE_PIECES = st.sampled_from([b"\n", b"{}", "é".encode(), b"\xff", b"a" * 7, b"\r", b" "])


@FUZZ
@given(
    content=st.binary(max_size=200) | st.lists(LINE_PIECES, max_size=60).map(b"".join),
    chunk=st.integers(1, 70),
)
def test_the_reverse_line_reader_yields_every_line_newest_first_at_any_chunk_size(
    tmp_path, content, chunk
):
    path = tmp_path / "events.jsonl"
    path.write_bytes(content)
    expected = [ln.decode("utf-8", "replace") for ln in content.split(b"\n") if ln][::-1]
    assert list(events._iter_lines_reverse(path, chunk_size=chunk)) == expected
    # positive control: the production chunk size reads the same lines
    assert list(events._iter_lines_reverse(path)) == expected


GARBAGE_LINES = st.sampled_from(["{", "NaN", '{"ts": Infinity}', "}{", "", "   ", '{"a": 1'])


@FUZZ
@given(
    sources=st.lists(st.sampled_from(["hook", "worker", "mcp"]), min_size=0, max_size=25),
    steps=st.lists(st.integers(0, 4000), min_size=25, max_size=25),
    garbage=st.lists(st.tuples(st.integers(0, 30), GARBAGE_LINES), max_size=5),
    rotated_upto=st.integers(0, 25),
    limit=st.integers(1, 30),
    cutoff_at=st.none() | st.integers(0, 30),
)
def test_read_events_returns_the_newest_matching_rows_and_skips_malformed_lines(
    tmp_path, sources, steps, garbage, rotated_upto, limit, cutoff_at
):
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    rows, t = [], t0
    for i, source in enumerate(sources):
        t += timedelta(seconds=steps[i])
        rows.append({"ts": t.isoformat(), "source": source, "event": "e", "n": i})
    lines = [json.dumps(r) for r in rows]
    for at, junk in sorted(garbage, reverse=True):
        lines.insert(min(at, len(lines)), junk)
    split = min(rotated_upto, len(lines))
    for name in (events.EVENTS_FILENAME, events.ROTATED_FILENAME):
        (tmp_path / name).unlink(missing_ok=True)
    if split:
        (tmp_path / events.ROTATED_FILENAME).write_text("\n".join(lines[:split]) + "\n")
    (tmp_path / events.EVENTS_FILENAME).write_text("\n".join(lines[split:]) + "\n")

    cutoff = None
    if cutoff_at is not None and rows:
        cutoff = datetime.fromisoformat(rows[min(cutoff_at, len(rows) - 1)]["ts"])
    wanted = [
        r for r in rows
        if r["source"] == "hook" and (cutoff is None or datetime.fromisoformat(r["ts"]) >= cutoff)
    ]  # fmt: skip
    got = events.read_events(
        tmp_path, match=lambda r: r.get("source") == "hook", cutoff=cutoff, limit=limit
    )
    assert got == wanted[-limit:]


@pytest.mark.xfail(
    strict=True,
    reason="POST /events stores a payload nested ~1000 deep that the strict reader "
    "cannot decode (RecursionError), and every later GET /events answers 500",
)
def test_an_event_the_broker_accepted_never_makes_reading_events_a_server_error(tmp_path):
    client, _ = _broker(tmp_path)
    shallow = {"source": "hook", "event": "shallow", "payload": {"a": [[[1]]]}}
    assert _post_raw(client, "/events", json.dumps(shallow)).status_code == 204
    r = client.get("/events")
    assert r.status_code == 200
    assert [(e["event"], e["payload"]) for e in r.json()] == [("shallow", {"a": [[[1]]]})]
    # Seeded scan: where a body stops parsing depends on the interpreter's
    # recursion limit and the stack below the route, so try every depth around
    # it. Any depth the broker accepts must stay readable.
    for depth in [*range(700, 1101, 2), 1500, 3000, 6000, 9000]:
        body = b'{"source":"hook","event":"deep","payload":{"a":' + b"[" * depth
        body += b"]" * depth + b"}}"
        if _post_raw(client, "/events", body).status_code != 204:
            continue
        r = client.get("/events")
        assert r.status_code == 200, (depth, r.status_code)
        assert r.json()[0]["event"] == "shallow"


@pytest.mark.xfail(
    strict=True,
    reason="read_events skips only JSONDecodeError, so an events.jsonl line that is JSON "
    "but not an object makes GET /events answer 500 or return that value as an event",
)
@pytest.mark.parametrize("line", ["5", "null", '"source"', '["source"]'])
@pytest.mark.parametrize("since", [None, "1h"])
def test_a_line_that_is_json_but_not_an_event_is_skipped_like_any_malformed_line(
    tmp_path, line, since
):
    client, logs = _broker(tmp_path)
    ev = {"source": "hook", "event": "kept", "payload": {"k": 1}}
    assert _post_raw(client, "/events", json.dumps(ev)).status_code == 204
    params = {"since": since} if since else {}
    before = client.get("/events", params=params)
    assert before.status_code == 200
    assert [(e["event"], e["payload"]) for e in before.json()] == [("kept", {"k": 1})]
    with (logs / events.EVENTS_FILENAME).open("a") as f:
        f.write(line + "\n")
    after = client.get("/events", params=params)
    assert after.status_code == 200, after.text[:200]
    assert after.json() == before.json()


# --- /proc/<pid>/stat --------------------------------------------------------


@FUZZ
@given(
    comm=st.text(max_size=20),
    state=st.sampled_from("RSDZTtXIW"),
    nums=st.lists(st.integers(0, 2**63), min_size=19, max_size=49),
    pid=st.integers(1, 2**22),
)
@example(comm="a) b (c", state="S", nums=list(range(19)), pid=7)
def test_parse_stat_reads_field_22_whatever_the_process_name_holds(comm, state, nums, pid):
    line = f"{pid} ({comm}) {state} " + " ".join(map(str, nums)) + "\n"
    assert procident.parse_stat(line) == procident.ProcStat(start_ticks=nums[18], state=state)


@FUZZ
@given(text=st.text(max_size=80) | st.text(alphabet="0123456789 ()SRZ-", max_size=120))
def test_parse_stat_on_any_text_returns_a_stat_or_raises_value_error(text):
    try:
        st_ = procident.parse_stat(text)
    except ValueError:
        pass
    else:
        tail = text.rpartition(")")[2].split()
        assert st_ == procident.ProcStat(start_ticks=int(tail[19]), state=tail[0])
    assert procident.parse_stat("1 (x) S" + " 0" * 18 + " 99") == procident.ProcStat(99, "S")


def _spawn_named_sleep(directory: Path, name: str) -> subprocess.Popen:
    """A copy of `sleep` named `name`, returned once the kernel shows the new
    name in /proc/<pid>/comm (between fork and exec it is still pytest's)."""
    exe = directory / name
    shutil.copy(shutil.which("sleep") or "/bin/sleep", exe)
    proc = subprocess.Popen([str(exe), "30"])
    want = os.fsencode(name)[:15]
    comm = Path(f"/proc/{proc.pid}/comm")
    deadline = time.monotonic() + 10
    while comm.read_bytes().rstrip(b"\n") != want:
        assert time.monotonic() < deadline, "never exec'd"
        time.sleep(0.01)
    return proc


def _raw_start_ticks(pid: int) -> int:
    return int(Path(f"/proc/{pid}/stat").read_bytes().rpartition(b")")[2].split()[19])


@pytest.mark.skipif(not LINUX or shutil.which("sleep") is None, reason="needs Linux /proc")
@pytest.mark.xfail(
    strict=True,
    reason="procident.read_stat decodes /proc/<pid>/stat as UTF-8, so a process whose "
    "15-byte comm cuts a multi-byte character cannot be read (UnicodeDecodeError)",
)
def test_read_stat_reads_a_live_process_whose_name_is_not_valid_utf8(tmp_path):
    ok = _spawn_named_sleep(tmp_path, "plain-sleeper")
    # 14 ASCII bytes then 'é' (2 bytes): the kernel keeps 15 bytes of the name,
    # cutting the character in half.
    bad = _spawn_named_sleep(tmp_path, "abcdefghijklmné-x")
    try:
        assert procident.read_stat(ok.pid).start_ticks == _raw_start_ticks(ok.pid)
        assert Path(f"/proc/{bad.pid}/comm").read_bytes() == b"abcdefghijklmn\xc3\n"
        assert procident.read_stat(bad.pid).start_ticks == _raw_start_ticks(bad.pid)
    finally:
        for p in (ok, bad):
            p.kill()
            p.wait()


# --- cgroup.procs ------------------------------------------------------------


JUNK_PROC_LINES = st.sampled_from(["", "   ", "abc", "1.5", "0x1f", "pid", "-", "12a"])


@FUZZ
@given(
    entries=st.lists(
        st.integers(1, 2**22).map(lambda p: ("pid", p))
        | JUNK_PROC_LINES.map(lambda j: ("junk", j)),
        max_size=12,
    ),
    pad=st.sampled_from(["", " ", "\t"]),
)
def test_list_scope_pids_returns_exactly_the_pids_in_order(tmp_path, entries, pad):
    text = "".join(f"{pad}{v}{pad}\n" for _, v in entries)
    (tmp_path / "cgroup.procs").write_text(text)
    assert cgroup_walk.list_scope_pids(tmp_path) == [v for k, v in entries if k == "pid"]
    assert cgroup_walk.list_scope_pids(tmp_path / "gone") == []  # no file: no pids


@pytest.mark.xfail(
    strict=True,
    reason="cgroup_walk.list_scope_pids returns the 0 cgroup v2 writes for a member "
    "outside the reader's PID namespace, and kill_scope then calls os.kill(0, SIGKILL)",
)
def test_a_zero_in_cgroup_procs_is_never_signalled(tmp_path, monkeypatch):
    # Kernel format: cgroup_procs_show prints task_pid_vnr(), which is 0 for a
    # task the reader's PID namespace cannot see.
    (tmp_path / "cgroup.procs").write_text("4242\n0\n")
    kills: list[tuple[int, int]] = []
    monkeypatch.setattr(cgroup_walk.os, "kill", lambda pid, sig: kills.append((pid, sig)))
    attempted = cgroup_walk.kill_scope(tmp_path)
    assert (4242, signal.SIGKILL) in kills  # positive control: the real pid is signalled
    assert kills == [(4242, signal.SIGKILL)]
    assert attempted == [4242]


# --- CTestCostData.txt -------------------------------------------------------


NAME = st.lists(st.from_regex(r"[A-Za-z0-9_.:/]{1,8}", fullmatch=True), min_size=1, max_size=3)


@FUZZ
@given(
    rows=st.lists(
        st.tuples(NAME, st.integers(0, 10**6), st.floats(0, 1e6, allow_nan=False)), max_size=8
    ),
    after=st.text(max_size=40),
)
def test_the_cost_file_parser_reads_every_row_up_to_the_separator(tmp_path, rows, after):
    body = "".join(f"{' '.join(n)}  {c}\t{cost!r}\n" for n, c, cost in rows)
    path = tmp_path / "CTestCostData.txt"
    path.write_text(body + "---\n" + after)
    assert ctest_eta._parse_cost_file(path) == [(" ".join(n), c, cost) for n, c, cost in rows]


@FUZZ
@given(text=st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=80))
def test_the_cost_file_parser_never_raises_on_any_utf8_text(tmp_path, text):
    path = tmp_path / "CTestCostData.txt"
    path.write_text(text, encoding="utf-8")
    rows = ctest_eta._parse_cost_file(path)
    assert all(
        isinstance(n, str) and isinstance(c, int) and isinstance(s, float) for n, c, s in rows
    )
    path.write_text("t1 3 1.5\n")
    assert ctest_eta._parse_cost_file(path) == [("t1", 3, 1.5)]


def _ctest_job(client: TestClient, cwd: Path) -> httpx.Response:
    return client.post(
        "/submit", json={"cmd": ["ctest", "-R", "t"], "cwd": str(cwd), "project": "p"}
    )


@pytest.mark.xfail(
    strict=True,
    reason="ctest_eta._parse_cost_file reads 'inf'/'nan' costs as floats, so POST /submit "
    "queues the job and then answers 500 rendering a non-finite ETA",
)
@pytest.mark.parametrize("cost", ["inf", "nan", "1e999"])
def test_a_non_finite_ctest_cost_never_breaks_the_submit_answer(tmp_path, monkeypatch, cost):
    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")
    client, _ = _broker(tmp_path / "b")
    cost_file = tmp_path / "src" / "build" / "Testing" / "Temporary" / "CTestCostData.txt"
    cost_file.parent.mkdir(parents=True)
    cost_file.write_text("t1 1 2.5\n")
    first = _ctest_job(client, tmp_path / "src")
    assert first.status_code == 200
    assert (first.json()["eta_p50_s"], first.json()["eta_basis"]) == (2.5, "ctest-cost-K=1")

    cost_file.write_text(f"t1 1 2.5\nt2 1 {cost}\n")
    second = _ctest_job(client, tmp_path / "src")
    assert len(client.get("/jobs").json()) == 2  # the job was queued either way
    assert second.status_code == 200, second.text[:200]
    assert second.json()["eta_p50_s"] in (None, 2.5)


@pytest.mark.xfail(
    strict=True,
    reason="ctest_eta._parse_cost_file catches only OSError, so a CTestCostData.txt that "
    "is not UTF-8 raises UnicodeDecodeError and GET /jobs/{id} answers 500",
)
def test_a_cost_file_that_is_not_utf8_never_breaks_reading_the_job(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")
    client, _ = _broker(tmp_path / "b")
    cost_file = tmp_path / "src" / "build" / "Testing" / "Temporary" / "CTestCostData.txt"
    cost_file.parent.mkdir(parents=True)
    cost_file.write_text("t1 1 2.5\n")
    job_id = _ctest_job(client, tmp_path / "src").json()["id"]
    r = client.get(f"/jobs/{job_id}")
    assert (r.status_code, r.json()["eta_p50_s"]) == (200, 2.5)  # positive control

    cost_file.write_bytes(b"t\xff9 1 7.0\nt1 1 2.5\n")
    r = client.get(f"/jobs/{job_id}")
    assert r.status_code == 200, r.text[:200]
    assert r.json()["eta_p50_s"] in (None, 2.5)


# --- YAML config files -------------------------------------------------------


@FUZZ
@given(
    priorities=st.dictionaries(
        TEXT.filter(lambda s: s.strip() != ""),
        st.integers(-(10**6), 10**6) | st.floats(-1e6, 1e6) | st.booleans() | TEXT | st.none(),
        max_size=5,
    )
)
def test_the_priority_overlay_loads_each_usable_value_clamped_and_skips_the_rest(
    tmp_path, priorities
):
    import yaml

    path = tmp_path / "project-priorities.yaml"
    path.write_text(yaml.safe_dump({"priorities": priorities}))
    expected = {}
    for name, v in priorities.items():
        try:
            expected[str(name)] = max(0, min(100, int(v)))
        except (TypeError, ValueError):
            continue
    assert config.load_project_overrides(path) == expected
    path.write_text("priorities:\n  p: 65\n")
    assert config.load_project_overrides(path) == {"p": 65}  # positive control


@pytest.mark.xfail(
    strict=True,
    reason="load_project_overrides lets OverflowError (.inf) and a YAML syntax error "
    "escape, so a damaged optional overlay stops the broker from starting",
)
@pytest.mark.parametrize(
    "overlay", ["priorities:\n  a: .inf\n  b: 70\n", "priorities:\n  a: [\n  b: 70\n"]
)
def test_a_damaged_priority_overlay_never_stops_the_broker_from_starting(tmp_path, overlay):
    client, _ = _broker(tmp_path / "ok")
    assert client.get("/projects").json()["p"]["priority"] == 50  # positive control
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "project-priorities.yaml").write_text(overlay)
    client, _ = _broker(bad)  # build_app loads the overlay
    assert client.get("/projects").json()["p"]["priority"] == 50


@FUZZ
@given(roots=st.lists(st.text(alphabet="/.ab-_ ", max_size=12), max_size=4))
@example(roots=["//home/x/", "/a/./b"])
def test_project_roots_are_normalised_absolute_or_refused_with_value_error(roots):
    try:
        got = config._parse_roots(roots, "p")
    except ValueError as e:
        assert str(e).startswith("projects.yaml 'p': ")
        return
    assert len(got) == len(roots)
    for r in got:
        assert r.startswith("/") and not r.startswith("//") and r != "/"
        assert ".." not in r.split("/")
    assert config._parse_roots(["//home/x/"], "p") == ["/home/x"]


@pytest.mark.xfail(
    strict=True,
    reason="config loaders let a wrong-shaped entry escape as TypeError/KeyError/"
    "AttributeError instead of the documented ValueError naming the file",
)
@pytest.mark.parametrize(
    ("filename", "text"),
    [
        ("projects.yaml", "projects:\n  p: {priority: null}\n"),
        ("projects.yaml", "projects:\n  2024: {priority: 5}\n"),
        ("profiles.yaml", "profiles:\n  gpu:\n"),
        ("classifier.yaml", "rules:\n  - {match: [], suggest_profile: s, confidence: low}\n"),
    ],
)
def test_a_wrong_shaped_config_entry_is_refused_as_value_error(tmp_path, filename, text):
    good = {
        "projects.yaml": "projects:\n  p: {priority: 5}\n",
        "profiles.yaml": "profiles:\n  gpu: {cpus: 2}\n",
        "classifier.yaml": "rules:\n  - {id: r, match: [], suggest_profile: s, confidence: low}\n",
    }

    def load(path: Path):
        if path.name == "projects.yaml":
            return config.load_effective_projects(path, tmp_path / "none.yaml")[0]
        if path.name == "profiles.yaml":
            return config.load_profiles(path)
        return config.load_classifier_rules(path)

    ok = tmp_path / "ok"
    ok.mkdir()
    (ok / filename).write_text(good[filename])
    loaded = load(ok / filename)
    assert len(loaded) == (2 if filename == "projects.yaml" else 1)  # positive control

    (tmp_path / filename).write_text(text)
    try:
        load(tmp_path / filename)
    except ValueError as e:
        assert filename in str(e) or "validation error" in str(e)
    # (a load that succeeds is also an answer: the entry was understood)


CLASSIFIER_RULE = (
    "rules:\n  - id: r\n    match:\n      - {command_regex: 'train', command_contains: lora}\n"
    "      - {MATCH}\n    suggest_profile: gpu\n    confidence: {CONF}\n"
)


@pytest.mark.xfail(
    strict=True,
    reason="load_classifier_rules stores an invalid regex, a non-string substring or an "
    "unknown confidence unchecked, and every later POST /classify answers 500",
)
@pytest.mark.parametrize(
    ("match", "confidence"),
    [("command_regex: '('", "high"), ("command_contains: 5", "high"),
     ("command_contains: never", "certain")],
)  # fmt: skip
def test_a_classifier_file_the_broker_loads_never_makes_classify_a_server_error(
    tmp_path, match, confidence
):
    good = CLASSIFIER_RULE.replace("{MATCH}", "command_contains: never").replace("{CONF}", "high")
    client, _ = _broker(tmp_path / "ok", classifier=good)
    r = client.post("/classify", json={"cmd": "python train.py"})
    assert (r.status_code, r.json()["rule_id"], r.json()["heavy"]) == (200, "r", True)

    text = CLASSIFIER_RULE.replace("{MATCH}", match).replace("{CONF}", confidence)
    try:
        client, _ = _broker(tmp_path / "bad", classifier=text)
    except ValueError:
        return  # refused at load: the operator is told at boot, not per request
    for cmd in ("python train.py", "ls -l"):
        r = client.post("/classify", json={"cmd": cmd})
        assert r.status_code == 200, (cmd, r.status_code)


# --- worker and broker read the same cuda-Ngb tag the same way ---------------


@FUZZ
@given(
    vram=st.floats(0, 1e6) | st.just(0.0),
    needs=st.lists(
        st.from_regex(r"cuda-[0-9_+ \-٠-٩]{0,6}gb", fullmatch=True) | TEXT | st.just("cuda-gb"),
        max_size=4,
    ),
    gpu=st.none() | st.booleans(),
)
@example(vram=0.0, needs=["cuda-16gb", "cuda-8gb"], gpu=None)
def test_the_worker_reads_a_jobs_vram_request_exactly_as_the_broker_does(vram, needs, gpu):
    broker = matcher.vram_request_gb(vram, JobRequires(needs=needs, gpu=gpu))
    job = {"vram_gb": vram, "requires": {"needs": needs, "gpu": gpu}}
    assert jw.effective_vram_request_gb_from_job(job) == broker
    assert matcher.vram_request_gb(0.0, JobRequires(needs=["cuda-16gb", "cuda-8gb"])) == 16.0


# --- the bearer token header -------------------------------------------------


@FUZZ
@given(header=st.none() | st.text(alphabet=st.characters(max_codepoint=255), max_size=30))
@example(header="Bearer s3cret-token\n")
@example(header="bearer s3cret-token")
def test_any_authorization_header_is_accepted_only_as_the_token_else_401(monkeypatch, header):
    monkeypatch.delenv("JOBD_ALLOW_NO_AUTH", raising=False)
    monkeypatch.setenv("JOBD_API_TOKEN", "s3cret-token\n")
    auth._check_token("Bearer s3cret-token")  # positive control
    matches = (
        header is not None
        and header.startswith("Bearer ")
        and header[len("Bearer ") :].strip() == "s3cret-token"
    )
    try:
        auth._check_token(header)
    except HTTPException as e:
        assert e.status_code == 401 and not matches
    else:
        assert matches


# --- the client's reading of a broker refusal --------------------------------


@FUZZ
@given(
    status=st.integers(400, 599),
    body=st.binary(max_size=40)
    | JSON_VALUES.map(lambda v: json.dumps(v).encode())
    | st.fixed_dictionaries({"detail": JSON_VALUES}).map(lambda v: json.dumps(v).encode()),
)
@example(status=404, body=b'{"detail": "no such job: 7"}')
def test_the_client_turns_any_error_reply_into_its_own_exception(status, body):
    jc = JobdClient(base_url="http://broker.invalid")
    jc._client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(status, content=body))
    )
    with jc:
        try:
            jc.status(7)
        except BrokerServerError as e:
            assert status >= 500 and e.status_code == status
        except BrokerRefusal as e:
            assert status < 500 and e.status_code == status
            mapped = map_broker_refusal(e)
            assert isinstance(mapped["kind"], str) and isinstance(mapped["message"], str)
            if body == b'{"detail": "no such job: 7"}':
                assert (mapped["kind"], mapped["message"]) == ("not_found", "no such job: 7")
        else:
            pytest.fail(f"a {status} was returned as a result")


# --- the adopted-job watcher's reading of GET /jobs/{id}/signal --------------


class _ScriptedClient:
    """The worker's broker client: GETs answered from a script, POSTs recorded."""

    def __init__(self, *answers: httpx.Response):
        self.answers = list(answers)
        self.posts: list[tuple[str, dict]] = []

    def get(self, path, **kw):
        return self.answers.pop(0)

    def post(self, path, **kw):
        self.posts.append((path, kw["json"]))
        return httpx.Response(200, json={})


def _not_json(b: bytes) -> bool:
    try:
        json.loads(b)
    except ValueError:
        return True
    return False


SIGNAL_REPLIES = (
    st.binary(max_size=30).filter(_not_json).map(lambda b: (httpx.Response(200, content=b), None))
    | st.sampled_from([b"<html>proxy error</html>", b"", b"\xff\xfe"]).map(
        lambda b: (httpx.Response(200, content=b), None)
    )
    | (JSON_VALUES.filter(lambda v: not isinstance(v, dict))).map(
        lambda v: (httpx.Response(200, json=v), None)
    )
    | (st.none() | st.sampled_from(["cancel", "preempt"]) | TEXT).map(
        lambda s: (httpx.Response(200, json={"signal": s}), s)
    )
)


@pytest.mark.xfail(
    strict=True,
    reason="_watch_adopted_job's signal poll calls r.json().get() unguarded, so one 200 "
    "reply that is not a JSON object ends the watch and reports the live job failed",
)
@FUZZ
@given(reply=SIGNAL_REPLIES)
@example(reply=(httpx.Response(200, text="<html>bad gateway</html>"), None))
def test_an_unreadable_signal_reply_is_not_a_signal_and_the_watch_goes_on(reply):
    first, expected = reply
    job = {"id": 31, "adopt_pid": 4242, "adopt_start_ticks": 1000}
    polled: list = []

    def fake_watch(pid, start_ticks, *, poll_signal, **kw):
        polled.append(poll_signal())
        polled.append(poll_signal())
        return adopt.AdoptOutcome("cancelled", None) if polled[-1] == "cancel" else None

    client = _ScriptedClient(first, httpx.Response(200, json={"signal": "cancel"}))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(jw._adopt, "watch", fake_watch)
        jw._register_in_flight(job)
        try:
            jw._watch_adopted_job(client, dict(job), set(), threading.Event())
        finally:
            with jw._in_flight_lock:
                jw._in_flight.pop(31, None)
                jw._adopt_done.discard(31)
    # the second reply, a real cancel, is read: the watch did not end on the first
    assert polled == [expected, "cancel"]
    assert [(p, j["final_state"]) for p, j in client.posts] == [("/jobs/31/complete", "cancelled")]
