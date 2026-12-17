"""Audit: time, timezone and locale (DST, naive vs aware, date formats,
non-UTF-8 locales, path conventions).

Every test pins exact values and carries a positive control beside its
negative assertion. Tests marked ``xfail(strict=True)`` reproduce a real bug
in the current code; each reason names the defect. They are strict, so the
day a fix lands they XPASS and fail the suite until the marker comes off.

Local time is moved with POSIX TZ rule strings (``EST5EDT,M3.2.0,M11.1.0``),
which libc parses without a tz database, so the zone exists on every Linux
host. The non-UTF-8 locale is the C locale with Python's UTF-8 mode and
locale coercion turned off, which every Linux host has; each such test first
checks, in the child, that the locale encoding really is ASCII.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from jobd.db import Job, Worker

REPO = Path(__file__).resolve().parents[1]

# US Eastern with its DST rules, as a POSIX TZ string (no tzdata needed).
# 2026 DST starts Sun 2026-03-08 02:00 EST (07:00Z), ends Sun 2026-11-01
# 02:00 EDT (06:00Z).
EASTERN = "EST5EDT,M3.2.0,M11.1.0"
# One second before the 2026 spring-forward instant, in UTC.
SPRING_EVE = datetime(2026, 3, 8, 6, 59, 59, tzinfo=UTC)


@pytest.fixture
def local_zone(monkeypatch):
    """Put the process in US Eastern (with DST) for the test, then restore."""
    monkeypatch.setenv("TZ", EASTERN)
    time.tzset()
    # Control: the zone took, and the spring-forward instant shows it (the
    # local wall clock jumps from 01:59:59 EST to 03:00:00 EDT).
    assert datetime.fromtimestamp(SPRING_EVE.timestamp()).hour == 1
    assert datetime.fromtimestamp(SPRING_EVE.timestamp() + 1).hour == 3
    yield
    monkeypatch.undo()
    time.tzset()


def _frozen_datetime(instant: datetime) -> type[datetime]:
    """A `datetime` whose now(tz) reads `instant`, converted to `tz` the way
    the real clock is (now() is local wall time, now(UTC) aware UTC)."""

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[override]
            return datetime.fromtimestamp(instant.timestamp(), tz)

    return Frozen


def _heartbeat(host: str, mount_roots: list[str]) -> dict:
    return {
        "host": host,
        "free_vram_gb": 0,
        "unregistered_vram_gb": 0,
        "free_ram_gb": 16,
        "idle_cpus": 4,
        "host_aliases": [],
        "mount_roots": mount_roots,
    }


# ---------------------------------------------------------------------------
# Absolute and relative `since` windows: offsets, DST, naive values.
# ---------------------------------------------------------------------------


def test_broker_since_reads_offsets_across_the_fall_back_hour_as_distinct_instants(local_zone):
    """01:30 happens twice in New York on 2026-11-01. The offset says which;
    the parser must keep both apart, and read a bare time as UTC."""
    from jobd.broker.events import _parse_since

    first = _parse_since("2026-11-01T01:30:00-04:00")  # EDT, before fall-back
    second = _parse_since("2026-11-01T01:30:00-05:00")  # EST, after fall-back
    assert first == datetime(2026, 11, 1, 5, 30, tzinfo=UTC)
    assert second == datetime(2026, 11, 1, 6, 30, tzinfo=UTC)
    assert second - first == timedelta(hours=1)
    # A trailing Z means UTC, aware. (Date-only values with an offset are a
    # separate, failing case: test_date_only_value_with_an_offset_is_...)
    assert _parse_since("2026-11-01T01:30:00Z") == datetime(2026, 11, 1, 1, 30, tzinfo=UTC)
    # No offset means UTC, not the broker's local zone (04:00 would be 08:00Z in EDT).
    assert _parse_since("2026-03-08T04:00:00") == datetime(2026, 3, 8, 4, 0, tzinfo=UTC)
    # Negative control: a non-timestamp is the caller's 400, not a 500.
    with pytest.raises(HTTPException) as ei:
        _parse_since("yesterday")
    assert ei.value.status_code == 400
    assert ei.value.detail == ("invalid since='yesterday': Invalid isoformat string: 'yesterday'")


def test_broker_relative_since_is_counted_in_utc_not_local_wall_time(local_zone, monkeypatch):
    """`since=24h` across the spring-forward night is 24 real hours, whatever
    the broker's local zone does (local wall time loses an hour that night)."""
    import jobd.broker.events as bev

    monkeypatch.setattr(bev, "datetime", _frozen_datetime(SPRING_EVE + timedelta(hours=2)))
    got = bev._parse_since("24h")
    assert got == datetime(2026, 3, 7, 8, 59, 59, tzinfo=UTC)
    assert got.utcoffset() == timedelta(0)
    assert bev._parse_since(" 1w ") == datetime(2026, 3, 1, 8, 59, 59, tzinfo=UTC)
    with pytest.raises(HTTPException) as ei:
        bev._parse_since("0h")
    assert (ei.value.status_code, ei.value.detail) == (400, "invalid since='0h': must be positive")


def test_mcp_parse_when_returns_utc_for_offsets_naive_values_and_dst(local_zone):
    """parse_when normalises to aware UTC. A naive value is UTC (the zone every
    broker timestamp is in), never the MCP server's local zone."""
    from jobd.mcp.tools import ArgumentError, parse_when

    edt = parse_when("finished_after", "2026-11-01T01:30:00-04:00")
    est = parse_when("finished_after", "2026-11-01T01:30:00-05:00")
    assert (edt, est) == (
        datetime(2026, 11, 1, 5, 30, tzinfo=UTC),
        datetime(2026, 11, 1, 6, 30, tzinfo=UTC),
    )
    assert edt.tzinfo is UTC and est.tzinfo is UTC
    # Naive 02:30 on spring-forward day does not exist in New York; as UTC it is fine.
    naive = parse_when("finished_after", "2026-03-08T02:30:00")
    assert naive == datetime(2026, 3, 8, 2, 30, tzinfo=UTC)
    # A relative window straddling spring-forward is 24 real hours.
    now = SPRING_EVE + timedelta(hours=2)
    assert parse_when("x", "24h", now) == now - timedelta(hours=24)
    with pytest.raises(ArgumentError) as ei:
        parse_when("finished_before", "03/08/2026")
    assert str(ei.value) == (
        "finished_before='03/08/2026' is not a timestamp: Invalid isoformat string: '03/08/2026'"
    )


def test_read_events_cutoff_compares_instants_across_mixed_offsets(tmp_path, local_zone):
    """Rows whose ts carry different offsets (and one naive, read as UTC) are
    kept or dropped by instant, and the backward scan stops at the first older
    row rather than at the first row whose wall-clock digits look older."""
    from jobd.events import EVENTS_FILENAME, read_events

    rows = [
        {"ts": "2026-03-08T06:00:00+00:00", "event": "a"},  # 06:00Z, too old
        {"ts": "2026-03-08T06:15:00", "event": "n"},  # naive = 06:15Z, too old (10:15Z if local)
        {"ts": "2026-03-08T01:30:00-05:00", "event": "b"},  # 06:30Z, == cutoff
        {"ts": "2026-03-08T12:15:00+05:30", "event": "c"},  # 06:45Z
        {"ts": "2026-03-08T07:00:00", "event": "d"},  # naive, 07:00Z
    ]
    (tmp_path / EVENTS_FILENAME).write_text("".join(json.dumps(r) + "\n" for r in rows))
    cutoff = datetime(2026, 3, 8, 6, 30, tzinfo=UTC)
    got = read_events(tmp_path, match=lambda r: True, cutoff=cutoff, limit=100)
    assert [r["event"] for r in got] == ["b", "c", "d"]
    # Control: no cutoff returns every row, oldest first.
    every = read_events(tmp_path, match=lambda r: True, cutoff=None, limit=100)
    assert [r["event"] for r in every] == ["a", "n", "b", "c", "d"]


def test_event_ts_parser_reads_naive_as_utc_and_refuses_non_strings(local_zone):
    from jobd.events import _parse_ts

    assert _parse_ts("2026-11-01T01:30:00-05:00") == datetime(2026, 11, 1, 6, 30, tzinfo=UTC)
    naive = _parse_ts("2026-11-01T01:30:00")
    assert naive == datetime(2026, 11, 1, 1, 30, tzinfo=UTC)
    assert naive.utcoffset() == timedelta(0)
    assert _parse_ts("2026-11-01T01:30:00Z") == datetime(2026, 11, 1, 1, 30, tzinfo=UTC)
    assert _parse_ts(1762000000) is None
    assert _parse_ts(None) is None
    assert _parse_ts("Sun, 01 Nov 2026 01:30:00 GMT") is None


def test_cli_recent_filter_compares_instants_not_local_wall_clock(local_zone, monkeypatch):
    """`job graph --since` keeps a job by its submitted instant: an offset
    value converts, a naive value is UTC, a garbled one is dropped."""
    import job_cli.cli as cli

    now = SPRING_EVE + timedelta(hours=2)  # 2026-03-08T08:59:59Z
    monkeypatch.setattr(cli, "datetime", _frozen_datetime(now))
    jobs = [
        {"id": 1, "submitted_at": "2026-03-08T07:59:59+00:00"},  # exactly 1h ago: kept
        {"id": 2, "submitted_at": "2026-03-08T02:59:58-05:00"},  # 07:59:58Z: 1s too old
        {"id": 3, "submitted_at": "2026-03-08T04:30:00-04:00"},  # 08:30Z (EDT): kept
        {"id": 4, "submitted_at": "2026-03-08T08:00:00"},  # naive = 08:00Z: kept
        {
            "id": 5,
            "submitted_at": "2026-03-08T04:00:00",
        },  # naive = 04:00Z: dropped (08:00Z if local)
        {"id": 6, "submitted_at": "not a time"},
        {"id": 7},
    ]
    got = cli._filter_recent(jobs, timedelta(hours=1))
    assert [j["id"] for j in got] == [1, 3, 4]
    # Control: a wide window keeps every parseable row.
    assert [j["id"] for j in cli._filter_recent(jobs, timedelta(days=1))] == [1, 2, 3, 4, 5]


# A date-only ISO value with a UTC offset. `datetime.fromisoformat` takes ANY
# single character after the date as the date/time separator, so it reads
# "2026-04-26+05:00" as the naive time 05:00 on 2026-04-26 and drops the
# offset. Every parser then calls the naive value UTC: 2026-04-26T05:00Z. The
# instant the text names is midnight at +05:00, 2026-04-25T19:00Z, ten hours
# earlier. A NEGATIVE offset hides the bug ("-05:00" misreads as 05:00Z, which
# is also midnight at -05:00), and so does "Z" (midnight either way), so only a
# positive offset can tell a correct parser from this one. Either correct fix
# passes: read the instant, or refuse the value as not a timestamp.
DATE_ONLY_PLUS_5 = "2026-04-26+05:00"
FULL_PLUS_5 = "2026-04-26T00:00:00+05:00"
MIDNIGHT_PLUS_5 = datetime(2026, 4, 25, 19, 0, tzinfo=UTC)
REFUSED = "refused"


def _via_broker_since(v):
    from jobd.broker.events import _parse_since

    try:
        return _parse_since(v)
    except HTTPException as e:
        assert e.status_code == 400
        return REFUSED


def _via_event_ts(v):
    from jobd.events import _parse_ts

    got = _parse_ts(v)
    return REFUSED if got is None else got


def _via_mcp_parse_when(v):
    from jobd.mcp.tools import ArgumentError, parse_when

    try:
        return parse_when("finished_after", v)
    except ArgumentError:
        return REFUSED


def _via_mcp_finished(v):
    from jobd.mcp.tools import _finished

    try:
        return _finished({"finished_at": v})
    except ValueError:
        return REFUSED


def _via_mcp_translate(v):
    from jobd.mcp.translate import _parse_iso

    got = _parse_iso(v)
    return REFUSED if got is None else got


@pytest.mark.xfail(
    strict=True,
    reason="a date-only ISO value with a positive offset (2026-04-26+05:00) is read "
    "as naive 05:00 and then called UTC, ten hours after the instant it names: "
    "fromisoformat takes '+' as the date/time separator (broker/events.py:37, "
    "events.py:90, mcp/tools.py:385,404, mcp/translate.py:80)",
)
@pytest.mark.parametrize(
    "parse",
    [
        _via_broker_since,
        _via_event_ts,
        _via_mcp_parse_when,
        _via_mcp_finished,
        _via_mcp_translate,
    ],
    ids=["broker_since", "event_ts", "mcp_parse_when", "mcp_finished", "mcp_translate"],
)
def test_date_only_value_with_an_offset_is_read_at_that_offset_or_refused(parse, local_zone):
    # Positive control: the same instant written in full is read exactly.
    full = parse(FULL_PLUS_5)
    assert full == MIDNIGHT_PLUS_5
    assert full.utcoffset() is not None
    # Negative control: a non-timestamp is refused, not guessed.
    assert parse("26/04/2026") == REFUSED
    got = parse(DATE_ONLY_PLUS_5)
    # A naive result compares unequal to the aware instant, so it fails here too.
    assert got in (REFUSED, MIDNIGHT_PLUS_5), got


@pytest.mark.xfail(
    strict=True,
    reason="job graph --since keeps a job submitted '2026-04-26+05:00' (read as "
    "05:00Z) when its real instant, 2026-04-25T19:00Z, is outside the window "
    "(job_cli/cli.py:1621 _filter_recent: fromisoformat reads '+' as the separator)",
)
def test_cli_recent_filter_reads_a_date_only_offset_at_that_offset(local_zone, monkeypatch):
    import job_cli.cli as cli

    now = MIDNIGHT_PLUS_5 + timedelta(hours=1, seconds=1)  # cutoff 1s after 19:00Z
    monkeypatch.setattr(cli, "datetime", _frozen_datetime(now))
    jobs = [
        {"id": 1, "submitted_at": "2026-04-26T00:30:00+05:00"},  # 19:30Z: kept
        {"id": 2, "submitted_at": FULL_PLUS_5},  # 19:00Z: 1s too old
        {"id": 3, "submitted_at": DATE_ONLY_PLUS_5},  # also 19:00Z: too old
    ]
    got = cli._filter_recent(jobs, timedelta(hours=1))
    # Control: the full forms sort correctly on either side of the cutoff.
    assert 1 in [j["id"] for j in got] and 2 not in [j["id"] for j in got]
    assert [j["id"] for j in got] == [1]


def test_cli_since_option_bounds_and_refusals():
    import typer

    import job_cli.cli as cli

    assert cli._parse_since("36h") == timedelta(hours=36)
    assert cli._parse_since(" 2w ") == timedelta(weeks=2)
    with pytest.raises(typer.BadParameter) as ei:
        cli._parse_since("2026-03-08")
    assert str(ei.value) == "--since must look like Nh|Nd|Nw (got '2026-03-08')"
    with pytest.raises(typer.BadParameter) as ei:
        cli._parse_since("0d")
    assert str(ei.value) == "--since must be positive"


# ---------------------------------------------------------------------------
# Naive (stored) vs aware (computed) datetimes.
# ---------------------------------------------------------------------------


def test_naive_utc_converts_aware_values_and_passes_naive_through():
    from jobd.broker.state import _naive_utc

    edt = datetime(2026, 11, 1, 1, 30, tzinfo=timezone(timedelta(hours=-4)))
    est = datetime(2026, 11, 1, 1, 30, tzinfo=timezone(timedelta(hours=-5)))
    assert _naive_utc(edt) == datetime(2026, 11, 1, 5, 30)
    assert _naive_utc(est) == datetime(2026, 11, 1, 6, 30)
    assert _naive_utc(edt).tzinfo is None
    stored = datetime(2026, 11, 1, 1, 30)
    assert _naive_utc(stored) is stored
    assert _naive_utc(None) is None


def test_as_utc_iso_marks_stored_naive_values_as_utc(local_zone):
    """The API's timestamp contract: a naive value read back from SQLite is
    UTC and is written with +00:00, never as a bare local-looking time."""
    from jobd.models import _as_utc_iso

    assert _as_utc_iso(datetime(2026, 3, 8, 2, 30)) == "2026-03-08T02:30:00+00:00"
    assert _as_utc_iso(datetime(2026, 3, 8, 2, 30, tzinfo=UTC)) == "2026-03-08T02:30:00+00:00"
    assert _as_utc_iso(None) is None


def test_remaining_for_running_mixes_naive_start_and_aware_now_as_utc(local_zone):
    """started_at comes back naive from SQLite and now is aware: the elapsed
    time is the real interval, not shifted by the local zone or by DST."""
    from jobd.estimator import WallPrediction, remaining_for_running

    pred = WallPrediction(p50_s=600.0, p90_s=900.0, n_samples=5, clipped=False)
    # Started 01:59:59 local EST (06:59:59Z); now is 03:01:59 local EDT, which
    # reads as 62 wall-clock minutes later but is 120 real seconds.
    job = Job(started_at=datetime(2026, 3, 8, 6, 59, 59))
    now = SPRING_EVE + timedelta(seconds=120)
    assert remaining_for_running(job, pred, now) == (480.0, 780.0)
    # An aware start reads the same.
    job_aware = Job(started_at=SPRING_EVE)
    assert remaining_for_running(job_aware, pred, now) == (480.0, 780.0)
    # Floors at zero; no start means the whole prediction remains.
    assert remaining_for_running(job, pred, now + timedelta(hours=1)) == (0.0, 0.0)
    assert remaining_for_running(Job(started_at=None), pred, now) == (600.0, 900.0)


def test_api_timestamps_round_trip_through_sqlite_as_utc(client, app, local_zone):
    """submitted_at is stored naive and served with +00:00; it is the UTC
    instant of the submit, not the broker's local wall time."""
    before = datetime.now(UTC).replace(microsecond=0)
    jid = client.post(
        "/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a"}
    ).json()["id"]
    after = datetime.now(UTC) + timedelta(seconds=1)
    body = client.get(f"/jobs/{jid}").json()
    served = datetime.fromisoformat(body["submitted_at"])
    assert body["submitted_at"].endswith("+00:00")
    assert before <= served <= after
    with app.state.engine.connect() as conn:
        stored = conn.execute(select(Job.submitted_at).where(Job.id == jid)).scalar_one()
    assert stored.tzinfo is None
    assert stored.replace(tzinfo=UTC) == served
    assert body["started_at"] is None


@pytest.mark.xfail(
    strict=True,
    reason="GET /jobs/{id}/output serves pruned_at as a naive isoformat with no "
    "UTC offset, unlike every other API timestamp (routes/jobs.py:819)",
)
def test_output_pruned_at_carries_a_utc_offset(client, app, monkeypatch, local_zone):
    from jobd.broker.sweeper import prune_old_logs

    monkeypatch.setenv("JOBD_LOG_RETENTION_DAYS", "1")
    logs_dir = app.state.shared["logs_dir"]
    jid = client.post(
        "/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a"}
    ).json()["id"]
    (logs_dir / f"{jid}.log").write_text("hello\n")
    finished = datetime(2026, 1, 2, 3, 4, 5)
    with app.state.engine.begin() as conn:
        conn.execute(
            update(Job)
            .where(Job.id == jid)
            .values(state="completed", exit_code=0, finished_at=finished)
        )
    stamp = datetime(2026, 3, 8, 7, 30, 0)  # naive UTC, as the sweeper passes it
    assert prune_old_logs(app.state.SessionLocal, logs_dir, now=stamp) == 1
    # Control: the job's other timestamps carry the offset.
    assert client.get(f"/jobs/{jid}").json()["finished_at"] == "2026-01-02T03:04:05+00:00"
    body = client.get(f"/jobs/{jid}/output").json()
    assert (body["pruned"], body["size_bytes"]) == (True, 0)
    # A consumer reading the value as an instant gets the stamp, in any zone.
    assert body["pruned_at"] == "2026-03-08T07:30:00+00:00"


@pytest.mark.xfail(
    strict=True,
    reason="sweeper's worker_offline/worker_stale/job_orphaned events write "
    "last_heartbeat as naive isoformat with no UTC offset (sweeper.py:875,897,908)",
)
def test_worker_offline_event_last_heartbeat_carries_a_utc_offset(client, app, local_zone):
    from jobd.broker.sweeper import sweep_once
    from jobd.events import EVENTS_FILENAME

    logs_dir = app.state.shared["logs_dir"]
    assert client.post("/heartbeat", json=_heartbeat("gone-host", ["/tmp"])).status_code == 200
    silent_since = (datetime.now(UTC) - timedelta(hours=2)).replace(tzinfo=None, microsecond=0)
    with app.state.engine.begin() as conn:
        conn.execute(
            update(Worker).where(Worker.host == "gone-host").values(last_heartbeat=silent_since)
        )
    sweep_once(app.state.SessionLocal, logs_dir, lambda: None)
    rows = [json.loads(ln) for ln in (logs_dir / EVENTS_FILENAME).read_text().splitlines()]
    offline = [r for r in rows if r["event"] == "worker_offline"]
    assert len(offline) == 1
    # Control: the envelope ts and GET /workers both carry +00:00.
    assert datetime.fromisoformat(offline[0]["ts"]).utcoffset() == timedelta(0)
    served = {w["host"]: w for w in client.get("/workers").json()}["gone-host"]
    expected = silent_since.replace(tzinfo=UTC).isoformat()
    assert served["last_heartbeat"] == expected
    assert offline[0]["payload"]["last_heartbeat"] == expected


# ---------------------------------------------------------------------------
# Encodings: non-UTF-8 bytes and non-UTF-8 locales.
# ---------------------------------------------------------------------------


def _ascii_locale_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LC_", "PYTHON"))}
    env.update(LC_ALL="C", LANG="C", PYTHONUTF8="0", PYTHONCOERCECLOCALE="0")
    return env


def _run_child(code: str, env: dict[str, str]) -> dict:
    """Run `code` in a fresh interpreter (the locale encoding is fixed at
    start-up); it prints one JSON object as its last line."""
    prelude = (
        "import json, locale, sys\n"
        "enc = locale.getencoding()\n"
        "out = {'encoding': enc, 'utf8_mode': sys.flags.utf8_mode}\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(code) + "\nprint(json.dumps(out))"],
        env=env,
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


_LOAD_SHIPPED = """
from jobd import config
path = {path!r}
try:
    loaded = getattr(config, {loader!r})(path)
    out['result'] = sorted(loaded) if isinstance(loaded, dict) else [r.id for r in loaded]
except Exception as e:
    out['error'] = f'{{type(e).__name__}}: {{e}}'
"""


def _shipped_expectation(name: str) -> list[str]:
    data = yaml.safe_load((REPO / "config" / name).read_bytes())
    if name == "classifier.yaml":
        return [r["id"] for r in data["rules"]]
    return sorted(data[name.removesuffix(".yaml")])


@pytest.mark.xfail(
    strict=True,
    reason="config loaders read YAML with the locale's encoding (Path.read_text() "
    "with no encoding, config.py:240,309,366,418,437); under a non-UTF-8 locale the "
    "shipped config files (em-dash comments) raise UnicodeDecodeError at broker boot",
)
@pytest.mark.parametrize(
    ("loader", "name"),
    [
        ("load_projects", "projects.yaml"),
        ("load_profiles", "profiles.yaml"),
        ("load_classifier_rules", "classifier.yaml"),
    ],
)
def test_shipped_config_loads_the_same_under_a_non_utf8_locale(loader, name):
    path = str(REPO / "config" / name)
    expected = _shipped_expectation(name)
    assert len(expected) >= 4
    code = _LOAD_SHIPPED.format(path=path, loader=loader)
    # Positive control: in UTF-8 mode the loader reads every entry.
    utf8 = _run_child(code, {**_ascii_locale_env(), "PYTHONUTF8": "1"})
    assert (utf8["utf8_mode"], utf8.get("result")) == (1, expected)
    ascii_ = _run_child(code, _ascii_locale_env())
    # The child really is in a non-UTF-8 locale (the precondition of the bug).
    assert (ascii_["encoding"], ascii_["utf8_mode"]) == ("ANSI_X3.4-1968", 0)
    assert ascii_.get("error") is None
    assert ascii_["result"] == expected


@pytest.mark.xfail(
    strict=True,
    reason="worker.yaml is read with the locale's encoding (capabilities.py:226); "
    "under a non-UTF-8 locale a valid UTF-8 file is refused with WorkerConfigError",
)
def test_worker_yaml_with_utf8_comment_loads_under_a_non_utf8_locale(tmp_path):
    cfg = tmp_path / "worker.yaml"
    cfg.write_text("# GPU off — shared desk machine\ngpu: false\ntags: [quiet]\n", "utf-8")
    code = """
from jobd.worker.capabilities import _load_config_overrides
try:
    out['result'] = _load_config_overrides()
except Exception as e:
    out['error'] = f'{type(e).__name__}: {e}'
"""
    env = {**_ascii_locale_env(), "JOBD_WORKER_CONFIG": str(cfg)}
    utf8 = _run_child(code, {**env, "PYTHONUTF8": "1"})
    assert utf8.get("result") == {"gpu": False, "tags": ["quiet"]}
    ascii_ = _run_child(code, env)
    assert (ascii_["encoding"], ascii_["utf8_mode"]) == ("ANSI_X3.4-1968", 0)
    assert ascii_.get("error") is None
    assert ascii_["result"] == {"gpu": False, "tags": ["quiet"]}


def _ctest_tree(root: Path, body: bytes) -> None:
    d = root / "build" / "Testing" / "Temporary"
    d.mkdir(parents=True)
    (d / "CTestCostData.txt").write_bytes(body)


@pytest.mark.xfail(
    strict=True,
    raises=UnicodeDecodeError,
    reason="ctest_eta._parse_cost_file decodes CTestCostData.txt strictly and "
    "catches only OSError (ctest_eta.py:66): one non-UTF-8 test name raises "
    "UnicodeDecodeError out of predict_ctest",
)
def test_ctest_cost_file_with_a_latin1_test_name_still_predicts(tmp_path, monkeypatch):
    from jobd.ctest_eta import CtestPrediction, predict_ctest

    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")
    good = tmp_path / "good"
    _ctest_tree(good, b"unit_ok 3 2.5\nunit_slow 2 1.0\n---\nmeta\n")
    assert predict_ctest(["ctest", "-R", "unit"], str(good)) == CtestPrediction(3.5, 2)
    bad = tmp_path / "bad"
    # Same rows plus a test named in Latin-1 (CMake writes names as raw bytes).
    _ctest_tree(bad, b"unit_ok 3 2.5\ncaf\xe9_check 4 9.0\nunit_slow 2 1.0\n---\n")
    assert predict_ctest(["ctest", "-R", "unit"], str(bad)) == CtestPrediction(3.5, 2)


@pytest.mark.xfail(
    strict=True,
    reason="with JOBD_CTEST_PARSE=1, a `ctest -R` job whose cwd holds a "
    "CTestCostData.txt with a non-UTF-8 byte is committed by /submit, which then "
    "answers 500, and every GET /jobs answers 500 while it is queued "
    "(jobinfo.py:185 -> ctest_eta.py:66)",
)
def test_job_list_survives_a_non_utf8_ctest_cost_file(app, tmp_path, monkeypatch):
    monkeypatch.setenv("JOBD_CTEST_PARSE", "1")
    client = TestClient(app, raise_server_exceptions=False)
    good, bad = tmp_path / "good", tmp_path / "bad"
    _ctest_tree(good, b"unit_ok 3 2.5\n---\n")
    _ctest_tree(bad, b"unit_ok 3 2.5\nna\xefve 1 1.0\n---\n")
    sub = {"cmd": ["ctest", "-R", "unit"], "project": "project-a"}
    gid = client.post("/submit", json={**sub, "cwd": str(good)}).json()["id"]
    # Control: the ASCII file drives the ETA.
    ok = client.get(f"/jobs/{gid}")
    assert ok.status_code == 200
    assert (ok.json()["eta_basis"], ok.json()["eta_p50_s"]) == ("ctest-cost-K=1", 2.5)
    r = client.post("/submit", json={**sub, "cwd": str(bad)})
    with app.state.engine.connect() as conn:
        queued = conn.execute(select(Job.id).where(Job.cwd == str(bad))).scalars().all()
    assert len(queued) == 1  # the job is queued whatever the answer was
    assert r.status_code == 200
    bid = r.json()["id"]
    assert bid == queued[0]
    listed = client.get("/jobs")
    assert listed.status_code == 200
    by_id = {j["id"]: j for j in listed.json()}
    assert (by_id[bid]["eta_basis"], by_id[bid]["eta_p50_s"]) == ("ctest-cost-K=1", 2.5)


def test_output_tail_replaces_invalid_bytes_and_reports_byte_counts(client, app):
    """Control for the tail test below: bytes that are not UTF-8 in the log
    itself are shown as U+FFFD, and the byte counts are exact."""
    jid = client.post(
        "/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a"}
    ).json()["id"]
    (app.state.shared["logs_dir"] / f"{jid}.log").write_bytes(b"ok \xff\xfe done\n")
    body = client.get(f"/jobs/{jid}/output", params={"tail": 4096}).json()
    assert body["tail"] == "ok �� done\n"
    assert (body["size_bytes"], body["returned_bytes"], body["truncated"]) == (11, 11, False)


def test_output_tail_does_not_split_a_multibyte_character(client, app):
    """Regression pin: the tail used to start with a U+FFFD when `tail` cut a
    multi-byte character (found by this audit, fixed on main by dropping the
    cut character's continuation bytes)."""
    jid = client.post(
        "/submit", json={"cmd": ["true"], "cwd": "/tmp", "project": "project-a"}
    ).json()["id"]
    log = "température: 21°C\n"  # ends "21°C\n": ° is 2 bytes
    (app.state.shared["logs_dir"] / f"{jid}.log").write_text(log, "utf-8")
    size = len(log.encode())
    # Control: a tail that starts on a character boundary is exact.
    even = client.get(f"/jobs/{jid}/output", params={"tail": 4}).json()
    assert (even["tail"], even["size_bytes"], even["returned_bytes"]) == ("°C\n", size, 4)
    # One byte fewer starts inside the °: the caller must not see a U+FFFD.
    odd = client.get(f"/jobs/{jid}/output", params={"tail": 3}).json()
    assert "�" not in odd["tail"]
    assert odd["tail"] == "C\n"


# ---------------------------------------------------------------------------
# Paths: prefix boundaries and the Windows (WSL) drive mounts.
# ---------------------------------------------------------------------------


def test_project_roots_use_a_path_boundary_not_a_string_prefix():
    """config's own resolver gets the boundary right; it is the contract the
    mount_roots checks below are held to."""
    from jobd.config import _path_is_within

    assert _path_is_within("/data/run", "/data") is True
    assert _path_is_within("/data", "/data") is True
    assert _path_is_within("/data/../data2/run", "/data") is False
    assert _path_is_within("/data2/run", "/data") is False
    assert _path_is_within("/mnt/cdrom/x", "/mnt/c") is False


@pytest.mark.xfail(
    strict=True,
    reason="matcher._covers tests mount_roots with str.startswith (matcher.py:351), "
    "so root /data 'covers' /data2/run and /submit queues a cwd no worker has",
)
def test_submit_refuses_a_cwd_that_only_shares_a_string_prefix_with_a_mount_root(client):
    assert client.post("/heartbeat", json=_heartbeat("w1", ["/data"])).status_code == 200
    ok = client.post("/submit", json={"cmd": ["ls"], "cwd": "/data/run", "project": "project-a"})
    assert ok.status_code == 200  # control: really under the root
    r = client.post("/submit", json={"cmd": ["ls"], "cwd": "/data2/run", "project": "project-a"})
    assert r.status_code == 400
    assert [j["cwd"] for j in client.get("/jobs").json()] == ["/data/run"]


@pytest.mark.xfail(
    strict=True,
    reason="/next-job filters queued jobs by mount_roots with str.startswith "
    "(routes/workers.py:391): a worker with root /data is handed a /data2 job",
)
def test_next_job_does_not_offer_a_sibling_prefix_cwd(client):
    assert client.post("/heartbeat", json=_heartbeat("has-data", ["/data"])).status_code == 200
    assert client.post("/heartbeat", json=_heartbeat("has-data2", ["/data2"])).status_code == 200
    sub = client.post("/submit", json={"cmd": ["ls"], "cwd": "/data2/run", "project": "project-a"})
    assert sub.status_code == 200
    jid = sub.json()["id"]
    first = client.post("/next-job", json=_heartbeat("has-data", ["/data"])).json()
    assert first in (None, {})
    # Control: the worker that has /data2 gets it.
    second = client.post("/next-job", json=_heartbeat("has-data2", ["/data2"])).json()
    assert second["id"] == jid


@pytest.mark.xfail(
    strict=True,
    reason="mnt_c_pin_error only checks the /mnt/c/ prefix (matcher.py:422); an "
    "unpinned /mnt/d/ cwd (another per-host Windows drive, which workers advertise) "
    "is queued for whichever WSL host claims it",
)
def test_unpinned_cwd_on_any_wsl_drive_mount_is_refused(client):
    for host in ("wsl-a", "wsl-b"):
        hb = _heartbeat(host, ["/home", "/mnt/c", "/mnt/d"])
        assert client.post("/heartbeat", json=hb).status_code == 200
    c = client.post("/submit", json={"cmd": ["ls"], "cwd": "/mnt/c/proj", "project": "project-a"})
    assert c.status_code == 400  # control: the C: drive is refused unpinned
    assert c.json()["detail"].startswith("cwd '/mnt/c/proj' is under /mnt/c/ (a Windows mount")
    pinned = client.post(
        "/submit",
        json={"cmd": ["ls"], "cwd": "/mnt/d/proj", "project": "project-a", "host_pin": "wsl-a"},
    )
    assert pinned.status_code == 200  # control: pinned to one host is fine
    d = client.post("/submit", json={"cmd": ["ls"], "cwd": "/mnt/d/proj", "project": "project-a"})
    assert d.status_code == 400
