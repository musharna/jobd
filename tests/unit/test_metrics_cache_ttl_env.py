"""`JOBD_METRICS_CACHE_TTL_S`: blank means the default, and a TTL that no
elapsed time can reach is refused, naming the variable.

The 2026-12-14 fail-loud audit moved every numeric broker knob onto
`jobd.envnum.env_number` (unset or blank is the default; a value that is not a
bare number stops the broker naming the variable). The /metrics cache TTL was
left on a bare `float(os.environ.get(...))`, so:

- a blank value (`JOBD_METRICS_CACHE_TTL_S=` in a compose file or `.env`)
  stopped the broker with `could not convert string to float: ''`, naming
  nothing, where every other knob reads blank as its default;
- `5s` stopped it with the same nameless message;
- `nan` or `inf` started the broker and froze every `jobd_jobs` /
  `jobd_workers` gauge at the first scrape's counts for the life of the
  process: the expiry test `age >= ttl` is never true for either, so the cache
  was never refreshed and nothing said so.

Each test drives the real collector against a fake clock, or builds the real
app on a real SQLite file, and ends with the control: a good value, read and
used.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from jobd import metrics as metrics_mod
from jobd.app import build_app
from jobd.metrics import _JobdCollector

VAR = "JOBD_METRICS_CACHE_TTL_S"


class _CountingCollector(_JobdCollector):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.queries = 0

    def _query_counts(self):
        self.queries += 1
        return {"queued": self.queries}, {}, []


def _queued(collector: _JobdCollector) -> float:
    jobs = next(iter(collector.collect()))
    return {s.labels["state"]: s.value for s in jobs.samples}["queued"]


@pytest.fixture
def clock(monkeypatch):
    now = {"t": 1000.0}
    monkeypatch.setattr(metrics_mod, "time", SimpleNamespace(monotonic=lambda: now["t"]))
    return now


@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_a_blank_ttl_is_the_five_second_default(monkeypatch, clock, blank):
    monkeypatch.setenv(VAR, blank)
    c = _CountingCollector(None)
    assert c._cache_ttl_s == 5.0

    # And it behaves as the default: cached inside 5 s, re-queried at 5 s.
    assert _queued(c) == 1.0
    clock["t"] += 4.9
    assert _queued(c) == 1.0
    clock["t"] += 0.1
    assert _queued(c) == 2.0

    # Positive control: a set value is still read.
    monkeypatch.setenv(VAR, " 2.5 ")
    assert _JobdCollector(None)._cache_ttl_s == 2.5


@pytest.mark.parametrize("bad", ["5s", "five", "1e"])
def test_a_ttl_that_is_not_a_number_is_refused_naming_the_variable(monkeypatch, bad):
    monkeypatch.setenv(VAR, bad)
    with pytest.raises(ValueError) as info:
        _JobdCollector(None)
    assert str(info.value).startswith(f"{VAR}={bad!r} is not a number: "), info.value

    monkeypatch.setenv(VAR, "7")
    assert _JobdCollector(None)._cache_ttl_s == 7.0


@pytest.mark.parametrize("bad", ["nan", "NaN", "inf", "+inf", "Infinity"])
def test_a_ttl_no_elapsed_time_reaches_is_refused_naming_the_variable(monkeypatch, bad):
    monkeypatch.setenv(VAR, bad)
    with pytest.raises(ValueError) as info:
        _JobdCollector(None)
    assert str(info.value).startswith(f"{VAR}={bad!r} would never expire the cache: "), info.value

    # Positive control: a large finite TTL is accepted.
    monkeypatch.setenv(VAR, "86400")
    assert _JobdCollector(None)._cache_ttl_s == 86400.0


def test_the_refusal_quotes_the_value_as_read_without_surrounding_blanks(monkeypatch):
    monkeypatch.setenv(VAR, "  inf\n")
    with pytest.raises(ValueError) as info:
        _JobdCollector(None)
    assert str(info.value).startswith(f"{VAR}='inf' would never expire the cache: "), info.value

    monkeypatch.setenv(VAR, "  3\n")
    assert _JobdCollector(None)._cache_ttl_s == 3.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_ttl_argument_no_elapsed_time_reaches_is_refused(bad):
    with pytest.raises(ValueError, match=r"^cache_ttl_s=(nan|inf) would never expire the cache"):
        _JobdCollector(None, cache_ttl_s=bad)

    assert _JobdCollector(None, cache_ttl_s=1e9)._cache_ttl_s == 1e9


@pytest.mark.parametrize("off", ["-inf", "-1", "0"])
def test_minus_infinity_disables_the_cache_like_any_ttl_at_or_below_zero(monkeypatch, off):
    """Unchanged behaviour, pinned: a TTL <= 0 (documented as `0`) queries every
    scrape. `-inf` is not refused because it never froze anything."""
    monkeypatch.setenv(VAR, off)
    c = _CountingCollector(None)
    assert [_queued(c), _queued(c), _queued(c)] == [1.0, 2.0, 3.0]


def test_what_a_non_finite_ttl_did_the_gauges_never_refresh(monkeypatch, clock):
    """The failure the refusal prevents, stated on the cache itself: with any
    finite TTL, however large, the counts refresh once that much time passes."""
    monkeypatch.setenv(VAR, "3600")
    c = _CountingCollector(None)
    assert _queued(c) == 1.0
    clock["t"] += 3599.0
    assert _queued(c) == 1.0
    clock["t"] += 1.0
    assert _queued(c) == 2.0
    assert c.queries == 2


@pytest.fixture
def config(sample_projects_yaml, sample_profiles_yaml, sample_classifier_yaml):
    return {
        "projects_path": str(sample_projects_yaml),
        "profiles_path": str(sample_profiles_yaml),
        "classifier_path": str(sample_classifier_yaml),
    }


@pytest.mark.parametrize(
    ("bad", "says"),
    [
        ("nan", "would never expire the cache"),
        ("inf", "would never expire the cache"),
        ("5s", "is not a number"),
    ],
)
def test_build_app_refuses_a_bad_ttl_and_starts_on_a_blank_one(
    tmp_path, config, monkeypatch, bad, says
):
    # build_app opens the database before it mounts /metrics, so a refused
    # build leaves an engine nothing can reach. Record and dispose every one.
    import jobd.app as app_mod

    engines = []
    real_create_engine = app_mod.create_engine

    def recording_create_engine(*args, **kwargs):
        engines.append(real_create_engine(*args, **kwargs))
        return engines[-1]

    monkeypatch.setattr(app_mod, "create_engine", recording_create_engine)
    try:
        _refuse_then_start(tmp_path, config, monkeypatch, bad, says)
    finally:
        for engine in engines:
            engine.dispose()


def _refuse_then_start(tmp_path, config, monkeypatch, bad, says):
    db_url = f"sqlite:///{tmp_path / 'jobd.db'}"
    monkeypatch.setenv(VAR, bad)
    with pytest.raises(ValueError) as info:
        build_app(db_url=db_url, logs_path=tmp_path / "logs", **config)
    assert str(info.value).startswith(f"{VAR}={bad!r} {says}: "), info.value

    # Positive control: blank is the default, the broker starts and /metrics serves.
    monkeypatch.setenv(VAR, "")
    app = build_app(db_url=db_url, logs_path=tmp_path / "logs", **config)
    r = TestClient(app).get("/metrics")
    assert r.status_code == 200
    assert 'jobd_jobs{state="queued"} 0.0' in r.text
