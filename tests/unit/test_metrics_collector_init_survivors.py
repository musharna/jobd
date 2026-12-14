"""`jobd.metrics._JobdCollector.__init__`: the /metrics cache TTL and its state (#189).

A whole-module mutation sweep left five `__init__` mutants alive. Nothing read
the TTL from `JOBD_METRICS_CACHE_TTL_S` (every test passed `cache_ttl_s`), so
a renamed or lower-cased variable lived (9, 10). And every test's clock read
1000 s or more on its first scrape, so an empty cache that was not `None`
looked expired anyway (13). Here the variable is read by its exact name, and
the first scrape happens before the monotonic clock has passed one TTL.

Mutants 14 and 15 (`_cached_at` starting at `None` or `1.0`) are equivalent:
`_counts` reads `_cached_at` only once `_cache` is not `None`, and the one
statement pair that fills `_cache` sets `_cached_at` beside it.
"""

from __future__ import annotations

from types import SimpleNamespace

from jobd import metrics as metrics_mod
from jobd.metrics import _JobdCollector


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


def test_ttl_comes_from_the_environment_variable_by_its_exact_name(monkeypatch):
    monkeypatch.setenv("JOBD_METRICS_CACHE_TTL_S", "0.25")
    monkeypatch.setenv("jobd_metrics_cache_ttl_s", "7")

    assert _JobdCollector(None)._cache_ttl_s == 0.25
    # An explicit TTL wins over the variable.
    assert _JobdCollector(None, cache_ttl_s=60.0)._cache_ttl_s == 60.0


def test_ttl_defaults_to_five_seconds_without_the_variable(monkeypatch):
    monkeypatch.delenv("JOBD_METRICS_CACHE_TTL_S", raising=False)
    monkeypatch.setenv("jobd_metrics_cache_ttl_s", "0")

    assert _JobdCollector(None)._cache_ttl_s == 5.0


def test_a_zero_ttl_from_the_environment_queries_on_every_scrape(monkeypatch):
    monkeypatch.setenv("JOBD_METRICS_CACHE_TTL_S", "0")
    c = _CountingCollector(None)

    assert [_queued(c), _queued(c), _queued(c)] == [1.0, 2.0, 3.0]
    assert c.queries == 3


def test_the_first_scrape_queries_even_before_the_clock_passes_one_ttl(monkeypatch):
    clock = {"t": 2.0}
    monkeypatch.setattr(metrics_mod, "time", SimpleNamespace(monotonic=lambda: clock["t"]))
    c = _CountingCollector(None, cache_ttl_s=5.0)

    # Nothing is cached yet, so the first scrape at t=2 s (less than one TTL
    # after the monotonic clock's zero) must query, not serve an empty cache.
    assert _queued(c) == 1.0
    assert c.queries == 1

    # Positive control: inside the TTL the second scrape is served the cache.
    clock["t"] = 4.0
    assert _queued(c) == 1.0
    assert c.queries == 1
