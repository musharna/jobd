"""`jobd.metrics._JobdCollector._counts`: the /metrics TTL cache (#189).

A whole-module mutation sweep left three `_counts` mutants alive. The tests
used TTLs of 0, 5 and 60 s and checked expiry at 4.9 and 5.1 s, so:

- `<= 0` turned `<= 1` (2) read the same: no TTL between 0 and 1 was tried;
- `>=` turned `>` (7) read the same: no scrape came exactly one TTL later;
- `<= 0` turned `< 0` (1) gave the same counts: at TTL 0 the cached branch
  re-queries every time too, but it serialises every scrape on the lock and
  keeps a cache. Here the query reports whether it ran under the lock, which
  is the docstring's contract both ways: under it when caching (one DB
  round-trip per burst), not when the TTL is 0 (real-time, as before the cache).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jobd import metrics as metrics_mod
from jobd.metrics import _JobdCollector


class _Recorder(_JobdCollector):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.locked_during_query: list[bool] = []

    def _query_counts(self):
        self.locked_during_query.append(self._lock.locked())
        n = len(self.locked_during_query)
        return {"queued": n}, {"online": n}, [(f"h{n}", "v")]


@pytest.fixture
def clock(monkeypatch):
    now = {"t": 1000.0}
    monkeypatch.setattr(metrics_mod, "time", SimpleNamespace(monotonic=lambda: now["t"]))
    return now


def test_a_zero_ttl_queries_every_scrape_outside_the_lock_and_caches_nothing(clock):
    c = _Recorder(None, cache_ttl_s=0.0)

    assert c._counts() == ({"queued": 1}, {"online": 1}, [("h1", "v")])
    assert c._counts() == ({"queued": 2}, {"online": 2}, [("h2", "v")])
    assert c.locked_during_query == [False, False]
    assert c._cache is None

    # Positive control: with a TTL the query runs under the lock, once, and
    # the second scrape is served what the first one stored.
    cached = _Recorder(None, cache_ttl_s=5.0)
    assert cached._counts() == ({"queued": 1}, {"online": 1}, [("h1", "v")])
    assert cached._counts() == ({"queued": 1}, {"online": 1}, [("h1", "v")])
    assert cached.locked_during_query == [True]
    assert cached._cache == ({"queued": 1}, {"online": 1}, [("h1", "v")])


def test_a_ttl_below_one_second_still_caches(clock):
    c = _Recorder(None, cache_ttl_s=0.5)

    assert c._counts()[0] == {"queued": 1}
    clock["t"] += 0.25
    assert c._counts()[0] == {"queued": 1}
    assert c.locked_during_query == [True]

    clock["t"] += 0.25  # exactly 0.5 s after the query
    assert c._counts()[0] == {"queued": 2}
    assert c.locked_during_query == [True, True]


def test_the_cache_expires_exactly_one_ttl_after_the_query(clock):
    c = _Recorder(None, cache_ttl_s=5.0)
    assert c._counts()[0] == {"queued": 1}

    clock["t"] = 1004.75  # just inside the TTL: served from the cache
    assert c._counts()[0] == {"queued": 1}
    assert len(c.locked_during_query) == 1

    clock["t"] = 1005.0  # exactly one TTL later: expired, re-queried
    assert c._counts()[0] == {"queued": 2}
    assert len(c.locked_during_query) == 2

    # The new query restarts the window from its own time.
    clock["t"] = 1009.75
    assert c._counts()[0] == {"queued": 2}
    clock["t"] = 1010.0
    assert c._counts()[0] == {"queued": 3}
