"""`_DispatchClient`: every POST carries the run's dispatch header, and
everything else is the wrapped client's.

A whole-module mutation sweep of `job_worker` (#189) left all 4 mutants of
`__getattr__` and 1 of `post`'s 5 alive: the tests that reach it read the
header of a POST, so neither an attribute read through the wrapper (`get`,
which the signal poll uses) nor the keyword arguments a POST passes on (its
`json` and `timeout`) were compared.
"""

from __future__ import annotations

import jobd.worker.job_worker as jw


class _Client:
    base_url = "http://broker.test"

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def post(self, *args, **kwargs):
        self.calls.append(("post", args, kwargs))
        return "posted"

    def get(self, *args, **kwargs):
        self.calls.append(("get", args, kwargs))
        return "got"


def test_a_post_carries_the_header_and_every_argument_it_was_given():
    inner = _Client()
    client = jw._DispatchClient(inner, {"X-Jobd-Dispatch": "3"})

    assert client.post("/jobs/7/log", content=b"x", timeout=10.0) == "posted"
    assert client.post("/jobs/7/complete", headers={"A": "1"}, json={"k": 1}) == "posted"
    assert inner.calls == [
        (
            "post",
            ("/jobs/7/log",),
            {"headers": {"X-Jobd-Dispatch": "3"}, "content": b"x", "timeout": 10.0},
        ),
        (
            "post",
            ("/jobs/7/complete",),
            {"headers": {"A": "1", "X-Jobd-Dispatch": "3"}, "json": {"k": 1}},
        ),
    ]


def test_any_other_attribute_is_the_wrapped_clients():
    inner = _Client()
    client = jw._DispatchClient(inner, {"X-Jobd-Dispatch": "3"})

    assert client.base_url == "http://broker.test"
    assert client.get("/jobs/7/signal", timeout=5.0) == "got"
    assert inner.calls == [("get", ("/jobs/7/signal",), {"timeout": 5.0})]
