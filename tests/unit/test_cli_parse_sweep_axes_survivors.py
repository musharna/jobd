"""`_parse_sweep_axes`: `job submit --sweep KEY=v1,v2` into the broker's `sweep` axes.

The nightly mutation run (#189) left 14 of its mutants alive: its tests passed
one well-formed axis and one refusal and read the exit status, so which `=`
splits the spec, the empty values dropped from the list, the key's whitespace,
the `or` that refuses an empty key OR an empty value list, and the refusal's
text, stream and colour were each observed by nothing.
"""

from __future__ import annotations

import pytest

from job_cli.cli import _parse_sweep_axes
from tests.unit.cli_rig import Broker, ok, red, run, use


@pytest.mark.parametrize(
    ("specs", "axes"),
    [
        ([], []),
        (["lr=0.1,0.01"], [{"key": "lr", "values": ["0.1", "0.01"]}]),
        (["seed=1"], [{"key": "seed", "values": ["1"]}]),
        # The key is stripped; values are not (a value is the user's text).
        ([" seed =1, 2"], [{"key": "seed", "values": ["1", " 2"]}]),
        # Empty values are dropped, wherever they fall.
        (["seed=,1,,2,"], [{"key": "seed", "values": ["1", "2"]}]),
        # Only the first `=` splits, so a value may hold one.
        (["opt=a=b,c=d"], [{"key": "opt", "values": ["a=b", "c=d"]}]),
        (
            ["lr=0.1,0.01", "seed=1,2,3"],
            [{"key": "lr", "values": ["0.1", "0.01"]}, {"key": "seed", "values": ["1", "2", "3"]}],
        ),
    ],
)
def test_each_spec_becomes_its_axes(specs: list[str], axes: list[dict]) -> None:
    assert _parse_sweep_axes(specs) == axes


@pytest.mark.parametrize("bad", ["lr", "lr:1,2", "=1,2", " =1,2", "lr=", "lr=,,", "="])
def test_a_malformed_spec_is_refused_before_anything_is_sent(monkeypatch, bad: str) -> None:
    broker = use(monkeypatch, Broker({("POST", "/submit"): ok({"id": 5})}))

    refused = run(
        ["submit", "-p", "demo", "--no-eta", "--sweep", "seed=1,2", "--sweep", bad, "--", "echo"]
    )

    assert (refused.exit_code, refused.stdout, refused.stderr) == (
        2,
        "",
        red(f"invalid --sweep {bad!r}; expected KEY=v1,v2,v3") + "\n",
    )
    assert broker.requests == []

    # The positive control: the valid axis alone is sent as an axis.
    accepted = run(["submit", "-p", "demo", "--no-eta", "--sweep", "seed=1,2", "--", "echo"])

    assert (accepted.exit_code, accepted.stdout, accepted.stderr) == (0, '{"id": 5}\n', "")
    assert [r.body["sweep"] for r in broker.requests] == [[{"key": "seed", "values": ["1", "2"]}]]
    assert [(r.method, r.path) for r in broker.requests] == [("POST", "/submit")]
