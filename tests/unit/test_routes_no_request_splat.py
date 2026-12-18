"""No route spreads a request's data into a call's keyword arguments.

POST /events used to call `_emit_event(logs_dir, ..., **body.payload)`. The
payload's keys are the caller's, so spreading them made each key a candidate
keyword argument: a `logs_dir` key once collided with the parameter (a 500),
and CodeQL traced the request body into the `logs_dir` the row is written
under (py/path-injection, high), because `**` can bind any parameter that is
not positional-only. The payload now goes over as one dict
(`jobd.broker.events._emit_payload`).

The check is static, so it runs here rather than only in CodeQL on CI: in
every route module, no call inside an endpoint spreads (`**`) a value read
from one of the endpoint's own parameters, which is where FastAPI puts what
the request carried.
"""

from __future__ import annotations

import ast
from pathlib import Path

import jobd.broker.routes as routes_pkg

ROUTES_DIR = Path(routes_pkg.__file__).parent
_HTTP_METHODS = {"get", "post", "put", "patch", "delete", "head", "options", "api_route"}


def _is_endpoint(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Attribute) and target.attr in _HTTP_METHODS:
            return True
    return False


def _root_name(node: ast.expr) -> str | None:
    while isinstance(node, ast.Attribute | ast.Subscript | ast.Call):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def request_splats(source: str, filename: str = "<src>") -> list[str]:
    """`file:line` of each `**` spread of an endpoint parameter in `source`."""
    found = []
    for fn in ast.walk(ast.parse(source, filename)):
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef) or not _is_endpoint(fn):
            continue
        a = fn.args
        params = {p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)}
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if kw.arg is None and _root_name(kw.value) in params:
                    found.append(f"{filename}:{kw.value.lineno}")
    return found


def test_no_route_spreads_request_data_into_keyword_arguments():
    files = sorted(ROUTES_DIR.glob("*.py"))
    assert any(f.name == "events.py" for f in files)  # the module this was found in
    hits = [h for f in files for h in request_splats(f.read_text(), f.name)]
    assert hits == []


def test_the_check_finds_a_spread_request_payload_and_passes_one_handed_over_whole():
    spread = (
        "@router.post('/events')\n"
        "def ingest(body):\n"
        "    emit(logs_dir, body.event, **body.payload)\n"
    )
    whole = (
        "@router.post('/events')\n"
        "def ingest(body):\n"
        "    emit(logs_dir, body.event, payload=body.payload)\n"
    )
    own = (  # a dict the endpoint builds itself is not request data
        "@router.get('/x')\ndef x(body):\n    values = {'a': 1}\n    f(**values)\n"
    )
    assert request_splats(spread) == ["<src>:3"]
    assert request_splats(whole) == []
    assert request_splats(own) == []
