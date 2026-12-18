"""No route spreads a request's data into a call's keyword arguments.

POST /events used to call `_emit_event(logs_dir, ..., **body.payload)`. The
payload's keys are the caller's, so spreading them made each key a candidate
keyword argument: a `logs_dir` key once collided with the parameter (a 500),
and CodeQL traced the request body into the `logs_dir` the row is written
under (py/path-injection, high), because `**` can bind any parameter that is
not positional-only. The payload now goes over as one dict
(`jobd.broker.events._emit_payload`).

The check is static, so it runs here rather than only in CodeQL on CI: in
every route module, no call inside an endpoint spreads (`**`) a mapping whose
keys came from the request. Request data is what FastAPI puts in the
endpoint's own parameters, and any local bound from it as a whole
(`payload = body.payload`, `dict(payload)`, a comprehension over it); a
mapping whose keys the code writes (`dict(state=body.state)`) chooses no
keyword argument and is not reported.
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


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _bound_names(target: ast.AST) -> set[str]:
    """Names a binding target rebinds: `x`, `a, b`, `*rest`. A store into an
    element (`d["k"] = v`, `o.k = v`) leaves the container's keys as they were."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, ast.Tuple | ast.List):
        return set().union(*(_bound_names(e) for e in target.elts))
    if isinstance(target, ast.Starred):
        return _bound_names(target.value)
    return set()


def _bindings(fn: ast.AST) -> list[tuple[ast.AST, ast.AST]]:
    """(target, value) for each way a body binds a name from an expression."""
    pairs: list[tuple[ast.AST, ast.AST]] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            pairs += [(t, node.value) for t in node.targets]
        elif (
            isinstance(node, ast.AnnAssign | ast.AugAssign)
            and node.value is not None
            or isinstance(node, ast.NamedExpr)
        ):
            pairs.append((node.target, node.value))
        elif isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
            pairs.append((node.target, node.iter))
        elif isinstance(node, ast.With | ast.AsyncWith):
            pairs += [(i.optional_vars, i.context_expr) for i in node.items if i.optional_vars]
    return pairs


def _carries_request_keys(node: ast.AST, tainted: set[str]) -> bool:
    """Whether `node` can hold a mapping whose KEYS came from the request.

    The bug class is keys choosing keyword arguments, so a mapping the code
    writes the keys of (`{"k": body.v}`, `dict(k=body.v)`) carries none, while
    request data reached as a whole (`body.payload`, `payload.copy()`,
    `dict(payload)`, `{**payload}`, a comprehension over it) does. A call that
    takes request data positionally is assumed to pass its keys on.
    """
    if isinstance(node, ast.Name):
        return node.id in tainted
    if isinstance(node, ast.Attribute | ast.Subscript | ast.Starred):
        return _carries_request_keys(node.value, tainted)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute) and _carries_request_keys(node.func.value, tainted):
            return True
        spread = [k.value for k in node.keywords if k.arg is None]
        return any(_carries_request_keys(a, tainted) for a in (*node.args, *spread))
    if isinstance(node, ast.Dict):
        return any(
            _carries_request_keys(v if k is None else k, tainted)
            for k, v in zip(node.keys, node.values, strict=True)
        )
    if isinstance(node, ast.DictComp | ast.ListComp | ast.SetComp | ast.GeneratorExp):
        return bool(_names(node) & tainted)
    if isinstance(node, ast.BoolOp):
        return any(_carries_request_keys(v, tainted) for v in node.values)
    if isinstance(node, ast.BinOp):
        return any(_carries_request_keys(v, tainted) for v in (node.left, node.right))
    if isinstance(node, ast.IfExp):
        return any(_carries_request_keys(v, tainted) for v in (node.body, node.orelse))
    if isinstance(node, ast.Tuple | ast.List):
        return any(_carries_request_keys(e, tainted) for e in node.elts)
    return False


def _request_names(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """The endpoint's parameters, and every local bound from an expression that
    carries their keys (`payload = body.payload`, `p = dict(payload)`), to a
    fixed point. Not flow-sensitive: a name ever bound from request data
    counts, which can only report more."""
    a = fn.args
    tainted = {p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)}
    pairs = _bindings(fn)
    while True:
        more = {
            n
            for target, value in pairs
            if _carries_request_keys(value, tainted)
            for n in _bound_names(target)
        }
        if more <= tainted:
            return tainted
        tainted |= more


def request_splats(source: str, filename: str = "<src>") -> list[str]:
    """`file:line` of each `**` spread of request data in an endpoint in `source`."""
    found = []
    for fn in ast.walk(ast.parse(source, filename)):
        if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef) or not _is_endpoint(fn):
            continue
        tainted = _request_names(fn)
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            for kw in node.keywords:
                if kw.arg is None and _carries_request_keys(kw.value, tainted):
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


def _endpoint(*body: str) -> str:
    return "@router.post('/events')\ndef ingest(body):\n" + "".join(f"    {b}\n" for b in body)


def test_the_check_follows_request_data_through_local_names():
    """A local that holds request data is request data, however it was bound;
    the spread is reported on its own line. (The 2026-12-18 review's case is
    the first: lifting `body.payload` into a local hid it from the check.)"""
    aliased = [
        ("payload = body.payload", "emit(logs_dir, **payload)"),
        ("payload: dict = body.payload", "emit(logs_dir, **payload)"),
        ("p = body.payload", "payload = dict(p)", "emit(logs_dir, **payload)"),
        ("event, payload = body.event, body.payload", "emit(logs_dir, **payload)"),
        ("if (payload := body.payload):", "    emit(logs_dir, **payload)"),
        ("for payload in body.items:", "    emit(logs_dir, **payload)"),
        ("with open_payload(body) as payload:", "    emit(logs_dir, **payload)"),
        ("emit(logs_dir, **{k: v for k, v in body.payload.items()})",),
    ]
    for lines in aliased:
        assert request_splats(_endpoint(*lines)) == [f"<src>:{len(lines) + 2}"], lines

    # Controls: a local built from the endpoint's own constants is not request
    # data, a request value handed over whole is not a spread, and a local
    # derived from request data does not taint an unrelated spread.
    clean = [
        ("payload = {'a': 1}", "emit(logs_dir, **payload)"),
        ("payload = body.payload", "emit(logs_dir, payload=payload)"),
        ("n = len(body.payload)", "emit(logs_dir, n=n, **DEFAULTS)"),
        # Keys written in code, values from the request (routes/jobs.py's
        # `complete_values` and `cancel_event_kw`): the keys choose nothing.
        ("kw = dict(state=body.state)", "kw['reason'] = body.reason", "emit(logs_dir, **kw)"),
        ("kw = {'state': body.state}", "emit(logs_dir, **kw)"),
    ]
    for lines in clean:
        assert request_splats(_endpoint(*lines)) == [], lines
