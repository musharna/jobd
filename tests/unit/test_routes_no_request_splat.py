"""No route spreads a mapping whose keys came from the request into a call.

POST /events used to call `_emit_event(logs_dir, ..., **body.payload)`. The
payload's keys are the caller's, so spreading them made each key a candidate
keyword argument: a `logs_dir` key once collided with the parameter (a 500),
and CodeQL traced the request body into the `logs_dir` the row is written
under (py/path-injection, high), because `**` can bind any parameter that is
not positional-only. The payload now goes over as one dict
(`jobd.broker.events._emit_payload`).

This is a static check over `jobd/broker/routes/*.py`, so the class fails in
pytest and not only in CodeQL on CI. Exactly what it does:

- An endpoint is a function decorated `@<router>.<get|post|put|patch|delete|
  head|options|api_route>(...)`. Only endpoints' own bodies are read.
- Request data is the endpoint's parameters, and to a fixed point every plain
  local that gets keys from request data by being bound (`=`, annotated,
  augmented including `|=`, `:=`, a `for` or comprehension target, `with ...
  as`) or by an in-place merge (`x.update(m)`, `x.update(**m)`,
  `x.setdefault(k, ...)`, `x[k] = ...`, the last two with a request key `k`).
  It is not flow-sensitive: a name that ever gets request keys counts.
- An expression carries request keys when it is request data reached as a
  whole (an attribute, subscript or method call of it: `body.payload`,
  `payload.copy()`), `{**m}` or a request-valued dict key, a comprehension
  whose key (or item) expression or iterable carries them (an `if` filter
  does not), or one of the builtins in `_KEY_PRESERVING` (`dict(m)`,
  `sorted(m)`, ...) applied to such an expression. A mapping whose keys the
  code writes (`dict(state=body.state)`, `{"k": body.v}`, `x["k"] = body.v`)
  carries none.
- Reported: each `**` argument, in any call in an endpoint, that carries
  request keys.

What it does NOT see (`test_the_documented_blind_spots_stay_unreported`):
any call into a helper (its result is opaque, so `helper(body.payload)` and a
spread inside the helper or a service the route calls are both missed);
a merge through a second name for the same dict (`alias = kw;
alias.update(...)`); merges into attributes, globals or closure variables
(`self.kw.update(...)`); reflection (`getattr`, `setattr`, `vars()`,
`locals()`, `exec`); routes registered without a method decorator
(`add_api_route`); and any module outside `jobd/broker/routes`. CodeQL on CI
is the backstop for those, and it reports only a spread whose keys then reach
one of its sinks (a path, a query, a command), not every spread.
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


# Calls whose result holds the keys (or key/value pairs) of what they are given.
_KEY_PRESERVING = frozenset(
    {"dict", "list", "tuple", "set", "frozenset", "sorted", "reversed", "iter", "zip"}
    | {"ChainMap", "OrderedDict", "MappingProxyType"}
)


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
    """(target, value) for each way a body gives a name keys from an expression:
    binding it (`=`, annotated, augmented including `|=`, `:=`, `for`, a
    comprehension, `with ... as`) or merging into it in place (`x.update(v)`,
    `x.setdefault(k, ...)` and `x[k] = ...`, the last two giving `x` the key `k`)."""
    pairs: list[tuple[ast.AST, ast.AST]] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            pairs += [(t, node.value) for t in node.targets]
            # `x[k] = v` gives `x` the key `k`.
            pairs += [(t.value, t.slice) for t in node.targets if isinstance(t, ast.Subscript)]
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
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            receiver, method = node.func.value, node.func.attr
            if method == "update":
                # `x.update(m)` and `x.update(**m)` merge m's keys; `x.update(k=v)`
                # merges the key the code wrote.
                spread = [k.value for k in node.keywords if k.arg is None]
                pairs += [(receiver, v) for v in (*node.args, *spread)]
            elif method == "setdefault" and node.args:
                pairs.append((receiver, node.args[0]))
    return pairs


def _carries_request_keys(node: ast.AST, tainted: set[str]) -> bool:
    """Whether `node` can hold a mapping whose KEYS came from the request.

    The bug class is keys choosing keyword arguments, so a mapping the code
    writes the keys of (`{"k": body.v}`, `dict(k=body.v)`) carries none, while
    request data reached as a whole (`body.payload`, `payload.copy()`,
    `dict(payload)`, `{**payload}`, a comprehension over it) does. Of calls,
    only a method of request data and the builtins in `_KEY_PRESERVING` pass
    keys on; any other call is opaque.
    """
    if isinstance(node, ast.Name):
        return node.id in tainted
    if isinstance(node, ast.Attribute | ast.Subscript | ast.Starred):
        return _carries_request_keys(node.value, tainted)
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Attribute) and _carries_request_keys(func.value, tainted):
            return True  # `payload.copy()`, `body.payload.items()`
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name not in _KEY_PRESERVING:
            return False  # a helper's result is opaque here; see the module docstring
        spread = [k.value for k in node.keywords if k.arg is None]
        return any(_carries_request_keys(a, tainted) for a in (*node.args, *spread))
    if isinstance(node, ast.Dict):
        return any(
            _carries_request_keys(v if k is None else k, tainted)
            for k, v in zip(node.keys, node.values, strict=True)
        )
    if isinstance(node, ast.DictComp | ast.ListComp | ast.SetComp | ast.GeneratorExp):
        # The expression that makes the keys (a list's items are the pairs a
        # `dict(...)` of it would take) and what it iterates decide; an `if`
        # filter only drops keys. A target bound from a request iterable is
        # tainted through `_bindings`, so `{k: v for k, v in body.p.items()}`
        # is caught by its key `k`.
        made = node.key if isinstance(node, ast.DictComp) else node.elt
        return _carries_request_keys(made, tainted) or any(
            _carries_request_keys(g.iter, tainted) for g in node.generators
        )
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
        ("with body.opened() as payload:", "    emit(logs_dir, **payload)"),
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


def test_the_check_follows_request_keys_merged_into_a_local_in_place():
    """A mapping that request keys are merged into in place carries them, as
    one bound from them does. (Review of #379, round 2: `kw.update(...)` was
    invisible to the check.)"""
    merged = [
        ("kw = {}", "kw.update(body.payload)", "emit(logs_dir, **kw)"),
        ("kw = {}", "kw |= body.payload", "emit(logs_dir, **kw)"),
        ("kw = {}", "kw.setdefault(body.key, 1)", "emit(logs_dir, **kw)"),
        ("kw = {}", "kw[body.key] = 1", "emit(logs_dir, **kw)"),
        ("kw = {}", "for k in body.keys:", "    kw[k] = 1", "emit(logs_dir, **kw)"),
    ]
    for lines in merged:
        assert request_splats(_endpoint(*lines)) == [f"<src>:{len(lines) + 2}"], lines
    # `update(**m)` is itself a spread of request keys, so it is reported where
    # it is, and the spread of what it filled is reported too.
    spread_merge = ("kw = {}", "kw.update(**body.payload)", "emit(logs_dir, **kw)")
    assert request_splats(_endpoint(*spread_merge)) == ["<src>:4", "<src>:5"]

    # Controls: merging keys the code writes, with request values, chooses no
    # keyword argument (routes/jobs.py's `complete_values.update(peak_fields(...))`
    # passes request values to a helper whose result keys are its own, and is
    # not this shape).
    clean = [
        ("kw = {}", "kw.update(state=body.state)", "emit(logs_dir, **kw)"),
        ("kw = {}", "kw.update({'state': body.state})", "emit(logs_dir, **kw)"),
        ("kw = {}", "kw.setdefault('state', body.state)", "emit(logs_dir, **kw)"),
        ("kw = {}", "kw['state'] = body.state", "emit(logs_dir, **kw)"),
        ("kw = {}", "other = {}", "other.update(body.payload)", "emit(logs_dir, **kw)"),
        # routes/jobs.py:466's shape: request values into a helper whose result
        # keys the helper writes.
        ("kw = {}", "kw.update(peak_fields(job_id, body.peak))", "emit(logs_dir, **kw)"),
    ]
    for lines in clean:
        assert request_splats(_endpoint(*lines)) == [], lines


def test_a_request_value_in_a_comprehension_filter_chooses_no_key():
    """Only the expression that makes the keys, and what it iterates, decide;
    a request value in the `if` only drops keys the code wrote. (Review of
    #379, round 2.)"""
    filtered = "emit(logs_dir, **{k: v for k, v in DEFAULTS.items() if k != body.exclude})"
    assert request_splats(_endpoint(filtered)) == []
    # Positive controls: request data as the keys, or as what is iterated.
    keyed = "emit(logs_dir, **{body.prefix + k: v for k, v in DEFAULTS.items()})"
    iterated = "emit(logs_dir, **{k: 1 for k in body.keys if k != 'x'})"
    assert request_splats(_endpoint(keyed)) == ["<src>:3"]
    assert request_splats(_endpoint(iterated)) == ["<src>:3"]


def test_the_documented_blind_spots_stay_unreported():
    """What the module docstring says the check does not see, pinned so that
    widening it is a decision, not an accident. CodeQL is the backstop."""
    blind = [
        # a helper's result is opaque, whatever it does with its argument
        ("kw = helper(body.payload)", "emit(logs_dir, **kw)"),
        # a merge through a second name for the same dict
        ("kw = {}", "alias = kw", "alias.update(body.payload)", "emit(logs_dir, **kw)"),
        # a merge into something other than a plain local
        ("self.kw.update(body.payload)", "emit(logs_dir, **self.kw)"),
        # reflection
        ("kw = getattr(body, 'pay' + 'load')", "emit(logs_dir, **kw)"),
    ]
    for lines in blind:
        assert request_splats(_endpoint(*lines)) == [], lines
