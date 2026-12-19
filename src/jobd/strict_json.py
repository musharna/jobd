"""JSON the broker can write back: RFC 8259 numbers, and nesting it can encode.

The standard library's `json.loads` accepts the tokens NaN, Infinity and
-Infinity, and FastAPI reads request bodies with it; the JSON the broker writes
back refuses them (`allow_nan=False`). So a body that carried one got past every
float field and broke the response instead: a job inserted and then a 500, a
422 that could not be written, an event that made every later `GET /events` a
500. Python's own `json.dumps(float("nan"))` writes them, so a hook or script
built on the standard library sends them.

A number literal too large for a float (`1e400`) is the same value by another
spelling: `float()` reads it as inf. It made `POST /submit` a 500 (the 422
echoed inf) and `POST /events` answer 204 for an event no read could return.

From Python 3.12 the C decoder's recursion no longer counts against the
interpreter's recursion limit, so it reads a document nested deeper than the
broker's response encoder (FastAPI's recursive `jsonable_encoder`) can write:
an event nested ~1000 deep was stored, and every later `GET /events` was a 500.

`loads` refuses all three as the malformed JSON they are: the tokens, a number
that overflows a float, and nesting past `MAX_DEPTH`. The broker's routes read
bodies through it (`jobd.broker.routes.strict.StrictJSONRoute`), and
`jobd.events.read_events` (through `decode_str`) skips an events.jsonl line that
holds one, as it skips any other line that is not JSON.
"""

from __future__ import annotations

import json
import math
from typing import Any, NoReturn

# Levels of arrays and objects a document may nest. `GET /events` answered 500
# from ~960 under the test client; half that leaves room for the frames a real
# server stacks below the encoder, and stays far above any payload a hook writes.
MAX_DEPTH = 512


def _refuse_constant(token: str) -> NoReturn:
    # The decoder does not say where the token was, so the position given is
    # the start of the document; the message names the token.
    raise json.JSONDecodeError(f"{token} is not valid JSON", "", 0)


def _finite_float(literal: str) -> float:
    value = float(literal)
    if math.isinf(value):
        # Cut: the literal is the caller's, and a 422 sends the message back.
        shown = literal if len(literal) <= 40 else literal[:37] + "..."
        raise json.JSONDecodeError(f"{shown} is out of range for a float", "", 0)
    return value


def _refuse_past_max_depth(value: Any) -> None:
    """Raise JSONDecodeError if `value` nests past MAX_DEPTH. Called only for a
    source holding more than MAX_DEPTH of "[" and "{": each level opens with one,
    so a source with no more of them cannot nest past it, and the common case
    costs two C scans and no walk. A bytes source is counted as bytes: "[" and
    "{" encode to one byte 0x5B or 0x7B in UTF-8, and include it in UTF-16 and
    UTF-32, and any other byte that matches only raises the count."""
    # Iterative: the point is a value too deep to recurse over.
    todo: list[tuple[Any, int]] = [(value, 0)]
    while todo:
        item, depth = todo.pop()
        if isinstance(item, dict):
            children: Any = item.values()
        elif isinstance(item, list):
            children = item
        else:
            continue
        if depth == MAX_DEPTH:
            raise json.JSONDecodeError(f"nested deeper than {MAX_DEPTH} levels", "", 0)
        todo.extend((child, depth + 1) for child in children)


def loads(data: str | bytes) -> Any:
    """`json.loads`, refusing NaN, Infinity, -Infinity, a number that overflows
    a float, and nesting past MAX_DEPTH, each with JSONDecodeError."""
    value = json.loads(data, parse_constant=_refuse_constant, parse_float=_finite_float)
    if isinstance(data, str):
        opens = data.count("[") + data.count("{")
    else:
        opens = data.count(b"[") + data.count(b"{")
    if opens > MAX_DEPTH:
        _refuse_past_max_depth(value)
    return value


# One decoder for line-at-a-time readers: `json.loads` with a keyword builds a
# new JSONDecoder on every call.
_decoder = json.JSONDecoder(parse_constant=_refuse_constant, parse_float=_finite_float)


def decode_str(s: str) -> Any:
    """`loads` for a str, with one shared decoder."""
    value = _decoder.decode(s)
    if s.count("[") + s.count("{") > MAX_DEPTH:
        _refuse_past_max_depth(value)
    return value
