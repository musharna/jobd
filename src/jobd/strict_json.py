"""JSON as RFC 8259 defines it, which has no NaN, Infinity or -Infinity.

The standard library's `json.loads` accepts those three tokens, and FastAPI
reads request bodies with it; the JSON the broker writes back refuses them
(`allow_nan=False`). So a body that carried one got past every float field and
broke the response instead: a job inserted and then a 500, a 422 that could not
be written, an event that made every later `GET /events` a 500. Python's own
`json.dumps(float("nan"))` writes them, so a hook or script built on the
standard library sends them.

`loads` refuses them as the malformed JSON they are. The broker's routes read
bodies through it (`jobd.broker.routes.strict.StrictJSONRoute`), and
`jobd.events.read_events` (through `decode_str`) skips an events.jsonl line
that holds one, as it skips any other line that is not JSON.
"""

from __future__ import annotations

import json
from typing import Any, NoReturn


def _refuse_constant(token: str) -> NoReturn:
    # The decoder does not say where the token was, so the position given is
    # the start of the document; the message names the token.
    raise json.JSONDecodeError(f"{token} is not valid JSON", "", 0)


def loads(data: str | bytes) -> Any:
    """`json.loads`, refusing NaN, Infinity and -Infinity with JSONDecodeError."""
    return json.loads(data, parse_constant=_refuse_constant)


# One decoder for line-at-a-time readers: `json.loads` with a keyword builds a
# new JSONDecoder on every call.
decode_str = json.JSONDecoder(parse_constant=_refuse_constant).decode
