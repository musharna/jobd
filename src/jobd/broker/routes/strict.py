"""The route class every broker router uses: request bodies are strict JSON.

See jobd.strict_json for why. FastAPI reads a JSON body with `request.json()`,
so the route hands its handler a request whose `json()` is `strict_json.loads`;
the JSONDecodeError it raises is what FastAPI turns into a 422 `json_invalid`.

It also keeps every 422 writable. A request model refuses a string holding a lone
UTF-16 surrogate (jobd.models), and FastAPI's 422 echoes the refused value as
`input`: a surrogate has no UTF-8 encoding, so that 422 could not be sent and became
a 500. Such an error is sent without `input`, typed `string_unicode` and located at
the string itself, as POST /events locates one (jobd.broker.routes.events).
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from jobd import strict_json


class _StrictJSONRequest(Request):
    async def json(self) -> Any:
        if not hasattr(self, "_json"):
            self._json = strict_json.loads(await self.body())
        return self._json


def _escaped(part: str | int) -> str | int:
    if isinstance(part, str):
        return part.encode("utf-8", "backslashreplace").decode("utf-8")
    return part


def _writable_error(err: dict[str, Any]) -> dict[str, Any]:
    """`err` as a 422 can send it: unchanged unless its input or location holds a
    lone surrogate. Then `input` is dropped, the location runs on to the string
    holding it, and every surrogate in the location is written as `\\uXXXX`."""
    # Imported here: the events router imports this module.
    from jobd.broker.routes.events import _lone_surrogate_loc

    bad = _lone_surrogate_loc(err.get("input"))
    if bad is None and _lone_surrogate_loc(list(err["loc"])) is None:
        return err
    out = {k: v for k, v in err.items() if k != "input"}
    if bad is not None:
        out["type"] = "string_unicode"
        out["loc"] = (*err["loc"], *bad)
    out["loc"] = tuple(_escaped(part) for part in out["loc"])
    return out


class StrictJSONRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def strict_handler(request: Request) -> Response:
            try:
                return await handler(_StrictJSONRequest(request.scope, request.receive))
            except RequestValidationError as exc:
                errors = list(exc.errors())
                writable = [_writable_error(e) for e in errors]
                if writable == errors:
                    raise
                raise RequestValidationError(writable) from None

        return strict_handler
