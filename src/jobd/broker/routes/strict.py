"""The route class every broker router uses: request bodies are strict JSON.

See jobd.strict_json for why. FastAPI reads a JSON body with `request.json()`,
so the route hands its handler a request whose `json()` is `strict_json.loads`;
the JSONDecodeError it raises is what FastAPI turns into a 422 `json_invalid`.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import Request, Response
from fastapi.routing import APIRoute

from jobd import strict_json


class _StrictJSONRequest(Request):
    async def json(self) -> Any:
        if not hasattr(self, "_json"):
            self._json = strict_json.loads(await self.body())
        return self._json


class StrictJSONRoute(APIRoute):
    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def strict_handler(request: Request) -> Response:
            return await handler(_StrictJSONRequest(request.scope, request.receive))

        return strict_handler
