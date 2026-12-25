"""The person whose local workspace the editor may restore."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from aiohttp import web
from dinkster_store.http_endpoints import Routes

routes = Routes("identity", error_headers={"Cache-Control": "no-store"})
PRINCIPALS_KEY: web.AppKey[Callable[[web.Request], Awaitable[web.Response]]] = web.AppKey(
    "principals"
)


@routes.get("/api/principals", audience={"frontend", "operator"}, capability=None)
async def principals(request: web.Request) -> web.Response:
    return await request.app[PRINCIPALS_KEY](request)
