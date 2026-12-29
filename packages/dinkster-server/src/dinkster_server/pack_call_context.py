"""Host-supplied dispatch bound to the authenticated retained editor request."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass

from aiohttp import web
from dinkster_protocol.pack_functions import PackFunctionAnswer, PackFunctionRequest
from dinkster_protocol.pack_surfaces import PackRoute
from dinkster_store.http_endpoints import EndpointError

from .projects import retained_project


@dataclass(frozen=True)
class PackCallContext:
    """Dispatches own their resource lifetime, including shared lookup tasks."""

    partition: tuple[str, ...]
    lookup: Callable[[str, str, Sequence[object]], Coroutine[object, object, object]]
    function: Callable[
        [PackFunctionRequest, Callable[[float, str], None]], Awaitable[PackFunctionAnswer]
    ]
    route: Callable[[str, PackRoute, Mapping[str, object], str], Awaitable[dict[str, object]]]


PACK_CALL_CONTEXT_KEY: web.AppKey[Callable[[web.Request], PackCallContext]] = web.AppKey(
    "retained_pack_call_context"
)


def pack_call_context(request: web.Request) -> PackCallContext | None:
    """Ordinary callers retain their dispatch; retained callers never fall back."""
    if retained_project(request) is None:
        return None
    factory = request.app.get(PACK_CALL_CONTEXT_KEY)
    if factory is None:
        raise EndpointError(
            403, "target-route-unavailable", "Scoped pack execution is unavailable."
        )
    return factory(request)
