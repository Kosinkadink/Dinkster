"""Pack settings, managed installation previews and development lifecycle."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import cast

from aiohttp import web
from dinkster_library import LibraryError
from dinkster_library.http_routes import library_error_message
from dinkster_protocol import PackSettingsSchema
from dinkster_store.http_endpoints import EndpointError, JsonBody, Routes

from ..app import PACK_SETTINGS_KEY, STATE_KEY, PackInfo

routes = Routes("packs", error_headers={"Cache-Control": "no-store"})
provider_routes = Routes("packs", error_headers={"Cache-Control": "no-store"})
activation_routes = Routes("packs", error_headers={"Cache-Control": "no-store"})
reload_routes = Routes("packs", error_headers={"Cache-Control": "no-store"})


@dataclass(frozen=True)
class PackParams:
    pack_id: str


@dataclass(frozen=True)
class ProviderBody:
    node_type: str

    def __post_init__(self) -> None:
        if (
            not self.node_type.strip()
            or len(self.node_type) > 512
            or self.node_type in {".", ".."}
            or not self.node_type.isprintable()
            or "/" in self.node_type
            or "\\" in self.node_type
        ):
            raise ValueError("Supply one node type")


PROVIDERS_KEY: web.AppKey[Callable[[str], Awaitable[web.Response]]] = web.AppKey("pack_providers")


@provider_routes.post(
    "/api/packs/install/providers",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    person_only=True,
    body=ProviderBody,
    strict=True,
)
async def providers(request: web.Request, *, body: ProviderBody) -> web.Response:
    return await request.app[PROVIDERS_KEY](body.node_type)


@dataclass(frozen=True)
class ActivationBody:
    generation: int | None = None


@dataclass(frozen=True)
class ActivationControls:
    plan: Callable[[web.Request], Awaitable[web.Response]]
    activate: Callable[[web.Request, ActivationBody], Awaitable[web.Response]]


@dataclass(frozen=True)
class ReloadControls:
    reload: Callable[[web.Request, PackParams], Awaitable[web.Response]]
    remove: Callable[[web.Request, PackParams], Awaitable[web.Response]]


ACTIVATION_KEY: web.AppKey[ActivationControls] = web.AppKey("pack_activation_controls")
RELOAD_KEY: web.AppKey[ReloadControls] = web.AppKey("pack_reload_controls")


def _settings_info(request: web.Request, params: PackParams) -> tuple[PackInfo, PackSettingsSchema]:
    info = request.app[STATE_KEY].packs.get(params.pack_id)
    if info is None or info.settings_schema is None:
        raise EndpointError(404, "unknown-pack-settings", "no such pack settings")
    return info, info.settings_schema


def _settings_wire(
    pack_id: str, info: PackInfo, schema: PackSettingsSchema, values: object
) -> dict[str, object]:
    return {
        "packId": pack_id,
        "displayName": info.display_name,
        "schema": schema.to_wire(),
        "values": values,
    }


def _library_error(error: LibraryError, *, mutating: bool = False) -> EndpointError:
    return EndpointError(
        409 if mutating and error.code == "stale" else 503,
        error.code,
        library_error_message(error, mutating=mutating),
    )


@routes.get(
    "/api/packs/{packId}/settings", audience={"frontend"}, capability=None, params=PackParams
)
async def settings(request: web.Request, *, params: PackParams) -> web.Response:
    info, schema = _settings_info(request, params)
    try:
        values = await asyncio.to_thread(
            request.app[PACK_SETTINGS_KEY].read, params.pack_id, schema
        )
    except LibraryError as error:
        raise _library_error(error) from error
    except ValueError as error:
        raise EndpointError(500, "pack-settings-invalid", str(error)) from error
    return web.json_response(_settings_wire(params.pack_id, info, schema, values))


@routes.put(
    "/api/packs/{packId}/settings",
    audience={"frontend"},
    capability="settings:write",
    params=PackParams,
    body=JsonBody,
)
async def update_settings(
    request: web.Request, *, params: PackParams, body: JsonBody
) -> web.Response:
    info, schema = _settings_info(request, params)
    value = body.value
    if not isinstance(value, dict):
        raise EndpointError(400, "invalid-request", "pack settings must be a JSON object")
    try:
        values = await asyncio.to_thread(
            request.app[PACK_SETTINGS_KEY].write,
            params.pack_id,
            schema,
            cast(dict[str, object], value),
        )
    except LibraryError as error:
        raise _library_error(error, mutating=True) from error
    except ValueError as error:
        raise EndpointError(400, "invalid-request", str(error)) from error
    except OSError as error:
        raise EndpointError(
            500, "pack-settings-unavailable", f"pack settings could not be persisted: {error}"
        ) from error
    return web.json_response(_settings_wire(params.pack_id, info, schema, values))


@activation_routes.get("/api/install/activation", audience={"operator"}, capability="settings:read")
async def activation_plan(request: web.Request) -> web.Response:
    return await request.app[ACTIVATION_KEY].plan(request)


@activation_routes.post(
    "/api/install/activation",
    audience={"operator"},
    capability="settings:write",
    body=ActivationBody,
    body_optional=True,
)
async def activate(request: web.Request, *, body: ActivationBody) -> web.Response:
    return await request.app[ACTIVATION_KEY].activate(request, body)


@reload_routes.post(
    "/api/packs/{packId}/reload",
    audience={"operator"},
    capability="settings:write",
    params=PackParams,
)
async def reload(request: web.Request, *, params: PackParams) -> web.Response:
    return await request.app[RELOAD_KEY].reload(request, params)


@reload_routes.delete(
    "/api/packs/{packId}", audience={"operator"}, capability="settings:write", params=PackParams
)
async def remove(request: web.Request, *, params: PackParams) -> web.Response:
    return await request.app[RELOAD_KEY].remove(request, params)
