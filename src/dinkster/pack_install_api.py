"""Authenticated browser requests to Home's surviving installation manager."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from aiohttp import web
from dinkster_server import PathRedactor, principal_for
from dinkster_shared_routes.pack_jobs import (
    INSTALL_KEY,
    PACK_REVOKE_KEY,
    PACK_SESSION_KEY,
    ApplyBody,
    InstallControls,
    PackContinuation,
    PackJobRequest,
    PackRevocation,
    PreparationBody,
    PrepareBody,
    call_pack_manager,
    install_routes_group,
)
from dinkster_store.http_endpoints import EndpointError, Handler, install_routes
from dinkster_store.machine_authority import (
    CALLER_KEY,
    SUPERVISOR_KEY_ENV,
    install_machine_receiver,
    require_software_authority,
)

from .registries import parse_install_selection


def add_pack_install_routes(
    app: web.Application,
    *,
    redactor: PathRedactor,
    manager_path: Path | None,
) -> None:
    install_machine_receiver(app, os.environ.get(SUPERVISOR_KEY_ENV))
    registered: set[tuple[str, str]] = set()

    async def authority_guard(request: web.Request, decode: Handler) -> web.StreamResponse:
        require_software_authority(request)
        return await decode(request)

    async def call(body: PackJobRequest | PackRevocation) -> web.Response:
        status, result = await call_pack_manager(manager_path, body)
        outcome = result.get("result")
        if isinstance(outcome, dict):
            review = outcome.get("review")
            if isinstance(review, str):
                outcome["review"] = redactor.redact_text(review)
        return web.json_response(result, status=status, headers={"Cache-Control": "no-store"})

    async def revoke(source: str, revision: str) -> None:
        if (source, revision) not in registered:
            return
        response = await call(PackRevocation(source, revision))
        if response.status != 200:
            raise EndpointError(
                503, "installation-manager-unavailable", "Cannot end installation authority."
            )
        registered.discard((source, revision))

    app[PACK_REVOKE_KEY] = revoke

    @asynccontextmanager
    async def session(request: web.Request) -> AsyncIterator[PackContinuation | None]:
        factory = app.get(PACK_SESSION_KEY)
        if factory is None:
            yield None
        else:
            async with factory(request) as continuation:
                yield continuation

    async def handle_prepare(request: web.Request, body: PrepareBody) -> web.Response:
        selections: list[str] = []
        for item in body.packs:
            pack, version = item.pack, item.version
            selection = f"{pack}@{version if version is not None else 'compatible'}"
            if parse_install_selection(selection) != (pack, version):
                raise EndpointError(
                    400, "invalid-request", "pack must be canonical and version exact or null"
                )
            selections.append(selection)
        if len({selection.partition("@")[0] for selection in selections}) != len(selections):
            raise EndpointError(400, "invalid-request", "pack selections must be unique")
        async with session(request) as continuation:
            if continuation is not None:
                # A lost acknowledgement can still leave an accepted preparation.
                registered.add((continuation.source, continuation.revision))
            return await call(
                PackJobRequest(
                    "prepare",
                    principal_for(request).principal_id,
                    request[CALLER_KEY],
                    project=body.project,
                    revision=body.revision,
                    packs=selections,
                    scope=body.scope,
                    continuation=continuation,
                ),
            )

    async def handle_status(request: web.Request, body: PreparationBody) -> web.Response:
        return await call(
            PackJobRequest(
                "status",
                principal_for(request).principal_id,
                request[CALLER_KEY],
                preparation=body.preparation,
            ),
        )

    async def handle_cancel(request: web.Request, body: PreparationBody) -> web.Response:
        return await call(
            PackJobRequest(
                "cancel",
                principal_for(request).principal_id,
                request[CALLER_KEY],
                preparation=body.preparation,
            ),
        )

    async def handle_apply(request: web.Request, body: ApplyBody) -> web.Response:
        return await call(
            PackJobRequest(
                "apply",
                principal_for(request).principal_id,
                request[CALLER_KEY],
                preparation=body.preparation,
                confirmation=body.confirmation,
                scope=body.scope,
            ),
        )

    async def handle_reconnect(request: web.Request, body: PreparationBody) -> web.Response:
        raise EndpointError(
            503, "installation-manager-unavailable", "Reconnect through the managed browser entry."
        )

    app[INSTALL_KEY] = InstallControls(
        handle_prepare, handle_status, handle_cancel, handle_apply, handle_reconnect
    )
    install_routes(app, install_routes_group, guard=authority_guard)
