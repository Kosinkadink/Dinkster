"""Authenticated browser requests to Home's surviving installation manager."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import asdict
from pathlib import Path
from typing import cast

import aiohttp
from aiohttp import web
from dinkster_server import PathRedactor, principal_for
from dinkster_server.routes.packs import (
    INSTALL_KEY,
    ApplyBody,
    InstallControls,
    PreparationBody,
    PrepareBody,
    install_routes_group,
)
from dinkster_shared_routes.pack_jobs import PATH, PackJobManager, PackJobRequest
from dinkster_store.http_endpoints import EndpointError, Handler, install_routes
from dinkster_store.machine_authority import (
    CALLER_KEY,
    SUPERVISOR_KEY_ENV,
    install_machine_receiver,
    require_software_authority,
)
from dinkster_store.primitives import read_text

from .registries import parse_registry_spec


def add_pack_install_routes(
    app: web.Application,
    *,
    redactor: PathRedactor,
    manager_path: Path | None,
) -> None:
    install_machine_receiver(app, os.environ.get(SUPERVISOR_KEY_ENV))

    async def authority_guard(request: web.Request, decode: Handler) -> web.StreamResponse:
        require_software_authority(request)
        return await decode(request)

    async def call(body: PackJobRequest) -> web.Response:
        try:
            if manager_path is None:
                raise ValueError("No managed installation connection")
            record = json.loads(await asyncio.to_thread(read_text, manager_path))
            if not isinstance(record, dict) or set(cast("dict[str, object]", record)) != {
                "url",
                "authorization",
            }:
                raise ValueError("Invalid managed installation connection")
            values = cast("dict[str, object]", record)
            if not isinstance(values["url"], str) or not isinstance(values["authorization"], str):
                raise ValueError("Invalid managed installation connection")
            manager = PackJobManager(values["url"], values["authorization"])
            # This is a private capability, never a browser credential. A moved
            # listener must be rebound by Home; mutations are never retried.
            async with (
                aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session,
                session.post(
                    manager.url + PATH,
                    headers={"Authorization": manager.authorization},
                    json=asdict(body),
                    allow_redirects=False,
                ) as response,
            ):
                if response.status not in {200, 202, 400, 403, 404, 409, 503}:
                    raise ValueError("Invalid managed installation response")
                result = await response.json()
                if not isinstance(result, dict):
                    raise ValueError("Invalid managed installation response")
                result = cast("dict[str, object]", result)
                outcome = result.get("result")
                if isinstance(outcome, dict):
                    review = outcome.get("review")
                    if isinstance(review, str):
                        outcome["review"] = redactor.redact_text(review)
                return web.json_response(
                    result, status=response.status, headers={"Cache-Control": "no-store"}
                )
        except (OSError, ValueError, aiohttp.ClientError, TimeoutError):
            raise EndpointError(
                503,
                "installation-manager-unavailable",
                "Open this native managed installation in Home before installing software.",
            ) from None

    async def handle_prepare(request: web.Request, body: PrepareBody) -> web.Response:
        selections: list[str] = []
        for item in body.packs:
            pack, version = item.pack, item.version
            if parse_registry_spec(f"{pack}@{version}") != (pack, version):
                raise EndpointError(
                    400, "invalid-request", "pack must be canonical and version exact"
                )
            selections.append(f"{pack}@{version}")
        if len({selection.partition("@")[0] for selection in selections}) != len(selections):
            raise EndpointError(400, "invalid-request", "pack selections must be unique")
        return await call(
            PackJobRequest(
                "prepare",
                principal_for(request).principal_id,
                request[CALLER_KEY],
                project=body.project,
                revision=body.revision,
                packs=selections,
                destination=body.destination,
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

    app[INSTALL_KEY] = InstallControls(handle_prepare, handle_status, handle_cancel, handle_apply)
    install_routes(app, install_routes_group, guard=authority_guard)
