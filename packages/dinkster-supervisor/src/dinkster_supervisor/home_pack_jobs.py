"""Private, installation-bound access to Home's surviving installation jobs."""

from __future__ import annotations

import asyncio
import secrets
import time
from pathlib import Path
from typing import cast

from aiohttp import web
from dinkster_shared_routes.pack_jobs import (
    PACK_JOB_CALL_KEY,
    PackJobManager,
    PackJobRequest,
    routes,
)
from dinkster_store.http_endpoints import EndpointError, Handler, install_routes

from .environment_runtime import engine_connection
from .home_setup import SetupJobs, SetupRefused

_ROOT_KEY: web.RequestKey[Path] = web.RequestKey("pack_job_installation")


class PackJobs:
    def __init__(self, jobs: SetupJobs, entry_public_key: str) -> None:
        self._jobs = jobs
        self._entry_public_key = entry_public_key
        self._runner: web.AppRunner | None = None
        self._url = ""
        self._lock = asyncio.Lock()
        self._bindings: dict[tuple[Path, str], tuple[str, PackJobManager]] = {}
        self._capabilities: dict[str, Path] = {}
        self._preparations: dict[tuple[Path, str, str], str] = {}

    async def open(self) -> None:
        async with self._lock:
            if self._runner is not None:
                return
            app = web.Application()
            app[PACK_JOB_CALL_KEY] = self.call

            async def admit(request: web.Request, decode: Handler) -> web.StreamResponse:
                values = request.headers.getall("Authorization", [])
                root = self._capabilities.get(values[0]) if len(values) == 1 else None
                # No browser credential, Origin or proxy header is accepted here.
                if (
                    root is None
                    or "Origin" in request.headers
                    or "Sec-Fetch-Site" in request.headers
                    or "Cookie" in request.headers
                    or "Forwarded" in request.headers
                    or any(name.lower().startswith("x-forwarded-") for name in request.headers)
                ):
                    raise EndpointError(
                        403, "invalid-manager-capability", "Private manager access required."
                    )
                request[_ROOT_KEY] = root
                return await decode(request)

            install_routes(app, routes, guard=admit)
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            try:
                await web.TCPSite(runner, "127.0.0.1", 0).start()
            except BaseException:
                await runner.cleanup()
                raise
            self._runner = runner
            self._url = f"http://127.0.0.1:{runner.addresses[0][1]}"

    async def bind(self, root: Path, engine: str) -> dict[str, str]:
        """Deliver a root-bound capability over the verified supervisor's OS mailbox."""
        await self.open()
        async with self._lock:
            connection = await asyncio.to_thread(engine_connection, root, engine)
            key = root, engine
            previous = self._bindings.get(key)
            if previous is not None and previous[0] == connection["instance"]:
                return connection
            authorization = "Bearer " + secrets.token_hex(32)
            descriptor = PackJobManager(self._url, authorization)
            self._capabilities[authorization] = root
            try:
                bound = await asyncio.to_thread(
                    engine_connection,
                    root,
                    engine,
                    entry_public_key=self._entry_public_key,
                    manager=descriptor,
                )
                if bound != connection:
                    raise ValueError(
                        "The supervisor changed while binding its installation manager."
                    )
            except BaseException:
                del self._capabilities[authorization]
                raise
            if previous is not None:
                self._capabilities.pop(previous[1].authorization, None)
            self._bindings[key] = connection["instance"], descriptor
            return connection

    async def call(self, request: web.Request, body: PackJobRequest) -> web.Response:
        if not body.caller.local or not time.time() < body.caller.expires <= time.time() + 30:
            raise EndpointError(
                403, "local-operator-required", "Local Manage software is required."
            )
        root = request[_ROOT_KEY]
        try:
            if body.action == "prepare":
                for key, current in tuple(self._preparations.items()):
                    try:
                        await self._jobs.get(current)
                    except KeyError:
                        del self._preparations[key]
                if len(self._preparations) >= 64:
                    raise EndpointError(
                        503, "too-many-plans", "Too many pack preparations are pending."
                    )
                job = await self._jobs.plan_packs(
                    root,
                    tuple(cast("list[str]", body.packs)),
                    project=cast("str", body.project),
                    revision=cast("int", body.revision),
                    scope=cast("str", body.scope),
                )
                preparation = cast("str", job["id"])
                key = root, body.owner, preparation
                self._preparations[key] = preparation
            else:
                preparation = cast("str", body.preparation)
                key = root, body.owner, preparation
                current = self._preparations[key]
                if body.action == "cancel":
                    await self._jobs.cancel(current)
                elif body.action == "apply":
                    if current != preparation:
                        attempt = await self._jobs.get(current)
                        error = attempt.get("error")
                        if not (
                            attempt["state"] == "failed"
                            and isinstance(error, dict)
                            and cast("dict[str, object]", error).get("code") == "pack-space-refused"
                        ):
                            raise EndpointError(
                                409, "plan-consumed", "This approval was already used."
                            )
                    reviewed = await self._jobs.get(preparation)
                    if reviewed["state"] != "completed":
                        raise EndpointError(
                            409, "plan-not-ready", "Review a completed preparation first."
                        )
                    result = cast("dict[str, object]", reviewed["result"])
                    plan = cast("dict[str, object]", result["packPlan"])
                    scope = "only-project" if "fork" in plan else "every-project"
                    if body.scope != scope:
                        raise EndpointError(
                            409, "plan-scope-changed", "Confirm the reviewed project scope."
                        )
                    job = await self._jobs.start(
                        cast("str", reviewed["planId"]),
                        operation="packs-apply",
                        approval=body.confirmation,
                    )
                    self._preparations[key] = cast("str", job["id"])
            result = await self.snapshot(preparation, self._preparations[key])
        except KeyError as error:
            raise EndpointError(
                404, "preparation-not-found", "No such owned pack preparation."
            ) from error
        except SetupRefused as error:
            raise EndpointError(409, error.code, str(error)) from error
        except (OSError, ValueError) as error:
            raise EndpointError(409, "pack-job-refused", str(error)) from error
        return web.json_response(
            result,
            status=202 if body.action in {"prepare", "apply"} else 200,
            headers={"Cache-Control": "no-store"},
        )

    async def snapshot(self, preparation: str, current: str) -> dict[str, object]:
        job = await self._jobs.get(current)
        planning = job["operation"] == "packs-plan"
        state = {
            "running": "preparing" if planning else "applying",
            "completed": "ready" if planning else "applied",
        }.get(cast("str", job["state"]), job["state"])
        result: dict[str, object] = {
            "preparation": preparation,
            "state": state,
            "progress": job["progress"],
        }
        if job["state"] == "completed":
            outcome = cast("dict[str, object]", job["result"])
            if planning:
                plan = cast("dict[str, object]", outcome["packPlan"])
                if cast("float", plan["expires"]) <= time.time():
                    await self._jobs.cancel(current)
                    return {"preparation": preparation, "state": "failed", "error": "plan-stale"}
                result["result"] = {
                    "plan": plan,
                    "review": "\n".join(cast("list[str]", outcome["plan"])),
                    "confirmation": outcome["approval"],
                    "expiresInSeconds": max(0, int(cast("float", plan["expires"]) - time.time())),
                    "scope": "only-project" if "fork" in plan else "every-project",
                }
            else:
                result["result"] = outcome
        if job.get("error") is not None:
            result["error"] = job["error"]
        return result

    async def close(self) -> None:
        async with self._lock:
            self._capabilities.clear()
            self._bindings.clear()
            if self._runner is not None:
                await self._runner.cleanup()
                self._runner = None
                self._url = ""
