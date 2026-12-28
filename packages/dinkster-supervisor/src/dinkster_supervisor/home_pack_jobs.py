"""Private, installation-bound access to Home's surviving installation jobs."""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from pathlib import Path
from typing import cast

from aiohttp import web
from dinkster_shared_routes.pack_jobs import (
    INSTALL_KEY,
    PACK_JOB_CALL_KEY,
    PACK_JOB_REVOKE_KEY,
    READBACK_PATHS,
    InstallControls,
    PackContinuation,
    PackJobManager,
    PackJobRequest,
    PackRevocation,
    PreparationBody,
    install_routes_group,
    proxy_pack_readback,
    routes,
)
from dinkster_store.account_session import native_session_expiry
from dinkster_store.http_endpoints import EndpointError, Handler, install_routes
from dinkster_store.machine_authority import MachineCaller
from dinkster_store.primitives import read_text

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
        self._continuations: dict[tuple[Path, str, str], PackContinuation] = {}
        self._revoked: dict[tuple[Path, str, str], float] = {}

    async def open(self) -> None:
        async with self._lock:
            if self._runner is not None:
                return
            app = web.Application()
            app[PACK_JOB_CALL_KEY] = self.call
            app[PACK_JOB_REVOKE_KEY] = self.revoke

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

            async def readback_guard(request: web.Request, decode: Handler) -> web.StreamResponse:
                if request.path not in READBACK_PATHS:
                    raise EndpointError(
                        403, "readback-only", "Only retained job readback is allowed."
                    )
                return await admit(request, decode)

            async def unavailable(request: web.Request, body: object) -> web.Response:
                raise EndpointError(403, "readback-only", "Only retained job readback is allowed.")

            async def status(request: web.Request, body: PreparationBody) -> web.Response:
                return await self._public_readback(request, body, cancel=False)

            async def cancel(request: web.Request, body: PreparationBody) -> web.Response:
                return await self._public_readback(request, body, cancel=True)

            app[INSTALL_KEY] = InstallControls(unavailable, status, cancel, unavailable)
            install_routes(app, install_routes_group, guard=readback_guard)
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

    async def proxy_readback(
        self, request: web.Request, root: Path, engine: str
    ) -> web.Response | None:
        binding = self._bindings.get((root, engine))
        return await proxy_pack_readback(request, binding[1]) if binding is not None else None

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
                        self._preparations.pop(key, None)
                        self._continuations.pop(key, None)
                retained = {
                    (key[0], continuation.source, continuation.revision)
                    for key, continuation in self._continuations.items()
                }
                for lifecycle, until in tuple(self._revoked.items()):
                    if until <= time.time() and lifecycle not in retained:
                        self._revoked.pop(lifecycle, None)
                if len(self._preparations) >= 64 or len(self._revoked) >= 64:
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
                if body.continuation is not None:
                    async with self._lock:
                        continuation = body.continuation
                        if (
                            body.caller.expires <= time.time()
                            or continuation.origin != body.caller.origin
                            or (root, continuation.source, continuation.revision) in self._revoked
                        ):
                            await self._jobs.cancel(preparation)
                            raise EndpointError(
                                403, "account-session-ended", "Installation authority ended."
                            )
                        self._continuations[key] = continuation
            else:
                preparation = cast("str", body.preparation)
                key = root, body.owner, preparation
                current = self._preparations[key]
                if body.action == "cancel":
                    await self._jobs.cancel(current)
                elif body.action == "apply":
                    if current != preparation:
                        raise EndpointError(409, "plan-consumed", "This approval was already used.")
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

    async def revoke(self, request: web.Request, body: PackRevocation) -> web.Response:
        async with self._lock:
            # Retained jobs stay revoked. A late prepare can arrive only within
            # the original caller's 30-second authority lifetime.
            self._revoked[request[_ROOT_KEY], body.source, body.revision] = time.time() + 30
        return web.json_response({}, headers={"Cache-Control": "no-store"})

    async def _public_readback(
        self, request: web.Request, body: PreparationBody, *, cancel: bool
    ) -> web.Response:
        try:
            names = ("Origin", "Local", "Expires", "Verifier")
            values: list[str] = []
            for name in names:
                headers = request.headers.getall("X-Dinkster-Pack-" + name, [])
                if len(headers) != 1:
                    raise ValueError("Missing private readback context")
                values.append(headers[0])
            origin, local, expires, verifier = values
            caller = MachineCaller(local == "1", float(expires), origin)
        except ValueError:
            raise EndpointError(
                403, "invalid-pack-context", "Invalid job readback context."
            ) from None
        return await self.readback(
            request[_ROOT_KEY],
            body.preparation,
            cancel=cancel,
            caller=caller,
            verifier=verifier,
        )

    async def readback(
        self,
        root: Path,
        preparation: str,
        *,
        cancel: bool,
        caller: MachineCaller,
        verifier: str,
    ) -> web.Response:
        """Read or cancel exactly one retained job, never recover a general principal."""
        async with self._lock:
            matches = [
                (key, continuation)
                for key, continuation in self._continuations.items()
                if key[0] == root
                and key[2] == preparation
                and caller.origin == continuation.origin
                and secrets.compare_digest(verifier, continuation.verifier)
            ]
            if not caller.local or not time.time() < caller.expires <= time.time() + 30:
                raise EndpointError(
                    403, "local-operator-required", "Local Manage software is required."
                )
            if len(matches) != 1:
                raise EndpointError(404, "preparation-not-found", "No such owned pack preparation.")
            key, continuation = matches[0]
            lifecycle = root, continuation.source, continuation.revision
            valid = continuation.expires is None or continuation.expires > time.time()
            if valid and continuation.native_path is not None:
                try:
                    state: object = json.loads(
                        await asyncio.to_thread(read_text, Path(continuation.native_path))
                    )
                    valid = (
                        isinstance(state, dict)
                        and native_session_expiry(
                            cast("dict[str, object]", state),
                            cast("str", continuation.native_session),
                        )
                        is not None
                    )
                except (OSError, ValueError):
                    valid = False
            if not valid:
                self._revoked[lifecycle] = time.time() + 30
            if lifecycle in self._revoked:
                raise EndpointError(403, "account-session-ended", "Installation authority ended.")
            try:
                current = self._preparations[key]
                if cancel:
                    await self._jobs.cancel(current)
                result = await self.snapshot(preparation, current)
            except KeyError:
                self._continuations.pop(key, None)
                raise EndpointError(
                    404, "preparation-not-found", "No such owned pack preparation."
                ) from None
            return web.json_response(result, headers={"Cache-Control": "no-store"})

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
            self._continuations.clear()
            self._revoked.clear()
            runner, self._runner = self._runner, None
            self._url = ""
        if runner is not None:
            await runner.cleanup()
