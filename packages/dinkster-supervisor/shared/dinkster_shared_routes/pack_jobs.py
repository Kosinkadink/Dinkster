"""Public installation controls and Home's private managed pack jobs."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import aiohttp
from aiohttp import web
from dinkster_store.http_endpoints import EndpointError, Routes
from dinkster_store.machine_authority import CALLER_KEY, MachineCaller, credential_verifier
from dinkster_store.primitives import read_text

PATH = "/supervisor/pack-jobs"
RECONNECT_PATH = "/api/packs/install/preparation/reconnect"
TARGET_PREFIX = "/api/packs/install/targets/"
routes = Routes("pack-jobs", error_headers={"Cache-Control": "no-store"})
install_routes_group = Routes("packs", error_headers={"Cache-Control": "no-store"})


MANAGER_PATH_ENV = "DINKSTER_PACK_MANAGER_PATH"
READBACK_PATHS = frozenset(
    {"/api/packs/install/preparation/status", "/api/packs/install/preparation/cancel"}
)


@dataclass(frozen=True)
class PackSelection:
    pack: str
    version: str | None


@dataclass(frozen=True)
class PrepareBody:
    packs: list[PackSelection]
    project: str
    revision: int
    scope: str

    def __post_init__(self) -> None:
        if not 1 <= len(self.packs) <= 64:
            raise ValueError("packs must contain 1 to 64 selections")
        if not self.project or self.revision < 1:
            raise ValueError("Supply an explicit project and its observed revision")
        if self.scope not in {"every-project", "only-project"}:
            raise ValueError("Choose the project scope")


@dataclass(frozen=True)
class PreparationBody:
    preparation: str


@dataclass(frozen=True)
class ApplyBody:
    preparation: str
    confirmation: str
    scope: str

    def __post_init__(self) -> None:
        if not self.preparation or not self.confirmation or not self.confirmation.isascii():
            raise ValueError("Supply the preparation and its reviewed confirmation")
        if self.scope not in {"every-project", "only-project"}:
            raise ValueError("Confirm the reviewed project scope")


@dataclass(frozen=True)
class InstallControls:
    prepare: Callable[[web.Request, PrepareBody], Awaitable[web.Response]]
    status: Callable[[web.Request, PreparationBody], Awaitable[web.Response]]
    cancel: Callable[[web.Request, PreparationBody], Awaitable[web.Response]]
    apply: Callable[[web.Request, ApplyBody], Awaitable[web.Response]]
    reconnect: Callable[[web.Request, PreparationBody], Awaitable[web.Response]]


INSTALL_KEY: web.AppKey[InstallControls] = web.AppKey("pack_install_controls")


@dataclass(frozen=True)
class PackContinuation:
    """One source's job-only authority; never a recoverable account session."""

    source: str
    revision: str
    origin: str
    verifier: str = field(repr=False)
    expires: float | None = None
    issuer: str | None = None
    native_path: str | None = field(default=None, metadata={"wire_name": "native_path"})
    native_session: str | None = field(
        default=None, repr=False, metadata={"wire_name": "native_session"}
    )

    def __post_init__(self) -> None:
        origin = urlsplit(self.origin)
        if (
            not self.source
            or not self.revision
            or origin.scheme not in {"http", "https"}
            or not origin.netloc
            or origin.path
            or origin.query
            or origin.fragment
            or len(self.verifier) != 64
            or any(char not in "0123456789abcdef" for char in self.verifier)
            or (self.expires is not None and not math.isfinite(self.expires))
            or (
                self.native_path is not None
                and (
                    not Path(self.native_path).is_absolute()
                    or not self.native_session
                    or not self.issuer
                    or self.expires is None
                )
            )
            or (
                self.native_path is None
                and (self.native_session is not None or self.issuer is not None)
            )
        ):
            raise ValueError("Invalid job-scoped installation authority.")


PACK_SESSION_KEY: web.AppKey[
    Callable[[web.Request], AbstractAsyncContextManager[PackContinuation | None]]
] = web.AppKey("pack_session")
PACK_REVOKE_KEY: web.AppKey[Callable[[str, str], Awaitable[None]]] = web.AppKey("pack_revoke")


@dataclass(frozen=True)
class PackRevocation:
    source: str
    revision: str


@install_routes_group.post(
    "/api/packs/install/prepare",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    person_only=True,
    body=PrepareBody,
    strict=True,
)
async def prepare(request: web.Request, *, body: PrepareBody) -> web.Response:
    return await request.app[INSTALL_KEY].prepare(request, body)


@install_routes_group.post(
    "/api/packs/install/preparation/status",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    person_only=True,
    body=PreparationBody,
    strict=True,
)
async def preparation_status(request: web.Request, *, body: PreparationBody) -> web.Response:
    return await request.app[INSTALL_KEY].status(request, body)


@install_routes_group.post(
    "/api/packs/install/preparation/cancel",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    person_only=True,
    body=PreparationBody,
    strict=True,
)
async def preparation_cancel(request: web.Request, *, body: PreparationBody) -> web.Response:
    return await request.app[INSTALL_KEY].cancel(request, body)


@install_routes_group.post(
    "/api/packs/install/apply",
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    person_only=True,
    body=ApplyBody,
    strict=True,
)
async def apply(request: web.Request, *, body: ApplyBody) -> web.Response:
    return await request.app[INSTALL_KEY].apply(request, body)


@install_routes_group.post(
    RECONNECT_PATH,
    audience={"frontend"},
    capability="settings:write",
    operator=True,
    person_only=True,
    body=PreparationBody,
    strict=True,
)
async def reconnect(request: web.Request, *, body: PreparationBody) -> web.Response:
    return await request.app[INSTALL_KEY].reconnect(request, body)


@dataclass(frozen=True)
class PackJobManager:
    url: str
    authorization: str = field(repr=False)

    def __post_init__(self) -> None:
        address = urlsplit(self.url)
        if (
            address.scheme != "http"
            or address.hostname != "127.0.0.1"
            or address.port is None
            or not 1 <= address.port <= 65535
            or address.netloc != f"127.0.0.1:{address.port}"
            or address.path
            or address.query
            or address.fragment
            or not self.authorization.startswith("Bearer ")
            or len(self.authorization) != 71
            or any(char not in "0123456789abcdef" for char in self.authorization[7:])
        ):
            raise ValueError("Invalid private installation manager.")

    @classmethod
    def read(cls, path: Path | None) -> PackJobManager:
        if path is None:
            raise ValueError("No managed installation connection")
        record: object = json.loads(read_text(path))
        if not isinstance(record, dict):
            raise ValueError("Invalid managed installation connection")
        values = cast("dict[str, object]", record)
        if (
            set(values) != {"url", "authorization"}
            or not isinstance(values["url"], str)
            or not isinstance(values["authorization"], str)
        ):
            raise ValueError("Invalid managed installation connection")
        return cls(values["url"], values["authorization"])


@dataclass(frozen=True)
class PackJobRequest:
    action: str
    owner: str
    caller: MachineCaller
    project: str | None = None
    revision: int | None = None
    packs: list[str] | None = None
    preparation: str | None = None
    confirmation: str | None = None
    scope: str | None = None
    continuation: PackContinuation | None = None

    def __post_init__(self) -> None:
        if self.action not in {"prepare", "status", "cancel", "apply"}:
            raise ValueError("Unknown pack job action.")
        if self.continuation is not None and self.action != "prepare":
            raise ValueError("Only a new preparation can retain its initiating authority.")
        if self.scope is not None and self.scope not in {"every-project", "only-project"}:
            raise ValueError("Unknown pack installation scope.")
        if not self.owner:
            raise ValueError("An authenticated person is required.")
        if self.action == "prepare":
            if (
                not self.project
                or self.revision is None
                or self.revision < 1
                or not self.packs
                or len(self.packs) > 64
                or self.preparation is not None
                or self.confirmation is not None
                or self.scope is None
            ):
                raise ValueError("Supply pack selections and an observed project revision.")
        elif (
            not self.preparation
            or self.project is not None
            or self.revision is not None
            or self.packs is not None
            or (self.action == "apply" and (not self.confirmation or self.scope is None))
            or (
                self.action != "apply" and (self.confirmation is not None or self.scope is not None)
            )
        ):
            raise ValueError("Supply the owned preparation and its reviewed apply choice.")


@dataclass(frozen=True)
class PackTargetRequest:
    preparation: str
    caller: MachineCaller
    method: str
    path: str
    verifier: str

    def __post_init__(self) -> None:
        address = urlsplit(self.path)
        if (
            not self.preparation
            or self.method not in {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}
            or not self.path.startswith("/")
            or address.scheme
            or address.netloc
            or address.fragment
            or len(self.verifier) != 64
            or any(char not in "0123456789abcdef" for char in self.verifier)
        ):
            raise ValueError("Invalid installation target request.")


PACK_TARGET_KEY: web.AppKey[Callable[[web.Request, PackTargetRequest], Awaitable[web.Response]]] = (
    web.AppKey("pack_target")
)
TARGET_RESOLVER_KEY: web.AppKey[
    Callable[[web.Request, PackTargetRequest], Awaitable[dict[str, object]]]
] = web.AppKey("pack_target_resolver")


PACK_JOB_CALL_KEY: web.AppKey[Callable[[web.Request, PackJobRequest], Awaitable[web.Response]]] = (
    web.AppKey("pack_job_call")
)
PACK_JOB_REVOKE_KEY: web.AppKey[
    Callable[[web.Request, PackRevocation], Awaitable[web.Response]]
] = web.AppKey("pack_job_revoke")


@routes.post(PATH, audience={"peer"}, capability=None, body=PackJobRequest, strict=True)
async def pack_job(request: web.Request, *, body: PackJobRequest) -> web.Response:
    return await request.app[PACK_JOB_CALL_KEY](request, body)


@routes.post(PATH + "/revoke", audience={"peer"}, capability=None, body=PackRevocation, strict=True)
async def revoke(request: web.Request, *, body: PackRevocation) -> web.Response:
    return await request.app[PACK_JOB_REVOKE_KEY](request, body)


@routes.post(
    PATH + "/target", audience={"peer"}, capability=None, body=PackTargetRequest, strict=True
)
async def target(request: web.Request, *, body: PackTargetRequest) -> web.Response:
    return await request.app[PACK_TARGET_KEY](request, body)


async def call_pack_manager(
    manager_path: Path | None, body: PackJobRequest | PackRevocation | PackTargetRequest
) -> tuple[int, dict[str, object]]:
    """Make one private request; never retry an installation mutation."""
    try:
        manager = await asyncio.to_thread(PackJobManager.read, manager_path)
        suffix = (
            "/revoke"
            if isinstance(body, PackRevocation)
            else "/target"
            if isinstance(body, PackTargetRequest)
            else ""
        )
        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session,
            session.post(
                manager.url + PATH + suffix,
                headers={"Authorization": manager.authorization},
                json=asdict(body),
                allow_redirects=False,
            ) as response,
        ):
            if response.status not in {200, 202, 400, 403, 404, 409, 503}:
                raise ValueError("Invalid managed installation response")
            result: object = await response.json()
            if not isinstance(result, dict):
                raise ValueError("Invalid managed installation response")
            return response.status, cast("dict[str, object]", result)
    except (OSError, ValueError, aiohttp.ClientError, TimeoutError):
        raise EndpointError(
            503,
            "installation-manager-unavailable",
            "Open this native managed installation in Home before installing software.",
        ) from None


async def proxy_pack_readback(request: web.Request, manager: PackJobManager) -> web.Response:
    """Proxy job readback without forwarding any browser credential to the manager."""
    caller = request[CALLER_KEY]
    try:
        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session,
            session.post(
                manager.url + request.path_qs,
                headers={
                    "Authorization": manager.authorization,
                    "Content-Type": request.headers.get("Content-Type", "application/json"),
                    "X-Dinkster-Pack-Origin": caller.origin or "",
                    "X-Dinkster-Pack-Local": "1" if caller.local else "0",
                    "X-Dinkster-Pack-Expires": str(caller.expires),
                    "X-Dinkster-Pack-Verifier": credential_verifier(request),
                },
                data=await request.read(),
                allow_redirects=False,
            ) as response,
        ):
            return web.Response(
                status=response.status,
                body=await response.read(),
                content_type="application/json",
                headers={"Cache-Control": "no-store"},
            )
    except (aiohttp.ClientError, TimeoutError):
        raise EndpointError(
            503, "installation-manager-unavailable", "The installation manager is unavailable."
        ) from None
