"""Public installation controls and Home's private managed pack jobs."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from aiohttp import web
from dinkster_store.http_endpoints import Routes
from dinkster_store.machine_authority import MachineCaller

PATH = "/supervisor/pack-jobs"
routes = Routes("pack-jobs", error_headers={"Cache-Control": "no-store"})
install_routes_group = Routes("packs", error_headers={"Cache-Control": "no-store"})


MANAGER_PATH_ENV = "DINKSTER_PACK_MANAGER_PATH"


@dataclass(frozen=True)
class PackSelection:
    pack: str
    version: str


@dataclass(frozen=True)
class PrepareBody:
    packs: list[PackSelection]
    project: str
    revision: int
    scope: str

    def __post_init__(self) -> None:
        if not 1 <= len(self.packs) <= 64:
            raise ValueError("packs must contain 1 to 64 exact selections")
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


INSTALL_KEY: web.AppKey[InstallControls] = web.AppKey("pack_install_controls")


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

    def __post_init__(self) -> None:
        if self.action not in {"prepare", "status", "cancel", "apply"}:
            raise ValueError("Unknown pack job action.")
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
                raise ValueError("Supply exact packs and an observed project revision.")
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


PACK_JOB_CALL_KEY: web.AppKey[Callable[[web.Request, PackJobRequest], Awaitable[web.Response]]] = (
    web.AppKey("pack_job_call")
)


@routes.post(PATH, audience={"peer"}, capability=None, body=PackJobRequest, strict=True)
async def pack_job(request: web.Request, *, body: PackJobRequest) -> web.Response:
    return await request.app[PACK_JOB_CALL_KEY](request, body)
