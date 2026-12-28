"""Engine-to-Home pack jobs, admitted only on Home's private manager listener."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from aiohttp import web
from dinkster_store.http_endpoints import Routes
from dinkster_store.machine_authority import MachineCaller

PATH = "/supervisor/pack-jobs"
routes = Routes("pack-jobs", error_headers={"Cache-Control": "no-store"})


MANAGER_PATH_ENV = "DINKSTER_PACK_MANAGER_PATH"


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
    destination: str | None = None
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
                or self.scope is not None
            ):
                raise ValueError("Supply exact packs and an observed project revision.")
        elif (
            not self.preparation
            or self.project is not None
            or self.revision is not None
            or self.packs is not None
            or self.destination is not None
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
