"""Upload and saved-record contracts shared by the engine and stopped Home."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from aiohttp import web
from dinkster_store.http_endpoints import Routes, StreamBody

from . import library_errors


@dataclass(frozen=True)
class RecordParams:
    record_id: str


@dataclass(frozen=True)
class ScopeQuery:
    scope: str | None = field(default=None, metadata={"single": True})


@dataclass(frozen=True)
class UploadQuery:
    scope: str | None = None
    name: str | None = None
    kind: str | None = None
    project: str | None = None
    mount: str | None = None
    folder: str | None = None
    extra: dict[str, list[str]] = field(
        default_factory=dict[str, list[str]], metadata={"query_extra": True}
    )

    def fields(self) -> set[str]:
        return {
            name
            for name in ("scope", "name", "kind", "project", "mount", "folder")
            if getattr(self, name) is not None
        } | self.extra.keys()


@dataclass(frozen=True)
class CreateRecordBody:
    scope: str
    digest: str
    name: str = field(default="", metadata={"reject_null": True})
    media_type: str = field(default="", metadata={"reject_null": True})
    folder: str = field(default="", metadata={"reject_null": True})
    labels: list[str] = field(default_factory=list[str], metadata={"reject_null": True})
    project: str | None = field(default=None, metadata={"reject_null": True})


@dataclass(frozen=True)
class UpdateRecordBody:
    scope: str
    revision: int
    digest: str | None = None
    name: str | None = None
    media_type: str | None = None
    folder: str | None = None
    labels: list[str] | None = None
    project: str | None = field(default=None, metadata={"reject_null": True})


@dataclass(frozen=True)
class RecordControls:
    upload: Callable[[web.Request, UploadQuery, StreamBody], Awaitable[web.Response]]
    create: Callable[[web.Request, CreateRecordBody], Awaitable[web.Response]]
    get: Callable[[web.Request, RecordParams, ScopeQuery], Awaitable[web.Response]]
    update: Callable[[web.Request, RecordParams, UpdateRecordBody], Awaitable[web.Response]]


RECORD_CONTROLS_KEY: web.AppKey[RecordControls] = web.AppKey("record_controls")
routes = Routes("libraryRecords")
upload_routes = Routes("assets")


@routes.post(
    "/api/library", audience={"frontend"}, capability="assets:write", body=CreateRecordBody
)
async def create(request: web.Request, *, body: CreateRecordBody) -> web.Response:
    with library_errors(mutating=True):
        return await request.app[RECORD_CONTROLS_KEY].create(request, body)


@routes.get(
    "/api/library/{recordId}",
    audience={"frontend"},
    capability="assets:read",
    params=RecordParams,
    query=ScopeQuery,
)
async def get(request: web.Request, *, params: RecordParams, query: ScopeQuery) -> web.Response:
    with library_errors():
        return await request.app[RECORD_CONTROLS_KEY].get(request, params, query)


@routes.patch(
    "/api/library/{recordId}",
    audience={"frontend"},
    capability="assets:write",
    params=RecordParams,
    body=UpdateRecordBody,
)
async def update(
    request: web.Request, *, params: RecordParams, body: UpdateRecordBody
) -> web.Response:
    with library_errors(mutating=True):
        return await request.app[RECORD_CONTROLS_KEY].update(request, params, body)


@upload_routes.post(
    "/api/assets",
    audience={"frontend"},
    capability="assets:write",
    query=UploadQuery,
    body=StreamBody,
    strict=True,
)
async def upload(request: web.Request, *, query: UploadQuery, body: StreamBody) -> web.Response:
    with library_errors(mutating=True):
        return await request.app[RECORD_CONTROLS_KEY].upload(request, query, body)
