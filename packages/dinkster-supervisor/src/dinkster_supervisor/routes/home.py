"""Home's own routes: the open engine, a project's installation and folder,
the provisional node table, and Home's shutdown and update marker.

Home also answers the shared protocol status and engine restart
(``routes.supervisor``). Home supplies this group's behavior as one
``HomeControls`` under ``HOME_CONTROLS_KEY``; each callable answers the
request or raises ``EndpointError``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from aiohttp import web
from dinkster_store.http_endpoints import WORKFLOW_BODY_LIMIT, EndpointError, Routes

from ..home_enrollment import EnrollmentBody, HomeEnrollment

routes = Routes("home")
development_routes = Routes("developmentHome", error_headers={"Cache-Control": "no-store"})
SELECTED_WORKFLOW = "/supervisor/development/selected-workflow"


@dataclass(frozen=True)
class WorkflowRead:
    handle: str
    record: str


WorkflowReader = Callable[[web.Request, WorkflowRead], Awaitable[bytes]]
WORKFLOW_READER_KEY: web.AppKey[WorkflowReader] = web.AppKey("development_workflow_reader")


@development_routes.post(
    SELECTED_WORKFLOW, audience={"operator"}, capability="loopback", body=WorkflowRead, strict=True
)
async def selected_workflow(request: web.Request, *, body: WorkflowRead) -> web.Response:
    data = await request.app[WORKFLOW_READER_KEY](request, body)
    return web.Response(
        body=data,
        content_type="application/x-dinkster-workflow+json",
        headers={"Cache-Control": "no-store"},
    )


ENROLLMENT_KEY: web.AppKey[HomeEnrollment] = web.AppKey("home_enrollment")


@routes.post(
    "/supervisor/remote-enrollment",
    audience={"operator"},
    capability="loopback",
    body=EnrollmentBody,
    strict=True,
)
async def prepare_enrollment(request: web.Request, *, body: EnrollmentBody) -> web.Response:
    try:
        record = await request.app[ENROLLMENT_KEY].prepare(body)
    except (OSError, ValueError) as error:
        raise EndpointError(409, "enrollment-unavailable", str(error)) from error
    return web.json_response(record, headers={"Cache-Control": "no-store"})


def _non_empty(name: str, value: str) -> None:
    if not value:
        raise ValueError(f"'{name}' must be a non-empty string")


@dataclass(frozen=True)
class OpenEngineBody:
    root: str
    engine: str = "main"

    def __post_init__(self) -> None:
        _non_empty("root", self.root)
        _non_empty("engine", self.engine)


@dataclass(frozen=True)
class ProjectParams:
    project: str


@dataclass(frozen=True)
class RecoveryScope:
    personId: str
    projectUid: str


@dataclass(frozen=True)
class RecoveryList(RecoveryScope):
    after: str | None = None


@dataclass(frozen=True)
class RecoveryRead(RecoveryScope):
    slot: str


@dataclass(frozen=True)
class RecoveryWrite(RecoveryRead):
    bindingId: str
    expectedRevision: str | None = field(metadata={"required": True})
    draft: str | None = field(metadata={"required": True})


RecoveryRequest = RecoveryList | RecoveryRead


@dataclass(frozen=True)
class ProjectInstallationBody:
    root: str
    revision: int

    def __post_init__(self) -> None:
        if not Path(self.root).is_absolute() or self.revision < 1:
            raise ValueError("supply an installation root and positive project revision")


@dataclass(frozen=True)
class ProvisionalNodesQuery:
    project: str | None = None


@dataclass(frozen=True)
class UpdateAttempt:
    attempt: str


@dataclass(frozen=True)
class PrepareUpdate(UpdateAttempt):
    protocol: int
    homeInstance: str
    desktopPid: int
    offerSha256: str


@dataclass(frozen=True)
class FinishUpdate(UpdateAttempt):
    protocol: int
    epoch: int
    token: str


@dataclass(frozen=True)
class RemoteAccessBody:
    enabled: bool


Answer = Callable[[web.Request], Awaitable[web.Response]]


@dataclass(frozen=True)
class HomeControls:
    """Home's answers to its own routes."""

    open_engine: Callable[[web.Request, OpenEngineBody], Awaitable[web.Response]]
    stop_engine: Answer
    engine_log: Answer
    shutdown: Answer
    desktop_tools: Answer
    desktop_update: Callable[[web.Request, str, UpdateAttempt], Awaitable[web.Response]]
    mark_updating: Answer
    open_project_folder: Callable[[web.Request, str], Awaitable[web.Response]]
    recovery: Callable[[web.Request, str, RecoveryRequest], Awaitable[web.Response]]
    project_installation: Callable[
        [web.Request, str, ProjectInstallationBody | None], Awaitable[web.Response]
    ]
    provisional_nodes: Callable[[web.Request, str | None], Awaitable[web.Response]]
    remote_access: Callable[[RemoteAccessBody | None], Awaitable[web.Response]]


HOME_CONTROLS_KEY: web.AppKey[HomeControls] = web.AppKey("home_controls")


@routes.get("/supervisor/remote-access", audience={"operator"}, capability="loopback")
async def remote_access(request: web.Request) -> web.Response:
    return await _remote_access(request, None)


@routes.post(
    "/supervisor/remote-access",
    audience={"operator"},
    capability="loopback",
    body=RemoteAccessBody,
    strict=True,
)
async def set_remote_access(request: web.Request, *, body: RemoteAccessBody) -> web.Response:
    return await _remote_access(request, body)


async def _remote_access(request: web.Request, body: RemoteAccessBody | None) -> web.Response:
    try:
        response = await request.app[HOME_CONTROLS_KEY].remote_access(body)
    except (OSError, ValueError) as error:
        raise EndpointError(
            503, "consent-unavailable", "Home remote-access consent could not be read or saved."
        ) from error
    response.headers["Cache-Control"] = "no-store"
    return response


@routes.post("/supervisor/engine", audience={"frontend"}, capability=None, body=OpenEngineBody)
async def open_engine(request: web.Request, *, body: OpenEngineBody) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].open_engine(request, body)


@routes.post("/supervisor/engine/stop", audience={"frontend"}, capability=None)
async def stop_engine(request: web.Request) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].stop_engine(request)


@routes.get("/supervisor/engine/log", audience={"frontend"}, capability=None)
async def engine_log(request: web.Request) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].engine_log(request)


@routes.post("/supervisor/shutdown", audience={"operator"}, capability=None)
async def shutdown(request: web.Request) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].shutdown(request)


@routes.post("/supervisor/desktop-update/tools", audience={"operator"}, capability="loopback")
async def desktop_tools(request: web.Request) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].desktop_tools(request)


@routes.post(
    "/supervisor/desktop-update/prepare",
    audience={"operator"},
    capability="loopback",
    body=PrepareUpdate,
)
async def prepare(request: web.Request, *, body: PrepareUpdate) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].desktop_update(request, "prepare", body)


@routes.post(
    "/supervisor/desktop-update/commit",
    audience={"operator"},
    capability="loopback",
    body=FinishUpdate,
)
async def commit(request: web.Request, *, body: FinishUpdate) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].desktop_update(request, "commit", body)


@routes.post(
    "/supervisor/desktop-update/abort",
    audience={"operator"},
    capability="loopback",
    body=FinishUpdate,
)
async def abort(request: web.Request, *, body: FinishUpdate) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].desktop_update(request, "abort", body)


@routes.get(
    "/supervisor/desktop-update/status",
    audience={"operator"},
    capability="loopback",
    query=UpdateAttempt,
)
async def update_status(request: web.Request, *, query: UpdateAttempt) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].desktop_update(request, "status", query)


@routes.post("/supervisor/updating", audience={"operator"}, capability="loopback")
async def updating(request: web.Request) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].mark_updating(request)


@routes.post(
    "/supervisor/projects/{project}/folder",
    audience={"frontend"},
    capability=None,
    params=ProjectParams,
)
async def open_project_folder(request: web.Request, *, params: ProjectParams) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].open_project_folder(request, params.project)


@routes.post(
    "/supervisor/projects/{project}/recovery/list",
    audience={"frontend"},
    capability="loopback",
    params=ProjectParams,
    body=RecoveryList,
    strict=True,
)
async def list_recovery(
    request: web.Request, *, params: ProjectParams, body: RecoveryList
) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].recovery(request, params.project, body)


@routes.post(
    "/supervisor/projects/{project}/recovery/read",
    audience={"frontend"},
    capability="loopback",
    params=ProjectParams,
    body=RecoveryRead,
    strict=True,
)
async def read_recovery(
    request: web.Request, *, params: ProjectParams, body: RecoveryRead
) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].recovery(request, params.project, body)


@routes.post(
    "/supervisor/projects/{project}/recovery/write",
    audience={"frontend"},
    capability="loopback",
    params=ProjectParams,
    body=RecoveryWrite,
    body_limit=WORKFLOW_BODY_LIMIT,
    strict=True,
)
async def write_recovery(
    request: web.Request, *, params: ProjectParams, body: RecoveryWrite
) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].recovery(request, params.project, body)


@routes.get(
    "/supervisor/projects/{project}/installation",
    audience={"frontend"},
    capability=None,
    params=ProjectParams,
)
async def project_installation(request: web.Request, *, params: ProjectParams) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].project_installation(request, params.project, None)


@routes.put(
    "/supervisor/projects/{project}/installation",
    audience={"frontend"},
    capability=None,
    params=ProjectParams,
    body=ProjectInstallationBody,
    strict=True,
)
async def set_project_installation(
    request: web.Request, *, params: ProjectParams, body: ProjectInstallationBody
) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].project_installation(request, params.project, body)


@routes.get(
    "/api/nodes/provisional",
    audience={"frontend"},
    capability=None,
    query=ProvisionalNodesQuery,
)
async def provisional_nodes(request: web.Request, *, query: ProvisionalNodesQuery) -> web.Response:
    return await request.app[HOME_CONTROLS_KEY].provisional_nodes(request, query.project)
