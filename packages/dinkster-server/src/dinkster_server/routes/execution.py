"""Execution admission, queue controls, run history, and retained values."""

from __future__ import annotations

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from aiohttp import web
from dinkster_store.http_endpoints import (
    WORKFLOW_BODY_LIMIT,
    EndpointError,
    JsonBody,
    Routes,
    invalid_request,
)

from ..app import (
    STATE_KEY,
    ServerState,
    handle_events,
    handle_submit,
    handle_value,
    job_to_wire,
    read_source_document,
)
from ..auth import LOCAL_PRINCIPAL, principal_for, resolve_scope
from ..execution_journal import EXECUTION_JOURNAL_KEY
from ..history import HISTORY_KEY, HistoryRecord
from ..library import LIBRARY_KEY
from ..paging import decode_cursor, encode_cursor
from ..projects import retained_project, validate_project, validate_run_project
from ..queue import Job
from ..run_consent import RUN_CONSENT_KEY

routes = Routes("execution")
history_routes = Routes("execution")
journal_routes = Routes("execution")
plan_routes = Routes("execution")
run_consent_routes = Routes("execution", error_headers={"Cache-Control": "no-store"})
PLAN_WORKFLOW_KEY: web.AppKey[Callable[[web.Request, object], Awaitable[web.Response]]] = (
    web.AppKey("plan_workflow")
)


@dataclass(frozen=True)
class LoginProject:
    project: str


@dataclass(frozen=True)
class LoginCode:
    code: str


@run_consent_routes.get(
    "/run-consent/login", audience={"operator"}, capability=None, query=LoginProject
)
async def browser_login_page(request: web.Request, *, query: LoginProject) -> web.Response:
    return await request.app[RUN_CONSENT_KEY].login_page(request, query.project)


@run_consent_routes.post(
    "/api/run-consent/login/start", audience={"operator"}, capability=None, body=LoginProject
)
async def login_browser(request: web.Request, *, body: LoginProject) -> web.Response:
    return await request.app[RUN_CONSENT_KEY].login_start(request, body.project)


@run_consent_routes.post(
    "/api/run-consent/login/finish", audience={"operator"}, capability=None, body=LoginCode
)
async def finish_browser_login(request: web.Request, *, body: LoginCode) -> web.Response:
    return await request.app[RUN_CONSENT_KEY].login_finish(request, body.code)


@run_consent_routes.post(
    "/api/run-consent/browser", audience={"frontend"}, capability="jobs:submit"
)
async def run_browser(request: web.Request) -> web.Response:
    return await request.app[RUN_CONSENT_KEY].browser(request)


@dataclass(frozen=True)
class RunChallenge:
    challenge: str


@run_consent_routes.post(
    "/api/run-consent/confirm", audience={"frontend"}, capability="jobs:submit", body=RunChallenge
)
async def confirm_run(request: web.Request, *, body: RunChallenge) -> web.Response:
    return await request.app[RUN_CONSENT_KEY].confirm(request, body.challenge)


@plan_routes.post(
    "/api/workflows/plan",
    audience={"operator"},
    capability="assets:read",
    body=JsonBody,
    body_limit=WORKFLOW_BODY_LIMIT,
)
async def plan(request: web.Request, *, body: JsonBody) -> web.Response:
    return await request.app[PLAN_WORKFLOW_KEY](request, body.value)


@routes.post(
    "/api/jobs",
    audience={"frontend", "operator"},
    capability="jobs:submit",
    body=JsonBody,
    body_limit=WORKFLOW_BODY_LIMIT,
)
async def submit(request: web.Request, *, body: JsonBody) -> web.Response:
    # The graph, policies, and asset consent use their domain decoders at admission.
    return await handle_submit(request, body.value)


@routes.post(
    "/api/project-runs",
    audience={"frontend"},
    capability="jobs:submit",
    body=JsonBody,
    body_limit=WORKFLOW_BODY_LIMIT,
)
async def submit_project(request: web.Request, *, body: JsonBody) -> web.Response:
    # A separate path keeps an older engine from accepting an unguarded job.
    return await handle_submit(request, body.value, guarded=True)


@routes.post(
    "/api/workflows/check",
    audience={"frontend", "operator"},
    capability="jobs:submit",
    body=JsonBody,
    body_limit=WORKFLOW_BODY_LIMIT,
)
async def check_workflow(request: web.Request, *, body: JsonBody) -> web.Response:
    return await handle_submit(request, body.value, check_only=True)


@dataclass(frozen=True)
class ValueQuery:
    client_id: str
    job_id: str
    node_id: str
    output_id: str
    element: str = ""
    rendition: str | None = None
    playback: str | None = None
    fingerprint: str | None = None
    parameters: dict[str, list[str]] = field(
        default_factory=dict[str, list[str]], metadata={"query_extra": True}
    )


@routes.get("/api/values", audience={"frontend"}, capability="jobs:read", query=ValueQuery)
async def value(request: web.Request, *, query: ValueQuery) -> web.StreamResponse:
    if retained_project(request) is not None:
        _job(request, JobParams(query.client_id, query.job_id))
    return await handle_value(request, query=query)


@dataclass(frozen=True)
class EventsQuery:
    client_id: str | None = None


@routes.get(
    "/api/events",
    audience={"frontend"},
    capability="jobs:read",
    query=EventsQuery,
    socket_ticket=True,
)
async def stream(request: web.Request, *, query: EventsQuery) -> web.WebSocketResponse:
    return await handle_events(request, query=query)


@dataclass(frozen=True)
class JobParams:
    client_id: str
    job_id: str


@dataclass(frozen=True)
class JobRefParams:
    job_ref: str


def _job(request: web.Request, params: JobParams | JobRefParams) -> Job:
    state = request.app[STATE_KEY]
    if isinstance(params, JobParams):
        job = state.queue.get(params.client_id, params.job_id)
    else:
        job = state.queue.job_for_run(params.job_ref)
        if job is None:
            # The by-ref URL overlaps the keyed route for clientId="by-ref".
            job = state.queue.get("by-ref", params.job_ref)
    target = retained_project(request)
    if (
        job is None
        or target is not None
        and job.project != target
        or not principal_for(request).allows_in(job.scope, "jobs:read")
    ):
        raise EndpointError(404, "unknown-job", "no such job")
    return job


def _job_response(state: ServerState, job: Job) -> web.Response:
    return web.json_response(job_to_wire(job, state.node_states(job.run_id), state.engine.registry))


@routes.get(
    "/api/jobs/by-ref/{jobRef}",
    audience={"frontend", "operator"},
    capability="jobs:read",
    params=JobRefParams,
)
async def job_by_ref(request: web.Request, *, params: JobRefParams) -> web.Response:
    return _job_response(request.app[STATE_KEY], _job(request, params))


@routes.get(
    "/api/jobs/{clientId}/{jobId}",
    audience={"frontend", "operator"},
    capability="jobs:read",
    params=JobParams,
)
async def job(request: web.Request, *, params: JobParams) -> web.Response:
    return _job_response(request.app[STATE_KEY], _job(request, params))


async def _cancel(request: web.Request, job: Job) -> web.Response:
    if not principal_for(request).allows_in(job.scope, "jobs:cancel"):
        raise EndpointError(404, "unknown-job", "no such job")
    if "X-Dinkster-Run-Tab" in request.headers:
        consent = request.app.get(RUN_CONSENT_KEY)
        if consent is None:
            raise EndpointError(409, "run-consent-unavailable", "Run consent is unavailable.")
        await consent.cancel_if_unapproved(request, job)
    state = request.app[STATE_KEY]
    cancelled = state.queue.cancel(job.key.client_id, job.key.job_id)
    assert cancelled is job
    return _job_response(state, job)


@routes.delete(
    "/api/jobs/by-ref/{jobRef}",
    audience={"external"},
    capability="jobs:cancel",
    params=JobRefParams,
)
async def cancel_by_ref(request: web.Request, *, params: JobRefParams) -> web.Response:
    return await _cancel(request, _job(request, params))


@routes.delete(
    "/api/jobs/{clientId}/{jobId}",
    audience={"frontend"},
    capability="jobs:cancel",
    params=JobParams,
)
async def cancel(request: web.Request, *, params: JobParams) -> web.Response:
    return await _cancel(request, _job(request, params))


@dataclass(frozen=True)
class ReplayQuery:
    after: str = "0"

    def __post_init__(self) -> None:
        if not self.after.isdigit():
            raise ValueError("after must be a non-negative integer")


@routes.get(
    "/api/jobs/by-ref/{jobRef}/events",
    audience={"operator"},
    capability="jobs:read",
    params=JobRefParams,
    query=ReplayQuery,
)
async def events(request: web.Request, *, params: JobRefParams, query: ReplayQuery) -> web.Response:
    state = request.app[STATE_KEY]
    job = state.queue.job_for_run(params.job_ref)
    target = retained_project(request)
    if (
        job is None
        or target is not None
        and job.project != target
        or not principal_for(request).allows_in(job.scope, "jobs:read")
    ):
        raise EndpointError(404, "unknown-job", "no such job")
    events = state.replay_events(job.run_id, int(query.after))
    if events is None:
        raise EndpointError(410, "resync-required", "The job event cursor is no longer retained.")
    return web.json_response({"events": events, "latestSeq": state.latest_seq(job.run_id)})


@routes.get("/api/queue/idle", audience={"supervisor"}, capability="queue:control")
async def queue_idle(request: web.Request) -> web.Response:
    queue = request.app[STATE_KEY].queue
    return web.json_response({"idle": not queue.pending() and not queue.running()})


@routes.post("/api/queue/update", audience={"supervisor"}, capability="queue:control")
async def update_lease(request: web.Request) -> web.Response:
    """Close admission only on an empty queue, with bounded recovery after a lost Home."""
    state = request.app[STATE_KEY]
    token = request.headers.get("X-Dinkster-Update-Lease", "")
    action = request.headers.get("X-Dinkster-Update-Action")
    if not 32 <= len(token) <= 128 or action not in {"reserve", "release"}:
        raise invalid_request("Invalid update lease.")
    now = time.monotonic()
    lease = state.update_lease
    if lease and lease[1] > now and lease[0] != token:
        raise EndpointError(409, "update-pending", "Another restart is pending.")
    if action == "release":
        state.update_lease = None
    elif state.queue.pending() or state.queue.running():
        raise EndpointError(409, "queue-busy", "Wait for queued and running jobs to finish.")
    else:
        state.update_lease = (token, now + 300)
    return web.json_response({"reserved": state.update_lease is not None})


def _publish_queue_state(state: ServerState) -> None:
    # A paused queue that looks live is misleading; never shed control-state changes.
    wire: dict[str, object] = {"type": "queue_state"}
    wire.update(state.queue.status())
    state.hub.publish(wire, client_id=None, droppable=False)


@routes.post("/api/queue/pause", audience={"operator"}, capability="queue:control")
async def pause(request: web.Request) -> web.Response:
    state = request.app[STATE_KEY]
    state.queue.pause()
    _publish_queue_state(state)
    return web.json_response(state.queue.status())


@routes.post("/api/queue/resume", audience={"operator"}, capability="queue:control")
async def resume(request: web.Request) -> web.Response:
    state = request.app[STATE_KEY]
    try:
        state.queue.resume()
    except RuntimeError as error:
        raise EndpointError(409, "queue-unavailable", str(error)) from error
    _publish_queue_state(state)
    return web.json_response(state.queue.status())


@dataclass(frozen=True)
class ClearBody:
    client_id: str | None = None

    def __post_init__(self) -> None:
        if self.client_id == "":
            raise ValueError("'clientId' must be a non-empty string when present")


@routes.post(
    "/api/queue/clear",
    audience={"operator"},
    capability="queue:control",
    body=ClearBody,
    body_optional=True,
)
async def clear(request: web.Request, *, body: ClearBody) -> web.Response:
    cleared = request.app[STATE_KEY].queue.clear(body.client_id)
    # Each cleared job already emitted its cancelled job_state transition.
    return web.json_response(
        {"cleared": [{"clientId": job.key.client_id, "jobId": job.key.job_id} for job in cleared]}
    )


@dataclass(frozen=True)
class RunParams:
    run_id: str


@dataclass(frozen=True)
class ScopeQuery:
    scope: str | None = None


def _scope(request: web.Request, value: str | None, capability: str) -> str:
    principal = principal_for(request)
    if principal.local:
        if value is None or not value.strip():
            raise invalid_request("scope is required (single-user: 'local')")
        return value.strip()
    if value is None:
        return resolve_scope(principal, capability, None)
    if not value or value != value.strip() or any(ch.isspace() for ch in value):
        raise invalid_request("scope must be a non-empty whitespace-free string")
    return value


def _scope_allowed(request: web.Request, scope: str, capability: str) -> bool:
    principal = principal_for(request)
    return principal is LOCAL_PRINCIPAL or principal.allows_in(scope, capability)


@dataclass(frozen=True)
class HistoryQuery(ScopeQuery):
    project: str | None = field(default=None, metadata={"single": True})
    workflow_lineage: str | None = field(default=None, metadata={"single": True})
    client_id: str = ""
    source_document: str = ""
    state: str = ""
    limit: int = 50
    cursor: str | None = None


@history_routes.get(
    "/api/history", audience={"frontend"}, capability="history:read", query=HistoryQuery
)
async def history(request: web.Request, *, query: HistoryQuery) -> web.Response:
    store = request.app[HISTORY_KEY]
    scope = _scope(request, query.scope, "history:read")
    project = retained_project(request)
    limit = min(200, max(1, query.limit))
    bound = {"s": scope, "c": query.client_id, "d": query.source_document, "t": query.state}
    principal = principal_for(request)
    lineage = query.workflow_lineage
    wire: dict[str, object] = {"records": []}
    allowed = _scope_allowed(request, scope, "history:read")
    if lineage is not None or query.project is not None:
        if (
            not lineage
            or not lineage.strip()
            or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", query.project or "")
        ):
            raise invalid_request("workflowLineage and project are required together")
        # Earlier engines ignore unknown query fields and return unfiltered rows.
        wire.update(project=query.project, workflowLineage=lineage)
        if not allowed or not principal.allows_in(scope, "assets:read"):
            return web.json_response(wire)
        project = query.project
        uid = await validate_project(request, project)
        bound.update(
            workflowLineage=lineage,
            projectUid=uid or "",
            principalId=principal.principal_id,
            principalKind=principal.kind,
        )
    if project is not None:
        bound["project"] = project
    after = None
    if query.cursor:
        after = decode_cursor(query.cursor, bound)
    records: list[HistoryRecord] = []
    # Older rows store only a digest. Page candidates by keyset, but expose a
    # cursor only for a matching run, never a skipped principal's position.
    batch = limit + 1 if lineage is None else max(50, limit + 1)
    while allowed:
        candidates = await asyncio.to_thread(
            store.query,
            scope,
            project=project,
            client_id=query.client_id,
            source_document=query.source_document,
            state=query.state,
            limit=batch,
            after=after,
        )
        if lineage is None:
            records = candidates
            break
        matches: dict[str, bool] = {}
        for row in candidates:
            if (row.principal_id, row.principal_kind) != (principal.principal_id, principal.kind):
                continue
            digest = row.source_document
            if digest not in matches:
                document = await read_source_document(
                    request, request.app.get(LIBRARY_KEY), digest, scope, retained_only=True
                )
                matches[digest] = (
                    document is not None
                    and document.get("format") == "dinkster-workflow"
                    and type(document.get("formatVersion")) is int
                    and document["formatVersion"] == 1
                    and document.get("lineage") == lineage
                )
            if matches[digest]:
                records.append(row)
                if len(records) > limit:
                    break
        if len(records) > limit or len(candidates) < batch:
            break
        after = candidates[-1].finished_at, candidates[-1].run_id
    wire["records"] = [record.to_wire() for record in records[:limit]]
    if len(records) > limit:
        last = records[limit - 1]
        wire["cursor"] = encode_cursor(bound, (last.finished_at, last.run_id))
    return web.json_response(wire)


@history_routes.get(
    "/api/history/{runId}",
    audience={"frontend"},
    capability="history:read",
    params=RunParams,
    query=ScopeQuery,
)
async def history_record(
    request: web.Request, *, params: RunParams, query: ScopeQuery
) -> web.Response:
    scope = _scope(request, query.scope, "history:read")
    record = (
        await asyncio.to_thread(
            request.app[HISTORY_KEY].get, scope, params.run_id, project=retained_project(request)
        )
        if _scope_allowed(request, scope, "history:read")
        else None
    )
    if record is None:
        raise EndpointError(404, "unknown-run", "no such run")
    return web.json_response(record.to_wire())


@history_routes.delete(
    "/api/history/{runId}",
    audience={"frontend"},
    capability="jobs:cancel",
    params=RunParams,
    query=ScopeQuery,
)
async def delete_history_record(
    request: web.Request, *, params: RunParams, query: ScopeQuery
) -> web.Response:
    scope = _scope(request, query.scope, "jobs:cancel")
    await validate_run_project(request, scope, params.run_id)
    deleted = (
        await asyncio.to_thread(request.app[HISTORY_KEY].delete, scope, params.run_id)
        if _scope_allowed(request, scope, "jobs:cancel")
        else False
    )
    if not deleted:
        raise EndpointError(404, "unknown-run", "no such run")
    return web.Response(status=204)


@dataclass(frozen=True)
class ClearHistoryQuery(ScopeQuery):
    project: str | None = None
    workflow_lineage: str | None = None
    client_id: str = ""
    source_document: str = ""
    state: str = ""
    before: float | None = None


@history_routes.delete(
    "/api/history", audience={"frontend"}, capability="jobs:cancel", query=ClearHistoryQuery
)
async def clear_history(request: web.Request, *, query: ClearHistoryQuery) -> web.Response:
    if query.project is not None or query.workflow_lineage is not None:
        raise invalid_request("workflow history filters are read-only")
    store = request.app[HISTORY_KEY]
    scope = _scope(request, query.scope, "jobs:cancel")
    deleted = (
        await asyncio.to_thread(
            lambda: store.delete_where(
                scope,
                client_id=query.client_id,
                source_document=query.source_document,
                state=query.state,
                before=query.before,
            )
        )
        if _scope_allowed(request, scope, "jobs:cancel")
        else 0
    )
    return web.json_response({"deleted": deleted})


@dataclass(frozen=True)
class JournalQuery(ScopeQuery):
    after: int = 0
    limit: int = 500

    def __post_init__(self) -> None:
        if self.after < 0:
            raise ValueError("after must be non-negative")


@journal_routes.get(
    "/api/runs/{runId}/journal",
    audience={"frontend"},
    capability="jobs:read",
    params=RunParams,
    query=JournalQuery,
)
async def journal(request: web.Request, *, params: RunParams, query: JournalQuery) -> web.Response:
    scope = _scope(request, query.scope, "jobs:read")
    await validate_run_project(request, scope, params.run_id)
    page = (
        await asyncio.to_thread(
            request.app[EXECUTION_JOURNAL_KEY].read_scoped,
            params.run_id,
            scope,
            after=query.after,
            limit=min(1000, max(1, query.limit)),
        )
        if _scope_allowed(request, scope, "jobs:read")
        else None
    )
    if page is None:
        raise EndpointError(404, "unknown-run", "no such run")
    return web.json_response(
        {
            "records": [record.to_wire() for record in page.records],
            "latestSeq": page.latest_seq,
            "coalescedBelow": page.coalesced_below,
        }
    )
