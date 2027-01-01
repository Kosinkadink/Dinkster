"""Project requests use the tools-selected library helper, not a record file."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
from collections.abc import AsyncIterator, Callable, Mapping
from datetime import UTC, datetime
from typing import cast

from aiohttp import web
from dinkster_assets import AssetError, AssetRef, LibraryRecord
from dinkster_library import AsyncLibraryClient, LibraryClient, LibraryError
from dinkster_shared_routes.projects import PROJECT_CALL_KEY
from dinkster_shared_routes.projects import routes as project_routes
from dinkster_store.http_endpoints import EndpointError, install_routes
from dinkster_store.machine_authority import CALLER_KEY
from dinkster_store.run_selection import selection_current

PROJECTS_KEY: web.AppKey[AsyncLibraryClient] = web.AppKey("library_helper", AsyncLibraryClient)
STARTUP_GRANTS_KEY: web.AppKey[set[str]] = web.AppKey("startup_grants")
ACTIVE_ENVIRONMENT_KEY: web.AppKey[dict[str, str] | None] = web.AppKey("active_environment")
_DELETING_PROJECTS_KEY: web.AppKey[set[str]] = web.AppKey("deleting_projects")


def project_is_deleting(app: web.Application, identifier: object) -> bool:
    return isinstance(identifier, str) and identifier in app.get(_DELETING_PROJECTS_KEY, set[str]())


async def project_for_run(
    app: web.Application, identifier: str, *, project_uid: str | None
) -> dict[str, object] | None:
    client = app.get(PROJECTS_KEY)
    if client is None:
        return None
    result = await client.call("projects.get", id=identifier)
    project = cast("dict[str, object] | None", result["project"])
    if (
        project is None
        or project["deleted"]
        or project["uid"] != project_uid
        or project_is_deleting(app, identifier)
    ):
        raise ValueError("project is unavailable")
    return project


async def record_project_run(
    app: web.Application, identifier: str, started_at: float, *, project_uid: str | None
) -> None:
    if project_is_deleting(app, identifier):
        return
    while (project := await project_for_run(app, identifier, project_uid=project_uid)) is not None:
        environment = app[ACTIVE_ENVIRONMENT_KEY]
        if environment is None:
            return
        previous = cast("dict[str, object] | None", project["environment"])
        last_run = datetime.fromtimestamp(started_at, UTC)
        if previous is not None and previous["lastRunAt"] is not None:
            try:
                previous_run = datetime.fromisoformat(cast(str, previous["lastRunAt"]))
            except ValueError:
                previous_run = None
            if (
                previous_run is not None
                and previous_run.tzinfo is not None
                and previous_run >= last_run
            ):
                return
        try:
            await app[PROJECTS_KEY].call(
                "projects.patch",
                id=identifier,
                revision=project["revision"],
                expectedUid=project_uid,
                patch={
                    "environment": {
                        "id": environment["id"],
                        "lastSnapshot": environment["snapshot"],
                        "lastRunAt": last_run.isoformat(),
                    }
                },
            )
            return
        except LibraryError as error:
            if error.code != "stale":
                raise


def run_destination(request: web.Request) -> dict[str, str] | None:
    from .auth import principal_for

    home = request.headers.get("X-Dinkster-Home")
    epoch = request.headers.get("X-Dinkster-Selection")
    active = request.app.get(ACTIVE_ENVIRONMENT_KEY)
    if not home or not epoch or not active or not selection_current(home, epoch):
        return None
    principal = principal_for(request)
    return {
        "homeId": home,
        "selection": epoch,
        "principalId": principal.principal_id,
        "ownerId": principal.authority_id,
        "environmentId": active["id"],
        "snapshot": active["snapshot"],
    }


def guard_run(
    request: web.Request, body: Mapping[str, object], uid: str | None, scope: str
) -> Callable[[], None]:
    from .auth import RAW_PRINCIPAL_KEY, current_principal, principal_for

    destination = run_destination(request)
    if (
        not uid
        or "project" not in body
        or body.get("expectedProjectUid") != uid
        or destination is None
        or body.get("destination") != destination
        or body.get("expectedEnvironmentId") != destination["environmentId"]
    ):
        raise EndpointError(
            409, "destination-changed", "Choose the project and installation again."
        )
    app = request.app
    raw = request.get(RAW_PRINCIPAL_KEY, principal_for(request))

    def recheck() -> None:
        principal = current_principal(app, raw)
        active = app.get(ACTIVE_ENVIRONMENT_KEY)
        if (
            not selection_current(destination["homeId"], destination["selection"])
            or active is None
            or active["id"] != destination["environmentId"]
            or active["snapshot"] != destination["snapshot"]
            or principal.principal_id != destination["principalId"]
            or principal.authority_id != destination["ownerId"]
            or not principal.allows_in(scope, "jobs:submit")
        ):
            raise EndpointError(409, "destination-changed", "Choose the run destination again.")

    recheck()
    return recheck


def retained_project(request: web.Request) -> str | None:
    """The deny-only project boundary carried by a retained installation route."""
    caller = request.get(CALLER_KEY)
    return (
        caller.target_project or ""
        if caller is not None and caller.target_person is not None
        else None
    )


async def validate_project(
    request: web.Request, project: object, *, expected: object = None
) -> str | None:
    target = retained_project(request)
    if target is not None and project != target:
        raise EndpointError(
            403, "target-project-unavailable", "Use the initiating project on this target."
        )
    # The process and its queue keep the same managed identity for their lifetime.
    if expected is not None:
        active = request.app.get(ACTIVE_ENVIRONMENT_KEY)
        if active is None or active["id"] != expected:
            raise EndpointError(409, "environment-changed", "Choose the installation again.")
    client = request.app.get(PROJECTS_KEY)
    if client is None:
        return
    try:
        result = await client.call("projects.get", id=project)
        selected = result["project"]
        if (
            selected is None
            or cast("dict[str, object]", selected)["deleted"]
            or project_is_deleting(request.app, project)
        ):
            raise web.HTTPBadRequest(text="project is unavailable")
        return cast(str, cast("dict[str, object]", selected)["uid"])
    except LibraryError as error:
        if error.code == "invalid":
            raise web.HTTPBadRequest(text=str(error)) from error
        raise web.HTTPServiceUnavailable(text=str(error)) from error


async def validate_run_project(request: web.Request, scope: str, identifier: str) -> None:
    target = retained_project(request)
    if target is None:
        return
    from .app import STATE_KEY
    from .history import HISTORY_KEY

    job = request.app[STATE_KEY].queue.job_for_run(identifier)
    if job is not None:
        if job.scope == scope and job.project == target:
            return
    else:
        history = request.app.get(HISTORY_KEY)
        if (
            history is not None
            and await asyncio.to_thread(history.get, scope, identifier, project=target) is not None
        ):
            return
    raise EndpointError(404, "unknown-run", "No such project run.")


async def validate_record_project(request: web.Request, scope: str, identifier: str) -> None:
    if retained_project(request) is None:
        return
    client = request.app[PROJECTS_KEY]
    result = await client.call("records.get", scope=scope, id=identifier)
    record = cast("dict[str, object] | None", result["record"])
    if record is None:
        raise EndpointError(404, "missing", "No such project record.")
    project = record.get("project", "default")
    if record["mediaType"] == "application/x-dinkster-workflow+json":
        project = (await client.call("workflows.get", scope=scope, id=identifier))["project"]
    await validate_project(request, project)


async def workflow_project(
    request: web.Request, body: Mapping[str, object], *, record_id: str | None = None
) -> str | None:
    client = request.app.get(PROJECTS_KEY)
    if client is None:
        return None
    try:
        owner = (
            await client.call("workflows.get", scope=body["scope"], id=record_id)
            if record_id is not None
            else None
        )
    except LibraryError as error:
        raise web.HTTPServiceUnavailable(text=str(error)) from error
    project = body.get("project", owner["project"] if owner is not None else "default")
    await validate_project(request, project)
    if owner is not None and owner["project"] != project:
        raise web.HTTPBadRequest(text="copy the workflow to put it in another project")
    return cast(str, project)


async def workflow_record_wire(
    request: web.Request, record: LibraryRecord, *, project: str | None = None
) -> dict[str, object]:
    wire = record.to_wire()
    client = request.app.get(PROJECTS_KEY)
    if client is None or record.media_type != "application/x-dinkster-workflow+json":
        return wire
    from .app import STATE_KEY
    from .library import LIBRARY_KEY, require_asset_read
    from .workflow_facts import workflow_facts

    await require_asset_read(request, record.digest, scope=record.scope)
    library = request.app[LIBRARY_KEY]

    def read_facts() -> dict[str, object] | None:
        data = AssetRef(record.digest, record.name, 0, resolver=library.vault).read_bytes()
        state = request.app[STATE_KEY]
        return workflow_facts(
            data, record.digest, state.schemas, library, node_packs=state.node_packs
        )

    try:
        current = await client.call("workflows.get", scope=record.scope, id=record.id)
        wire["project"] = current["project"] if project is None else project
        if project is None and current["facts"] is not None:
            return wire
        if project is not None:
            current = await client.call(
                "workflows.record",
                scope=record.scope,
                id=record.id,
                revision=current["revision"],
                project=project,
            )
    except LibraryError as error:
        raise web.HTTPServiceUnavailable(text=str(error)) from error
    facts = await asyncio.to_thread(read_facts)
    if facts is None:
        return wire
    try:
        await client.call(
            "workflows.record",
            scope=record.scope,
            id=record.id,
            revision=current["revision"],
            facts=facts,
        )
    except LibraryError as error:
        if error.code in {"stale", "missing"}:
            # A concurrent save or deletion wins; facts stay digest-checked.
            return wire
        raise web.HTTPServiceUnavailable(text=str(error)) from error
    return wire


async def project_needs(
    request: web.Request, identifier: str, *, include_nodes: bool = False
) -> dict[str, object]:
    from .app import STATE_KEY
    from .auth import principal_for, resolve_scope
    from .library import LIBRARY_KEY, require_asset_read
    from .workflow_facts import NodeUse, input_problems, workflow_facts

    if retained_project(request) is not None:
        await validate_project(request, identifier)
    selected = await request.app[PROJECTS_KEY].call(
        "projects.needs", id=identifier, includeWorkflows=True
    )
    workflows = cast("list[dict[str, str]]", selected["workflows"])
    # Scope refusal must not reveal whether another record has a byte grant.
    try:
        for record in workflows:
            resolve_scope(principal_for(request), "assets:read", record["scope"])
    except web.HTTPForbidden as error:
        raise EndpointError(403, "forbidden", "project needs are unavailable") from error
    unreadable: set[tuple[str, str]] = set()
    for record in workflows:
        try:
            await require_asset_read(request, record["digest"], scope=record["scope"])
        except web.HTTPNotFound:
            unreadable.add((record["scope"], record["id"]))
    state = request.app[STATE_KEY]
    library = request.app[LIBRARY_KEY]
    schemas, node_packs = state.schemas, state.node_packs
    choices = state.choices
    unavailable: Mapping[str, str] = (
        state.engine.pin_execution().node_unavailability if include_nodes else {}
    )
    can_write = principal_for(request).allows("assets:write")
    installed = [
        {"pack": pack, "version": info.version or None}
        for pack, info in sorted(state.packs.items())
    ]

    def compute() -> dict[str, object]:
        packs: dict[str, dict[str, object]] = {}
        unknown: list[dict[str, object]] = []
        blocked: list[dict[str, object]] = []
        problems: dict[str, set[str]] = {}
        for record in workflows:
            identity: dict[str, object] = {"scope": record["scope"], "id": record["id"]}
            if (record["scope"], record["id"]) in unreadable:
                unknown.append(identity)
                blocked.append(identity)
                continue
            uses: list[NodeUse] = []
            try:
                data = AssetRef(
                    record["digest"], record["name"], 0, resolver=library.vault
                ).read_bytes()
                facts = workflow_facts(
                    data,
                    record["digest"],
                    schemas,
                    library,
                    node_packs=node_packs,
                    include_models=False,
                    uses=uses if include_nodes else None,
                )
            except (AssetError, OSError):
                facts = None
            if facts is None:
                unknown.append(identity)
                blocked.append(identity)
                continue
            if facts.get("unattributed"):
                unknown.append(identity)
            else:
                for pack in cast("list[dict[str, object]]", facts["packs"]):
                    packs[json.dumps(pack, sort_keys=True)] = pack
            for node, values, ports in uses:
                schema = schemas.get(node)
                reasons = problems.setdefault(node, set())
                if schema is None:
                    continue
                if node in unavailable:
                    reasons.add(unavailable[node])
                reasons.update(input_problems(schema, values, choices))
                if schema.is_static:
                    for direction, port in ports:
                        socket = schema.input(port) if direction == "input" else schema.output(port)
                        if socket is None:
                            reasons.add(f"select a provider supporting {direction} {port}")
        needs: list[dict[str, object]] = []
        for node, reasons in sorted(problems.items()):
            # A saved stamp cannot identify the current provider of an absent node.
            owner = node_packs.get(node, "core") if node in schemas else None
            if owner is None:
                status = "unknown"
                reasons.add("No installed provider. Look up this node in a trusted registry.")
            else:
                status = "incompatible" if reasons else "available"
            needs.append(
                {"pack": owner, "node": node, "status": status, "reasons": sorted(reasons)}
            )
        return {
            **({"nodeNeeds": needs, "unreadable": blocked} if include_nodes else {}),
            "packs": [packs[key] for key in sorted(packs)],
            "extra": (
                sorted(
                    set(cast("list[str]", selected["extra"]))
                    | {cast("str", pack["pack"]) for pack in installed}
                )
                if selected["allInstalled"]
                else selected["extra"]
            ),
            "unknown": unknown,
            "installed": installed,
            "hasInstalledNodes": bool(schemas),
            "canWrite": can_write,
        }

    return await asyncio.to_thread(compute)


async def call_project(
    request: web.Request, operation: str, **arguments: object
) -> dict[str, object]:
    """Supply live engine facts and deletion settlement to the shared HTTP routes."""
    from .app import STATE_KEY
    from .auth import principal_for

    client = request.app[PROJECTS_KEY]
    identifier = cast(str, arguments.get("id"))
    caller = request.get(CALLER_KEY)
    if caller is not None and caller.target_person is not None:
        await validate_project(request, arguments.get("project", identifier))
    if operation == "projects.needs":
        return await project_needs(request, identifier, include_nodes=True)
    if operation == "projects.removal":
        result = await client.call(operation, **arguments)
        result["runs"] = sum(
            job.project == identifier and job.state in ("queued", "running")
            for job in request.app[STATE_KEY].queue.jobs()
        )
        return result
    if operation in {"projects.patch", "projects.delete"} and project_is_deleting(
        request.app, identifier
    ):
        raise EndpointError(409, "project-deleting", "project deletion is in progress")
    if operation != "projects.delete":
        return await client.call(operation, **arguments)
    if arguments.get("deleteFolders") is True and not principal_for(request).may_operate:
        raise EndpointError(
            403, "operator-required", "An operator is required to delete project folders."
        )
    deleting = request.app[_DELETING_PROJECTS_KEY]
    project = cast(
        "dict[str, object] | None", (await client.call("projects.get", id=identifier))["project"]
    )
    if project is None:
        raise EndpointError(404, "missing", "project does not exist")
    if identifier == "default":
        raise EndpointError(400, "invalid-request", "the default project cannot be deleted")
    if type(arguments.get("revision")) is not int or arguments["revision"] != project["revision"]:
        raise EndpointError(409, "stale", "project changed; read it again before deleting")
    arguments["expectedUid"] = project["uid"]
    if identifier in deleting:
        raise EndpointError(409, "project-deleting", "project deletion is in progress")
    deleting.add(identifier)
    try:
        state = request.app[STATE_KEY]
        await state.queue.remove_project(identifier)
        state.prune_job_state()
        return await client.call(operation, **arguments)
    finally:
        deleting.discard(identifier)


def add_project_routes(app: web.Application, helper: LibraryClient, *, engine_version: str) -> None:
    environment: dict[str, str] | None = None
    app[_DELETING_PROJECTS_KEY] = set()
    startup_grants = app[STARTUP_GRANTS_KEY] = set[str]()

    async def relay_changes(client: AsyncLibraryClient, cursor: int) -> None:
        from dinkster_schema import core_logger

        from .app import STATE_KEY

        unavailable = False
        while True:
            try:
                page = await client.call("changes", cursor=cursor, limit=1000)
            except LibraryError as error:
                if not unavailable:
                    core_logger("server").warning("Library change relay unavailable: %s", error)
                unavailable = True
                await asyncio.sleep(0.5)
                continue
            unavailable = False
            cursor = cast(int, page["cursor"])
            items = cast("list[dict[str, object]]", page["items"])
            for identifier in {
                cast(str, item["id"]) for item in items if item["kind"] == "project"
            }:
                if project_is_deleting(app, identifier):
                    continue
                project = (await client.call("projects.get", id=identifier))["project"]
                created = (
                    cast("dict[str, object]", project)["created"] if project is not None else None
                )
                await app[STATE_KEY].queue.remove_project(
                    identifier,
                    submitted_before=datetime.fromisoformat(cast(str, created)).timestamp()
                    if created is not None
                    else None,
                )
                app[STATE_KEY].prune_job_state()
            # Working-reference publications do not change a library view. No
            # record identities or scope details cross the broadcast; subscribers
            # refetch through their authorized HTTP routes.
            # Startup publishes its own discoveries together. Other grants and
            # authority changes in the same page still need their normal relay.
            kinds: set[str] = set()
            for item in items:
                kind = cast(str, item["kind"])
                if kind == "grant" and item["id"] in startup_grants:
                    startup_grants.discard(cast(str, item["id"]))
                elif kind != "engine-references":
                    kinds.add(kind)
            if kinds:
                app[STATE_KEY].hub.publish(
                    {"type": "library_changed", "kinds": sorted(kinds)},
                    client_id=None,
                    droppable=False,
                )
            if len(items) < 1000:
                await asyncio.sleep(0.5)

    async def helper_lifetime(app: web.Application) -> AsyncIterator[None]:
        nonlocal environment
        client = AsyncLibraryClient(helper)
        relay: asyncio.Task[None] | None = None
        try:
            if not {"changes.head", "projects.pack-selection"}.issubset(
                cast("list[str]", client.sync.hello["capabilities"])
            ):
                raise LibraryError("capability", "Project library requires updated tools.")
            identity = os.environ.get("DINKSTER_ENGINE_IDENTITY")
            if identity is not None:
                value: object = json.loads(identity)
                if not isinstance(value, dict):
                    raise ValueError("engine identity must be an object")
                supplied = cast("dict[str, object]", value)
                if supplied.get("identityVersion") == 1:
                    identifier, snapshot = supplied.get("environment"), supplied.get("snapshot")
                    if (
                        not isinstance(identifier, str)
                        or re.fullmatch(r"[0-9a-f]{32}", identifier) is None
                        or not isinstance(snapshot, str)
                        or re.fullmatch(r"[1-9][0-9]*", snapshot) is None
                    ):
                        raise ValueError("invalid managed environment identity")
                    environment = {"id": identifier, "snapshot": snapshot}
                await client.call(
                    "engines.seen",
                    environment=supplied.get("environment"),
                    snapshot=supplied.get("snapshot"),
                    engineVersion=engine_version,
                    apiVersion=1,
                )
            app[PROJECTS_KEY] = client
            app[ACTIVE_ENVIRONMENT_KEY] = environment
            cursor = cast(int, (await client.call("changes.head"))["cursor"])
            relay = asyncio.create_task(relay_changes(client, cursor))
            yield
        finally:
            from .app import STATE_KEY

            try:
                if relay is not None:
                    relay.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await relay
            finally:
                state = app.get(STATE_KEY)
                if state is not None:
                    await state.queue.close()

    app.cleanup_ctx.append(helper_lifetime)
    from dinkster_shared_routes.library import routes as library_browse_routes

    from .library import LIBRARY_KEY
    from .routes.projects import environment_routes

    app[PROJECT_CALL_KEY] = call_project
    install_routes(app, environment_routes)
    install_routes(app, project_routes)
    if LIBRARY_KEY in app:
        install_routes(app, library_browse_routes)
