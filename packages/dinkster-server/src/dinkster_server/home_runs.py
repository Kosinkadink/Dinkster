"""Explicit development-only Home admission, never enabled by directory presence."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from ipaddress import ip_address

from aiohttp import web
from dinkster_graph import Graph, GraphNode
from dinkster_graph.numeric import NUMERIC_OPERATIONS
from dinkster_store.http_endpoints import EndpointError, invalid_request

from .auth import Principal
from .projects import ACTIVE_ENVIRONMENT_KEY, ProjectEnvironmentError, project_for_run

PROJECT_RUNS = "/api/project-runs"


@dataclass(frozen=True)
class DevelopmentHomeRunGate:
    public_key: bytes
    check: Callable[[str, str, str, str, str, Graph, Sequence[str]], Awaitable[None]]
    destination: Mapping[str, str]
    # The offline host supplies a trusted, input-free fixture with local weights
    # and data. A remote caller cannot select files, parameters or other nodes.
    local_model_node: str | None = None

    async def validate_target(
        self,
        request: web.Request,
        body: Mapping[str, object],
        principal: Principal,
        project: str,
        uid: str | None,
        scope: str,
    ) -> None:
        if set(body) != {
            "clientId",
            "jobId",
            "graph",
            "targets",
            "scope",
            "project",
            "expectedProjectUid",
            "expectedEnvironmentId",
            "destination",
        }:
            raise invalid_request("development Home runs require a guarded project destination")
        if not uid:
            raise EndpointError(403, "home-project-required", "A durable project is required")
        if scope != "project:" + uid:
            raise EndpointError(
                403, "home-project-mismatch", "Scope must name this engine's project"
            )
        target = self.destination
        if (
            body.get("expectedProjectUid") != uid
            or body.get("destination") != target
            or body.get("expectedEnvironmentId") != target["environmentId"]
            or request.headers.get("X-Dinkster-Home") != target["homeId"]
            or request.headers.get("X-Dinkster-Selection") != target["selection"]
            or principal.principal_id != target["principalId"]
            or principal.authority_id != target["ownerId"]
            or request.app.get(ACTIVE_ENVIRONMENT_KEY)
            != {"id": target["environmentId"], "snapshot": target["snapshot"]}
        ):
            raise EndpointError(409, "destination-changed", "Choose the run destination again.")
        try:
            await project_for_run(request.app, project, project_uid=uid)
        except ProjectEnvironmentError as error:
            raise EndpointError(
                409, "destination-changed", "Choose the installation again."
            ) from error
        except ValueError as error:
            raise invalid_request("project is unavailable") from error

    async def admit(
        self,
        principal: Principal,
        client: str,
        request_id: str,
        project: str,
        scope: str,
        graph: Graph,
        targets: Sequence[str],
    ) -> None:
        if principal.local or principal.kind != "human" or principal.owner_id is not None:
            raise EndpointError(403, "home-caller-required", "An account caller is required")
        if not principal.allows_in(scope, "jobs:submit"):
            raise EndpointError(403, "home-project-denied", "Project execution is not allowed")
        local_model = (
            self.local_model_node is not None
            and graph == Graph(nodes={"model": GraphNode(self.local_model_node)})
            and tuple(targets) == ("model",)
        )
        if not local_model and (
            not graph.nodes
            or graph.seed_fields
            or len(graph.nodes) > 16
            or any(
                not isinstance(node, GraphNode) or node.node_type not in NUMERIC_OPERATIONS
                for node in graph.nodes.values()
            )
        ):
            raise EndpointError(
                403, "home-free-only", "Expected scalar conversions or the approved local fixture"
            )
        await self.check(principal.principal_id, client, request_id, project, scope, graph, targets)


HOME_RUN_GATE: web.AppKey[DevelopmentHomeRunGate] = web.AppKey("development_home_run_gate")


@web.middleware
async def private_home_requests(
    request: web.Request,
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> web.StreamResponse:
    if (
        not request.remote
        or not ip_address(request.remote).is_loopback
        or request.method != "POST"
        or request.path != PROJECT_RUNS
    ):
        raise web.HTTPForbidden()
    return await handler(request)
