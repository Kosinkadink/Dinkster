"""Explicit development-only Home admission, never enabled by directory presence."""

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from ipaddress import ip_address

from aiohttp import web
from dinkster_graph import Graph, GraphNode
from dinkster_graph.numeric import NUMERIC_OPERATIONS
from dinkster_store.http_endpoints import EndpointError

from .auth import Principal


@dataclass(frozen=True)
class DevelopmentHomeRunGate:
    public_key: bytes
    check: Callable[[str, str, str, str, str, Graph, Sequence[str]], Awaitable[None]]
    # The offline host supplies a trusted, input-free fixture with local weights
    # and data. A remote caller cannot select files, parameters or other nodes.
    local_model_node: str | None = None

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
        or request.path != "/api/jobs"
    ):
        raise web.HTTPForbidden()
    return await handler(request)
