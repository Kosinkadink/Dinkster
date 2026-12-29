"""Placement and input requirements for the selected graph only."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from dinkster_assets import AssetError, AssetNeed, RemoteSource, is_digest
from dinkster_engine.placement import resolve_placement_plan
from dinkster_graph import Graph, GraphNode, resolve_hierarchical_placement
from dinkster_graph.model import placement_nodes
from dinkster_schema import AssetWidget, NodeSchema

from .preflight import graph_asset_names, graph_model_assets

if TYPE_CHECKING:
    from .app import ServerState, WorkerInfo
    from .library import ServerLibrary


async def selected_placement(
    state: ServerState,
    graph: Graph,
    selected: Graph,
    schemas: Mapping[str, NodeSchema],
    placement: dict[str, str],
    *,
    local: bool,
) -> tuple[dict[str, str], WorkerInfo | None]:
    # Drop overrides for branches removed by selectors, but keep unknown paths
    # so validation still rejects malformed requests.
    if placement and selected is not graph:
        for path in placement_nodes(graph).keys() - placement_nodes(selected).keys():
            placement.pop(path, None)
    if "auto" in placement.values():
        placement = await automatic_placement(selected, schemas, placement, state.workers())
    shared = None
    if (
        state.shared_workers
        and local
        and placement
        and set(placement.values()).difference(w.name for w in state.workers())
    ):
        shared = next(
            (w for w in await state.shared_workers() if w.name in placement.values()), None
        )
    state.validate_placement(selected, placement, shared)
    return placement, shared


async def automatic_placement(
    graph: Graph,
    schemas: Mapping[str, NodeSchema],
    hints: Mapping[str, str],
    workers: Sequence[WorkerInfo],
) -> dict[str, str]:
    explicit = {path: target for path, target in hints.items() if target != "auto"}
    plan = resolve_placement_plan(graph, schemas, explicit_hints=explicit)
    for unit in plan.gpu_units:
        if any(resolve_hierarchical_placement(explicit, path) for path in unit.nodes):
            continue
        candidates = [
            worker
            for worker in workers
            if worker.status == "connected"
            and worker.gpu_count
            and set(unit.node_types).issubset(worker.node_types)
        ]
        if not candidates:
            continue
        digests = [d for d in unit.model_digests if is_digest(d)]
        best = (-1, -1, -1)
        for worker in candidates:
            loaded = worker.resident_models() if worker.resident_models else frozenset[str]()
            held = (
                await worker.held_assets(digests) if digests and worker.held_assets else set[str]()
            )
            # Names are a locality hint only. Admission still checks exact bytes.
            score = (
                len(loaded.intersection(digests)),
                len(held),
                len(loaded.intersection(unit.model_names)),
            )
            if score > best:
                best = score
                for path in unit.nodes:
                    explicit[path] = worker.name
    # Recompute the data-local cutoffs after selecting the resident units.
    routes = resolve_placement_plan(graph, schemas, explicit_hints=explicit).node_targets
    return {**{path: "local" for path in hints}, **routes, **explicit}


def worker_inputs(
    graph: Graph,
    schemas: Mapping[str, NodeSchema],
    placement: Mapping[str, str],
    library: ServerLibrary,
    scope: str,
    project: str,
    shared: str | None = None,
) -> tuple[dict[str, list[AssetNeed]], set[str]]:
    """Borrowed workers use owner-approved digests, never staged inputs."""
    by_worker: dict[str, list[AssetNeed]] = {}
    local: set[str] = set()
    direct: set[str] = set()
    for path, node in placement_nodes(graph).items():
        if not isinstance(node, GraphNode):
            continue
        target = resolve_hierarchical_placement(placement, path)
        single = Graph(nodes={"node": node})
        inputs = graph_asset_names(
            single, schemas, allow_local=False if target and target != "local" else scope == "local"
        )
        models = graph_model_assets(single, schemas)
        if shared and target == shared and node.node_type not in schemas:
            raise AssetError("Unknown shared compute node")
        if (
            shared
            and target == shared
            and not models
            and any(
                isinstance(port.widget, AssetWidget) and port.widget.kind.startswith("model/")
                for port in schemas[node.node_type].inputs
            )
        ):
            raise AssetError("Choose a model by digest for shared compute")
        if not target or target == "local":
            local.update(inputs)
            local.update(models)
            continue
        for digest, name in inputs.items():
            permitted = (
                digest in models
                and (scope == "local" or library.store.has_asset_grant(scope, digest))
                and not (library.hidden_model and library.hidden_model(digest, project))
                and not (
                    library.disabled_model_locations
                    and library.disabled_model_locations(digest, project)
                )
            )
            if target == shared:
                if not permitted:
                    raise AssetError("Shared compute requires an available exact model selection")
                direct.add(digest)
                continue
            need = library.asset_need(digest)
            if (
                permitted
                and need
                and need.kind == models[digest][1]
                and need.component_manifest is None
                and any(isinstance(source, RemoteSource) for source in need.sources)
            ):
                direct.add(digest)
            else:
                local.add(digest)
                need = AssetNeed(name=name or digest, digest=digest, kind="input/private")
            by_worker.setdefault(target, []).append(need)
    return by_worker, direct - local
