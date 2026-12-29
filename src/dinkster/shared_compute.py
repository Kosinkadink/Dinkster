"""Borrow a dedicated Home worker without moving the job or its project."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import math
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

from dinkster_assets import AssetRef, MountTable, require_digest
from dinkster_assets.integrity import digest_file_with_record
from dinkster_engine import Engine, ExecutionRuntime, ExecutionSelection
from dinkster_graph import Graph, GraphNode, Link, resolve_hierarchical_placement
from dinkster_graph.model import placement_nodes
from dinkster_protocol import (
    AttentionPolicyConfig,
    Invocation,
    InvocationResult,
    NodeError,
    OnInvocationEvent,
)
from dinkster_schema import AssetWidget, NodeSchema, elaborate, schema_signature
from dinkster_server.app import ServerState, WorkerInfo
from dinkster_server.auth import LOCAL_PRINCIPAL
from dinkster_server.library import ServerLibrary
from dinkster_server.preflight import model_input_license_problems
from dinkster_store.http_endpoints import EndpointError
from dinkster_store.primitives import read_text
from dinkster_values import (
    ASSET_TYPE,
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    MOUNT_TYPE,
    SAVE_TARGET_TYPE,
    TypeRegistry,
    Value,
    decode_image_array,
    encode_image_array,
)
from dinkster_values.asset_folders import use_asset_folders
from dinkster_values.model import PyObjPayload, ValueMeta
from dinkster_workers.routing import RoutingWorker

from .account import AccountError, AccountResponseLost, AccountSession
from .development_home_runs import DevelopmentHomeRuns, InstalledHome


def installation_pin(root: Path, record: Mapping[str, str], home: str, epoch: int) -> str:
    from dinkster_supervisor.environment_state import read_current, read_environment_identity

    environment, snapshot = read_environment_identity(root), read_current(root)
    if not environment or not snapshot:
        raise ValueError("No installed generation")
    binding = [record["id"], home, epoch, str(root.resolve(strict=True)), environment, snapshot]
    return hmac.digest(record["token"].encode(), json.dumps(binding).encode(), "sha256").hex()


def _local_output(schema: NodeSchema) -> bool:
    return (
        schema.output_node
        and not any(port.secret for port in schema.inputs)
        and any(
            port.type.runtime_type_id() in (MOUNT_TYPE, SAVE_TARGET_TYPE) for port in schema.inputs
        )
    )


@dataclass(frozen=True)
class _ModelSelection:
    loader: str
    signature: str
    digest: str


def _resident_types(runtime: ExecutionRuntime, registry: TypeRegistry) -> frozenset[str]:
    if runtime.resident_topology:
        return runtime.resident_topology.types
    return frozenset(t for t in registry.type_ids() if registry.spec(t).may_hold_resident)


def _loader_kind(schema: NodeSchema, residents: frozenset[str]) -> str | None:
    if len(schema.inputs) == len(schema.outputs) == 1:
        port = schema.inputs[0]
        output = schema.outputs[0].type.runtime_type_id()
        if (
            port.type.runtime_type_id() == ASSET_TYPE
            and isinstance(port.widget, AssetWidget)
            and port.widget.kind.startswith("model/")
            and output
            and output in residents
        ):
            return port.widget.kind
    return None


def _schema_hash(schema: NodeSchema, registry: TypeRegistry, residents: frozenset[str]) -> str:
    if (
        not schema.idempotent
        or schema.io_bound
        or schema.execution_context
        or schema.output_node
        or schema.may_expand_graph
        or schema.admission_validation
        or schema.model_profiles
        or schema.host_role
        or schema.input_types
        or any(i.secret or i.lazy or i.file_reader or i.source_filename for i in schema.inputs)
    ):
        raise ValueError("Only trusted offline computation may be shared")
    loader = _loader_kind(schema, residents)
    for port in (*schema.inputs, *schema.outputs):
        kind = port.type.runtime_type_id()
        if loader or (kind and port in schema.inputs and kind in residents):
            continue
        if (
            not kind
            or kind not in registry
            or (
                kind not in (CORE_INT, CORE_FLOAT, CORE_BOOLEAN)
                and registry.spec(kind).encode is not encode_image_array
            )
        ):
            raise ValueError("Shared compute requires numeric or pixel values")
    return hashlib.sha256(schema_signature(schema).encode()).hexdigest()


def _encode(values: Mapping[str, Value]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in values.items():
        raw = value.resolve()
        if isinstance(raw, _ModelSelection):
            result[name] = {"loader": raw.loader, "signature": raw.signature, "digest": raw.digest}
        elif value.type_id in (CORE_INT, CORE_FLOAT, CORE_BOOLEAN):
            result[name] = raw
        else:
            data = encode_image_array(raw)
            if not data.startswith(b"\x93NUMPY"):
                raise ValueError("Shared compute requires materialized pixels")
            result[name] = base64.b64encode(data).decode("ascii")
    if len(json.dumps(result, allow_nan=False)) > 8 * 1024 * 1024 - 2048:
        raise ValueError("Shared compute transfer too large")
    return result


def _decode(
    registry: TypeRegistry,
    schema: NodeSchema,
    raw: object,
    *,
    outputs: bool,
    residents: frozenset[str] = frozenset(),
) -> dict[str, Value]:
    ports = schema.outputs if outputs else schema.inputs
    if not isinstance(raw, dict) or set(raw) != {port.id for port in ports}:
        raise ValueError("Unexpected compute ports")
    values: dict[str, Value] = {}
    for port in ports:
        kind = port.type.runtime_type_id()
        value = cast("dict[str, Any]", raw)[port.id]
        if kind in (CORE_INT, CORE_FLOAT, CORE_BOOLEAN):
            if type(value) is not {CORE_INT: int, CORE_FLOAT: float, CORE_BOOLEAN: bool}[
                kind
            ] or not math.isfinite(value):
                raise ValueError("Expected a finite scalar")
        elif not outputs and kind and kind in residents:
            if not isinstance(value, dict) or set(value) != {"loader", "signature", "digest"}:
                raise ValueError("Expected a model selection")
            selection = _ModelSelection(**cast("dict[str, str]", value))
            values[port.id] = Value(
                kind, require_digest(selection.digest), ValueMeta(), PyObjPayload(selection)
            )
            continue
        elif kind and isinstance(value, str) and registry.spec(kind).encode is encode_image_array:
            data = base64.b64decode(value, validate=True)
            if not data.startswith(b"\x93NUMPY"):
                raise ValueError("Expected pixels, not a recipe or reference")
            value = decode_image_array(data)
        else:
            raise ValueError("Unsupported compute input")
        values[port.id] = registry.wrap(kind, value)
    return values


def _approved_asset(library: ServerLibrary, schema: NodeSchema, kind: str, digest: str) -> AssetRef:
    table = library.local_resolver
    if (
        not isinstance(table, MountTable)
        or (library.hidden_model and library.hidden_model(digest, "default"))
        or (
            library.disabled_model_locations and library.disabled_model_locations(digest, "default")
        )
    ):
        raise ValueError("Model not available")
    roots = table.roots_for_kind(kind)
    for mount in table.mounts_for_kind(kind):
        for entry in table.entries(mount):
            if entry.digest != digest:
                continue
            asset = table.ref(entry.virtual_path)
            path = asset.local_path().resolve(strict=True)
            if asset.digest != digest or not any(
                path.is_relative_to(root.resolve()) for root in roots
            ):
                raise ValueError("Model grant changed")
            if model_input_license_problems(
                schema, {schema.inputs[0].id: asset}, library, LOCAL_PRINCIPAL.authority_id
            ):
                raise ValueError("Model not permitted")
            if digest_file_with_record(path)[0] != digest:
                raise ValueError("Model changed")
            return asset
    raise ValueError("Model missing")


async def dispatch_compute(
    relay: DevelopmentHomeRuns,
    home: InstalledHome,
    state: ServerState,
    operation: str,
    message: dict[str, object],
    library: ServerLibrary | None = None,
) -> dict[str, object]:
    """Construct a fresh local invocation. Never deserialize job, context or worker authority."""
    try:
        work = cast("dict[str, Any]", message["compute"])
        root = home.target.root
        approval = root / "remote-compute" / str(UUID(str(message["shareId"])))
        node = str(work["node"])
        models: dict[str, _ModelSelection] = {}

        async def check() -> None:
            if await relay.mailbox(f"/operations/{operation}/check") != message:
                raise ValueError("Compute ended")
            allowed = json.loads(read_text(approval))
            if (
                not home.ready()
                or not home.enrollment.permits(relay.record)
                or node not in allowed["nodes"]
                or any(
                    m.loader not in allowed["nodes"] or m.digest not in allowed.get("models", ())
                    for m in models.values()
                )
                or allowed["pin"] != work["installation"]
                or allowed["pin"]
                != installation_pin(root, relay.record, home.home_id, home.selection_epoch)
            ):
                raise ValueError("Compute selection changed")

        await check()
        engine = state.engine
        call = uuid4().hex
        pinned = engine.pin_execution()
        schemas = pinned.schemas or {}
        schema = elaborate(schemas[node], work["inputs"].keys())
        residents = _resident_types(pinned, engine.registry)
        if _schema_hash(schema, engine.registry, residents) != work["schemaHash"]:
            raise ValueError("Compute schema changed")
        inputs = _decode(
            engine.registry, schema, work["inputs"], outputs=False, residents=residents
        )
        models = {
            key: raw
            for key, value in inputs.items()
            if isinstance(raw := value.resolve(), _ModelSelection)
        }
        # Bound allocation requests before starting a worker, not only the reply size.
        pixels = 1
        for key in ("width", "height", "batch_size", "frames"):
            if key in inputs:
                extent = inputs[key].resolve()
                if type(extent) is not int or extent < 1:
                    raise ValueError("Invalid image dimensions")
                pixels *= extent
        if pixels > 512 * 1024:
            raise ValueError("Image exceeds compute transfer budget")
        folders = None
        loaders: dict[str, tuple[str, NodeSchema, str]] = {}
        nodes: dict[str, GraphNode] = {}
        arguments: dict[str, object] = {}
        if models:
            await check()
            if not library or not library.project_folders_for:
                raise ValueError("No installed model library")
            folders = await asyncio.to_thread(library.project_folders_for, "default")
            for key, selection in models.items():
                base = schemas[selection.loader]
                loader = elaborate(base, [port.id for port in base.inputs])
                kind = _loader_kind(loader, residents)
                if (
                    not kind
                    or _schema_hash(loader, engine.registry, residents) != selection.signature
                    or loader.outputs[0].type.runtime_type_id() != inputs[key].type_id
                ):
                    raise ValueError("Loader changed")
                source = uuid4().hex
                loaders[key] = (source, loader, kind)
                nodes[source] = GraphNode(selection.loader)
                arguments[key] = Link(source, loader.outputs[0].id)
        nodes[call] = GraphNode(node, arguments)
        graph = Graph(nodes)
        placement = dict.fromkeys(nodes, "local")
        state.validate_placement(graph, placement)
        runtime = state.place_execution(pinned, placement, graph)
        if (
            models
            and runtime.resident_topology
            and runtime.resident_topology.validate(graph, schemas, runtime.placement_worker)
        ):
            raise ValueError("Loader and consumer must share a process")

        async def invoke(
            node_id: str, effective: NodeSchema, values: Mapping[str, Value]
        ) -> Mapping[str, Value]:
            plan = (
                await runtime.plan_execution(
                    node_id, effective.node_type, effective, values, call, None
                )
                if runtime.plan_execution
                else None
            )
            if plan and (plan.worker not in (None, "local") or plan.provider):
                raise ValueError("Only this installation may execute")
            invocation = Invocation(
                node_id,
                node_id,
                effective.node_type,
                values,
                effective,
                job_ref=call,
                asset_folders=folders,
                extension_snapshot_digest=runtime.extension_snapshot_digest
                if runtime.extension_behavior_hash is not None
                else None,
                attention_route_token=plan.attention_route_token if plan else None,
                executor=plan.target if plan else None,
                expected_execution_identity=plan.cache_tag if plan else None,
            )
            await check()
            result = await runtime.worker.invoke(invocation)
            if result.error or result.outputs is None or result.expansion or result.artifacts:
                raise ValueError("Compute failed")
            return result.outputs

        await runtime.worker.prepare([*(m.loader for m in models.values()), node])
        async with asyncio.timeout(300):
            with use_asset_folders(folders):
                for key, (source, loader, kind) in loaders.items():
                    assert library is not None
                    asset = await asyncio.to_thread(
                        _approved_asset, library, loader, kind, models[key].digest
                    )
                    loaded = await invoke(
                        source,
                        loader,
                        {loader.inputs[0].id: engine.registry.wrap(ASSET_TYPE, asset)},
                    )
                    inputs[key] = loaded[loader.outputs[0].id]
                outputs = _encode(await invoke(call, schema, inputs))
        await check()
        return {"outputs": outputs}
    except Exception as exc:
        # Neither worker diagnostics nor local paths cross the account boundary.
        raise EndpointError(403, "compute-refused", "Shared computation unavailable") from exc


@dataclass(frozen=True)
class BorrowedWorker:
    account: AccountSession
    session: str
    enrollment: UUID
    share: UUID
    installation: str
    name: str
    registry: TypeRegistry
    nodes: tuple[str, ...]
    residents: frozenset[str] = frozenset()

    async def prepare(self, node_types: Sequence[str]) -> None:
        if not set(node_types).issubset(self.nodes) or not self.account.matches_session(
            self.session
        ):
            raise ValueError("Choose shared compute again")

    async def invoke(
        self, invocation: Invocation, on_event: OnInvocationEvent | None = None
    ) -> InvocationResult:
        # UUIDv7 on Python 3.12: replace the timestamp and version, keeping
        # UUIDv4's random tail and RFC variant. All retries use this same key.
        call = UUID(f"{time.time_ns() // 1_000_000:012x}7{uuid4().hex[13:]}")
        request = partial(
            self.account.compute_request,
            self.session,
            self.enrollment,
            share=self.share,
            call=call,
        )
        try:
            schema = invocation.effective_schema
            if _loader_kind(schema, self.residents):
                # Only the consumer sends a request. Its owner creates and consumes
                # the resident value in one operation, without exporting a handle.
                asset = invocation.inputs[schema.inputs[0].id].resolve()
                output = schema.outputs[0]
                kind = output.type.runtime_type_id()
                if not isinstance(asset, AssetRef) or not kind:
                    raise ValueError("Select an exact model digest")
                selection = _ModelSelection(
                    invocation.node_type,
                    _schema_hash(schema, self.registry, self.residents),
                    asset.digest,
                )
                return InvocationResult(
                    outputs={
                        output.id: Value(kind, asset.digest, ValueMeta(), PyObjPayload(selection))
                    }
                )
            document = {
                "installation": self.installation,
                "node": invocation.node_type,
                "schemaHash": _schema_hash(schema, self.registry, self.residents),
                "inputs": _encode(invocation.inputs),
            }
            try:
                # A lost POST may already have dispatched. Only read its original key.
                with suppress(AccountResponseLost):
                    await asyncio.to_thread(request, document=document)
                async with asyncio.timeout(300):
                    while True:
                        await asyncio.sleep(0.3)
                        try:
                            result = await asyncio.to_thread(request)
                        except AccountResponseLost:
                            result = await asyncio.to_thread(request)
                        if not result.get("pending"):
                            break
                outputs = _decode(self.registry, schema, result["outputs"], outputs=True)
                return InvocationResult(outputs=outputs)
            finally:
                with suppress(AccountError, OSError):
                    await asyncio.to_thread(request, acknowledge=True)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            return InvocationResult(
                error=NodeError(
                    invocation.node_id, invocation.node_type, f"Shared compute unavailable: {exc}"
                )
            )

    def bind(
        self,
        runtime: ExecutionRuntime,
        graph: Graph,
        hints: Mapping[str, str],
        targets: Sequence[str],
    ) -> ExecutionRuntime:
        borrowed: set[str] = set()
        local: set[str] = set()
        residents = _resident_types(runtime, self.registry)
        for path, item in placement_nodes(graph).items():
            if not isinstance(item, GraphNode):
                continue
            base = (runtime.schemas or {}).get(item.node_type)
            if base is None:
                raise ValueError("Unknown shared compute node")
            schema = elaborate(base, item.inputs, item.output_members, item.slot_variants)
            if path in targets and _loader_kind(schema, residents):
                raise ValueError("Run the model consumer, not the loader alone")
            if _local_output(schema):
                if any(port.type.runtime_type_id() in residents for port in schema.inputs):
                    raise ValueError("Resident models cannot be saved locally")
                if resolve_hierarchical_placement(hints, path) not in (None, "local", self.name):
                    raise ValueError("Save outputs on this machine")
                local.add(item.node_type)
                continue
            if (
                resolve_hierarchical_placement(hints, path) != self.name
                or item.node_type not in self.nodes
            ):
                raise ValueError("Choose one shared worker for all compute nodes")
            _schema_hash(schema, self.registry, residents)
            borrowed.add(item.node_type)
        if not borrowed:
            raise ValueError("No shared compute selected")

        async def plan(
            node_id: str,
            kind: str,
            schema: NodeSchema,
            inputs: Mapping[str, Value],
            run_id: str,
            attention: AttentionPolicyConfig | None,
        ) -> ExecutionSelection | None:
            if kind in borrowed:
                return ExecutionSelection(self.name, str(self.share), worker=self.name)
            if kind not in local or not _local_output(schema):
                raise ValueError("Unapproved compute node")
            if runtime.plan_execution:
                selected = await runtime.plan_execution(
                    node_id, kind, schema, inputs, run_id, attention
                )
                if selected and (selected.provider or selected.worker not in (None, "local")):
                    raise ValueError("Save outputs on this machine")
                return selected
            return None

        return replace(
            runtime,
            worker=RoutingWorker(
                {
                    **dict.fromkeys(borrowed, replace(self, residents=residents)),
                    **dict.fromkeys(local, runtime.worker),
                }
            ),
            plan_execution=plan,
            shared_compute=True,
            resolve_providers=None,
            preflight_provider_assets=None,
            remote_model_needs=None,
            resident_topology=None,
            resident_results=False,
        )


async def shared_workers(account: AccountSession, engine: Engine) -> tuple[WorkerInfo, ...]:
    if not account.state_path.is_file():
        return ()
    try:
        identity = await asyncio.to_thread(account.authenticated_identity, "machines:manage")
        if not identity:
            return ()
        session, _ = identity
        directory = await asyncio.to_thread(account.homes)
        if not account.matches_session(session):
            return ()
        workers: list[WorkerInfo] = []
        runtime = engine.pin_execution()
        schemas = runtime.schemas or {}
        residents = _resident_types(runtime, engine.registry)
        sinks = tuple(kind for kind, schema in schemas.items() if _local_output(schema))
        for row in cast("list[dict[str, Any]]", directory.get("workers", [])):
            grant = UUID(row["share"])
            name = f"Shared: {row['owner']} / {row['name']} / {row['label']} ({grant.hex[-16:]})"
            worker = BorrowedWorker(
                account,
                session,
                UUID(row["home"]),
                grant,
                row["installation"],
                name,
                engine.registry,
                tuple(row["compute"]),
            )
            loaders = tuple(
                kind
                for kind in worker.nodes
                if kind in schemas and _loader_kind(schemas[kind], residents)
            )
            workers.append(
                WorkerInfo(
                    name,
                    "connected",
                    worker.nodes + sinks,
                    bind=worker.bind,
                    borrowed_model_loaders=loaders,
                )
            )
        return tuple(workers)
    except (ValueError, OSError, TypeError, KeyError):
        return ()
