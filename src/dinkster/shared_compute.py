"""Borrow a dedicated Home worker without moving the job or its project."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import math
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

from dinkster_engine import Engine, ExecutionRuntime, ExecutionSelection
from dinkster_graph import Graph, GraphNode, resolve_hierarchical_placement
from dinkster_graph.model import placement_nodes
from dinkster_protocol import (
    AttentionPolicyConfig,
    Invocation,
    InvocationResult,
    NodeError,
    OnInvocationEvent,
)
from dinkster_schema import NodeSchema, elaborate, schema_signature
from dinkster_server.app import ServerState, WorkerInfo
from dinkster_store.http_endpoints import EndpointError
from dinkster_store.primitives import read_text
from dinkster_values import (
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


def _schema_hash(schema: NodeSchema, registry: TypeRegistry) -> str:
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
    for port in (*schema.inputs, *schema.outputs):
        kind = port.type.runtime_type_id()
        if not kind or (
            kind not in (CORE_INT, CORE_FLOAT, CORE_BOOLEAN)
            and registry.spec(kind).encode is not encode_image_array
        ):
            raise ValueError("Shared compute requires numeric or pixel values")
    return hashlib.sha256(schema_signature(schema).encode()).hexdigest()


def _encode(values: Mapping[str, Value]) -> dict[str, object]:
    result: dict[str, object] = {}
    for name, value in values.items():
        raw = value.resolve()
        if value.type_id in (CORE_INT, CORE_FLOAT, CORE_BOOLEAN):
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
    registry: TypeRegistry, schema: NodeSchema, raw: object, *, outputs: bool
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
        elif kind and isinstance(value, str) and registry.spec(kind).encode is encode_image_array:
            data = base64.b64decode(value, validate=True)
            if not data.startswith(b"\x93NUMPY"):
                raise ValueError("Expected pixels, not a recipe or reference")
            value = decode_image_array(data)
        else:
            raise ValueError("Unsupported compute input")
        values[port.id] = registry.wrap(kind, value)
    return values


async def dispatch_compute(
    relay: DevelopmentHomeRuns,
    home: InstalledHome,
    state: ServerState,
    operation: str,
    message: dict[str, object],
) -> dict[str, object]:
    """Construct a fresh local invocation. Never deserialize job, context or worker authority."""
    try:
        work = cast("dict[str, Any]", message["compute"])
        root = home.target.root
        approval = root / "remote-compute" / str(UUID(str(message["shareId"])))
        node = str(work["node"])

        async def check() -> None:
            if await relay.mailbox(f"/operations/{operation}/check") != message:
                raise ValueError("Compute ended")
            allowed = json.loads(read_text(approval))
            if (
                not home.ready()
                or not home.enrollment.permits(relay.record)
                or node not in allowed["nodes"]
                or allowed["pin"] != work["installation"]
                or allowed["pin"]
                != installation_pin(root, relay.record, home.home_id, home.selection_epoch)
            ):
                raise ValueError("Compute selection changed")

        await check()
        engine = state.engine
        call = uuid4().hex
        placement = {call: "local"}
        graph = Graph({call: GraphNode(node)})
        state.validate_placement(graph, placement)
        runtime = state.place_execution(engine.pin_execution(), placement, graph)
        schema = elaborate((runtime.schemas or {})[node], work["inputs"].keys())
        if _schema_hash(schema, engine.registry) != work["schemaHash"]:
            raise ValueError("Compute schema changed")
        inputs = _decode(engine.registry, schema, work["inputs"], outputs=False)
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
        await runtime.worker.prepare([node])
        plan = (
            await runtime.plan_execution(call, node, schema, inputs, call, None)
            if runtime.plan_execution
            else None
        )
        if plan and (plan.worker not in (None, "local") or plan.provider):
            raise ValueError("Only this installation may execute")
        invocation = Invocation(
            call,
            call,
            node,
            inputs,
            schema,
            job_ref=call,
            extension_snapshot_digest=runtime.extension_snapshot_digest
            if runtime.extension_behavior_hash is not None
            else None,
            attention_route_token=plan.attention_route_token if plan else None,
            executor=plan.target if plan else None,
            expected_execution_identity=plan.cache_tag if plan else None,
        )
        await check()
        async with asyncio.timeout(300):
            result = await runtime.worker.invoke(invocation)
        if result.error or result.outputs is None or result.expansion or result.artifacts:
            raise ValueError("Compute failed")
        outputs = _encode(result.outputs)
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

    async def prepare(self, node_types: Sequence[str]) -> None:
        if not set(node_types).issubset(self.nodes) or not self.account.matches_session(
            self.session
        ):
            raise ValueError("Choose shared compute again")

    async def invoke(
        self, invocation: Invocation, on_event: OnInvocationEvent | None = None
    ) -> InvocationResult:
        request = partial(
            self.account.compute_request,
            self.session,
            self.enrollment,
            share=self.share,
            call=uuid4(),
        )
        try:
            schema = invocation.effective_schema
            document = {
                "installation": self.installation,
                "node": invocation.node_type,
                "schemaHash": _schema_hash(schema, self.registry),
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
        self, runtime: ExecutionRuntime, graph: Graph, hints: Mapping[str, str]
    ) -> ExecutionRuntime:
        borrowed: set[str] = set()
        local: set[str] = set()
        for path, item in placement_nodes(graph).items():
            if not isinstance(item, GraphNode):
                continue
            base = (runtime.schemas or {}).get(item.node_type)
            if base is None:
                raise ValueError("Unknown shared compute node")
            schema = elaborate(base, item.inputs, item.output_members, item.slot_variants)
            if _local_output(schema):
                if resolve_hierarchical_placement(hints, path) not in (None, "local", self.name):
                    raise ValueError("Save outputs on this machine")
                local.add(item.node_type)
                continue
            if (
                resolve_hierarchical_placement(hints, path) != self.name
                or item.node_type not in self.nodes
            ):
                raise ValueError("Choose one shared worker for all compute nodes")
            _schema_hash(schema, self.registry)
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
                {**dict.fromkeys(borrowed, self), **dict.fromkeys(local, runtime.worker)}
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
        schemas = engine.pin_execution().schemas or {}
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
            workers.append(WorkerInfo(name, "connected", worker.nodes + sinks, bind=worker.bind))
        return tuple(workers)
    except (ValueError, OSError, TypeError, KeyError):
        return ()
