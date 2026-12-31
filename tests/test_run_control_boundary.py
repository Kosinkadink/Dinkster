"""Live run control uses the same graph and admission across worker conversations."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from dinkster_assets import AssetRef, AssetVault, digest_bytes
from dinkster_assets.declared import produced_output_scratch
from dinkster_caches import BudgetedDiskCAS, MemoryLRUCache
from dinkster_engine import Engine, ExecutionError
from dinkster_graph import Graph, GraphNode, Link
from dinkster_memory import GovernorReservationService, MemoryGovernor, ReservationRequest
from dinkster_protocol import Invocation
from dinkster_schema import (
    Node,
    NodeSchema,
    Output,
    RunExecutionContext,
    TypeExpr,
    build_schemas,
    report_progress,
)
from dinkster_values import TypeRegistry, Value, ValueMeta, is_absent, register_core_types
from dinkster_workers import IsolatedWorker, RemoteWorker, current_execution_context

from tests.async_scenarios import run_scenario
from tests.test_run_control import NODES, Publisher, Waiter


class SourcePublisher(Publisher):
    @classmethod
    def define_schema(cls):
        return replace(super().define_schema(), node_type="control.source_publish")

    @classmethod
    async def execute(cls, value: int, execution_context: RunExecutionContext) -> dict[str, object]:
        vault = produced_output_scratch()
        assert vault is not None
        data = f"published-source-{value}".encode("ascii")
        digest = digest_bytes(data)
        with vault.writer(digest) as writer:
            writer.write(data)
            writer.commit()
        envelope = replace(
            execution_context.inputs["value"],
            meta=ValueMeta({"asset_refs": [AssetRef(digest, "source.bin", len(data)).to_wire()]}),
        )
        await execution_context.publish_run_value("waiter", {"value": envelope})
        return {}


class SignallingWaiter(Waiter):
    @classmethod
    def define_schema(cls):
        return replace(super().define_schema(), node_type="control.signal_wait")

    @classmethod
    async def execute(cls, execution_context: RunExecutionContext) -> Mapping[str, Value]:
        report_progress(0, 1)
        return await super().execute(execution_context)


class PartnerReader(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema("control.partner", body=(Output("value", TypeExpr.concrete("INT")),))

    @classmethod
    async def execute(cls) -> dict[str, object]:
        context = current_execution_context()
        assert context is not None and context.partner_operation is not None
        with pytest.raises(ValueError, match="Unsupported"):
            await context.partner_operation("sign", {"url": "https://invalid.example"})
        reply, data = await context.partner_operation("read", {"offset": 3}, b"")
        assert data == b"host-owned-media"
        return {"value": reply["value"]}


class PartnerPoller(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "control.poller",
            body=(Output("value", TypeExpr.concrete("INT")),),
            idempotent=False,
            io_bound=True,
        )

    @classmethod
    async def execute(cls) -> dict[str, object]:
        context = current_execution_context()
        assert context is not None and context.partner_operation is not None
        try:
            reply, _ = await context.partner_operation("poll", {"jobId": "owned"})
        except asyncio.CancelledError:
            await context.partner_operation("cancel", {"jobId": "owned"})
            raise
        return {"value": reply["value"]}


PACK_NODES = [*NODES, SourcePublisher, SignallingWaiter, PartnerReader, PartnerPoller]


@pytest.mark.parametrize(
    "withheld", [None, "poll", "cancel", "late-reply", "late-cancel", "late-poll"]
)
def test_cancelled_partner_poll_reply_preserves_the_worker_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, withheld: str | None
) -> None:
    async def scenario() -> None:
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "control"\nnamespaces = ["control"]\n'
            '[pack.entry]\nnodes = "tests.test_run_control_boundary:PACK_NODES"\n',
            encoding="ascii",
        )
        registry = TypeRegistry()
        register_core_types(registry)
        worker = IsolatedWorker(
            manifest,
            registry,
            extra_env={"PYTHONPATH": str(Path(__file__).resolve().parent.parent)},
        )
        first_poll, release_first = asyncio.Event(), asyncio.Event()
        first_reply, cancelling = asyncio.Event(), asyncio.Event()
        second_poll, release_second = asyncio.Event(), asyncio.Event()
        release_cancel = asyncio.Event()
        delayed_cancel, deliver_cancel = asyncio.Event(), asyncio.Event()
        first_id = ""
        delayed_replies = []
        from dinkster_workers import session as session_module
        from dinkster_workers.boundary import read_frame

        original_send = session_module.BoundarySession.send

        async def send(session, header, blobs, segments=()):
            if (
                withheld == "late-reply"
                and header.get("type") == "runControlResult"
                and header.get("invocationId") == first_id
            ):
                delayed_replies.append((session, header, blobs, segments))
                return
            await original_send(session, header, blobs, segments)

        async def read(reader):
            frame = await read_frame(reader)
            if (
                withheld == "late-poll"
                and frame is not None
                and frame[0].get("invocationId") == first_id
                and frame[0].get("partnerOperation") == "poll"
            ):
                first_poll.set()
                await deliver_cancel.wait()
            if (
                withheld == "late-cancel"
                and frame is not None
                and frame[0].get("partnerOperation") == "cancel"
            ):
                delayed_cancel.set()
                await deliver_cancel.wait()
            return frame

        monkeypatch.setattr(session_module.BoundarySession, "send", send)
        monkeypatch.setattr(session_module, "read_frame", read)

        async def bind(invocation: Invocation):
            nonlocal first_id
            if invocation.node_id == "first":
                first_id = invocation.invocation_id

            async def operation(name: str, document: Mapping[str, object], payload: bytes = b""):
                assert document == {"jobId": "owned"} and not payload
                if name == "cancel":
                    cancelling.set()
                    await release_cancel.wait()
                    return {"jobId": "owned", "state": "cancelled"}, b""
                assert name == "poll"
                if invocation.node_id == "first":
                    first_poll.set()
                    await release_first.wait()
                    first_reply.set()
                else:
                    second_poll.set()
                    await release_second.wait()
                return {"value": -37}, b""

            return operation

        try:
            await worker.start()
            engine = Engine(
                schemas=build_schemas(PACK_NODES),
                registry=registry,
                worker=worker,
                cache=MemoryLRUCache(),
            )
            runtime = replace(engine.pin_execution(), partner_operation=bind)
            first = asyncio.create_task(
                engine.run(
                    Graph({"first": GraphNode("control.poller")}), ["first"], execution=runtime
                )
            )
            await asyncio.wait_for(first_poll.wait(), 5)
            if withheld != "late-reply":
                first.cancel()
            else:
                # The host bounds handlers at 25s and the worker bounds replies
                # at 30s. Keep the second handler active past the first deadline.
                staggered = asyncio.Event()
                asyncio.get_running_loop().call_later(10, staggered.set)
                await staggered.wait()
            second = asyncio.create_task(
                engine.run(
                    Graph({"second": GraphNode("control.poller")}), ["second"], execution=runtime
                )
            )
            if withheld != "late-poll":
                await asyncio.wait_for(second_poll.wait(), 5)
            if withheld not in ("poll", "late-poll"):
                release_first.set()
                await asyncio.wait_for(first_reply.wait(), 5)
            if withheld in ("late-reply", "late-cancel", "late-poll"):
                if withheld == "late-cancel":
                    await asyncio.wait_for(delayed_cancel.wait(), 5)
                with pytest.raises(ExecutionError):
                    await asyncio.wait_for(first, 40)
                if withheld == "late-reply":
                    assert len(delayed_replies) == 1
                    await original_send(*delayed_replies[0])
                else:
                    deliver_cancel.set()
            release_second.set()
            result = await asyncio.wait_for(second, 5)
            assert result.outputs["second"]["value"].resolve() == -37
            if withheld in ("late-cancel", "late-poll"):
                assert not cancelling.is_set()
            if withheld == "late-poll":
                assert not first_reply.is_set()
            if withheld is None:
                await asyncio.wait_for(cancelling.wait(), 5)
                release_cancel.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(first, 5)
            elif withheld in ("poll", "cancel"):
                with pytest.raises(ExecutionError, match="cancellation is unconfirmed"):
                    await asyncio.wait_for(first, 10)
            assert worker.alive
            await worker.close()
            assert worker._proc is not None and worker._proc.returncode == 0
        finally:
            release_first.set()
            release_second.set()
            release_cancel.set()
            deliver_cancel.set()
            await worker.close()

    run_scenario(scenario())


def test_partner_operations_bind_to_the_actual_isolated_invocation(tmp_path: Path) -> None:
    async def scenario() -> None:
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "control"\nnamespaces = ["control"]\n'
            '[pack.entry]\nnodes = "tests.test_run_control_boundary:PACK_NODES"\n',
            encoding="ascii",
        )
        registry = TypeRegistry()
        register_core_types(registry)
        worker = IsolatedWorker(
            manifest,
            registry,
            extra_env={"PYTHONPATH": str(Path(__file__).resolve().parent.parent)},
        )
        seen: list[tuple[str, str]] = []

        async def bind(invocation: Invocation):
            async def operation(name: str, document: Mapping[str, object], payload: bytes = b""):
                assert name == "read" and document == {"offset": 3} and payload == b""
                seen.append((invocation.job_ref or "", invocation.node_id))
                return {"value": -37}, b"host-owned-media"

            return operation

        try:
            await worker.start()
            engine = Engine(
                schemas=build_schemas(PACK_NODES),
                registry=registry,
                worker=worker,
                cache=MemoryLRUCache(),
            )
            result = await engine.run(
                Graph({"first": GraphNode("control.partner")}),
                ["first"],
                run_id="restricted-partner-run",
                execution=replace(engine.pin_execution(), partner_operation=bind),
            )
            assert result.outputs["first"]["value"].resolve() == -37
            assert seen == [("restricted-partner-run", "first")]
        finally:
            await worker.close()

    run_scenario(scenario())


def reserve(_invocation: Invocation) -> Sequence[ReservationRequest]:
    return (ReservationRequest("ram", 1),)


@pytest.mark.parametrize(
    ("worker_kind", "use_shm"), [("isolated", False), ("isolated", True), ("remote", False)]
)
def test_control_round_trip_releases_admission_and_updates_only_its_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, worker_kind: str, use_shm: bool
) -> None:
    from test_remote import TOKEN, start_service, stop_service

    vault = AssetVault(tmp_path / "engine-vault")
    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(vault.root))

    async def scenario() -> None:
        manifest = tmp_path / "dinkster-pack.toml"
        manifest.write_text(
            '[pack]\nname = "control"\nnamespaces = ["control"]\n'
            '[pack.entry]\nnodes = "tests.test_run_control_boundary:PACK_NODES"\n'
            'reservations = "tests.test_run_control_boundary:reserve"\n',
            encoding="ascii",
        )
        root = Path(__file__).resolve().parent.parent
        registry = TypeRegistry()
        register_core_types(registry)
        reservations = GovernorReservationService(MemoryGovernor({"ram": 1}), timeout=2)
        service: asyncio.subprocess.Process | None = None
        worker: IsolatedWorker | RemoteWorker
        if worker_kind == "remote":
            service, host, port = await start_service(
                manifest,
                tmp_path,
                "--asset-vault",
                str(tmp_path / "producer"),
                "--value-store",
                str(tmp_path / "daemon-store"),
                pythonpath=(root,),
            )
            worker = RemoteWorker(
                host,
                port,
                TOKEN,
                registry,
                name="control",
                reservations=reservations,
                value_store=BudgetedDiskCAS(tmp_path / "transfer"),
            )
        else:
            worker = IsolatedWorker(
                manifest,
                registry,
                use_shm=use_shm,
                shm_threshold=1,
                reservations=reservations,
                extra_env={
                    "PYTHONPATH": str(root),
                    "DINKSTER_PACK_SCRATCH": str(tmp_path / "producer"),
                },
            )
        try:
            await worker.start()
            started = asyncio.Event()
            engine = Engine(
                schemas=build_schemas(PACK_NODES),
                worker=worker,
                cache=MemoryLRUCache(),
                registry=registry,
                max_concurrency=1,
                on_event=lambda event: started.set() if event.kind == "node_event" else None,
            )
            waiting = asyncio.create_task(
                engine.run(
                    Graph({"waiter": GraphNode("control.signal_wait")}),
                    ["waiter"],
                )
            )
            await asyncio.wait_for(started.wait(), 10)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(waiting, 10)
            for seed in (19, -43):
                result = await asyncio.wait_for(
                    engine.run(
                        Graph(
                            {
                                "waiter": GraphNode("control.wait"),
                                "publisher": GraphNode("control.publish", {"value": seed}),
                            }
                        ),
                        ["waiter", "publisher"],
                    ),
                    10,
                )
                assert result.outputs["waiter"]["value"].resolve() == seed
            result = await asyncio.wait_for(
                engine.run(
                    Graph(
                        {
                            "waiter": GraphNode("control.wait"),
                            "publisher": GraphNode("control.source_publish", {"value": 37}),
                        }
                    ),
                    ["waiter", "publisher"],
                ),
                10,
            )
            assert result.outputs["waiter"]["value"].resolve() == 37
            source_data = b"published-source-37"
            assert vault.has(digest_bytes(source_data))
            graph = Graph(
                {
                    "controller": GraphNode("control.edit"),
                    "source": GraphNode("control.pass", {"value": 45}),
                    "victim": GraphNode("control.pass", {"value": Link("controller", "value")}),
                    "muted": GraphNode("control.pass", {"value": Link("controller", "value")}),
                }
            )
            result = await asyncio.wait_for(engine.run(graph, ["victim", "muted"]), 10)
            assert result.outputs["victim"]["value"].resolve() == 45
            assert is_absent(result.outputs["muted"]["value"])
            assert graph.nodes["victim"].inputs["value"] == Link("controller", "value")
        finally:
            try:
                await worker.close()
            finally:
                if service is not None:
                    await stop_service(service)
        retained_source = vault.resolve(digest_bytes(source_data))
        assert retained_source is not None
        assert retained_source.read_bytes() == source_data

    run_scenario(scenario())
