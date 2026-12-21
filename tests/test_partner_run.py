"""Partner consent cannot keep cancelled queue work or shutdown alive."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from uuid import uuid4

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode
from dinkster_schema import Node, NodeSchema, Output, TypeExpr, build_node_types, build_schemas
from dinkster_server.queue import Job, JobQueue
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker

from dinkster.partner_run import PartnerRuns
from dinkster.services import Services
from tests.async_scenarios import run_scenario


@pytest.mark.parametrize("action", ["cancel", "shutdown"])
@pytest.mark.parametrize("delivery", ["abandoned", "late", "cancel-return"])
def test_queue_cancellation_drains_consent_without_dispatch(action: str, delivery: str) -> None:
    async def scenario() -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        stopped = asyncio.Event()
        dispatched: list[str] = []
        revoked: set[str] = set()
        handoffs: list[asyncio.Task[object]] = []
        pass_id = str(uuid4())

        class PartnerNode(Node):
            @classmethod
            def define_schema(cls) -> NodeSchema:
                return NodeSchema(
                    "dinkster.remote.seedance.asset_group",
                    body=(Output("group", TypeExpr.concrete("STRING")),),
                )

            @classmethod
            async def execute(cls) -> dict[str, object]:
                dispatched.append("partner")
                return {"group": "must not run"}

        async def end_pass(request: web.Request) -> web.Response:
            assert request.headers["Authorization"] == "Bearer synthetic-renewal"
            revoked.add(request.match_info["pass_id"])
            return web.Response(status=204)

        async def receive_grant(
            binding: Mapping[str, str], calls: Sequence[Mapping[str, object]]
        ) -> tuple[Mapping[str, object], Mapping[str, object]]:
            assert binding["run_id"] and len(calls) == 1
            task = asyncio.current_task()
            assert task is not None
            handoffs.append(task)
            entered.set()
            try:
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    if delivery != "cancel-return":
                        raise
                if delivery == "abandoned":
                    raise asyncio.CancelledError
                return {
                    "id": pass_id,
                    "access_token": "synthetic-access",
                    "renewal_token": "synthetic-renewal",
                }, {}
            finally:
                stopped.set()

        identity = web.Application()
        identity.router.add_delete("/v1/run-passes/{pass_id}", end_pass)
        async with TestServer(identity) as server:
            base = str(server.make_url("")).rstrip("/")
            manager = PartnerRuns(Services("test", base, base, base, "gateway"), receive_grant)
            registry = TypeRegistry()
            register_core_types(registry)
            engine = Engine(
                schemas=build_schemas([PartnerNode]),
                registry=registry,
                worker=InProcessWorker(build_node_types([PartnerNode]), registry),
                cache=MemoryLRUCache(),
            )

            async def prepare(job: Job) -> None:
                await manager.prepare_run(job, {"issuer": base, "id": str(uuid4())})

            queue = JobQueue(engine, prepare_job=prepare, finish_run=manager.finish_run)
            queue.start()
            job = queue.submit(
                "client",
                "pending",
                Graph({"group": GraphNode(PartnerNode.define_schema().node_type)}),
                ["group"],
            )
            closing: asyncio.Task[None] | None = None
            try:
                await asyncio.wait_for(entered.wait(), 10)
                assert job.task is not None
                if action == "cancel":
                    queue.cancel("client", "pending")
                    completion = job.task
                else:
                    closing = asyncio.create_task(queue.close())
                    completion = closing
                if delivery == "late":
                    # Queue shutdown must enter cancellation before consent returns.
                    await asyncio.sleep(0)
                    release.set()
                done, _ = await asyncio.wait({completion}, timeout=20)
                assert done, "cancelled consent blocked queue cancellation or shutdown"
                assert job.state == "cancelled"
                assert stopped.is_set()
                assert dispatched == []
                assert revoked == (set() if delivery == "abandoned" else {pass_id})
                assert all(task.done() for task in handoffs)
            finally:
                # Release the broken implementation too, so a failed regression cannot hang pytest.
                release.set()
                await queue.close()
                if closing is not None:
                    await closing

    run_scenario(scenario())
