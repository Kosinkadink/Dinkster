"""Partner consent cannot keep cancelled queue work or shutdown alive."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from dinkster_assets import digest_bytes
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode
from dinkster_protocol import Invocation
from dinkster_schema import Node, NodeSchema, Output, TypeExpr, build_node_types, build_schemas
from dinkster_server.queue import Job, JobQueue
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker

from dinkster.account import AccountError
from dinkster.partner_operations import BoundPartnerOperation
from dinkster.partner_run import PartnerRuns, _PartnerRun
from dinkster.services import Services
from tests.async_scenarios import run_scenario


def test_partner_media_is_private_and_reads_only_owned_verified_bytes() -> None:
    async def scenario() -> None:
        job_id = str(uuid4())
        content = b"owned-media"
        digest = digest_bytes(content)
        downloads: list[str] = []

        async def download(request: web.Request) -> web.Response:
            assert "Authorization" not in request.headers and "Cookie" not in request.headers
            assert request.query["signature"] == "private-canary"
            downloads.append(request.path)
            return web.Response(body=content)

        app = web.Application()
        app.router.add_get("/v1/downloads/{job}/{output}", download)
        async with TestServer(app) as server:
            base = str(server.make_url("")).rstrip("/")
            descriptor = {
                "digest": digest,
                "size": len(content),
                "mediaType": "image/png",
                "downloadUrl": f"{base}/v1/downloads/{job_id}/images.0?signature=private-canary",
                "expiresAt": "private-expiry",
                "signature": "private-canary",
                "extra": {"url": "private-canary"},
                "width": 7,
            }

            async def gateway_request(*args: object, **kwargs: object) -> object:
                return {
                    "job": {
                        "jobId": job_id,
                        "previews": [descriptor],
                        "outputs": {"nested": [{"image": descriptor}]},
                    }
                }

            run = cast(
                _PartnerRun,
                SimpleNamespace(
                    run_id=str(uuid4()),
                    services=Services("test", base, base, base, "gateway"),
                    require_live=lambda: None,
                    gateway_request=gateway_request,
                    _manifest={"steps": [{"id": "step", "schema_signature": "schema"}]},
                ),
            )
            schema = NodeSchema("dinkster.remote.image")
            invocation = Invocation("invocation", "image", schema.node_type, {}, schema)
            operation = BoundPartnerOperation(run, invocation, "step")
            request = {
                "gateway": base,
                "submission": {
                    "nodeType": schema.node_type,
                    "schemaVersion": schema.version,
                    "schemaSignature": "schema",
                    "inputs": {},
                    "routing": {"mode": "pooled"},
                    "resultDelivery": "client",
                },
            }
            reply, _ = await operation("submit", request)
            safe = {"digest": digest, "size": len(content), "mediaType": "image/png", "width": 7}
            assert reply == {
                "job": {
                    "jobId": job_id,
                    "previews": [safe],
                    "outputs": {"nested": [{"image": safe}]},
                }
            }
            assert "private-canary" not in json.dumps(reply)
            read = {"gateway": base, "digest": digest, "offset": 2}
            metadata, data = await operation("read", read)
            assert metadata == {"size": len(content)} and data == content[2:]
            with pytest.raises(AccountError, match="no owned"):
                await operation("read", {**read, "digest": digest_bytes(b"other-invocation")})
            with pytest.raises(AccountError, match="offset"):
                await operation("read", {**read, "offset": len(content) + 1})
            assert len(downloads) == 1
            for changes in (
                {"downloadUrl": f"{base}/v1/downloads/{uuid4()}/images.0"},
                {"downloadUrl": f"{base}/v1/downloads/{job_id}/%2e%2e"},
                {"downloadUrl": "https://other.example/private"},
                {"digest": "invalid"},
                {"size": True},
                {"size": -1},
                {"size": len(content) + 1},
            ):
                previous = dict(descriptor)
                descriptor.update(changes)
                with pytest.raises(AccountError):
                    await operation("poll", {"gateway": base, "jobId": job_id})
                descriptor.clear()
                descriptor.update(previous)
            descriptor["digest"] = digest_bytes(b"wrong-content")
            await operation("poll", {"gateway": base, "jobId": job_id})
            with pytest.raises(AccountError, match="does not match"):
                await operation("read", {**read, "digest": descriptor["digest"]})

    run_scenario(scenario())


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
