"""Private development submissions retain run identity and recheck live authority."""

import asyncio
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_assets import AssetVault, LibraryStore
from dinkster_graph import Graph, GraphNode, TypedLiteral, graph_to_wire
from dinkster_library import LibraryClient
from dinkster_security.forwarding import CALLER_HEADER, sign_caller
from dinkster_server import STATE_KEY, HistoryStore, Principal, create_app
from dinkster_server.home_runs import DevelopmentHomeRunGate
from dinkster_server.library import ServerLibrary
from dinkster_server.projects import add_project_routes
from dinkster_store.http_endpoints import EndpointError
from dinkster_values import CORE_FLOAT

from tests.async_scenarios import run_scenario
from tests.test_history import SCHEMAS, make_engine


def test_local_model_requires_exact_host_approval_and_live_authority() -> None:
    async def scenario() -> None:
        check = AsyncMock()
        gate = DevelopmentHomeRunGate(b"", check, local_model_node="test.classify")
        principal = Principal("alice", {"project:p": frozenset({"jobs:submit"})})
        args = (principal, "home", "request", "private", "project:p")
        node = GraphNode("test.classify")
        graph = Graph(nodes={"model": node})
        with pytest.raises(EndpointError):
            await DevelopmentHomeRunGate(b"", check).admit(*args, graph, ["model"])
        for changed, targets in (
            (Graph(nodes={"model": GraphNode("test.classify", {"path": "other"})}), ["model"]),
            (Graph(nodes={"model": node, "extra": node}), ["model"]),
            (graph, ["other"]),
        ):
            with pytest.raises(EndpointError):
                await gate.admit(*args, changed, targets)
        check.assert_not_awaited()
        await gate.admit(*args, graph, ["model"])
        check.assert_awaited_once_with(
            "alice", "home", "request", "private", "project:p", graph, ["model"]
        )

    run_scenario(scenario())


def test_private_home_run_replay_restart_and_dispatch_revocation(tmp_path: Path) -> None:
    async def scenario() -> None:
        key = Ed25519PrivateKey.generate()
        allowed = True
        preparing, release = asyncio.Event(), asyncio.Event()
        release.set()

        async def check(
            subject: str,
            client: str,
            request_id: str,
            project: str,
            scope: str,
            graph: Graph,
            targets: Sequence[str],
        ) -> None:
            if subject != "alice" or not allowed:
                raise EndpointError(403, "home-access-ended", "Permission ended")

        async def prepare(project: str) -> None:
            preparing.set()
            await release.wait()

        gate = DevelopmentHomeRunGate(key.public_key().public_bytes_raw(), check)
        with LibraryClient(tmp_path / "library") as helper:
            helper.call("references.engine.attach", engine="41" * 16)
            project = helper.call("projects.register", id="private")["project"]
            other = helper.call("projects.register", id="other")["project"]
            assert isinstance(project, dict) and isinstance(other, dict)
            scope = "project:" + project["uid"]
            other_scope = "project:" + other["uid"]
            principal = Principal(
                "alice",
                {scope: frozenset({"jobs:submit"}), other_scope: frozenset({"jobs:submit"})},
            )
            record = {field.name: getattr(principal, field.name) for field in fields(principal)}
            record["grants"] = {name: sorted(grants) for name, grants in principal.grants.items()}

            def headers(subject: str = "alice") -> dict[str, str]:
                return {
                    CALLER_HEADER: sign_caller(
                        key,
                        {**record, "principal_id": subject},
                        method="POST",
                        target="/api/jobs",
                        local_to_machine=False,
                    )
                }

            def body(value: float = -4.75) -> dict[str, object]:
                graph = Graph(
                    nodes={"whole": GraphNode("$toInt", {"value": TypedLiteral(CORE_FLOAT, value)})}
                )
                return {
                    "clientId": "home",
                    "jobId": "request-one",
                    "project": "private",
                    "scope": scope,
                    "graph": graph_to_wire(graph),
                    "targets": ["whole"],
                }

            def application():
                history = HistoryStore(helper, accepted_path=tmp_path / "accepted.sqlite")
                app = create_app(
                    make_engine,
                    SCHEMAS,
                    history=history,
                    runtime_offline=True,
                    secret_execution_available=False,
                    development_home_runs=gate,
                    library=ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(helper)),
                    prepare_project_run=prepare,
                )
                add_project_routes(app, helper, engine_version="development")
                return app, history

            app, history = application()
            async with TestClient(TestServer(app)) as client:
                assert (await client.post("/api/jobs", json=body())).status == 403
                assert (
                    await client.post("/api/jobs", headers=headers("bob"), json=body())
                ).status == 403
                assert (await client.get("/api/projects", headers=headers())).status == 403
                other_graph = Graph(nodes={"whole": GraphNode("test.echo", {"text": "blocked"})})
                response = await client.post(
                    "/api/jobs",
                    headers=headers(),
                    json={**body(), "graph": graph_to_wire(other_graph)},
                )
                assert response.status == 403
                assert (await response.json())["error"] == "home-free-only"
                response = await client.post(
                    "/api/jobs",
                    headers=headers(),
                    json={**body(), "scope": other_scope},
                )
                assert response.status == 403
                response = await client.post("/api/jobs", headers=headers(), json=body())
                assert response.status == 202, await response.text()
                run_id = (await response.json())["runId"]
                async with asyncio.timeout(10):
                    while True:
                        response = await client.post("/api/jobs", headers=headers(), json=body())
                        result = await response.json()
                        assert response.status == 202, result
                        assert result["state"] not in {"failed", "interrupted", "cancelled"}, result
                        if result["state"] == "completed":
                            break
                        await asyncio.sleep(0.01)
                assert result["runId"] == run_id and result["duplicate"]
                job = app[STATE_KEY].queue.get("home", "request-one")
                assert job is not None and job.result is not None
                assert job.result.outputs["whole"]["result"].resolve() == -4
                assert len(history.query(scope)) == 1
                assert (
                    await client.post("/api/jobs", headers=headers(), json=body(8.25))
                ).status == 409
                assert (
                    await client.post(
                        "/api/jobs",
                        headers=headers(),
                        json={**body(), "project": "other", "scope": other_scope},
                    )
                ).status == 409

                # Permission disappears after admission while preparation is blocked.
                preparing.clear()
                release.clear()
                response = await client.post(
                    "/api/jobs", headers=headers(), json={**body(), "jobId": "revoked"}
                )
                assert response.status == 202
                await preparing.wait()
                allowed = False
                release.set()
                async with asyncio.timeout(10):
                    while len(history.query(scope)) < 2:
                        await asyncio.sleep(0.01)
                blocked = app[STATE_KEY].queue.get("home", "revoked")
                assert blocked is not None and blocked.state == "failed" and blocked.result is None
                assert (
                    await client.post("/api/jobs", headers=headers(), json=body())
                ).status == 403

            allowed = True
            app, history = application()
            async with TestClient(TestServer(app)) as client:
                response = await client.post("/api/jobs", headers=headers(), json=body())
                result = await response.json()
                assert response.status == 202, result
                assert (
                    result["runId"] == run_id
                    and result["state"] == "completed"
                    and result["duplicate"]
                )
                assert app[STATE_KEY].queue.get("home", "request-one") is None
                assert history.delete(scope, run_id)
                response = await client.post("/api/jobs", headers=headers(), json=body())
                result = await response.json()
                assert result == {
                    "runId": run_id,
                    "jobRef": run_id,
                    "state": "not-retained",
                    "duplicate": True,
                }
                assert app[STATE_KEY].queue.get("home", "request-one") is None

    run_scenario(scenario())
