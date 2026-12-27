"""Explicit loopback experiment: outbound Home requests, no production enable switch."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit

import aiohttp
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_graph import Graph, graph_to_wire
from dinkster_library import LibraryClient, LibraryError
from dinkster_security.forwarding import CALLER_HEADER, sign_caller
from dinkster_security.machine_access import MachineAccessPolicy
from dinkster_server.auth import Principal, load_authenticator
from dinkster_server.home_runs import PROJECT_RUNS, DevelopmentHomeRunGate
from dinkster_store.http_endpoints import EndpointError
from dinkster_supervisor.environment_state import read_current, read_environment_identity
from dinkster_supervisor.environment_stores import installation_id
from dinkster_supervisor.home import Home
from dinkster_supervisor.home_context import resolve_installation_root


def loopback_origin(value: str) -> str:
    url = urlsplit(value)
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "::1"}
        or url.username
        or url.password
        or url.query
        or url.fragment
        or url.path not in {"", "/"}
    ):
        raise ValueError("isolated Home runs require a literal loopback HTTP origin")
    return value.rstrip("/")


class DevelopmentHomeRuns:
    def __init__(
        self,
        home: Home,
        record: dict[str, str],
        *,
        engine_origin: str,
        home_policy: MachineAccessPolicy,
        engine_policy: MachineAccessPolicy,
        home_grants: Path,
        engine_grants: Path,
        library: LibraryClient,
        local_model_node: str | None = None,
    ) -> None:
        self.home = home
        self.record = dict(record)
        self.identity = loopback_origin(record["identity"])
        self.engine = loopback_origin(engine_origin)
        self.home_policy, self.engine_policy = home_policy, engine_policy
        self.home_grants, self.engine_grants = home_grants, engine_grants
        self.library = library
        self.key = Ed25519PrivateKey.generate()
        self.operations: dict[str, str] = {}
        self.target = home.target
        if self.target is None:
            raise ValueError("Select a managed installation before enabling Home runs")
        root = self.target.root
        self.installation = installation_id(root)
        environment = read_environment_identity(root)
        snapshot = read_current(root)
        if not environment or not snapshot:
            raise ValueError("Remote runs require a managed environment and snapshot")
        self.gate = DevelopmentHomeRunGate(
            self.key.public_key().public_bytes_raw(),
            self.check,
            {
                "homeId": home.home_id,
                "selection": str(home.selection_epoch),
                "principalId": record["subject"],
                "ownerId": record["subject"],
                "environmentId": environment,
                "snapshot": str(snapshot),
            },
            local_model_node,
        )

    async def check_installation(self) -> list[dict[str, object]]:
        # A retained release can still exist after its current pointer moves.
        # Neither a reused address nor a copied environment-id selects a host.
        expected = self.gate.destination
        try:
            roots = await self.home.installations()
            selected = self.home.target
            if (
                selected is not None
                and selected == self.target
                and selected.root in roots
                and self.home.home_id == expected["homeId"]
                and str(self.home.selection_epoch) == expected["selection"]
                and self.home.enrollment.status().get("enrollmentId") == self.record["id"]
                and resolve_installation_root(Path(self.installation)) == selected.root
                and installation_id(selected.root) == self.installation
                and read_environment_identity(selected.root) == expected["environmentId"]
                and str(read_current(selected.root)) == expected["snapshot"]
            ):
                inventory: list[dict[str, object]] = []
                environments: set[str] = set()
                pointers: set[str] = set()
                for root in sorted(roots):
                    pointer = installation_id(root)
                    environment = read_environment_identity(root)
                    snapshot = read_current(root)
                    if pointer in pointers or environment in environments:
                        raise ValueError("Ambiguous installation")
                    pointers.add(pointer)
                    if environment:
                        environments.add(environment)
                        if snapshot and resolve_installation_root(Path(pointer)) == root:
                            inventory.append(
                                {
                                    "environmentId": environment,
                                    "snapshot": str(snapshot),
                                    "selected": root == selected.root,
                                }
                            )
                return inventory
        except (OSError, ValueError):
            pass
        raise EndpointError(409, "destination-changed", "Choose the installation again.")

    def principal(
        self, subject: str, project: str, *, engine: bool, discovery: bool = False
    ) -> Principal:
        policy = self.engine_policy if engine else self.home_policy
        grants = self.engine_grants if engine else self.home_grants
        if (
            subject != self.record["subject"]
            or not self.home.remote_access.permits(self.record["revision"])
            or self.home.link.state != "ready"
            or self.home.link.base_url != self.engine
            or "control-engine" not in policy.permissions_for(self.identity, subject)
        ):
            raise EndpointError(403, "home-access-ended", "Home or engine permission ended")
        try:
            selected = self.library.call("projects.get", id=project)["project"]
        except LibraryError as error:
            raise EndpointError(403, "home-project-ended", "Project is unavailable") from error
        if not isinstance(selected, dict) or selected.get("deleted"):
            raise EndpointError(403, "home-project-ended", "Project is unavailable")
        scope = "project:" + str(selected["uid"])
        person = load_authenticator(grants).principal(subject)
        if person is None or person.kind != "human" or not person.allows_in(scope, "jobs:submit"):
            raise EndpointError(403, "home-project-denied", "Project execution is not allowed")
        capability = "assets:read" if discovery else "jobs:submit"
        if discovery and not person.allows_in(scope, capability):
            raise EndpointError(403, "home-project-denied", "Project discovery is not allowed")
        return replace(person, issuer=self.identity, grants={scope: frozenset({capability})})

    def headers(self, principal: Principal, method: str, path: str) -> dict[str, str]:
        record = {field.name: getattr(principal, field.name) for field in fields(principal)}
        record["grants"] = {key: sorted(value) for key, value in principal.grants.items()}
        caller = sign_caller(self.key, record, method=method, target=path, local_to_machine=False)
        return {CALLER_HEADER: caller, **self.home.run_headers()}

    async def discover(self, subject: str, project: str) -> dict[str, object]:
        await self.check_installation()
        principal = self.principal(subject, project, engine=False, discovery=True)
        scope = next(iter(principal.grants))
        if scope not in self.principal(subject, project, engine=True, discovery=True).grants:
            raise EndpointError(403, "home-project-changed", "Project identity changed")
        path = "/api/environment"
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=5), trust_env=False
        ) as client:
            async with client.get(
                self.engine + path,
                headers=self.headers(principal, "GET", path),
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    raise EndpointError(403, "home-project-denied", "Environment unavailable")
                destination = (await response.json()).get("runDestination")
        inventory = await self.check_installation()
        if destination != self.gate.destination:
            raise EndpointError(409, "destination-changed", "Choose the installation again.")
        for engine in (False, True):
            if scope not in self.principal(subject, project, engine=engine, discovery=True).grants:
                raise EndpointError(403, "home-project-changed", "Project identity changed")
        return {
            "installations": inventory,
            "project": project,
            "expectedProjectUid": scope.removeprefix("project:"),
            "expectedEnvironmentId": destination["environmentId"],
            "runDestination": destination,
        }

    async def identity_request(
        self, path: str, body: dict[str, object] | None = None
    ) -> dict[str, object]:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=5), trust_env=False
        ) as client:
            async with client.post(
                self.identity + "/development/homes/" + self.record["id"] + path,
                headers={"Authorization": "Bearer " + self.record["token"]},
                json=body,
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    raise EndpointError(403, "home-request-ended", "Identity refused the request")
                return cast("dict[str, object]", await response.json())

    async def check(
        self,
        subject: str,
        client: str,
        request_id: str,
        project: str,
        scope: str,
        graph: Graph,
        targets: Sequence[str],
    ) -> None:
        operation = self.operations.get(request_id)
        if client != self.record["id"] or operation is None:
            raise EndpointError(403, "home-request-required", "No authenticated Home request")
        proof = await self.identity_request("/operations/" + operation + "/check")
        if proof != {
            "subject": subject,
            "requestId": request_id,
            "project": project,
            "expectedProjectUid": scope.removeprefix("project:"),
            "expectedEnvironmentId": self.gate.destination["environmentId"],
            "destination": self.gate.destination,
            "graph": graph_to_wire(graph),
            "targets": list(targets),
        }:
            raise EndpointError(403, "home-request-mismatch", "Request identity changed")
        # Re-read both local policies after the network await. No captured grants
        # or previous presence response can authorize dispatch.
        await self.check_installation()
        for engine in (False, True):
            if scope not in self.principal(subject, project, engine=engine).grants:
                raise EndpointError(403, "home-project-changed", "Project identity changed")

    async def step(self) -> bool:
        message = await self.identity_request("/next")
        if not message:
            self.operations.clear()
            return False
        operation, request_id, subject, project = (
            str(message[key]) for key in ("operation", "requestId", "subject", "project")
        )
        if message.get("discovery") is True:
            try:
                facts = await self.discover(subject, project)
                status = 200
            except EndpointError as error:
                status, facts = error.status, {"error": error.code}
            await self.identity_request(
                "/operations/" + operation + "/reply", {"status": status, "body": facts}
            )
            return True
        # The mailbox offers one live request at a time. Do not retain expired
        # deliveries as apparent authority for queued work.
        self.operations = {request_id: operation}
        try:
            await self.check_installation()
            principal = self.principal(subject, project, engine=False)
            scope = next(iter(principal.grants))
            destination = self.gate.destination
            if (
                message.get("destination") != destination
                or message.get("expectedEnvironmentId") != destination["environmentId"]
                or message.get("expectedProjectUid") != scope.removeprefix("project:")
            ):
                raise EndpointError(409, "destination-changed", "Choose the run destination again.")
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=10), trust_env=False
            ) as client:
                async with client.post(
                    self.engine + PROJECT_RUNS,
                    headers=self.headers(principal, "POST", PROJECT_RUNS),
                    json={
                        "clientId": self.record["id"],
                        "jobId": request_id,
                        "project": project,
                        "expectedProjectUid": message["expectedProjectUid"],
                        "expectedEnvironmentId": message["expectedEnvironmentId"],
                        "destination": destination,
                        "scope": scope,
                        "graph": message["graph"],
                        "targets": message["targets"],
                    },
                    allow_redirects=False,
                ) as response:
                    status = response.status
                    if status in {404, 405}:
                        raise EndpointError(409, "destination-changed", "Guarded runs unavailable")
                    result = cast("dict[str, object]", await response.json())
        except EndpointError as error:
            status, result = error.status, {"error": error.code}
        if status >= 400 or result.get("state") in {
            "completed",
            "failed",
            "cancelled",
            "interrupted",
            "not-retained",
        }:
            await self.identity_request(
                "/operations/" + operation + "/reply", {"status": status, "body": result}
            )
            self.operations.pop(request_id, None)
        return True

    async def maintain(self) -> None:
        while True:
            try:
                await self.step()
            except (aiohttp.ClientError, TimeoutError, EndpointError, OSError, ValueError):
                pass
            await asyncio.sleep(0.1)
