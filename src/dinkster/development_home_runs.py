"""Explicit loopback experiment: outbound Home requests, no production enable switch."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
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
from dinkster_server.home_runs import JOB_PATH, PROJECT_RUNS, DevelopmentHomeRunGate
from dinkster_store.http_endpoints import EndpointError
from dinkster_supervisor.environment_state import read_current, read_environment_identity
from dinkster_supervisor.environment_stores import installation_id
from dinkster_supervisor.home import Home
from dinkster_supervisor.home_context import resolve_installation_root
from dinkster_supervisor.supervisor import PROTOCOL_VERSION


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


@dataclass(frozen=True)
class Submission:
    operation: str
    grant: str
    project: str
    scope: str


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
        self.operations: dict[tuple[str, str], Submission] = {}
        if home.target is None:
            raise ValueError("Select a managed installation before enabling Home runs")
        self.target = home.target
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

    def principal(self, subject: str, capability: str) -> Principal:
        if (
            subject != self.record["subject"]
            or not self.home.remote_access.permits(self.record["revision"])
            or self.home.link.state != "ready"
            or self.home.link.base_url != self.engine
            or any(
                "control-engine" not in policy.permissions_for(self.identity, subject)
                for policy in (self.home_policy, self.engine_policy)
            )
        ):
            raise EndpointError(403, "home-access-ended", "Home or engine permission ended")
        person = load_authenticator(self.home_grants).principal(subject)
        engine = load_authenticator(self.engine_grants).principal(subject)
        if person is None or engine is None or person.kind != "human" or engine.kind != "human":
            raise EndpointError(403, "home-project-denied", "Project access is not allowed")
        scopes = person.scopes_for(capability) & engine.scopes_for(capability)
        scopes &= person.scopes_for("jobs:submit") & engine.scopes_for("jobs:submit")
        grants = {
            scope: frozenset({capability}) for scope in scopes if scope.startswith("project:")
        }
        if not grants:
            raise EndpointError(403, "home-project-denied", "Project access is not allowed")
        return replace(person, issuer=self.identity, grants=grants)

    def project_scope(self, principal: Principal, project: str) -> str:
        try:
            selected = self.library.call("projects.get", id=project)["project"]
        except LibraryError as error:
            raise EndpointError(403, "home-project-ended", "Project is unavailable") from error
        if not isinstance(selected, dict) or selected.get("deleted"):
            raise EndpointError(403, "home-project-ended", "Project is unavailable")
        scope = "project:" + str(selected["uid"])
        if scope not in principal.grants:
            raise EndpointError(403, "home-project-denied", "Project execution is not allowed")
        return scope

    def headers(self, principal: Principal, method: str, path: str) -> dict[str, str]:
        record = {field.name: getattr(principal, field.name) for field in fields(principal)}
        record["grants"] = {key: sorted(value) for key, value in principal.grants.items()}
        caller = sign_caller(self.key, record, method=method, target=path, local_to_machine=False)
        return {CALLER_HEADER: caller, **self.home.run_headers()}

    async def read(
        self, subject: str, grant: str, path: str, cursor: str = ""
    ) -> dict[str, object]:
        inventory = await self.check_installation()
        job = JOB_PATH.fullmatch(path)
        capability = "jobs:read" if job else "assets:read"
        principal = self.principal(subject, capability)
        if path == "/supervisor/status":
            # The picker compares roots for equality. Never transmit manager paths.
            return {
                "protocol": PROTOCOL_VERSION,
                "role": "home",
                "state": "ready",
                "homeId": self.home.home_id,
                "open": {
                    "root": self.gate.destination["environmentId"],
                    "engine": self.target.engine,
                },
                "installations": len(inventory),
            }
        if path == "/api/projects":
            items: list[dict[str, object]] = []
            size = 0
            while True:
                page = self.library.call("projects.list", cursor=cursor, limit=100)
                for item in cast("list[dict[str, object]]", page["items"]):
                    if not item["deleted"] and "project:" + str(item["uid"]) in principal.grants:
                        row = {
                            key: item[key]
                            for key in ("id", "uid", "name", "created", "revision", "deleted")
                        }
                        # Stay inside the mailbox body limit. Never reveal a hidden ID as a cursor.
                        size += len(json.dumps(row)) + 2
                        if size > 9800:
                            if not items:
                                raise EndpointError(
                                    413, "project-too-large", "Project name too large"
                                )
                            return {"items": items, "cursor": items[-1]["id"]}
                        items.append(row)
                if page["cursor"] is None:
                    return {"items": items, "cursor": None}
                cursor = str(page["cursor"])
        submission = None
        if job:
            submission = self.operations.get((job[1], job[2]))
            if (
                submission is None
                or submission.grant != grant
                or self.project_scope(principal, submission.project) != submission.scope
            ):
                raise EndpointError(404, "unknown-job", "No such job")
            principal = replace(principal, grants={submission.scope: frozenset({capability})})
        elif path != "/api/environment":
            raise EndpointError(404, "unknown-read", "No such Home read")
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=5), trust_env=False
        ) as client:
            async with client.get(
                self.engine + path,
                headers=self.headers(principal, "GET", path),
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    raise EndpointError(404 if job else 403, "home-read-denied", "Read unavailable")
                result = cast("dict[str, object]", await response.json())
        await self.check_installation()
        current = self.principal(subject, capability)
        if job and submission:
            if (
                self.project_scope(current, submission.project) != submission.scope
                or result.get("scope") != submission.scope
                or result.get("clientId") != job[1]
                or result.get("jobId") != job[2]
                or result.get("submittedBy") != {"principalId": subject, "kind": "human"}
            ):
                raise EndpointError(404, "unknown-job", "No such job")
            return result
        if result.get("runDestination") != self.gate.destination:
            raise EndpointError(409, "destination-changed", "Choose the installation again.")
        return {"runDestination": result["runDestination"], "environment": result["environment"]}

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
        submission = self.operations.get((client, request_id))
        if submission is None:
            raise EndpointError(403, "home-request-required", "No authenticated Home request")
        proof = await self.identity_request("/operations/" + submission.operation + "/check")
        if proof != {
            "subject": subject,
            "grant": submission.grant,
            "clientId": client,
            "jobId": request_id,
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
        if self.project_scope(self.principal(subject, "jobs:submit"), project) != scope:
            raise EndpointError(403, "home-project-changed", "Project identity changed")

    async def step(self) -> bool:
        message = await self.identity_request("/next")
        if not message:
            return False
        operation, subject, grant = (
            str(message.pop(key)) for key in ("operation", "subject", "grant")
        )
        try:
            if "read" in message:
                status, result = (
                    200,
                    await self.read(
                        subject, grant, str(message["read"]), str(message.get("cursor", ""))
                    ),
                )
            else:
                status, result = await self.submit(operation, subject, grant, message)
        except EndpointError as error:
            status, result = error.status, {"error": error.code}
        await self.identity_request(
            "/operations/" + operation + "/reply", {"status": status, "body": result}
        )
        return True

    async def submit(
        self, operation: str, subject: str, grant: str, message: dict[str, object]
    ) -> tuple[int, dict[str, object]]:
        await self.check_installation()
        project = str(message["project"])
        principal = self.principal(subject, "jobs:submit")
        scope = self.project_scope(principal, project)
        destination = self.gate.destination
        if (
            message.get("destination") != destination
            or message.get("expectedEnvironmentId") != destination["environmentId"]
            or message.get("expectedProjectUid") != scope.removeprefix("project:")
        ):
            raise EndpointError(409, "destination-changed", "Choose the run destination again.")
        key = str(message["clientId"]), str(message["jobId"])
        if key in self.operations:
            raise EndpointError(409, "request-conflict", "Look up the existing job.")
        if len(self.operations) >= 1024:
            raise EndpointError(429, "home-session-full", "Reconnect the development Home.")
        self.operations[key] = Submission(operation, grant, project, scope)
        principal = replace(principal, grants={scope: frozenset({"jobs:submit"})})
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=10), trust_env=False
        ) as client:
            async with client.post(
                self.engine + PROJECT_RUNS,
                headers=self.headers(principal, "POST", PROJECT_RUNS),
                json={**message, "scope": scope},
                allow_redirects=False,
            ) as response:
                if response.status != 202:
                    self.operations.pop(key, None)
                if response.status in {404, 405}:
                    raise EndpointError(409, "destination-changed", "Guarded runs unavailable")
                result = cast("dict[str, object]", await response.json())
                if result.get("duplicate"):
                    self.operations.pop(key, None)
                    raise EndpointError(409, "request-conflict", "Look up the existing job.")
                return response.status, result

    async def maintain(self) -> None:
        while True:
            try:
                await self.step()
            except (aiohttp.ClientError, TimeoutError, EndpointError, OSError, ValueError):
                pass
            await asyncio.sleep(0.1)
