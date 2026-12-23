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
from dinkster_library import LibraryClient
from dinkster_security.forwarding import CALLER_HEADER, sign_caller
from dinkster_security.machine_access import MachineAccessPolicy
from dinkster_server.auth import Principal, load_authenticator
from dinkster_server.home_runs import DevelopmentHomeRunGate
from dinkster_store.http_endpoints import EndpointError
from dinkster_supervisor.home import Home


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
        self.gate = DevelopmentHomeRunGate(
            self.key.public_key().public_bytes_raw(), self.check, local_model_node
        )

    def principal(self, subject: str, project: str, *, engine: bool) -> Principal:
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
        selected = self.library.call("projects.get", id=project)["project"]
        if not isinstance(selected, dict) or selected.get("deleted"):
            raise EndpointError(403, "home-project-ended", "Project is unavailable")
        scope = "project:" + str(selected["uid"])
        person = load_authenticator(grants).principal(subject)
        if person is None or person.kind != "human" or not person.allows_in(scope, "jobs:submit"):
            raise EndpointError(403, "home-project-denied", "Project execution is not allowed")
        return replace(person, issuer=self.identity, grants={scope: frozenset({"jobs:submit"})})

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
            "graph": graph_to_wire(graph),
            "targets": list(targets),
        }:
            raise EndpointError(403, "home-request-mismatch", "Request identity changed")
        # Re-read both local policies after the network await. No captured grants
        # or previous presence response can authorize dispatch.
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
        # The mailbox offers one live request at a time. Do not retain expired
        # deliveries as apparent authority for queued work.
        self.operations = {request_id: operation}
        try:
            principal = self.principal(subject, project, engine=False)
            scope = next(iter(principal.grants))
            record = {field.name: getattr(principal, field.name) for field in fields(principal)}
            record["grants"] = {scope: ["jobs:submit"]}
            caller = sign_caller(
                self.key, record, method="POST", target="/api/jobs", local_to_machine=False
            )
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=10), trust_env=False
            ) as client:
                async with client.post(
                    self.engine + "/api/jobs",
                    headers={CALLER_HEADER: caller},
                    json={
                        "clientId": self.record["id"],
                        "jobId": request_id,
                        "project": project,
                        "scope": scope,
                        "graph": message["graph"],
                        "targets": message["targets"],
                    },
                    allow_redirects=False,
                ) as response:
                    status = response.status
                    result = cast("dict[str, object]", await response.json())
        except EndpointError as error:
            response = error.response()
            status, result = response.status, {"error": "home-access-ended"}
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
