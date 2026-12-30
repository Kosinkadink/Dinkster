"""Opt-in Home relay for a dedicated offline engine."""

from __future__ import annotations

import asyncio
import hmac
import json
import re
import secrets
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast
from urllib.parse import urlsplit

import aiohttp
from dinkster_assets import digest_bytes
from dinkster_graph import graph_to_wire
from dinkster_server.auth import Principal
from dinkster_server.queue import Job
from dinkster_store.http_endpoints import EndpointError

if TYPE_CHECKING:
    from dinkster_supervisor.home import Home, OpenTarget
    from dinkster_supervisor.home_enrollment import HomeEnrollment

    from .development_home_workflow import DevelopmentWorkflow

WORKFLOW_READ = "/api/selected-workflow"
SAVED_WORKFLOWS = "/api/saved-workflows"
PROJECT_RUNS = "/api/project-runs"
JOB_PATH = re.compile(
    r"/api/jobs/(?!by-ref/)([a-zA-Z0-9_:-][a-zA-Z0-9_.:-]{0,127})/([a-zA-Z0-9_:-][a-zA-Z0-9_.:-]{0,127})"
)


def loopback_origin(value: str) -> str:
    url = urlsplit(value)
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "::1"}
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or url.path not in {"", "/"}
    ):
        raise ValueError("isolated Home runs require a literal loopback HTTP origin")
    return value.rstrip("/")


def relay_origin(value: str, *, owned: bool = False) -> str:
    from .services import resolve_services

    if value == resolve_services("qa").identity_base or (
        owned and value == resolve_services().identity_base
    ):
        return value
    return loopback_origin(value)


def run_fingerprint(graph: object, targets: object) -> str:
    return digest_bytes(json.dumps([graph, targets], sort_keys=True, allow_nan=False).encode())


@dataclass(frozen=True)
class InstalledHome:
    """The engine observes the live supervisor selection through its process lock."""

    home_id: str
    selection_epoch: int
    target: OpenTarget
    enrollment: HomeEnrollment
    output_allowed: Callable[[str], str | None]

    async def installations(self) -> frozenset[Path]:
        return frozenset({self.target.root})

    def ready(self) -> bool:
        from dinkster_store.run_selection import selection_current

        return selection_current(self.home_id, str(self.selection_epoch))


@dataclass
class Submission:
    operation: str
    proof: dict[str, object]
    run_id: str | None = None


class DevelopmentHomeRuns:
    """Compose with a dedicated offline engine's authenticator and prepare_remote_run."""

    def __init__(
        self,
        home: Home | InstalledHome,
        listener: str,
        record: Mapping[str, str],
        *,
        authorize: Callable[[], Principal | None],
        authorized_installations: Callable[[], frozenset[str]],
        job_for_run: Callable[[str], Job | None],
        offline_nodes: frozenset[str],
        saved_workflows: Callable[[Mapping[str, object]], dict[str, object]] | None = None,
    ) -> None:
        if home.target is None or not (
            home.ready() if isinstance(home, InstalledHome) else home.link.state == "ready"
        ):
            raise ValueError("Choose a ready installation")
        self.home = home
        self.target = home.target
        self.epoch = home.selection_epoch
        self.listener = loopback_origin(listener)
        self.record = dict(record)
        self.identity = (
            relay_origin(record["identity"], owned=saved_workflows is not None)
            + "/homes/"
            + record["id"]
        )
        self.credential = record["token"]
        self.subject = record["subject"]
        self.authorize = authorize
        self.authorized_installations = authorized_installations
        self.handle_key = secrets.token_bytes(32)
        self.job_for_run = job_for_run
        self.offline_nodes = offline_nodes
        self.workflow: DevelopmentWorkflow | None = None
        self.saved_workflows = saved_workflows
        self.compute: Callable[[str, dict[str, object]], Awaitable[dict[str, object]]] | None = None
        self.bearer = secrets.token_hex(32)
        self.operations: dict[tuple[str, str], Submission] = {}

    def inventory(self, roots: frozenset[Path], grant: str) -> list[dict[str, object]]:
        from dinkster_supervisor.environment_state import read_current, read_environment_identity
        from dinkster_supervisor.environment_stores import installation_id, installation_name

        allowed = self.authorized_installations()
        rows: list[dict[str, object]] = []
        seen: set[str] = set()
        for root in sorted(roots):
            key = installation_id(root)
            if key not in allowed:
                continue
            if key in seen or Path(key).resolve(strict=True) != root:
                raise ValueError("Ambiguous installation")
            seen.add(key)
            environment = read_environment_identity(root)
            snapshot = read_current(root)
            if not environment or not snapshot:
                continue
            binding = json.dumps([grant, key, str(root), environment, snapshot]).encode()
            rows.append(
                {
                    "handle": hmac.digest(self.handle_key, binding, "sha256").hex(),
                    "name": installation_name(root) or "Installation",
                    "selected": root == self.target.root,
                    "environmentId": environment,
                    "snapshot": str(snapshot),
                }
            )
        return rows

    async def resolve(self, message: Mapping[str, object]) -> list[dict[str, object]]:
        grants = self.principal().grants
        grant = message.get("grant")
        if not isinstance(grant, str) or not grant:
            raise EndpointError(403, "home-access-ended", "Home access ended")
        try:
            rows = await asyncio.to_thread(self.inventory, await self.home.installations(), grant)
        except (OSError, ValueError):
            raise EndpointError(
                409, "destination-changed", "Choose the installation again"
            ) from None
        if self.principal().grants != grants:
            raise EndpointError(403, "home-project-ended", "Project access changed")
        if message.get("read") == "/supervisor/status":
            return rows
        for row in rows:
            if row["selected"] and row["handle"] == message.get("handle"):
                destination = message.get("destination")
                if destination is None or (
                    isinstance(destination, dict)
                    and destination.get("environmentId") == row["environmentId"]
                    and destination.get("snapshot") == row["snapshot"]
                ):
                    return rows
        raise EndpointError(409, "destination-changed", "Choose the installation again")

    def principal(self) -> Principal:
        person = self.authorize()
        if (
            not self.home.enrollment.permits(self.record)
            or not person
            or person.local
            or person.kind != "human"
            or person.principal_id != self.subject
            or person.authority_id != self.subject
            or person.authorization_error
            or (person.expires_at is not None and person.expires_at <= time.time())
        ):
            raise EndpointError(403, "home-access-ended", "Home access ended")
        grants = {
            scope: capabilities & {"assets:read", "jobs:submit", "jobs:read"}
            for scope, capabilities in person.grants.items()
            if scope.startswith("project:") and "assets:read" in capabilities
        }
        if not grants:
            raise EndpointError(403, "home-project-ended", "Project access ended")
        if (
            self.home.target != self.target
            or self.epoch != self.home.selection_epoch
            or not (
                self.home.ready()
                if isinstance(self.home, InstalledHome)
                else self.home.link.state == "ready"
            )
        ):
            raise EndpointError(409, "destination-changed", "Choose the installation again")
        return replace(person, grants=grants)

    async def authenticate(self, token: str) -> Principal | None:
        if secrets.compare_digest(token, self.bearer):
            try:
                return self.principal()
            except EndpointError:
                return None
        return None

    async def mailbox(
        self, path: str, body: dict[str, object] | None = None, *, media: bool = False
    ) -> dict[str, object]:
        headers = {"Authorization": "Bearer " + self.credential}
        if media:
            headers["Content-Type"] = "application/json; profile=compute"
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
            async with session.post(
                self.identity + path,
                headers=headers,
                json=body,
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    raise EndpointError(403, "home-request-ended", "Identity refused the request")
                return cast("dict[str, object]", await response.json())

    async def forward(
        self, path: str, *, body: dict[str, object] | None = None, cursor: str = ""
    ) -> dict[str, object]:
        self.principal()
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
            async with session.request(
                "GET" if body is None else "POST",
                self.listener + path,
                headers={"Authorization": "Bearer " + self.bearer},
                params={"cursor": cursor} if cursor else {},
                json=body,
                allow_redirects=False,
            ) as response:
                if response.status != (200 if body is None else 202):
                    status = (
                        409
                        if body is not None and response.status in {404, 405}
                        else response.status
                    )
                    raise EndpointError(status, "home-refused", "Home refused the request")
                result = cast("dict[str, object]", await response.json())
        self.principal()
        return result

    async def projects(self, cursor: str) -> dict[str, object]:
        rows: list[dict[str, object]] = []
        scopes = self.principal().grants.keys()
        size = 0
        while True:
            page = await self.forward("/api/projects", cursor=cursor)
            if scopes != self.principal().grants.keys():
                raise EndpointError(403, "home-project-ended", "Project access changed")
            for item in cast("list[dict[str, object]]", page["items"]):
                if (
                    item["deleted"]
                    or not item.get("uid")
                    or "project:" + str(item["uid"]) not in scopes
                ):
                    continue
                row = {k: item[k] for k in ("id", "uid", "name")}
                size += len(json.dumps(row)) + 2
                if size > 9800:
                    if not rows:
                        raise EndpointError(413, "project-too-large", "Project name too large")
                    return {"items": rows, "cursor": rows[-1]["id"]}
                rows.append(row)
            if not page.get("cursor"):
                return {"items": rows, "cursor": None}
            cursor = str(page["cursor"])

    async def read(self, message: Mapping[str, object]) -> dict[str, object]:
        path = str(message["read"])
        if path == "/supervisor/status":
            status = await self.forward(path)
            if (
                status.get("role") != "home"
                or status.get("state") != "ready"
                or status.get("homeId") != self.home.home_id
                or cast(dict[str, object], status.get("open") or {}).get("root")
                != str(self.target.root)
            ):
                raise EndpointError(409, "destination-changed", "Choose the installation again")
            rows = await self.resolve(message)
            scopes = json.dumps(sorted(self.principal().grants)).encode()
            return {k: status[k] for k in ("role", "state", "homeId", "protocol")} | {
                "readRevision": hmac.digest(self.handle_key, scopes, "sha256").hex(),
                "installations": [
                    {k: row[k] for k in ("handle", "name", "selected")} for row in rows
                ],
            }
        match = JOB_PATH.fullmatch(path)
        if not match:
            await self.resolve(message)
        if path == "/api/environment":
            project, uid = message.get("project"), message.get("expectedProjectUid")
            if (
                not isinstance(project, str)
                or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", project)
                or not isinstance(uid, str)
                or not uid
            ):
                raise EndpointError(409, "project-changed", "Choose the project again")
            scope = "project:" + uid
            if not self.principal().allows_in(scope, "jobs:submit"):
                raise EndpointError(
                    403, "home-execution-denied", "Project execution is not allowed"
                )
            result = await self.forward(path)
            destination = cast(dict[str, object], result.get("runDestination") or {})
            if (
                destination.get("homeId") != self.home.home_id
                or destination.get("selection") != str(self.epoch)
                or destination.get("principalId") != self.subject
                or destination.get("ownerId") != self.subject
            ):
                raise EndpointError(409, "destination-changed", "Choose the installation again")
            # The same caller can have grants on both sides of a delete and recreate.
            # Check the live row after the environment read, before releasing its destination.
            row = (await self.forward("/api/projects/" + project)).get("project")
            if (
                not isinstance(row, dict)
                or row.get("deleted")
                or row.get("id") != project
                or row.get("uid") != uid
            ):
                raise EndpointError(409, "project-changed", "Choose the project again")
            if not self.principal().allows_in(scope, "jobs:submit"):
                raise EndpointError(
                    403, "home-execution-denied", "Project execution is not allowed"
                )
            await self.resolve({**message, "destination": destination})
            return {"expectedProjectUid": uid, "runDestination": destination}
        if path == "/api/projects":
            if "share" in message:
                if not self.workflow or "cursor" in message:
                    raise EndpointError(403, "workflow-unavailable", "Workflow unavailable")
                offer = await self.workflow.shared_offer(message)
                return {
                    "items": [
                        {"id": offer["project"], "uid": offer["uid"], "name": offer["projectName"]}
                    ],
                    "cursor": None,
                }
            page = await self.projects(str(message.get("cursor", "")))
            await self.resolve(message)
            return page
        if match and (entry := self.operations.get((match[1], match[2]))):
            proof = entry.proof
            scope = "project:" + str(proof["expectedProjectUid"])
            if (
                proof["handle"] == message["handle"]
                and proof["grant"] == message["grant"]
                and proof.get("share") == message.get("share")
                and proof.get("subject") == message.get("subject")
                and self.principal().allows_in(scope, "jobs:read")
            ):
                _, targets = await self.check_selection(proof)
                result = await self.forward(path)
                if (
                    entry.run_id is not None
                    and result.get("runId") == entry.run_id
                    and self.principal().allows_in(scope, "jobs:read")
                    and result.get("scope") == scope
                    and result.get("submittedBy") == {"principalId": self.subject, "kind": "human"}
                    and result.get("clientId") == match[1]
                    and result.get("jobId") == match[2]
                ):
                    await self.check_selection(proof)
                    receipt = {k: result[k] for k in ("clientId", "jobId", "state")}
                    if result["state"] == "completed":
                        outputs = cast(dict, result.get("outputs", {}))
                        values = {
                            node: {
                                port: desc["value"]
                                for port, desc in outputs[node].items()
                                if "value" in desc
                                and type(desc["value"]) in (str, int, float, bool, type(None))
                            }
                            for node in targets
                            if node in outputs
                        }
                        if len(json.dumps(values, allow_nan=False)) <= 7168:
                            receipt["outputs"] = values
                    return receipt
        raise EndpointError(404, "unknown-job", "No such job")

    async def check_selection(self, proof: dict[str, object]) -> tuple[dict, list[str]]:
        workflow = self.workflow
        if not workflow:
            raise EndpointError(403, "workflow-unavailable", "Choose a saved workflow")
        saved = await workflow.authorize_run(proof)
        if self.workflow is not workflow:
            raise EndpointError(403, "workflow-unavailable", "Choose a saved workflow")
        return saved

    async def check(self, entry: Submission) -> tuple[dict, list[str]]:
        if await self.mailbox(f"/operations/{entry.operation}/check") != entry.proof:
            raise EndpointError(403, "home-request-ended", "Request changed")
        saved = await self.check_selection(entry.proof)
        if isinstance(self.home, InstalledHome) and not self.home.output_allowed(
            str(entry.proof["project"])
        ):
            raise EndpointError(403, "home-output-denied", "Project output unavailable")
        scope = "project:" + str(entry.proof["expectedProjectUid"])
        if not self.principal().allows_in(scope, "jobs:submit"):
            raise EndpointError(403, "home-project-ended", "Project access ended")
        return saved

    async def prepare_remote_run(self, run_id: str, link: Mapping[str, object] | None) -> None:
        job = self.job_for_run(run_id)
        if job is not None and link is None:
            entry = self.operations.get((job.key.client_id, job.key.job_id))
            if entry:
                proof = entry.proof
                if (
                    job.principal_id == self.subject
                    and job.project == proof["project"]
                    and job.project_uid == proof["expectedProjectUid"]
                    and job.scope == "project:" + str(job.project_uid)
                ):
                    graph, targets = await self.check(entry)
                    if run_fingerprint(graph_to_wire(job.graph), job.targets) == run_fingerprint(
                        graph, targets
                    ):
                        return
        raise EndpointError(403, "home-request-required", "No matching private Home request")

    async def submit(self, operation: str, proof: dict[str, object]) -> dict[str, object]:
        key = str(proof["clientId"]), str(proof["jobId"])
        if key in self.operations or len(self.operations) >= 1024:
            raise EndpointError(409, "request-conflict", "Look up the existing job")
        if (
            not proof.get("expectedProjectUid")
            or not proof.get("expectedEnvironmentId")
            or not proof.get("destination")
        ):
            raise EndpointError(409, "destination-changed", "Choose the installation again")
        scope = "project:" + str(proof["expectedProjectUid"])
        if not self.principal().allows_in(scope, "jobs:submit"):
            raise EndpointError(409, "destination-changed", "Choose the project again")
        body = {
            k: proof[k]
            for k in (
                "clientId",
                "jobId",
                "project",
                "expectedProjectUid",
                "expectedEnvironmentId",
                "destination",
            )
        }
        entry = self.operations[key] = Submission(operation, proof)
        try:
            body["graph"], body["targets"] = await self.check(entry)
            result = await self.forward(PROJECT_RUNS, body={**body, "scope": scope})
            if result.get("duplicate"):
                raise EndpointError(409, "request-conflict", "Look up the existing job")
            entry.run_id = str(result["runId"])
        except EndpointError:
            self.operations.pop(key, None)
            raise
        return {k: result[k] for k in ("clientId", "jobId", "state")}

    async def step(self, workflow: DevelopmentWorkflow | None = None) -> str | None:
        """Return the verified discovery grant for a separate, local owner selection."""
        if not self.compute:
            self.principal()
        message = await self.mailbox("/next")
        if not message:
            return None
        operation = str(message.pop("operation"))
        try:
            if self.saved_workflows and (
                message.get("read") not in ("/supervisor/status", SAVED_WORKFLOWS)
                or "share" in message
                or "compute" in message
            ):
                raise EndpointError(403, "home-read-only", "Home allows owner reads only")
            if "compute" in message:
                if not self.compute:
                    raise EndpointError(403, "compute-unavailable", "Compute unavailable")
                output = await self.compute(operation, message)
                await self.mailbox(
                    f"/operations/{operation}/reply", {"status": 200, "body": output}, media=True
                )
                return None
            self.principal()
            shared = None
            if "share" in message:
                if (
                    not workflow
                    or workflow is not self.workflow
                    or await self.mailbox(f"/operations/{operation}/check") != message
                ):
                    raise EndpointError(403, "workflow-unavailable", "Workflow unavailable")
                shared = await workflow.shared_offer(message)
            elif message.get("subject") != self.subject:
                raise EndpointError(403, "wrong-home-owner", "Different account")
            if (
                "read" in message
                and await self.mailbox(f"/operations/{operation}/check") != message
            ):
                raise EndpointError(403, "home-request-ended", "Request changed")
            if message.get("read") == SAVED_WORKFLOWS and self.saved_workflows:
                await self.resolve(message)
                status, result = 200, await asyncio.to_thread(self.saved_workflows, message)
                await self.resolve(message)
            elif message.get("read") == WORKFLOW_READ:
                if workflow is None or workflow.relay is not self:
                    raise EndpointError(403, "workflow-unavailable", "Workflow unavailable")
                status, result = 200, await workflow.deliver(message)
            elif "read" in message:
                status, result = 200, await self.read(message)
                if message["read"] == "/supervisor/status" and workflow and workflow.relay is self:
                    offer = shared or await workflow.offer(message.get("grant"))
                    if shared:
                        result["installations"] = [
                            row
                            for row in cast(list[dict], result["installations"])
                            if row["handle"] == shared["handle"]
                        ]
                    if offer:
                        result["inspection"] = offer
            else:
                status, result = 202, await self.submit(operation, message)
        except EndpointError as error:
            status, result = error.status, {"error": error.code}
        await self.mailbox(f"/operations/{operation}/reply", {"status": status, "body": result})
        if status == 200 and "share" not in message and message.get("read") == "/supervisor/status":
            return str(message["grant"])
        return None
