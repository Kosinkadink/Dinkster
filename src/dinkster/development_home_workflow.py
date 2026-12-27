"""One disposable, host-selected workflow. Never enabled by discovery."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import secrets
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import aiohttp
from aiohttp import web
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from dinkster_library import LibraryClient, LibraryError
from dinkster_library._helper_locks import database_identity
from dinkster_library._workflows import WORKFLOW_MEDIA_TYPE
from dinkster_library.client import MAX_MESSAGE
from dinkster_server.auth import Principal, load_authenticator
from dinkster_store.http_endpoints import EndpointError
from dinkster_supervisor import home_workflows
from dinkster_supervisor.environment_state import library_root
from dinkster_supervisor.environment_stores import installation_id
from dinkster_supervisor.home import HOME_KEY
from dinkster_supervisor.routes.home import SELECTED_WORKFLOW, WorkflowRead

from .development_home_runs import (
    DevelopmentHomeRuns,
    InstalledHome,
    loopback_origin,
    run_fingerprint,
)
from .workflow_overview import OVERVIEW_FORMAT, project_overview


@dataclass(frozen=True)
class OwnerSelection:
    account: str
    home: str
    installation: str
    project: str
    uid: str
    record: str
    revision: int
    digest: str
    grant: str
    handle: str


class DevelopmentWorkflow:
    def __init__(self, relay: DevelopmentHomeRuns, library: LibraryClient):
        self.relay = relay
        self.library = library
        self.root = Path(library_root(relay.target.root)).resolve(strict=True)
        self._database = database_identity(self.root)[:2]
        self._binding: tuple[OwnerSelection | None, str] = (None, "")
        self._pending: tuple[str, bytes, float, Principal, object] | None = None
        self._execution: tuple[str, Path, tuple[str, ...], str, str] | None = None
        relay.workflow = self

    def select(self, selection: OwnerSelection | None) -> str:
        """Host only. Replacing or withdrawing consent retires even pending reads."""
        token = secrets.token_hex(32) if selection else ""
        self._pending = None
        self._execution = None
        self._binding = (selection, token)
        self._generation = secrets.token_hex(32)
        return token

    async def select_run(
        self, grant: str, record: str, targets: tuple[str, ...], acl: Path
    ) -> OwnerSelection:
        """Only the Home operator chooses the local record, targets and grant file."""
        self.select(None)
        binding = self._binding
        rows = await self.relay.resolve({"grant": grant, "read": "/supervisor/status"})
        (active,) = (r for r in rows if r["selected"])
        row = cast(dict, self.library.call("records.get", scope="local", id=record)["record"])
        project = cast(dict, self.library.call("projects.get", id=row["project"])["project"])
        selection = OwnerSelection(
            self.relay.subject,
            self.relay.home.home_id,
            installation_id(self.relay.target.root),
            row["project"],
            project["uid"],
            record,
            row["revision"],
            row["digest"],
            grant,
            str(active["handle"]),
        )
        if self._binding is not binding or not self._matches(selection):
            raise ValueError("Home selection changed")
        expected = _plain_graph(
            home_workflows._document(self.root, selection.digest), self.relay.offline_nodes
        )
        if not 1 <= len(targets) <= 16 or not set(targets) <= expected["nodes"].keys():
            raise ValueError("Invalid saved workflow targets")
        if not self._allowed(selection, acl):
            raise PermissionError("Home execution not authorized")
        self.select(selection)
        self._execution = (
            secrets.token_hex(32),
            acl,
            targets,
            run_fingerprint(expected, targets),
            row["name"],
        )
        return selection

    def _allowed(self, selection: OwnerSelection, acl: Path) -> bool:
        owner = load_authenticator(acl).principal(selection.account)
        scope = "project:" + selection.uid
        return bool(
            owner
            and owner.kind == "human"
            and all(
                owner.allows_in(scope, action) and self.relay.principal().allows_in(scope, action)
                for action in ("assets:read", "jobs:read", "jobs:submit")
            )
        )

    async def shared_offer(self, proof: Mapping[str, object]) -> dict[str, object]:
        """Bind a teammate to this exact host selection without releasing owner handles."""
        permit, _ = self._binding
        share = proof.get("share")
        denied = EndpointError(403, "workflow-unavailable", "Workflow unavailable")
        if (
            not permit
            or not isinstance(share, dict)
            or not share.get("id")
            or not proof.get("subject")
            or proof["subject"] == permit.account
        ):
            raise denied
        offer = await self.offer(permit.grant)
        if (
            not offer
            or not self._execution
            or share
            != {
                "id": share["id"],
                "owner": permit.account,
                "installation": permit.handle,
                "generation": offer["generation"],
                "project": permit.project,
                "expectedProjectUid": permit.uid,
                "record": permit.record,
                "revision": permit.revision,
            }
            or any(
                proof[k] != share[k]
                for k in ("project", "expectedProjectUid", "record", "revision")
                if k in proof
            )
        ):
            raise denied
        await self.relay.resolve({"grant": permit.grant, "handle": permit.handle})
        rows = await self.relay.resolve({"grant": proof.get("grant"), "read": "/supervisor/status"})
        active = next((r for r in rows if r["selected"]), None)
        if not active or self._binding[0] is not permit or not self._execution:
            raise denied
        binding = json.dumps(
            [share["id"], proof["subject"], proof["grant"], self._execution[0]]
        ).encode()
        offer.pop("runFingerprint", None)
        offer.update(
            handle=active["handle"],
            runHandle=hmac.digest(self.relay.handle_key, binding, "sha256").hex(),
        )
        return offer

    async def authorize_run(self, proof: dict[str, object]) -> tuple[dict, list[str]]:
        binding = self._binding
        permit, token = binding
        denied = EndpointError(403, "workflow-unavailable", "Workflow unavailable")
        shared = await self.shared_offer(proof) if "share" in proof else None
        if (
            not permit
            or not self._execution
            or proof.get("handle") != (shared["runHandle"] if shared else self._execution[0])
            or (not shared and proof.get("grant") != permit.grant)
            or proof.get("project") != permit.project
            or proof.get("expectedProjectUid") != permit.uid
            or (not shared and proof.get("subject") != permit.account)
            or proof.get("record") != permit.record
            or type(proof.get("revision")) is not int
            or proof.get("revision") != permit.revision
            or any(k in proof for k in ("graph", "targets"))
        ):
            raise denied
        try:
            await self.relay.resolve(
                {**proof, "handle": shared["handle"] if shared else permit.handle}
            )
            original = await self._original(permit, token)
            expected = _plain_graph(original, self.relay.offline_nodes)
            if (
                self._binding is not binding
                or not self._execution
                or not self._allowed(permit, self._execution[1])
                or run_fingerprint(expected, self._execution[2]) != self._execution[3]
            ):
                raise denied
            return expected, list(self._execution[2])
        except (
            aiohttp.ClientError,
            OSError,
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            RecursionError,
        ):
            raise denied from None

    async def offer(self, grant: object) -> dict[str, object] | None:
        """Advertise only the chosen record to its grant, never the listener token."""
        binding = self._binding
        permit, _ = binding
        if not permit or grant != permit.grant:
            return None
        try:
            if (
                permit.account != self.relay.subject
                or permit.home != self.relay.home.home_id
                or not await asyncio.to_thread(self._matches, permit)
                or self._binding is not binding
                or permit.installation not in self.relay.authorized_installations()
                or not self.relay.principal().allows_in("project:" + permit.uid, "assets:read")
            ):
                return None
        except (LibraryError, OSError, ValueError, EndpointError):
            return None
        result: dict[str, object] = {
            "handle": permit.handle,
            "project": permit.project,
            "uid": permit.uid,
            "record": permit.record,
            "revision": permit.revision,
            "generation": self._generation,
            "format": OVERVIEW_FORMAT,
        }
        try:
            if self._execution and not self._allowed(permit, self._execution[1]):
                self._execution = None
            if self._execution:
                project = cast(
                    dict, self.library.call("projects.get", id=permit.project)["project"]
                )
                if project["uid"] == permit.uid:
                    result.update(
                        workflowName=self._execution[4],
                        runHandle=self._execution[0],
                        projectName=project["name"],
                        runFingerprint=self._execution[3],
                    )
        except (LibraryError, OSError, ValueError, EndpointError):
            self._execution = None
        return result

    async def deliver(self, message: dict[str, object]) -> dict[str, object]:
        binding = self._binding
        permit, token = binding
        denied = EndpointError(403, "workflow-unavailable", "Workflow unavailable")
        shared = await self.shared_offer(message) if "share" in message else None
        if (
            permit is None
            or (not shared and message.get("subject") != permit.account)
            or (not shared and message.get("grant") != permit.grant)
            or message.get("handle") != (shared["handle"] if shared else permit.handle)
            or message.get("project") != permit.project
            or message.get("expectedProjectUid") != permit.uid
            or message.get("record") != permit.record
            or message.get("revision") != permit.revision
        ):
            raise denied
        # Recheck the pinned digest, installation and grants on confirmation too.
        principal = self.relay.principal()
        try:
            original = await self._original(permit, token)
            # Confirmation verifies the same digest; do not delay key release
            # with another parse after the listener's final authorization check.
            data = (
                None
                if "confirm" in message
                else await asyncio.to_thread(project_overview, original)
            )
        except (aiohttp.ClientError, OSError, ValueError):
            raise denied from None
        if binding is not self._binding:
            raise denied
        if (
            principal != self.relay.principal()
            or permit.installation not in self.relay.authorized_installations()
        ):
            raise denied
        if data is None:
            pending = self._pending
            if (
                not pending
                or message["confirm"] != pending[0]
                or time.monotonic() >= pending[2]
                or principal != pending[3]
                or message.get("grant") != pending[4]
            ):
                raise denied
            self._pending = None
            return {"stamp": pending[0], "key": pending[1].hex()}
        stamp = secrets.token_hex(16)
        key = AESGCM.generate_key(bit_length=256)
        nonce = secrets.token_bytes(12)
        sealed = nonce + AESGCM(key).encrypt(nonce, data, stamp.encode())
        self._pending = (stamp, key, time.monotonic() + 25, principal, message.get("grant"))
        return {"stamp": stamp, "document": base64.b64encode(sealed).decode()}

    def _matches(self, permit: OwnerSelection) -> bool:
        root = self.relay.target.root
        identity = database_identity(self.root)
        if (
            installation_id(root) != permit.installation
            or Path(library_root(root)).resolve(strict=True) != self.root
            or identity[:2] != self._database
            or identity != self.library.database_identity
        ):
            return False
        owner = self.library.call("projects.get", id=permit.project)["project"]
        row = self.library.call("records.get", scope="local", id=permit.record)["record"]
        return (
            isinstance(owner, dict)
            and owner.get("deleted") is False
            and owner.get("id") == permit.project
            and owner.get("uid") == permit.uid
            and isinstance(row, dict)
            and row.get("id") == permit.record
            and row.get("scope") == "local"
            and row.get("project") == permit.project
            and row.get("mediaType") == WORKFLOW_MEDIA_TYPE
            and row.get("revision") == permit.revision
            and row.get("digest") == permit.digest
            and self.library.call("grants.has", scope="local", digest=permit.digest)["granted"]
            is True
            and database_identity(self.root) == self.library.database_identity == identity
        )

    async def _original(self, permit: OwnerSelection, token: str) -> bytes:
        if isinstance(self.relay.home, InstalledHome):
            return await self._read(permit, token)
        return await read_selected_workflow(
            self.relay.listener, token, permit.handle, permit.record
        )

    async def answer(self, request: web.Request, body: WorkflowRead) -> bytes:
        binding = self._binding
        permit, token = binding
        denied = EndpointError(403, "workflow-unavailable", "Workflow unavailable")
        headers = request.headers.getall("Authorization", [])
        if (
            permit is None
            or request.app[HOME_KEY] is not self.relay.home
            or "Origin" in request.headers
            or len(headers) != 1
            or not secrets.compare_digest(headers[0].encode(), ("Bearer " + token).encode())
            or body.record != permit.record
            or body.handle != permit.handle
        ):
            raise denied
        return await self._read(permit, token)

    async def _read(self, permit: OwnerSelection, token: str) -> bytes:
        binding = self._binding
        denied = EndpointError(403, "workflow-unavailable", "Workflow unavailable")
        if binding != (permit, token):
            raise denied

        async def check(selection: OwnerSelection) -> None:
            await self.relay.resolve({"grant": selection.grant, "handle": selection.handle})
            principal = self.relay.principal()
            if (
                principal.principal_id != selection.account
                or self.relay.home.home_id != selection.home
                or not principal.allows_in("project:" + selection.uid, "assets:read")
                or not await asyncio.to_thread(self._matches, selection)
                or selection.installation not in self.relay.authorized_installations()
                or self.relay.principal() != principal
                or self._binding is not binding
            ):
                raise denied

        try:
            await check(permit)
            data = await asyncio.to_thread(home_workflows._document, self.root, permit.digest)
            await check(permit)
            return data
        except (LibraryError, OSError, ValueError, EndpointError):
            raise denied from None


def _plain_graph(data: bytes, offline_nodes: frozenset[str]) -> dict:
    """Only direct root occurrences with literal inputs and ordinary port links."""
    document = json.loads(data)
    root = document["graphs"][document["root"]]
    nodes = {}
    for key, node in root["nodes"].items():
        if (
            not key
            or node["id"] != key
            or node["type"] not in offline_nodes
            or set(node) - {"id", "type", "values"}
        ):
            raise ValueError("Unsupported saved node")
        values = node.get("values", {})
        if not isinstance(values, dict) or any(
            isinstance(v, (dict, list)) for v in values.values()
        ):
            raise ValueError("Expected plain literals")
        nodes[key] = {"nodeType": node["type"], "inputs": values}
    for link in root["links"].values():
        src, dst = link["from"], link["to"]
        inputs = nodes[dst["node"]]["inputs"]
        if src["node"] not in nodes or dst["port"] in inputs:
            raise ValueError("Invalid saved link")
        inputs[dst["port"]] = {"$link": {"node": src["node"], "output": src["port"]}}
    return {"nodes": nodes}


async def read_selected_workflow(listener: str, token: str, handle: str, record: str) -> bytes:
    """Native loopback client. Never follow a redirect with the selection credential."""
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10), auto_decompress=False
    ) as client:
        async with client.post(
            loopback_origin(listener) + SELECTED_WORKFLOW,
            headers={"Authorization": "Bearer " + token, "Accept-Encoding": "identity"},
            json={"handle": handle, "record": record},
            allow_redirects=False,
        ) as response:
            if response.status == 403:
                raise PermissionError("Workflow unavailable")
            if (
                response.status != 200
                or "Content-Encoding" in response.headers
                or response.content_type != WORKFLOW_MEDIA_TYPE
                or response.content_length is None
                or response.content_length > MAX_MESSAGE
            ):
                raise ValueError("Unexpected Home workflow response")
            return await response.read()
