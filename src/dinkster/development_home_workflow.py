"""One disposable, host-selected workflow. Never enabled by discovery."""

from __future__ import annotations

import asyncio
import base64
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

import aiohttp
from aiohttp import web
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from dinkster_library import LibraryClient, LibraryError
from dinkster_library._helper_locks import database_identity
from dinkster_library._workflows import WORKFLOW_MEDIA_TYPE
from dinkster_library.client import MAX_MESSAGE
from dinkster_server.auth import Principal
from dinkster_store.http_endpoints import EndpointError
from dinkster_supervisor import home_workflows
from dinkster_supervisor.environment_state import library_root
from dinkster_supervisor.environment_stores import installation_id
from dinkster_supervisor.home import HOME_KEY
from dinkster_supervisor.routes.home import SELECTED_WORKFLOW, WorkflowRead

from .development_home_runs import DevelopmentHomeRuns, loopback_origin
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
        self._pending: tuple[str, bytes, float, Principal] | None = None

    def select(self, selection: OwnerSelection | None) -> str:
        """Host only. Replacing or withdrawing consent retires even pending reads."""
        token = secrets.token_hex(32) if selection else ""
        self._pending = None
        self._binding = (selection, token)
        self._generation = secrets.token_hex(32)
        return token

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
        return {
            "handle": permit.handle,
            "project": permit.project,
            "uid": permit.uid,
            "record": permit.record,
            "revision": permit.revision,
            "generation": self._generation,
            "format": OVERVIEW_FORMAT,
        }

    async def deliver(self, message: dict[str, object]) -> dict[str, object]:
        binding = self._binding
        permit, token = binding
        denied = EndpointError(403, "workflow-unavailable", "Workflow unavailable")
        if (
            permit is None
            or message.get("subject") != permit.account
            or message.get("grant") != permit.grant
            or message.get("handle") != permit.handle
            or message.get("project") != permit.project
            or message.get("expectedProjectUid") != permit.uid
            or message.get("record") != permit.record
            or message.get("revision") != permit.revision
        ):
            raise denied
        # Re-read through the authenticated listener on confirmation too. It checks
        # the pinned digest and the current installation and grants on both sides.
        principal = self.relay.principal()
        try:
            original = await read_selected_workflow(
                self.relay.listener, token, permit.handle, permit.record
            )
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
            ):
                raise denied
            self._pending = None
            return {"stamp": pending[0], "key": pending[1].hex()}
        stamp = secrets.token_hex(16)
        key = AESGCM.generate_key(bit_length=256)
        nonce = secrets.token_bytes(12)
        sealed = nonce + AESGCM(key).encrypt(nonce, data, stamp.encode())
        self._pending = (stamp, key, time.monotonic() + 25, principal)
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
