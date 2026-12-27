"""One disposable, host-selected workflow. No account or mailbox route installs this."""

from __future__ import annotations

import asyncio
import secrets
from dataclasses import dataclass
from pathlib import Path

import aiohttp
from aiohttp import web
from dinkster_library import LibraryClient, LibraryError
from dinkster_library._helper_locks import database_identity
from dinkster_library._workflows import WORKFLOW_MEDIA_TYPE
from dinkster_library.client import MAX_MESSAGE
from dinkster_store.http_endpoints import EndpointError
from dinkster_supervisor import home_workflows
from dinkster_supervisor.environment_state import library_root
from dinkster_supervisor.environment_stores import installation_id
from dinkster_supervisor.home import HOME_KEY
from dinkster_supervisor.routes.home import SELECTED_WORKFLOW, WorkflowRead

from .development_home_runs import DevelopmentHomeRuns, loopback_origin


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

    def select(self, selection: OwnerSelection | None) -> str:
        """Host only. Replacing or withdrawing consent retires even pending reads."""
        token = secrets.token_hex(32) if selection else ""
        self._binding = (selection, token)
        return token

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
