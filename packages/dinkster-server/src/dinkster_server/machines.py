"""Account-owned trust choices for authenticated execution machines."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from aiohttp import web
from dinkster_protocol import MachineIdentity

from .auth import Principal, principal_for

if TYPE_CHECKING:
    from .app import WorkerInfo

MACHINES_KEY: web.AppKey[MachineTrustStore] = web.AppKey("machines")
_HEADERS = {"Cache-Control": "no-store"}
# Marks for deployment-owned values. No issuer is empty, and an operator-named
# principal (issuer None) is stored under "local", so no account can share it.
_DEPLOYMENT = ("", "deployment")


def _account(principal: Principal) -> tuple[str, str]:
    """Key marks by issuer as well as subject; the same subject elsewhere is another account."""
    return (principal.issuer or "local", principal.principal_id)


class MachineTrustStore:
    """Persist grants by account and authenticated machine identity, never label.

    Identities are supplied by the host's authenticated worker catalog. A
    renamed worker keeps its grant; a replacement with another identity does
    not inherit it. None selects ephemeral storage for embedded servers.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._grants: set[tuple[str, str, str]] = set()

    def trusted(
        self,
        principal: Principal,
        machine_id: str | None,
        approved: MachineIdentity | None = None,
        *,
        owner: str | None = "account",
    ) -> bool:
        return self.trust_source(principal, machine_id, approved, owner=owner) is not None

    def trust_source(
        self,
        principal: Principal,
        machine_id: str | None,
        approved: MachineIdentity | None = None,
        *,
        owner: str | None = "account",
    ) -> str | None:
        """Why a value ``owner`` holds may go to ``machine_id``: local, marked, account or service.

        An account's own value (``owner`` "account", or None when nothing is
        stored) follows ``principal``'s marks and own-account proof. A
        deployment value follows only an administrator's mark or a service
        proof, so no user can send it to a machine by trusting it themselves.
        ``approved`` is a proof the issuer answered active for this check; it
        counts only for the TLS identity it was made over. An explicit mark wins
        so that its control stays visible while an automatic reason also holds.
        """
        if machine_id == "local":
            return "local"
        if machine_id is None:
            return None
        deployment = owner == "deployment"
        if self._marked(_DEPLOYMENT if deployment else _account(principal), machine_id):
            return "marked"
        if approved is None or approved.machine_id != machine_id:
            return None
        if approved.machine_class == "service":
            return "service"
        # The same account means the same subject at the same issuer; an
        # operator-named principal or another issuer's subject never matches.
        if (
            not deployment
            and approved.machine_class == "account"
            and principal.issuer == approved.issuer
            and approved.subject == principal.principal_id
        ):
            return "account"
        return None

    def _marked(self, account: tuple[str, str], machine_id: str) -> bool:
        with self._lock:
            if self._path is None:
                return (*account, machine_id) in self._grants
            if not self._path.exists():
                return False
            connection = self._connect()
            try:
                return (
                    connection.execute(
                        "SELECT 1 FROM account_machine_trust "
                        "WHERE issuer = ? AND account = ? AND machine = ?",
                        (*account, machine_id),
                    ).fetchone()
                    is not None
                )
            finally:
                connection.close()

    def set_trusted(self, principal: Principal, machine_id: str, trusted: bool) -> None:
        """Mark or unmark for ``principal``; an administrator's mark also covers deployment."""
        if principal.kind != "human" or principal.delegation_id is not None:
            raise PermissionError("Only a person can change machine trust")
        if not machine_id or machine_id == "local":
            raise ValueError("Choose an authenticated remote machine")
        keys = [(*_account(principal), machine_id)]
        if principal.is_operator:
            keys.append((*_DEPLOYMENT, machine_id))
        with self._lock:
            if self._path is None:
                for key in keys:
                    if trusted:
                        self._grants.add(key)
                    else:
                        self._grants.discard(key)
                return
            connection = self._connect()
            try:
                with connection:
                    for key in keys:
                        if trusted:
                            connection.execute(
                                "INSERT OR IGNORE INTO account_machine_trust VALUES (?, ?, ?)", key
                            )
                        else:
                            connection.execute(
                                "DELETE FROM account_machine_trust "
                                "WHERE issuer = ? AND account = ? AND machine = ?",
                                key,
                            )
            finally:
                connection.close()

    def _connect(self) -> sqlite3.Connection:
        assert self._path is not None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self._path)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS account_machine_trust (issuer TEXT NOT NULL, "
            "account TEXT NOT NULL, machine TEXT NOT NULL, PRIMARY KEY (issuer, account, machine))"
        )
        return connection


def add_machine_routes(
    app: web.Application,
    store: MachineTrustStore,
    workers: Callable[[], Sequence[WorkerInfo]],
) -> None:
    app[MACHINES_KEY] = store

    async def approve_all(
        snapshot: Sequence[WorkerInfo],
    ) -> list[MachineIdentity | None]:
        async def approve(worker: WorkerInfo) -> MachineIdentity | None:
            return await worker.approve() if worker.approve is not None else None

        return list(await asyncio.gather(*(approve(worker) for worker in snapshot)))

    def describe(
        principal: Principal, worker: WorkerInfo, approved: MachineIdentity | None
    ) -> dict[str, object]:
        source = store.trust_source(principal, worker.machine_id, approved)
        return {
            "name": worker.name,
            "status": worker.status,
            "machineId": worker.machine_id,
            "trusted": source is not None,
            # Signing out on that machine, not a control here, ends automatic trust.
            "trustSource": source,
            "canChangeTrust": (
                principal.kind == "human"
                and principal.delegation_id is None
                and worker.machine_id not in (None, "local")
                and source not in ("account", "service")
            ),
        }

    async def machines(request: web.Request) -> web.Response:
        principal = principal_for(request)
        try:
            snapshot = tuple(workers())
            approvals = await approve_all(snapshot)
            entries = await asyncio.to_thread(
                lambda: [
                    describe(principal, worker, approved)
                    for worker, approved in zip(snapshot, approvals, strict=True)
                ]
            )
        except (OSError, sqlite3.Error):
            return web.json_response(
                {"error": "Cannot access machine trust. Try again"}, status=503, headers=_HEADERS
            )
        return web.json_response({"machines": entries}, headers=_HEADERS)

    async def change(request: web.Request) -> web.Response:
        principal = principal_for(request)
        if principal.kind != "human" or principal.delegation_id is not None:
            return web.json_response(
                {"error": "Machine trust cannot be changed by this caller"},
                status=403,
                headers=_HEADERS,
            )
        try:
            raw: object = await request.json()
        except (ValueError, UnicodeError):
            raw = None
        if not isinstance(raw, dict):
            return web.json_response(
                {"error": "Invalid machine trust"}, status=400, headers=_HEADERS
            )
        body = cast("dict[str, object]", raw)
        if (
            set(body) != {"machineId", "trusted"}
            or type(body["machineId"]) is not str
            or type(body["trusted"]) is not bool
        ):
            return web.json_response(
                {"error": "Invalid machine trust"}, status=400, headers=_HEADERS
            )
        worker = next((item for item in workers() if item.name == request.match_info["name"]), None)
        if (
            worker is None
            or worker.machine_id in (None, "local")
            or body["machineId"] != worker.machine_id
        ):
            return web.json_response(
                {"error": "The machine changed. Refresh before changing trust"},
                status=409,
                headers=_HEADERS,
            )
        try:
            await asyncio.to_thread(
                store.set_trusted,
                principal,
                worker.machine_id,
                body["trusted"],
            )
            (approved,) = await approve_all((worker,))
            entry = await asyncio.to_thread(describe, principal, worker, approved)
        except (OSError, sqlite3.Error):
            return web.json_response(
                {"error": "Cannot access machine trust. Try again"}, status=503, headers=_HEADERS
            )
        return web.json_response(entry, headers=_HEADERS)

    app.router.add_get("/api/machines", machines)
    app.router.add_put("/api/machines/{name}/trust", change)
