"""Account-owned trust choices for authenticated execution machines."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from aiohttp import web
from dinkster_protocol import MachineIdentity

from .auth import Principal, principal_for

if TYPE_CHECKING:
    from .app import WorkerInfo

MACHINES_KEY: web.AppKey[MachineTrustStore] = web.AppKey("machines")


class InstallAccount(Protocol):
    """The account this engine install is signed in with, at its identity issuer."""

    @property
    def issuer(self) -> str: ...

    async def subject(self) -> str | None:
        """The signed-in subject when its session may manage the account's machines,
        else None; ValueError or OSError when identity cannot answer."""
        ...

    async def revoke_machine(self, enrollment_id: str) -> None:
        """Revoke one of that account's machine enrollments; ValueError or OSError
        when identity cannot be reached or refuses."""
        ...


INSTALL_ACCOUNT_KEY: web.AppKey[InstallAccount] = web.AppKey("install_account")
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

    def install_account(request: web.Request, principal: Principal) -> InstallAccount | None:
        """The install's account when a person at its issuer could be its holder."""
        account = request.app.get(INSTALL_ACCOUNT_KEY)
        if (
            account is None
            or principal.kind != "human"
            or principal.delegation_id is not None
            or principal.issuer != account.issuer
        ):
            return None
        return account

    async def account_holder(request: web.Request, principal: Principal) -> bool:
        """Whether a person is the account this install is signed in with.

        Only that account's own token can revoke its machines at identity.
        """
        account = install_account(request, principal)
        return account is not None and await account.subject() == principal.principal_id

    async def offer_stop(
        request: web.Request, principal: Principal, entries: Sequence[dict[str, object]]
    ) -> None:
        """Offer "Stop trusting" on account-trusted rows only to the install's account holder."""
        if not any(entry["trustSource"] == "account" for entry in entries):
            return
        try:
            holder = await account_holder(request, principal)
        except (ValueError, OSError):
            holder = False
        for entry in entries:
            entry["canStopTrust"] = holder and entry["trustSource"] == "account"

    def offline_mark(principal: Principal, worker: WorkerInfo) -> bool:
        """Whether an offline worker's last identity carries a mark this caller can clear."""
        last = worker.last_machine_id
        if worker.machine_id is not None or last in (None, "local"):
            return False
        return store.trust_source(principal, last) == "marked" or (
            principal.is_operator
            and store.trust_source(principal, last, owner="deployment") == "marked"
        )

    def describe(
        principal: Principal, worker: WorkerInfo, approved: MachineIdentity | None
    ) -> dict[str, object]:
        machine_id = worker.machine_id
        if machine_id is None and offline_mark(principal, worker):
            # A marked machine that is offline keeps its mark visible and
            # clearable; a lost one must not wait to reconnect to be untrusted.
            machine_id = worker.last_machine_id
        source = store.trust_source(principal, machine_id, approved)
        if source is None and principal.is_operator:
            # An administrator's switch also covers deployment values, so it
            # shows, and can clear, a deployment mark another one set.
            source = store.trust_source(principal, machine_id, approved, owner="deployment")
        return {
            "name": worker.name,
            "status": worker.status,
            "machineId": machine_id,
            "trusted": source is not None,
            "trustSource": source,
            # Signing out on that machine, or its account holder stopping trust
            # here, ends automatic trust.
            "canStopTrust": False,
            "canChangeTrust": (
                principal.kind == "human"
                and principal.delegation_id is None
                and machine_id not in (None, "local")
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
        await offer_stop(request, principal, entries)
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
        # An offline machine can only be unmarked, by the identity it last showed.
        offline = (
            worker is not None
            and body["trusted"] is False
            and body["machineId"] == worker.last_machine_id
            and await asyncio.to_thread(offline_mark, principal, worker)
        )
        if worker is None or (
            not offline
            and (worker.machine_id in (None, "local") or body["machineId"] != worker.machine_id)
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
                body["machineId"],
                body["trusted"],
            )
            (approved,) = await approve_all((worker,))
            entry = await asyncio.to_thread(describe, principal, worker, approved)
        except (OSError, sqlite3.Error):
            return web.json_response(
                {"error": "Cannot access machine trust. Try again"}, status=503, headers=_HEADERS
            )
        await offer_stop(request, principal, [entry])
        return web.json_response(entry, headers=_HEADERS)

    async def stop_trust(request: web.Request) -> web.Response:
        """Revoke at identity the enrollment of a machine signed in to the caller's account."""
        principal = principal_for(request)
        account = install_account(request, principal)
        refused = web.json_response(
            {"error": "Machine trust cannot be changed by this caller"},
            status=403,
            headers=_HEADERS,
        )
        unreachable = web.json_response(
            {"error": "Cannot reach your account. Try again"}, status=503, headers=_HEADERS
        )
        if account is None:
            return refused
        try:
            raw: object = await request.json()
        except (ValueError, UnicodeError):
            raw = None
        body = cast("dict[str, object]", raw) if isinstance(raw, dict) else {}
        if set(body) != {"machineId"} or type(body["machineId"]) is not str:
            return web.json_response(
                {"error": "Invalid machine trust"}, status=400, headers=_HEADERS
            )
        try:
            if not await account_holder(request, principal):
                return refused
        except (ValueError, OSError):
            return unreachable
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
        (approved,) = await approve_all((worker,))
        if (
            approved is None
            or approved.enrollment_id is None
            or approved.machine_class != "account"
            or approved.issuer != principal.issuer
            or approved.subject != principal.principal_id
        ):
            return web.json_response(
                {"error": "This machine is no longer signed in to your account"},
                status=409,
                headers=_HEADERS,
            )
        try:
            await account.revoke_machine(approved.enrollment_id)
        except (ValueError, OSError):
            return unreachable
        try:
            (approved,) = await approve_all((worker,))
            entry = await asyncio.to_thread(describe, principal, worker, approved)
        except (OSError, sqlite3.Error):
            return web.json_response(
                {"error": "Cannot access machine trust. Try again"}, status=503, headers=_HEADERS
            )
        await offer_stop(request, principal, [entry])
        return web.json_response(entry, headers=_HEADERS)

    app.router.add_get("/api/machines", machines)
    app.router.add_put("/api/machines/{name}/trust", change)
    app.router.add_post("/api/machines/{name}/stop-trust", stop_trust)
