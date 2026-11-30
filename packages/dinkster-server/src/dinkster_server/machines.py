"""Account-owned trust choices for authenticated execution machines."""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

from aiohttp import web

from .auth import Principal, principal_for

if TYPE_CHECKING:
    from .app import WorkerInfo

MACHINES_KEY: web.AppKey[MachineTrustStore] = web.AppKey("machines")
_HEADERS = {"Cache-Control": "no-store"}


class MachineTrustStore:
    """Persist grants by account and authenticated machine identity, never label.

    Identities are supplied by the host's authenticated worker catalog. A
    renamed worker keeps its grant; a replacement with another identity does
    not inherit it. None selects ephemeral storage for embedded servers.
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._grants: set[tuple[str, str]] = set()

    def trusted(self, principal: Principal, machine_id: str | None) -> bool:
        if machine_id == "local":
            return True
        if machine_id is None:
            return False
        with self._lock:
            if self._path is None:
                return (principal.principal_id, machine_id) in self._grants
            if not self._path.exists():
                return False
            connection = self._connect()
            try:
                return (
                    connection.execute(
                        "SELECT 1 FROM machine_trust WHERE account = ? AND machine = ?",
                        (principal.principal_id, machine_id),
                    ).fetchone()
                    is not None
                )
            finally:
                connection.close()

    def set_trusted(self, principal: Principal, machine_id: str, trusted: bool) -> None:
        if principal.kind != "human" or principal.delegation_id is not None:
            raise PermissionError("Only a person can change machine trust")
        if not machine_id or machine_id == "local":
            raise ValueError("Choose an authenticated remote machine")
        with self._lock:
            key = (principal.principal_id, machine_id)
            if self._path is None:
                if trusted:
                    self._grants.add(key)
                else:
                    self._grants.discard(key)
                return
            connection = self._connect()
            try:
                with connection:
                    if trusted:
                        connection.execute("INSERT OR IGNORE INTO machine_trust VALUES (?, ?)", key)
                    else:
                        connection.execute(
                            "DELETE FROM machine_trust WHERE account = ? AND machine = ?", key
                        )
            finally:
                connection.close()

    def _connect(self) -> sqlite3.Connection:
        assert self._path is not None
        self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self._path)
        connection.execute(
            "CREATE TABLE IF NOT EXISTS machine_trust "
            "(account TEXT NOT NULL, machine TEXT NOT NULL, PRIMARY KEY (account, machine))"
        )
        return connection


def add_machine_routes(
    app: web.Application,
    store: MachineTrustStore,
    workers: Callable[[], Sequence[WorkerInfo]],
) -> None:
    app[MACHINES_KEY] = store

    def describe(principal: Principal, worker: WorkerInfo) -> dict[str, object]:
        return {
            "name": worker.name,
            "status": worker.status,
            "machineId": worker.machine_id,
            "trusted": store.trusted(principal, worker.machine_id),
            "canChangeTrust": (
                principal.kind == "human"
                and principal.delegation_id is None
                and worker.machine_id not in (None, "local")
            ),
        }

    async def machines(request: web.Request) -> web.Response:
        principal = principal_for(request)
        try:
            snapshot = tuple(workers())
            entries = await asyncio.to_thread(
                lambda: [describe(principal, worker) for worker in snapshot]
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
            entry = await asyncio.to_thread(describe, principal, worker)
        except (OSError, sqlite3.Error):
            return web.json_response(
                {"error": "Cannot access machine trust. Try again"}, status=503, headers=_HEADERS
            )
        return web.json_response(entry, headers=_HEADERS)

    app.router.add_get("/api/machines", machines)
    app.router.add_put("/api/machines/{name}/trust", change)
