"""A restart attempt shared by both listeners of a Desktop-owned Home."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import secrets
import time
from datetime import UTC, datetime, timedelta
from http.client import HTTPException
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, cast

from aiohttp import web
from dinkster_store.http_endpoints import EndpointError
from packaging.version import Version

from .environment_collection import automatic_generation_collection
from .environment_runtime import desktop_admission, desktop_engines, stop_engine
from .environment_state import EnvironmentError, dinkster_home, write_document, writer_lock
from .routes.home import FinishUpdate, PrepareUpdate, UpdateAttempt

if TYPE_CHECKING:
    from .home import Home


class DesktopUpdate:
    def __init__(self, home: Home) -> None:
        self.home = home
        self.owner = os.environ.pop("DINKSTER_DESKTOP_UPDATE_OWNER", None)
        self.state = "idle"
        self.writers = 0
        self.epoch = 0
        self.attempt = ""
        self.instance = ""
        self.token = ""
        self.lease = ""
        self.deadline = 0.0
        self.timer: asyncio.Task[None] | None = None
        self.connection: asyncio.Transport | None = None
        self.stopped: list[dict[str, object]] = []
        self.records: dict[tuple[Path, str], dict[str, object]] = {}
        self.blockers: list[str] = []

    def authorized(self, request: web.Request) -> bool:
        return bool(
            self.owner
            and "Origin" not in request.headers
            and secrets.compare_digest(
                request.headers.get("X-Dinkster-Desktop-Owner", "").encode(), self.owner.encode()
            )
        )

    async def tools(self, request: web.Request) -> web.Response:
        from .environment_tools import select_tools
        from .home_setup import RELEASE_MIRROR

        if not self.authorized(request):
            raise EndpointError(403, "not-owner", "Only the owning Desktop may check Home tools.")
        try:
            envelope, _, manifest = await asyncio.to_thread(
                select_tools, (RELEASE_MIRROR,), "stable"
            )
            newer = Version(str(manifest["version"])) > Version(version("dinkster-supervisor"))
        except (OSError, ValueError, HTTPException) as exc:
            raise EndpointError(
                503, "tools-unavailable", "Cannot verify Stable Home tools."
            ) from exc
        return web.json_response({"envelope": envelope.decode("ascii") if newer else None})

    @property
    def frozen(self) -> bool:
        if self.state == "stopped":
            # Only the original connection can finish the handoff. Once lost,
            # keep the stop receipt readable but allow a fresh preparation.
            return self.connection is not None and not self.connection.is_closing()
        return self.state in {"preparing", "prepared", "committing", "aborting"}

    def status(self) -> dict[str, object]:
        return {
            "protocol": 1,
            "attempt": self.attempt,
            "homeInstance": self.instance,
            "supervisorPid": os.getpid(),
            "epoch": self.epoch,
            "state": self.state,
            "blockers": self.blockers,
            "stopped": list(self.stopped),
        }

    def transact(self, commit: bool) -> None:
        opened = {(target.root, target.engine) for target in self.home.opened}
        with contextlib.ExitStack() as locks:
            current: dict[tuple[Path, str], dict[str, object]] = {}
            for root in sorted({root for root, _ in opened}):
                locks.enter_context(writer_lock(root, operation="desktop-update"))
                for record in desktop_engines(root, self.home.home_id):
                    key = (root, cast("str", record["name"]))
                    if key not in opened or key in current:
                        raise EnvironmentError("Unexpected engine assignment.")
                    current[key] = record
            target = self.home.target
            if (
                target
                and self.home.link.state == "ready"
                and (target.root, target.engine) not in current
            ):
                raise EnvironmentError("The open engine has no verified runtime record.")
            if commit and current != self.records:
                raise EnvironmentError("Engine identity changed after preparation.")
            self.records = current
            for record in current.values():
                desktop_admission(record, self.lease, reserve=True)
            if not commit:
                return
            receipt = dinkster_home() / "desktop-update.json"
            write_document(receipt, self.status())
            for (root, engine), record in current.items():
                desktop_admission(record, self.lease, reserve=True)
                stop_engine(
                    root, engine, generation=cast("int", record["generation"]), collect=False
                )
                self.stopped.append(
                    {
                        "root": str(root),
                        "engine": engine,
                        "instance": record["instance"],
                        "pid": record["pid"],
                    }
                )
                write_document(receipt, self.status())
            write_document(receipt, self.status() | {"state": "stopped"})
        for root in {root for root, _ in current}:
            automatic_generation_collection(root)

    async def release(self, state: str) -> None:
        self.state = "aborting"
        for record in self.records.values():
            with contextlib.suppress(OSError, ValueError):
                await asyncio.to_thread(desktop_admission, record, self.lease, reserve=False)
        self.records = {}
        self.state = state

    async def expire(self) -> None:
        while self.state == "prepared":
            if (
                time.monotonic() >= self.deadline
                or not self.connection
                or self.connection.is_closing()
            ):
                await self.release("aborted")
                return
            await asyncio.sleep(1)

    async def answer(
        self, request: web.Request, action: str, body: UpdateAttempt, instance: str | None
    ) -> web.Response:
        if not self.authorized(request) or not instance:
            raise EndpointError(403, "not-owner", "Only the owning Desktop may restart Home.")
        if isinstance(body, PrepareUpdate):
            if (
                body.protocol != 1
                or body.desktopPid != os.getppid()
                or body.homeInstance != instance
                or not re.fullmatch(r"[a-f0-9]{64}", body.offerSha256)
                or not body.attempt
            ):
                raise EndpointError(409, "wrong-owner", "Desktop ownership changed.")
            if self.frozen or body.attempt == self.attempt:
                raise EndpointError(409, "update-pending", "Restart already requested.")
            self.epoch += 1
            self.attempt, self.instance = body.attempt, instance
            self.connection = request.transport
            self.token, self.lease = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
            self.stopped, self.blockers = [], []
            self.state = "preparing"
            self.deadline = time.monotonic() + 120
            expires = datetime.now(UTC) + timedelta(seconds=120)
            try:
                if (
                    self.writers
                    or self.home.setup.busy
                    or self.home.link.state not in {"ready", "stopped"}
                ):
                    raise EnvironmentError("Home is busy.")
                await asyncio.to_thread(self.transact, False)
            except (OSError, ValueError):
                self.blockers = ["busy-or-unverified"]
                await self.release("blocked")
            else:
                self.state = "prepared"
                self.timer = asyncio.create_task(self.expire())
            return web.json_response(
                self.status()
                | {"expiresAt": expires.isoformat()}
                | ({"token": self.token} if self.state == "prepared" else {})
            )
        if body.attempt != self.attempt or not self.attempt:
            raise EndpointError(404, "unknown-attempt", "Unknown restart attempt.")
        if action == "status":
            return web.json_response(self.status())
        if (
            not isinstance(body, FinishUpdate)
            or body.protocol != 1
            or body.epoch != self.epoch
            or body.token != self.token
            or request.transport is not self.connection
        ):
            raise EndpointError(409, "invalid-attempt", "Restart ownership changed.")
        if action == "abort" and self.state == "aborted":
            return web.json_response(self.status())
        if self.state != "prepared":
            raise EndpointError(409, "not-prepared", "Check restart status before continuing.")
        if self.timer:
            self.timer.cancel()
        if action == "abort" or time.monotonic() >= self.deadline:
            await self.release("aborted")
        else:
            self.state = "committing"
            try:
                if self.writers or self.home.setup.busy:
                    raise EnvironmentError("Home is busy.")
                await asyncio.to_thread(self.transact, True)
            except (OSError, ValueError):
                self.blockers = ["stop-unverified"]
                await self.release("failed")
            else:
                self.home.opened.clear()
                self.records = {}
                self.state = "stopped"
        return web.json_response(self.status())
