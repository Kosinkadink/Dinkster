"""Personal approval through outbound machine requests, never an inbound callback."""

from __future__ import annotations

import asyncio
import inspect
import json
import secrets
from collections.abc import Mapping
from typing import cast
from uuid import UUID

from aiohttp import web
from dinkster_server.auth import (
    BROWSER_AUTH_KEY,
    BROWSER_ORIGINS_KEY,
    BrowserAuthenticator,
    Principal,
)
from dinkster_server.journal import JournalStore
from dinkster_server.queue import TERMINAL_STATES, Job
from dinkster_store.http_endpoints import EndpointError

from .account import AccountError, AccountSession, _base64url
from .browser_login import EditorBrowserLogin
from .pending_run import PendingRunRequest
from .run_consent import EngineRunConsent, _canonical, _Requester
from .services import Services


class _BrowserAccounts:
    """Keep native account controls and separately authenticated editor sessions."""

    def __init__(self, editor: EditorBrowserLogin, native: BrowserAuthenticator | None) -> None:
        self.editor, self.native = editor, native

    async def authenticate(self, request: web.Request) -> Principal | None:
        principal = await self.editor.authenticate(request)
        if principal is not None or self.native is None:
            return principal
        value = self.native.authenticate(request)
        return await value if inspect.isawaitable(value) else value

    def current(self, principal: Principal) -> bool:
        return self.editor.current(principal) or bool(
            self.native and self.native.current(principal)
        )

    def signed_in(self, principal_id: str) -> Principal | None:
        return self.native.signed_in(principal_id) if self.native else None


class InstalledRunConsent(EngineRunConsent):
    requires_browser = False

    def __init__(
        self, services: Services, machine_id: str, account: AccountSession, journal: JournalStore
    ) -> None:
        if not machine_id or services.partner_mode != "real" or not services.machine_client_id:
            raise ValueError("Personal approval requires a configured signed-in machine client")
        self.account = account
        self._machine_session: str | None = None
        self._legacy_runs: set[str] = set()
        self._initialize("", services, machine_id, journal)
        self.login = EditorBrowserLogin(
            self.origin, services.identity_base, self._project, self._login_private
        )

    def origin(self, request: web.Request) -> str:
        origin = request.headers.get("Origin", f"{request.scheme}://{request.host}")
        if (
            request.headers.get("Sec-Fetch-Site") == "cross-site"
            or origin != f"{request.scheme}://{request.host}"
            and origin not in request.app.get(BROWSER_ORIGINS_KEY, frozenset[str]())
        ):
            raise EndpointError(403, "run-browser-required", "Use this engine's browser origin.")
        return origin

    def _origin(self, request: web.Request) -> None:
        if not request.headers.get("Origin"):
            raise EndpointError(403, "run-browser-required", "The browser origin is required.")
        self.origin(request)

    def install(self, app: web.Application) -> None:
        native = app.get(BROWSER_AUTH_KEY)
        self.install_browser(app)
        app[BROWSER_AUTH_KEY] = _BrowserAccounts(self.login, native)

        async def lifecycle(app: web.Application):
            self.actions.recover_interrupted()
            task = asyncio.create_task(self._answer_checks())
            try:
                yield
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                self._sessions.clear()
                self._tickets.clear()
                self._jobs.clear()
                self.actions.journal.close()

        app.cleanup_ctx.append(lifecycle)

    async def _send(
        self, path: str, payload: Mapping[str, object]
    ) -> tuple[int, dict[str, object]]:
        status, value, session = await asyncio.to_thread(
            self.account.run_consent_request, path, payload, self._machine_session
        )
        if self._machine_session is not None and self._machine_session != session:
            raise AccountError("The signed-in machine changed")
        self._machine_session = session
        return status, value

    async def _login_private(self, action: str, payload: Mapping[str, object]) -> dict[str, object]:
        self._mode()
        status, value = await self._send("/v1/run-consent/login/" + action, payload)
        if status != 200:
            raise AccountError("Identity browser login was refused")
        return value

    async def _live_reply(self, record: _Requester, nonce: str) -> dict[str, object]:
        snapshot = await self.live_snapshot(record)
        snapshot.setdefault("login_id", None)
        payload = {"ticket": record.ticket, "nonce": nonce, "snapshot": snapshot}
        signature = self._run(record)._key.sign(
            b"dinkster-installed-current-v1\n" + _canonical(payload)
        )
        return {**payload, "signature": _base64url(signature)}

    async def _answer_checks(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            if self._machine_session is None or not any(
                record.document
                and not record.closed
                and record.job is not None
                and record.job.state not in TERMINAL_STATES
                for record in self._tickets.values()
            ):
                continue
            try:
                status, value = await self._send("/v1/run-consent/machine/poll", {})
                queries = value.get("queries")
                if status != 200 or not isinstance(queries, list):
                    raise AccountError("Invalid requester query")
                for query in cast("list[dict[str, str]]", queries):
                    record = self._tickets.get(query["ticket"])
                    if record is not None:
                        payload = await self._live_reply(record, query["nonce"])
                        await self._send("/v1/run-consent/machine/snapshot", payload)
            except (AccountError, EndpointError, OSError, ValueError, KeyError, TypeError):
                # No proof is better than a stale one. The issuer's bounded
                # challenge fails closed if the original queue has ended.
                continue

    async def handoff(
        self, pending: PendingRunRequest
    ) -> tuple[Mapping[str, object], Mapping[str, object]]:
        record = self._jobs[pending.run_id]
        record.document = pending.document
        record.created_at = json.loads(pending.document)["deadline"] - self.actions.lifetime
        status, value = await self._send(
            "/v1/run-consent/machine/register",
            await self._live_reply(record, secrets.token_hex(32)),
        )
        if status != 200 or value:
            raise AccountError("Original run registration was refused")
        return await super().handoff(pending)

    async def _private(
        self, record: _Requester, action: str, pass_id: str | None = None
    ) -> tuple[int, dict[str, object]]:
        status, value = await self._send(
            "/v1/run-consent/private", self.action_document(record, action, pass_id)
        )
        if status not in ({200, 409} if action == "cancel_if_unapproved" else {200, 202}):
            raise AccountError("Run delivery was refused")
        return status, value

    async def prepare_run(self, job: Job, link: Mapping[str, object] | None) -> None:
        if str(UUID(job.run_id)) in self._jobs:
            await super().prepare_run(job, link)
        else:
            self._legacy_runs.add(job.run_id)
            await asyncio.to_thread(self.account.prepare_run, job.run_id, link)

    async def finish_run(self, run_id: str) -> None:
        if run_id in self._legacy_runs:
            self._legacy_runs.discard(run_id)
            await asyncio.to_thread(self.account.finish_run, run_id)
        else:
            await super().finish_run(run_id)
