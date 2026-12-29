"""Opt-in local browser pairing; queue access is separate from spending consent."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
import secrets
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from typing import cast
from urllib.parse import urlsplit
from uuid import UUID

from aiohttp import ClientError, ClientSession, ClientTimeout, DummyCookieJar, web
from dinkster_server.app import STATE_KEY
from dinkster_server.auth import (
    AUTH_BOOTSTRAP_KEY,
    BROWSER_AUTH_KEY,
    PRINCIPAL_PERMISSIONS_KEY,
    SIGN_IN_REQUIRED_KEY,
    Principal,
    principal_for,
)
from dinkster_server.journal import JournalStore
from dinkster_server.partner_runs import PARTNER_SELECTORS
from dinkster_server.projects import PROJECTS_KEY, project_for_run
from dinkster_server.queue import TERMINAL_STATES, Job
from dinkster_server.routes.execution import run_consent_routes
from dinkster_server.routes.identity import run_consent_private_routes
from dinkster_server.run_consent import RUN_CONSENT_KEY
from dinkster_store.http_endpoints import EndpointError, install_routes

from .account import AccountError, _base64url
from .browser_login import EditorBrowserLogin
from .partner_run import PartnerRuns, _PartnerRun
from .pending_run import PendingRunActions, PendingRunContext, PendingRunRequest
from .services import Services

_HEX = re.compile(r"[0-9a-f]{64}\Z")
_COOKIE = "dinkster_run_requester"
_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


@dataclass(frozen=True)
class RunConsentConfig:
    browser_origin: str
    private_origin: str

    def __post_init__(self) -> None:
        for origin in (self.browser_origin, self.private_origin):
            url = urlsplit(origin)
            if (
                url.scheme != "http"
                or url.hostname not in {"127.0.0.1", "localhost"}
                or not url.port
                or url.netloc != f"{url.hostname}:{url.port}"
                or url.path
                or url.query
                or url.fragment
            ):
                raise ValueError("run pairing requires fixed loopback origins")


@dataclass
class _Requester:
    principal: Principal
    token_digest: str
    tab_digest: str
    revision: str
    expires: float
    origin: str = ""
    project: str = ""
    project_uid: str | None = None
    project_snapshot: str = ""
    fingerprint: str = ""
    job: Job | None = None
    ticket: str = field(default_factory=lambda: secrets.token_hex(32), repr=False)
    secret: str = field(default_factory=lambda: secrets.token_hex(32), repr=False)
    challenge: str | None = None
    document: str = ""
    created_at: float = 0
    acknowledged: bool = False
    closed: bool = False
    control: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)
    nonces: set[str] = field(default_factory=set, repr=False)


class EngineRunConsent:
    requires_browser = True

    def __init__(
        self,
        config: RunConsentConfig,
        services: Services,
        machine_id: str,
        pair_key: str,
        journal: JournalStore,
    ) -> None:
        if not _HEX.fullmatch(pair_key) or not machine_id or services.environment != "qa":
            raise ValueError(
                "local run pairing requires QA, engine identity and a private pair key"
            )
        RunConsentConfig(services.identity_base, services.gateway_base)
        self.config = config
        self._initialize(config.browser_origin, services, machine_id, journal)
        self._pair_key = pair_key

    def _initialize(
        self, origin: str, services: Services, machine_id: str, journal: JournalStore
    ) -> None:
        self.browser_origin, self.services, self.machine_id = origin, services, machine_id
        self._sessions: dict[str, _Requester] = {}
        self._tickets: dict[str, _Requester] = {}
        self._jobs: dict[str, _Requester] = {}
        self._app: web.Application | None = None
        self._client: ClientSession | None = None
        self.login = EditorBrowserLogin(
            origin, services.identity_base, self._project, self._login_private
        )
        self.actions = PendingRunActions(journal, self.context, self.handoff)
        self.runs = PartnerRuns(
            services, self._unused, pending_actions=self.actions, acknowledge=self.acknowledge
        )

    async def _unused(
        self, binding: Mapping[str, str], calls: object
    ) -> tuple[Mapping[str, object], Mapping[str, object]]:
        raise AccountError("Browser pairing requires the original pending action")

    def install(self, app: web.Application) -> None:
        if not app.get(SIGN_IN_REQUIRED_KEY, False):
            raise ValueError("Browser consent requires authenticated queue admission")
        self.install_browser(app)
        private = web.Application()
        private[RUN_CONSENT_KEY] = self
        install_routes(private, run_consent_private_routes)
        runner = web.AppRunner(private, access_log=None)

        async def start(app: web.Application) -> None:
            self.actions.recover_interrupted()
            self._client = ClientSession(
                cookie_jar=DummyCookieJar(), trust_env=False, timeout=ClientTimeout(total=10)
            )
            await runner.setup()
            assert isinstance(self.config, RunConsentConfig)
            address = urlsplit(self.config.private_origin)
            await web.TCPSite(runner, "127.0.0.1", address.port).start()

        async def stop(app: web.Application) -> None:
            await runner.cleanup()
            if self._client is not None:
                await self._client.close()
            self._sessions.clear()
            self._tickets.clear()
            self._jobs.clear()
            self.actions.journal.close()

        app.on_startup.append(start)
        app.on_cleanup.append(stop)

    def install_browser(self, app: web.Application) -> None:
        self._app = app
        app[RUN_CONSENT_KEY] = self
        app[BROWSER_AUTH_KEY] = self.login
        app[AUTH_BOOTSTRAP_KEY] = frozenset(
            {
                ("GET", "/run-consent/login"),
                ("POST", "/api/run-consent/login/start"),
                ("POST", "/api/run-consent/login/finish"),
            }
        )
        self.login.install(app)
        install_routes(app, run_consent_routes)

    async def _login_private(self, action: str, payload: Mapping[str, object]) -> dict[str, object]:
        self._mode()
        assert self._client is not None
        async with self._client.post(
            self.services.identity_base + "/v1/run-consent/login/" + action,
            json=dict(payload),
            headers={"Authorization": "Bearer " + self._pair_key},
            allow_redirects=False,
        ) as response:
            if response.status != 200:
                raise AccountError("Identity browser login was refused")
            value = await response.json()
            if not isinstance(value, dict):
                raise AccountError("Invalid Identity browser login response")
            return value

    async def login_page(self, request: web.Request, project: str) -> web.Response:
        self._mode()
        return await self.login.page(request, project)

    async def login_start(self, request: web.Request, project: str) -> web.Response:
        self._mode()
        try:
            return await self.login.start(request, project)
        except (AccountError, TimeoutError, ClientError, OSError, ValueError):
            raise EndpointError(503, "login-unavailable", "Sign-in could not start.") from None

    async def login_finish(self, request: web.Request, code: str) -> web.Response:
        self._mode()
        return await self.login.finish(request, code)

    def _mode(self) -> None:
        if self.services.partner_mode != "real" or self.runs.services != self.services:
            raise EndpointError(
                403, "run-mode-mismatch", "Personal consent requires operator real mode."
            )

    def discovery(self, node_types: Collection[str]) -> Mapping[str, object] | None:
        if self.services.partner_mode != "real" or self.runs.services != self.services:
            return None
        return {
            "nodeTypes": sorted(set(node_types).intersection(PARTNER_SELECTORS)),
            "identityOrigin": self.services.identity_base,
        }

    def _origin(self, request: web.Request) -> None:
        if request.headers.get("Origin") != self.browser_origin:
            raise EndpointError(403, "run-browser-required", "The original browser is required.")

    async def browser(self, request: web.Request) -> web.Response:
        self._origin(request)
        self._mode()
        principal = principal_for(request)
        token = request.headers.get("Authorization", "").partition(" ")[2]
        try:
            encoded = token.split(".")[1]
            claims = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
        except (ValueError, IndexError):
            claims = {}
        cookie_login = principal.browser_session_id is not None and self.login.current(principal)
        if (
            not isinstance(claims, dict)
            or not (principal.verified_jwt or cookie_login)
            or not principal.is_person
            or principal.local
            or principal.issuer != self.services.identity_base
            or principal.expires_at is None
            or principal.expires_at <= time.time()
            or principal.authorization_error
            or not cookie_login
            and (
                claims.get("key") is not None
                or claims.get("aud") != "dinkster-session-qa"
                or not claims.get("jti")
            )
        ):
            raise EndpointError(
                403, "run-human-required", "Verified human queue access is required."
            )
        for cookie, item in tuple(self._sessions.items()):
            if (item.closed or time.time() >= item.expires) and (
                item.job is None or item.job.state in TERMINAL_STATES
            ):
                self._sessions.pop(cookie, None)
                self._tickets.pop(item.ticket, None)
                if item.job is not None:
                    self._jobs.pop(str(UUID(item.job.run_id)), None)
        if len(self._sessions) >= 128:
            raise EndpointError(503, "run-browser-limit", "Too many pending browser bindings.")
        previous = self._sessions.get(request.cookies.get(_COOKIE, ""))
        if previous is not None:
            if (
                not previous.closed
                and previous.job is not None
                and previous.job.state not in TERMINAL_STATES
            ):
                raise EndpointError(
                    409, "run-browser-active", "The original browser run is still active."
                )
            previous.closed = True
        cookie, tab = secrets.token_hex(32), secrets.token_hex(32)
        record = _Requester(
            principal,
            hashlib.sha256((principal.browser_session_id or token).encode()).hexdigest(),
            hashlib.sha256(tab.encode()).hexdigest(),
            secrets.token_hex(32),
            min(principal.expires_at, time.time() + self.actions.lifetime),
            origin=request.headers.get("Origin", ""),
        )
        self._sessions[cookie] = record
        response = web.json_response({"tab": tab}, headers=_HEADERS)
        response.set_cookie(
            _COOKIE, cookie, secure=True, httponly=True, samesite="strict", path="/"
        )
        return response

    def _browser(self, request: web.Request) -> _Requester:
        self._origin(request)
        self._mode()
        record = self._sessions.get(request.cookies.get(_COOKIE, ""))
        tab = request.headers.get("X-Dinkster-Run-Tab", "")
        token = request.headers.get("Authorization", "").partition(" ")[2]
        principal = principal_for(request)
        if (
            record is None
            or record.closed
            or record.origin != request.headers.get("Origin", "")
            or time.time() >= record.expires
            or not _HEX.fullmatch(tab)
            or not secrets.compare_digest(
                record.tab_digest, hashlib.sha256(tab.encode()).hexdigest()
            )
            or not secrets.compare_digest(
                record.token_digest,
                hashlib.sha256((principal.browser_session_id or token).encode()).hexdigest(),
            )
            or principal.principal_id != record.principal.principal_id
            or not (principal.verified_jwt or self.login.current(principal))
            or not principal.is_person
            or principal.issuer != record.principal.issuer
            or principal.authorization_error
        ):
            raise EndpointError(
                403, "run-tab-required", "The original authenticated tab is required."
            )
        return record

    async def _project(
        self, app: web.Application, project: str, project_uid: str | None
    ) -> tuple[dict[str, object], str]:
        if project_uid is None:
            client = app.get(PROJECTS_KEY)
            selected = (
                (await client.call("projects.get", id=project))["project"] if client else None
            )
            if not isinstance(selected, dict) or not isinstance(selected.get("uid"), str):
                raise EndpointError(403, "run-project-required", "A linked project is required.")
            project_uid = selected["uid"]
        try:
            snapshot = await project_for_run(app, project, project_uid=project_uid)
        except ValueError:
            raise EndpointError(
                403, "run-project-required", "The original linked project ended."
            ) from None
        link = snapshot.get("accountProject") if snapshot is not None else None
        if (
            snapshot is None
            or not isinstance(link, dict)
            or link.get("issuer") != self.services.identity_base
        ):
            raise EndpointError(
                403, "run-project-required", "A current linked project is required."
            )
        try:
            return snapshot, "project:" + str(UUID(link["id"]))
        except (ValueError, KeyError, TypeError, AttributeError):
            raise EndpointError(
                403, "run-project-required", "A valid project link is required."
            ) from None

    async def project_scope(
        self, request: web.Request, project: str, project_uid: str | None
    ) -> str:
        return (await self._project(request.app, project, project_uid))[1]

    async def admit(
        self, request: web.Request, project: str, project_uid: str | None, scope: str
    ) -> Callable[[Job], Mapping[str, object]]:
        record = self._browser(request)
        if record.job is not None:
            raise EndpointError(409, "run-browser-used", "The browser binding was already used.")
        snapshot, expected_scope = await self._project(request.app, project, project_uid)
        if scope != expected_scope or not principal_for(request).allows_in(scope, "jobs:submit"):
            raise EndpointError(
                403, "run-project-required", "The linked project requires queue access."
            )
        record.project, record.project_uid = project, project_uid
        record.project_snapshot = _canonical(snapshot).decode()

        def attach(job: Job) -> Mapping[str, object]:
            if record.job is not None or str(UUID(job.run_id)) in self._jobs:
                raise EndpointError(
                    409, "run-browser-used", "The original queue request was already paired."
                )
            record.job = job
            record.fingerprint = job.fingerprint
            if job.execution is not None:
                job.execution = replace(job.execution, partner_generation_scope=record.token_digest)
            self._jobs[str(UUID(job.run_id))] = record
            self._tickets[record.ticket] = record
            return {"ticket": record.ticket, "identityOrigin": self.services.identity_base}

        return attach

    async def context(self, job: Job) -> PendingRunContext:
        self._mode()
        record = self._jobs.get(str(UUID(job.run_id)))
        assert self._app is not None
        if (
            record is None
            or record.job is not job
            or record.closed
            or time.time() >= record.expires
            or job.state in TERMINAL_STATES
            or job.task is not None
            and job.task.cancelling()
            or self._app[STATE_KEY].queue.job_for_run(job.run_id) is not job
        ):
            raise AccountError("The original queue requester ended")
        principal = self._app[PRINCIPAL_PERMISSIONS_KEY].apply(record.principal)
        if principal.browser_session_id is not None and not await self.login.recheck(principal):
            raise AccountError("The original browser session ended")
        snapshot = await project_for_run(self._app, job.project, project_uid=job.project_uid)
        if (
            not principal.allows_in(job.scope, "jobs:submit")
            or principal.expires_at is None
            or principal.expires_at <= time.time()
            or job.principal_id != principal.principal_id
            or job.principal_kind != "human"
            or job.fingerprint != record.fingerprint
            or job.project != record.project
            or job.project_uid != record.project_uid
            or snapshot is None
            or _canonical(snapshot).decode() != record.project_snapshot
        ):
            raise AccountError("The original queue requester changed")
        context = PendingRunContext(
            principal.principal_id,
            record.revision,
            self.machine_id,
            job.fingerprint,
            str(snapshot["revision"]),
            self.services.identity_base,
            "user",
            "",
            0,
            True,
            account_id=principal.principal_id,
        )
        run = self.runs._runs.get(job.run_id)
        if run is not None and run._binding is not None:
            context = replace(
                context,
                payer_id=cast(str, run._binding["payer_id"]),
                max_cost_uc=cast(int, run._binding["max_cost_uc"]),
            )
        return context

    def _run(self, record: _Requester) -> _PartnerRun:
        if record.job is None or not record.document:
            raise AccountError("The original pending run is unavailable")
        run = self.runs._runs.get(record.job.run_id)
        if run is None:
            raise AccountError("The original run signer is unavailable")
        return run

    async def confirm(self, request: web.Request, challenge: str) -> web.Response:
        record = self._browser(request)
        async with record.control:
            if (
                record.closed
                or not _HEX.fullmatch(challenge)
                or record.challenge is not None
                or record.job is None
            ):
                raise EndpointError(
                    409, "run-challenge-used", "The pending challenge cannot be replaced."
                )
            await self.context(record.job)
            if not record.document or self.actions.expired(record.job.run_id):
                raise EndpointError(410, "run-ended", "The pending run ended.")
            record.challenge = challenge
        return web.json_response({}, headers=_HEADERS)

    async def cancel_if_unapproved(self, request: web.Request, job: Job) -> None:
        record = self._browser(request)
        async with record.control:
            if (
                record.closed
                or record.job is not job
                or record.acknowledged
                or job.state in TERMINAL_STATES
            ):
                raise EndpointError(
                    409, "run-approval-claimed", "The run is no longer awaiting approval."
                )
            # Without confirmation Identity cannot bind or approve this requester.
            # The same lock prevents an in-flight confirmation from reviving it.
            if record.challenge is None:
                record.closed = True
                return
            try:
                status, value = await self._private(record, "cancel_if_unapproved")
                if status == 200 and value:
                    raise AccountError("Invalid conditional cancellation response")
            except (TimeoutError, AccountError, ClientError, OSError, ValueError):
                raise EndpointError(
                    503, "run-cancel-unconfirmed", "Pending cancellation was not confirmed."
                ) from None
            if status != 200:
                raise EndpointError(409, "run-approval-claimed", "Run approval already won.")
            record.closed = True

    async def current(self, request: web.Request, ticket: str, nonce: str) -> web.Response:
        if (
            request.remote != "127.0.0.1"
            or "Origin" in request.headers
            or "Cookie" in request.headers
            or not secrets.compare_digest(
                request.headers.get("Authorization", "").encode(),
                ("Bearer " + self._pair_key).encode(),
            )
        ):
            raise EndpointError(403, "private-pair-required", "Private pairing is required.")
        record = self._tickets.get(ticket) if _HEX.fullmatch(ticket) else None
        if (
            record is None
            or not _HEX.fullmatch(nonce)
            or nonce in record.nonces
            or len(record.nonces) >= 16384
            or record.job is None
        ):
            raise EndpointError(410, "run-ended", "The original run is unavailable.")
        record.nonces.add(nonce)
        result = await self.live_snapshot(record)
        message = {"ticket": ticket, "nonce": nonce, **result}
        signature = self._run(record)._key.sign(b"dinkster-current-v1\n" + _canonical(message))
        return web.json_response({**result, "signature": _base64url(signature)}, headers=_HEADERS)

    async def live_snapshot(self, record: _Requester) -> dict[str, object]:
        if record.job is None:
            raise AccountError("The original job is unavailable")
        try:
            # Queue admission returns before its pending document is prepared.
            # Keep validating the live requester while that short handoff starts.
            async with asyncio.timeout(2):
                while not record.document:
                    await self.context(record.job)
                    await asyncio.sleep(0.01)
            await self.context(record.job)
        except TimeoutError:
            raise EndpointError(
                503, "run-not-ready", "The pending run is still preparing."
            ) from None
        except (AccountError, ValueError) as error:
            raise EndpointError(410, "run-ended", str(error)) from None
        if not record.document or self.actions.expired(record.job.run_id):
            raise EndpointError(410, "run-ended", "The pending run ended.")
        result: dict[str, object] = {
            "document": record.document,
            "created_at": record.created_at,
            "renewal_digest": hashlib.sha256(record.secret.encode()).hexdigest(),
            "mode": "real",
            "challenge": record.challenge,
        }
        if record.principal.browser_session_id is not None:
            result["login_id"] = record.principal.browser_session_id
        return result

    def action_document(
        self, record: _Requester, action: str, pass_id: str | None = None
    ) -> dict[str, object]:
        run = self._run(record)
        nonce = secrets.token_hex(32)
        message = {
            "ticket": record.ticket,
            "action": action,
            "renewal_digest": hashlib.sha256(record.secret.encode()).hexdigest(),
            "pass_id": pass_id,
            "nonce": nonce,
            "challenge": record.challenge,
            "document_digest": hashlib.sha256(record.document.encode()).hexdigest(),
            "mode": "real",
        }
        signature = _base64url(run._key.sign(b"dinkster-private-v1\n" + _canonical(message)))
        return {
            "ticket": record.ticket,
            "action": action,
            "secret": record.secret,
            "pass_id": pass_id,
            "nonce": nonce,
            "signature": signature,
        }

    async def _private(
        self, record: _Requester, action: str, pass_id: str | None = None
    ) -> tuple[int, dict[str, object]]:
        assert self._client is not None
        async with self._client.post(
            self.services.identity_base + "/v1/run-consent/private",
            json=self.action_document(record, action, pass_id),
            headers={"Authorization": "Bearer " + self._pair_key},
            allow_redirects=False,
        ) as response:
            if response.status not in (
                {200, 409} if action == "cancel_if_unapproved" else {200, 202}
            ):
                raise AccountError("The original consent handoff ended or was refused")
            value = await response.json()
            if not isinstance(value, dict):
                raise AccountError("Invalid consent response")
            return response.status, value

    async def handoff(
        self, pending: PendingRunRequest
    ) -> tuple[Mapping[str, object], Mapping[str, object]]:
        record = self._jobs[pending.run_id]
        record.document = pending.document
        record.created_at = json.loads(pending.document)["deadline"] - self.actions.lifetime
        try:
            while True:
                assert record.job is not None
                await self.context(record.job)
                if self.actions.expired(pending.run_id):
                    raise AccountError("The original consent deadline expired")
                if record.challenge is not None:
                    status, value = await self._private(record, "deliver")
                    if status == 200:
                        grant = dict(cast(Mapping[str, object], value["grant"]))
                        grant["renewal_token"] = record.secret
                        return grant, cast(Mapping[str, object], value["manifest"])
                await asyncio.sleep(0.1)
        except BaseException:
            try:
                await asyncio.shield(self._private(record, "cancel"))
            except (TimeoutError, AccountError, ClientError, OSError):
                # A refused channel cannot authorize dispatch. The next issuer
                # currentness check also observes this closed requester.
                pass
            finally:
                record.closed = True
            raise

    async def acknowledge(self, claims: Mapping[str, object]) -> Mapping[str, object]:
        record = self._jobs[cast(str, claims["run_id"])]
        status, value = await self._private(record, "ack", cast(str, claims["pass_id"]))
        if status != 200:
            raise AccountError("Issuer acceptance is not confirmed")
        record.acknowledged = True
        return value

    async def prepare_run(self, job: Job, link: Mapping[str, object] | None) -> None:
        await self.runs.prepare_run(job, link)

    async def finish_run(self, run_id: str) -> None:
        try:
            await self.runs.finish_run(run_id)
        finally:
            record = self._jobs.get(str(UUID(run_id)))
            if record is not None:
                record.closed = True
