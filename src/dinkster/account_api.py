"""Operator-only browser controls for the install's native account session."""

from __future__ import annotations

import asyncio
import ipaddress
import secrets
import socket
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import cast
from urllib.parse import urlsplit
from uuid import UUID

from aiohttp import web
from dinkster_library import LibraryError
from dinkster_server.auth import (
    AGENT_ID_PREFIX,
    BROWSER_AUTH_KEY,
    BROWSER_ORIGINS_KEY,
    LOCAL_PRINCIPAL,
    Principal,
    principal_for,
)
from dinkster_server.machines import INSTALL_ACCOUNT_KEY
from dinkster_server.projects import PROJECTS_KEY
from dinkster_server.routes.identity import (
    ACCOUNT_KEY,
    AccountControls,
    AccountLinkBody,
    AccountProjectParams,
    RemoteProjectsBody,
    account_routes,
)
from dinkster_shared_routes.pack_jobs import PACK_REVOKE_KEY, PACK_SESSION_KEY, PackContinuation
from dinkster_store.http_endpoints import EndpointError, Handler, install_routes
from dinkster_store.machine_authority import CALLER_KEY, credential_verifier

from .account import (
    AccountError,
    AccountSession,
    AccountSignIn,
    AccountSignInDenied,
    AccountSignInExpired,
)
from .remote_projects import RemoteProjects
from .sign_in_page import browser_return_url
from .storelock import StoreLockTimeout

_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
_COOKIE = "dinkster_account"


def _account_error(status: int, code: str) -> EndpointError:
    messages = {
        "same-origin-required": "Account controls require the same browser origin.",
        "account-session-ended": "The account session ended. Sign in again.",
        "account-status-unavailable": "Cannot read account status. Try again.",
        "account-sign-in-owner-required": "Only the browser that started sign-in may control it.",
        "account-sign-in-requires-engine-machine": "Sign in from the machine running this engine.",
        "account-unavailable": "Account sign-in is not configured for this engine.",
        "account-sign-in-code-unavailable": "No account sign-in code is available.",
        "account-sign-out-failed": "Account sign-out failed. Try again.",
        "account-sign-in-pending": "Finish account sign-in before changing projects.",
        "account-projects-unavailable": "Cannot read account projects. Try again.",
        "project-library-unavailable": "The project library is unavailable.",
        "project-unavailable": "The project is unavailable.",
        "project-changed": "The project changed. Refresh before saving.",
        "account-project-unavailable": "The account project is unavailable.",
        "account-project-save-failed": "The account project link could not be saved.",
    }
    return EndpointError(status, code, messages[code])


def _same_origin(request: web.Request) -> bool:
    # Behind the supervisor's proxy this engine sees its private Host, not the
    # browser's origin. The browser's own same-origin marking counts, as in the
    # server's browser boundary, and so does an origin the operator allows. A
    # WebSocket handshake carries only Origin, so it needs the second.
    site = request.headers.get("Sec-Fetch-Site")
    if site == "same-origin":
        return True
    origin = request.headers.get("Origin")
    return site != "cross-site" and (
        origin is None
        or origin == f"{request.scheme}://{request.host}"
        or origin in request.app.get(BROWSER_ORIGINS_KEY, frozenset[str]())
    )


@dataclass
class _BrowserAccount:
    account: AccountSession
    invalidated: Callable[[str], None] = field(repr=False)
    token: str = field(default="", repr=False)
    revision: str = field(default_factory=lambda: secrets.token_hex(16))
    native_session: str | None = field(default=None, repr=False)
    principal: Principal | None = None
    initiator: Principal | None = None
    remote: RemoteProjects | None = None

    def owns(self, request: web.Request) -> bool:
        token = request.cookies.get(_COOKIE, "")
        return bool(self.token) and secrets.compare_digest(token.encode(), self.token.encode())

    def begin(self, principal: Principal) -> None:
        self.remote = None
        if principal.browser_session_id == self.revision and self.initiator is not None:
            principal = self.initiator
        self.token = secrets.token_urlsafe(32)
        self.revision = secrets.token_hex(16)
        self.native_session = None
        self.principal = None
        self.initiator = principal

    def end(self) -> None:
        self.remote = None
        self.token = ""
        self.revision = secrets.token_hex(16)
        self.native_session = None
        self.principal = None
        self.initiator = None

    def current(self, principal: Principal) -> bool:
        if principal.browser_session_id != self.revision or self.native_session is None:
            return False
        if not self.account.matches_session(self.native_session):
            self.invalidated(self.revision)
            self.end()
            return False
        return True

    def signed_in(self, principal_id: str) -> Principal | None:
        principal = self.principal
        if principal is None or principal.principal_id != principal_id:
            return None
        return principal if self.current(principal) else None

    def authenticate(self, request: web.Request) -> Principal | None:
        if _COOKIE not in request.cookies:
            return None
        if not _same_origin(request):
            raise web.HTTPForbidden(
                body=_account_error(403, "same-origin-required").response().body,
                content_type="application/json",
                headers=_HEADERS,
            )
        if self.owns(request) and self.principal is not None and self.current(self.principal):
            return self.principal
        if self.owns(request) and self.principal is None:
            return None
        # These account controls clear a stale binding; they never grant account authority.
        if request.path in {"/api/account", "/api/account/sign-in", "/api/account/sign-out"}:
            return None
        raise web.HTTPUnauthorized(
            body=_account_error(401, "account-session-ended").response().body,
            content_type="application/json",
            headers=_HEADERS,
        )

    def cookie(self, response: web.Response, request: web.Request) -> None:
        response.set_cookie(
            _COOKIE, self.token, httponly=True, secure=request.secure, samesite="Strict", path="/"
        )


class _InstallAccount:
    """The install's signed-in account for machine trust controls."""

    def __init__(self, account: AccountSession) -> None:
        self._account = account
        # The native session and its verified subject, so listing machines
        # asks identity again only after the session changes or expires.
        self._known: tuple[str, str] | None = None

    @property
    def issuer(self) -> str:
        return self._account.services.identity_base

    async def subject(self) -> str | None:
        known = self._known
        if known is not None and await asyncio.to_thread(self._account.matches_session, known[0]):
            return known[1]
        if not self._account.state_path.exists():
            return None
        try:
            # Identity revokes enrollments only for a session with machine permission.
            self._known = await asyncio.to_thread(
                self._account.authenticated_identity, "machines:manage"
            )
        except StoreLockTimeout as error:
            raise OSError("Account session is busy") from error
        return self._known[1] if self._known is not None else None

    async def revoke_machine(self, enrollment_id: str) -> None:
        try:
            await asyncio.to_thread(self._account.revoke_machine, enrollment_id)
        except StoreLockTimeout as error:
            raise OSError("Account session is busy") from error


@dataclass
class _SignIn:
    owner: str
    attempt: AccountSignIn = field(default_factory=AccountSignIn)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task[None] | None = None
    url: str = field(default="", repr=False)
    error: str | None = None


def add_account_routes(app: web.Application, account: AccountSession | None) -> None:
    pending: _SignIn | None = None
    control = asyncio.Lock()
    source = secrets.token_hex(16)
    invalidations: dict[str, asyncio.Task[None]] = {}

    async def invalidate(revision: str) -> None:
        if (revoke := app.get(PACK_REVOKE_KEY)) is not None:
            await revoke(source, revision)

    def invalidated(revision: str) -> None:
        task = asyncio.create_task(invalidate(revision))
        # A stream can discover invalidation before its HTTP handler finishes.
        # Retain failures for the request/cleanup boundary instead of losing them.
        task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        invalidations[revision] = task

    async def settle_invalidations() -> None:
        for revision, task in tuple(invalidations.items()):
            if task.done() and not task.cancelled() and task.exception() is not None:
                task = asyncio.create_task(invalidate(revision))
                invalidations[revision] = task
            await asyncio.shield(task)
            invalidations.pop(revision, None)

    @web.middleware
    async def account_lifecycle(request: web.Request, handler: Handler) -> web.StreamResponse:
        signing_out = request.path == "/api/account/sign-out"
        fenced = (
            request.path.startswith("/api/packs/install/")
            or request.path == "/api/account/sign-in"
            or (browser is not None and browser.owns(request))
        )
        try:
            if fenced and not signing_out:
                await settle_invalidations()
            try:
                return await handler(request)
            finally:
                try:
                    if fenced or signing_out:
                        await settle_invalidations()
                except EndpointError:
                    # A reachable native logout must run even if the manager
                    # cannot acknowledge revocation. Keep the failed fence.
                    if not signing_out:
                        raise
        except EndpointError as error:
            return error.response()

    # Authentication itself can discover native expiry or replacement. Complete
    # its surviving-host revocation before acknowledging that observation.
    app.middlewares.insert(0, account_lifecycle)

    async def close_lifecycle(app: web.Application) -> None:
        try:
            await settle_invalidations()
        except EndpointError:
            pass

    app.on_shutdown.append(close_lifecycle)
    browser = _BrowserAccount(account, invalidated=invalidated) if account is not None else None
    if account is not None and browser is not None:
        app[BROWSER_AUTH_KEY] = browser
        app[INSTALL_ACCOUNT_KEY] = _InstallAccount(account)

    @asynccontextmanager
    async def pack_session(request: web.Request) -> AsyncIterator[PackContinuation | None]:
        # Retaining an owned job and rotating the initiating browser are one
        # serialized lifecycle, including acknowledgement from the surviving host.
        async with control:
            principal = principal_for(request)
            caller = request.get(CALLER_KEY)
            if (
                caller is None
                or caller.origin is None
                or not principal.is_operator
                or principal.authorization_error is not None
                or (pending is not None and pending.task is not None and not pending.task.done())
            ):
                yield None
            elif principal is LOCAL_PRINCIPAL:
                yield PackContinuation(source, source, caller.origin, credential_verifier(request))
            elif (
                browser is not None
                and browser.initiator is LOCAL_PRINCIPAL
                and browser.owns(request)
                and browser.current(principal)
                and browser.native_session is not None
                and browser.account.setup_session is None
                and principal.issuer == browser.account.services.identity_base
            ):
                expiry = browser.account.session_expiry(browser.native_session)
                if expiry is None:
                    yield None
                else:
                    yield PackContinuation(
                        source,
                        browser.revision,
                        caller.origin,
                        credential_verifier(request),
                        expires=min(expiry, principal.expires_at)
                        if principal.expires_at is not None
                        else expiry,
                        issuer=principal.issuer,
                        native_path=str(browser.account.state_path),
                        native_session=browser.native_session,
                    )
            else:
                # Other authenticators keep their existing engine admission;
                # unknown current entitlement cannot survive the source engine.
                yield None

    app[PACK_SESSION_KEY] = pack_session

    async def revoke_pack_session() -> None:
        if browser is not None and (revoke := app.get(PACK_REVOKE_KEY)) is not None:
            await revoke(source, browser.revision)

    def authority(request: web.Request) -> str:
        if request.method not in {"GET", "HEAD"} and not _same_origin(request):
            raise _account_error(403, "same-origin-required")
        principal = principal_for(request)
        if browser is not None:
            if principal == browser.initiator and (not principal.local or browser.owns(request)):
                return browser.revision
            if browser.owns(request) and principal.browser_session_id == browser.revision:
                return browser.revision
        return principal.principal_id

    def reply(value: dict[str, object], status: int = 200) -> web.Response:
        if status >= 400 and isinstance(value.get("error"), str):
            raise _account_error(status, cast(str, value["error"]))
        return web.json_response(value, status=status, headers=_HEADERS)

    def local_browser(request: web.Request) -> bool:
        try:
            host = urlsplit(f"http://{request.host}").hostname or ""
            local_host = host == "localhost" or ipaddress.ip_address(host).is_loopback
            return local_host and ipaddress.ip_address(request.remote or "").is_loopback
        except ValueError:
            return False

    async def snapshot(request: web.Request) -> dict[str, object]:
        reason = None
        if account is None:
            reason = "account-unavailable"
        elif not local_browser(request):
            reason = "account-sign-in-requires-engine-machine"
        principal = principal_for(request)
        availability = {
            "canStartSignIn": reason is None,
            "signInUnavailableReason": reason,
            "principalRevision": (principal.browser_session_id or "local")
            if principal.authorization_error is None
            else "local",
        }
        if account is None:
            return {
                "available": False,
                **availability,
                "signedIn": False,
                "profile": None,
                "signIn": {"state": "idle"},
            }
        if pending is not None and pending.task is not None and not pending.task.done():
            sign_in: dict[str, object] = {"state": "pending"}
            if account.services.machine_client_id:
                # The code stays behind its own route, so status never carries it.
                sign_in.update(machineSignIn=True, computerName=socket.gethostname())
            return {
                "available": True,
                **availability,
                "signedIn": False,
                "profile": None,
                "signIn": sign_in,
            }
        try:
            result = (
                await asyncio.to_thread(account.status)
                if browser is not None
                and principal.browser_session_id == browser.revision
                and browser.principal is not None
                else {"signedIn": False, "profile": None}
            )
        except (AccountError, OSError):
            raise _account_error(503, "account-status-unavailable") from None
        state: dict[str, object] = {"state": "idle"}
        if pending is not None and pending.error is not None:
            state = {"state": "failed", "error": pending.error}
        return {
            "available": True,
            **availability,
            **result,
            "signIn": state,
            **(
                {
                    "machinesUrl": account.services.identity_base.rstrip("/")
                    + "/account/security#signed-in-computers"
                }
                if result.get("signedIn")
                else {}
            ),
        }

    async def stop(owner: str | None) -> None:
        nonlocal pending
        flow = pending
        if flow is None:
            return
        if (
            owner is not None
            and flow.owner != owner
            and flow.task is not None
            and not flow.task.done()
        ):
            raise _account_error(403, "account-sign-in-owner-required")
        await asyncio.to_thread(flow.attempt.cancel)
        if flow.task is not None:
            await asyncio.shield(flow.task)
        pending = None

    async def status(request: web.Request) -> web.Response:
        authority(request)
        response = reply(await snapshot(request))
        if browser is not None and _COOKIE in request.cookies and not browser.owns(request):
            response.del_cookie(_COOKIE, path="/")
        return response

    async def start(request: web.Request) -> web.Response:
        nonlocal pending
        owner = authority(request)
        if not local_browser(request):
            return reply({"error": "account-sign-in-requires-engine-machine"}, 409)
        if account is None:
            return reply({"error": "account-unavailable"}, 409)
        async with control:
            if pending is not None and pending.task is not None and not pending.task.done():
                if pending.owner != owner:
                    return reply({"error": "account-sign-in-owner-required"}, 403)
                return reply({**await snapshot(request), "authorizationUrl": pending.url}, 202)
            assert browser is not None
            await revoke_pack_session()
            browser.begin(principal_for(request))
            owner = browser.revision
            flow = _SignIn(owner)
            pending = flow
            loop = asyncio.get_running_loop()
            return_url = browser_return_url(
                request.headers.get("Origin"),
                f"{request.scheme}://{request.host}",
                same_origin=_same_origin(request),
            )

            def ready(url: str) -> None:
                def publish() -> None:
                    flow.url = url
                    flow.ready.set()

                loop.call_soon_threadsafe(publish)

            async def login() -> None:
                assert account is not None and browser is not None
                try:
                    await asyncio.to_thread(
                        account.login,
                        open_browser=ready,
                        sign_in=flow.attempt,
                        return_url=return_url,
                    )
                    identity = await asyncio.to_thread(account.authenticated_identity)
                    if identity is not None and identity[1].startswith(AGENT_ID_PREFIX):
                        flow.error = "account-sign-in-failed"
                    elif identity is not None and browser.revision == flow.owner:
                        session_id, subject = identity
                        browser.native_session = session_id
                        browser.principal = replace(
                            cast(Principal, browser.initiator),
                            principal_id=subject,
                            browser_session_id=browser.revision,
                            issuer=account.services.identity_base,
                        )
                except AccountSignInDenied:
                    flow.error = "account-sign-in-denied"
                except AccountSignInExpired:
                    flow.error = "account-sign-in-expired"
                except (AccountError, OSError):
                    flow.error = "account-sign-in-failed"
                finally:
                    flow.ready.set()

            flow.task = asyncio.create_task(login())
            try:
                await flow.ready.wait()
            except asyncio.CancelledError:
                await stop(owner)
                raise
            if not flow.url or flow.task.done():
                response = reply(await snapshot(request), 409)
            else:
                response = reply({**await snapshot(request), "authorizationUrl": flow.url}, 202)
            browser.cookie(response, request)
            return response

    async def cancel(request: web.Request) -> web.Response:
        owner = authority(request)
        async with control:
            was_pending = (
                pending is not None and pending.task is not None and not pending.task.done()
            )
            await stop(owner)
            if was_pending and browser is not None:
                await revoke_pack_session()
                browser.end()
            response = reply(await snapshot(request))
            if was_pending:
                response.del_cookie(_COOKIE, path="/")
            return response

    async def code(request: web.Request) -> web.Response:
        owner = authority(request)
        if not local_browser(request):
            return reply({"error": "account-sign-in-requires-engine-machine"}, 409)
        async with control:
            flow = pending
            if flow is None or flow.task is None or flow.task.done():
                flow = None
            if flow is not None and flow.owner != owner:
                return reply({"error": "account-sign-in-owner-required"}, 403)
            if flow is None or not flow.attempt.code:
                return reply({"error": "account-sign-in-code-unavailable"}, 409)
            return reply({"code": flow.attempt.code})

    async def sign_out(request: web.Request) -> web.Response:
        owner = authority(request)
        async with control:
            await stop(owner)
            if account is not None:
                try:
                    await asyncio.to_thread(account.logout)
                except (AccountError, OSError):
                    return reply({"error": "account-sign-out-failed"}, 503)
            if browser is not None:
                # Native logout already withdrew the credential, so an absent
                # manager cannot turn successful native logout into a false failure.
                try:
                    await revoke_pack_session()
                except EndpointError:
                    pass
                browser.end()
            response = reply(await snapshot(request))
            response.del_cookie(_COOKIE, path="/")
            return response

    async def remote_projects(request: web.Request, body: RemoteProjectsBody) -> web.Response:
        authority(request)
        principal = principal_for(request)
        if (
            browser is None
            or not local_browser(request)
            or not browser.owns(request)
            or not browser.current(principal)
            or browser.native_session is None
        ):
            raise _account_error(403, "account-session-ended")
        if browser.remote is None:
            browser.remote = RemoteProjects(
                browser.account, browser.native_session, principal.principal_id
            )
        remote = browser.remote
        try:
            result = await remote.request(body)
        except (ValueError, OSError, StoreLockTimeout):
            raise _account_error(409, "project-unavailable") from None
        if browser.remote is not remote or not browser.current(principal):
            raise _account_error(403, "account-session-ended")
        return reply(result)

    async def project_choices(request: web.Request) -> web.Response:
        authority(request)
        if account is None:
            return reply({"error": "account-unavailable"}, 409)
        async with control:
            if pending is not None and pending.task is not None and not pending.task.done():
                return reply({"error": "account-sign-in-pending"}, 409)
            try:
                rows = await asyncio.to_thread(account.projects)
                projects: list[dict[str, object]] = []
                for row in rows:
                    identifier = str(UUID(str(row.get("id", ""))))
                    name = row.get("display_name")
                    projects.append(
                        {
                            "id": identifier,
                            "displayName": name.strip() or None
                            if isinstance(name, str) and len(name) <= 2048
                            else None,
                        }
                    )
                client = request.app.get(PROJECTS_KEY)
                if client is not None:
                    names = {
                        row["id"]: row["displayName"]
                        for row in projects
                        if row["displayName"] is not None
                    }
                    cursor = ""
                    while True:
                        page = await client.call("projects.list", cursor=cursor)
                        for project in cast("list[dict[str, object]]", page["items"]):
                            link = project.get("accountProject")
                            if (
                                not isinstance(link, dict)
                                or link.get("issuer") != account.services.identity_base
                            ):
                                continue
                            name = names.get(link.get("id"))
                            if name is None or link.get("displayName") == name:
                                continue
                            try:
                                await client.call(
                                    "projects.patch",
                                    id=project["id"],
                                    revision=project["revision"],
                                    patch={"accountProject": {**link, "displayName": name}},
                                )
                            except LibraryError as error:
                                if error.code != "stale":
                                    raise
                        next_cursor = page["cursor"]
                        if next_cursor is None:
                            break
                        cursor = cast("str", next_cursor)
                return reply({"issuer": account.services.identity_base, "projects": projects})
            except (ValueError, OSError, LibraryError):
                return reply({"error": "account-projects-unavailable"}, 503)

    async def link_project(
        request: web.Request, params: AccountProjectParams, body: AccountLinkBody
    ) -> web.Response:
        authority(request)
        identifier = str(UUID(body.account_project)) if body.account_project is not None else None
        client = request.app.get(PROJECTS_KEY)
        if client is None:
            return reply({"error": "project-library-unavailable"}, 503)
        async with control:
            if pending is not None and pending.task is not None and not pending.task.done():
                return reply({"error": "account-sign-in-pending"}, 409)
            try:
                result = await client.call("projects.get", id=params.project)
                project = cast("dict[str, object] | None", result["project"])
                if project is None or project["deleted"]:
                    return reply({"error": "project-unavailable"}, 404)
                if project["revision"] != body.revision:
                    return reply({"error": "project-changed"}, 409)
                link = None
                if identifier is not None:
                    if account is None:
                        return reply({"error": "account-unavailable"}, 409)
                    link = await asyncio.to_thread(account.project_link, identifier)
                    if link is None:
                        return reply({"error": "account-project-unavailable"}, 400)
                result = await client.call(
                    "projects.patch",
                    id=params.project,
                    revision=body.revision,
                    patch={"accountProject": link},
                )
                return reply(result)
            except LibraryError as error:
                status = {"stale": 409, "missing": 404, "invalid": 400}.get(error.code, 503)
                return reply({"error": "account-project-save-failed"}, status)
            except (ValueError, OSError):
                return reply({"error": "account-projects-unavailable"}, 503)

    async def cleanup(_: web.Application) -> None:
        await stop(None)

    app[ACCOUNT_KEY] = AccountControls(
        status, project_choices, link_project, start, cancel, code, sign_out, remote_projects
    )
    install_routes(app, account_routes)
    app.on_cleanup.append(cleanup)
