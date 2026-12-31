"""Opt-in editor cookies backed by one exact Identity browser session."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import secrets
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from uuid import UUID

from aiohttp import ClientError, web
from dinkster_server.auth import Principal
from dinkster_store.http_endpoints import EndpointError

from .account import AccountError
from .sign_in_page import sign_in_page

_HEX = re.compile(r"[0-9a-f]{64}\Z")
_COOKIE = "dinkster_editor"
_PENDING = "dinkster_editor_login"
_HEADERS = {"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}


def _project_authority(snapshot: Mapping[str, object]) -> str:
    # Run metadata changes do not revoke a project's browser authority.
    return json.dumps(
        {key: snapshot.get(key) for key in ("id", "uid", "accountProject")}, sort_keys=True
    )


@dataclass
class _Login:
    project: str
    project_authority: str
    scope: str
    origin: str
    tab: str = field(repr=False)
    ticket: str = field(default_factory=lambda: secrets.token_hex(32), repr=False)
    deadline: float = field(default_factory=lambda: time.time() + 60)
    attestation: dict[str, object] | None = field(default=None, repr=False)
    principal: Principal | None = None
    checked: float = 0
    ended: bool = False


class EditorBrowserLogin:
    def __init__(
        self,
        origin: str | Callable[[web.Request], str],
        issuer: str,
        project: Callable[
            [web.Application, str, str | None], Awaitable[tuple[dict[str, object], str]]
        ],
        private: Callable[[str, Mapping[str, object]], Awaitable[dict[str, object]]],
    ) -> None:
        self.origin, self.issuer = origin, issuer
        self._project, self._private = project, private
        self._pending: dict[str, _Login] = {}
        self._sessions: dict[str, _Login] = {}
        self._app: web.Application | None = None

    def install(self, app: web.Application) -> None:
        self._app = app

        async def refresh() -> None:
            while True:
                await asyncio.sleep(1)
                for cookie, login in tuple(self._sessions.items()):
                    if not await self._refresh(login):
                        self._sessions.pop(cookie, None)

        async def lifecycle(app: web.Application):
            task = asyncio.create_task(refresh())
            try:
                yield
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                self._sessions.clear()
                self._pending.clear()

        app.cleanup_ctx.append(lifecycle)

    def _origin(self, request: web.Request) -> str:
        origin = self.origin(request) if callable(self.origin) else self.origin
        if (
            request.headers.get("Sec-Fetch-Site") == "cross-site"
            or request.headers.get("Origin") != origin
            or "Authorization" in request.headers
        ):
            raise EndpointError(403, "login-browser-required", "Use the initiating browser.")
        return origin

    async def start(self, request: web.Request, project: str) -> web.Response:
        origin = self._origin(request)
        now = time.time()
        self._pending = {k: v for k, v in self._pending.items() if v.deadline > now}
        self._sessions = {
            k: v
            for k, v in self._sessions.items()
            if v.principal is not None and (v.principal.expires_at or 0) > now
        }
        if len(self._pending) + len(self._sessions) >= 128:
            raise EndpointError(503, "login-limit", "Too many browser sessions.")
        snapshot, scope = await self._project(request.app, project, None)
        cookie, tab = secrets.token_hex(32), secrets.token_hex(32)
        login = _Login(
            project,
            _project_authority(snapshot),
            scope,
            origin,
            hashlib.sha256(tab.encode()).hexdigest(),
        )
        value = await self._private(
            "start", {"ticket": login.ticket, "project_id": scope[8:], "origin": origin}
        )
        if value:
            raise EndpointError(503, "login-unavailable", "Sign-in could not start.")
        self._pending[cookie] = login
        response = web.json_response({"ticket": login.ticket, "tab": tab}, headers=_HEADERS)
        response.set_cookie(
            _PENDING, cookie, secure=True, httponly=True, samesite="strict", path="/", max_age=60
        )
        return response

    def _attest(self, login: _Login, value: dict[str, object]) -> Principal:
        sub, grants, expires = value.get("sub"), value.get("grants"), value.get("expires_at")
        login_id = value.get("login_id")
        if (
            not isinstance(login_id, str)
            or not _HEX.fullmatch(login_id)
            or not isinstance(sub, str)
            or not sub.startswith("u_")
            or not isinstance(grants, list)
            or not all(isinstance(g, str) for g in grants)
            or "jobs:submit" not in grants
            or type(expires) is not int
            or not time.time() < expires <= time.time() + 900
            or value.get("iss") != self.issuer
            or value.get("project_id") != login.scope[8:]
        ):
            raise AccountError("Invalid browser login attestation")
        try:
            if str(UUID(sub[2:])) != sub[2:]:
                raise ValueError()
        except ValueError:
            raise AccountError("Invalid browser login subject") from None
        return Principal(
            sub,
            {login.scope: frozenset(grants)},
            expires_at=expires,
            browser_session_id=login_id,
            issuer=self.issuer,
        )

    async def finish(self, request: web.Request, code: str) -> web.Response:
        origin = self._origin(request)
        cookie = request.cookies.get(_PENDING, "")
        login = self._pending.get(cookie)
        tab = request.headers.get("X-Dinkster-Run-Tab", "")
        if (
            login is None
            or login.origin != origin
            or login.deadline <= time.time()
            or not _HEX.fullmatch(tab)
            or not _HEX.fullmatch(code)
            or not secrets.compare_digest(login.tab, hashlib.sha256(tab.encode()).hexdigest())
        ):
            raise EndpointError(403, "login-ended", "The original sign-in ended.")
        # Consume before I/O: loss or concurrent finish never redeems twice.
        self._pending.pop(cookie)
        try:
            value = await self._private("redeem", {"ticket": login.ticket, "code": code})
            principal = self._attest(login, value)
            snapshot, scope = await self._project(request.app, login.project, None)
            if (_project_authority(snapshot), scope) != (login.project_authority, login.scope):
                raise AccountError("The linked project changed")
        except (AccountError, ValueError, TimeoutError, ClientError, OSError):
            raise EndpointError(403, "login-ended", "Sign in again from this browser.") from None
        login.attestation, login.principal = value, principal
        login.checked = time.monotonic()
        session = secrets.token_hex(32)
        self._sessions[session] = login
        response = web.json_response({"project": login.project}, headers=_HEADERS)
        response.del_cookie(_PENDING, path="/")
        response.set_cookie(
            _COOKIE,
            session,
            secure=True,
            httponly=True,
            samesite="strict",
            path="/",
            max_age=max(1, int((principal.expires_at or 0) - time.time())),
        )
        return response

    async def _refresh(self, login: _Login) -> bool:
        principal = login.principal
        if login.ended or principal is None or (principal.expires_at or 0) <= time.time():
            login.ended = True
            login.checked = 0
            return False
        assert self._app is not None
        try:
            value = await self._private("current", {"login_id": principal.browser_session_id})
            self._attest(login, value)
            snapshot, scope = await self._project(self._app, login.project, None)
            if value != login.attestation or (_project_authority(snapshot), scope) != (
                login.project_authority,
                login.scope,
            ):
                raise AccountError("Browser project authority changed")
        except (AccountError, EndpointError, ValueError, TimeoutError, ClientError, OSError):
            login.ended = True
            login.checked = 0
            return False
        if login.ended:
            return False
        login.checked = time.monotonic()
        return True

    async def authenticate(self, request: web.Request) -> Principal | None:
        cookie = request.cookies.get(_COOKIE)
        if cookie is None:
            return None
        login = self._sessions.get(cookie)
        if login is None:
            raise EndpointError(401, "account-session-ended", "The browser session ended.")
        origin = request.headers.get("Origin")
        if (
            request.headers.get("Sec-Fetch-Site") == "cross-site"
            or (origin is not None and origin != login.origin)
            or (request.method not in {"GET", "HEAD"} and origin != login.origin)
        ):
            raise EndpointError(403, "login-browser-required", "Use the signed-in editor.")
        if not await self._refresh(login):
            self._sessions.pop(cookie, None)
            raise EndpointError(401, "account-session-ended", "The browser session ended.")
        return login.principal

    async def recheck(self, principal: Principal) -> bool:
        for login in tuple(self._sessions.values()):
            if login.principal == principal:
                return await self._refresh(login)
        return False

    def current(self, principal: Principal) -> bool:
        return any(
            login.principal == principal
            and not login.ended
            and login.checked > time.monotonic() - 2
            and (principal.expires_at or 0) > time.time()
            for login in self._sessions.values()
        )

    def signed_in(self, principal_id: str) -> Principal | None:
        # A browser session never grants ambient machine-account authority.
        return None

    async def page(self, request: web.Request, project: str) -> web.Response:
        await self._project(request.app, project, None)
        origin = self.origin(request) if callable(self.origin) else self.origin
        body, headers = sign_in_page(
            "Sign in to the editor", "Continue with your Identity browser session.", origin
        )
        nonce = secrets.token_hex(16)
        script = """
const originURL = __ISSUER__, project = __PROJECT__;
const action = document.querySelector('a'), message = document.querySelector('p');
action.textContent = 'Sign in'; action.href = '#';
action.onclick = async event => {
  event.preventDefault();
  const popup = window.open(originURL + '/v1/run-consent/login', 'dinkster-editor-login',
                            'popup,width=560,height=700');
  if (!popup) { message.textContent = 'Allow the sign-in popup and try again.'; return; }
  let binding, ready = false, ended = false;
  const send = () => { if (ready && binding) popup.postMessage(
    {type:'dinkster-login',ticket:binding.ticket}, originURL); };
  const close = () => {
    ended = true; popup.close(); window.removeEventListener('message', receive);
  };
  const receive = async event => {
    if (ended || event.source !== popup || event.origin !== originURL) return;
    if (event.data?.type === 'dinkster-login-ready') { ready = true; send(); }
    if (event.data?.type === 'dinkster-login-error') {
      close(); message.textContent = 'Sign-in was refused. Sign in to Identity and try again.';
    }
    if (event.data?.type !== 'dinkster-login-code' || !binding) return;
    close();
    try {
      const result = await fetch('/api/run-consent/login/finish', {method:'POST',
        headers:{'Content-Type':'application/json','X-Dinkster-Run-Tab':binding.tab},
        body:JSON.stringify({code:event.data.code})});
      if (!result.ok) throw new Error();
      const value = await result.json();
      location.replace('/?dinksterProject=' + encodeURIComponent(value.project));
    } catch { message.textContent = 'Sign-in ended. Try again.'; }
  };
  window.addEventListener('message', receive);
  setTimeout(() => {
    if (!ended) { close(); message.textContent = 'Sign-in expired. Try again.'; }
  }, 60000);
  try {
    const result = await fetch('/api/run-consent/login/start', {method:'POST',
      headers:{'Content-Type':'application/json'}, body:JSON.stringify({project})});
    if (!result.ok) throw new Error();
    binding = await result.json(); send();
  } catch { close(); message.textContent = 'Sign-in could not start. Try again.'; }
};
""".replace("__ISSUER__", json.dumps(self.issuer)).replace("__PROJECT__", json.dumps(project))
        # JSON script values cannot terminate the surrounding script element.
        script = script.replace("<", "\\u003c")
        body = body.replace(
            b"</body>", f'<script nonce="{nonce}">{script}</script></body>'.encode()
        )
        body = body.replace(b"script-src 'none'", f"script-src 'nonce-{nonce}'".encode()).replace(
            b"connect-src 'none'", b"connect-src 'self'"
        )
        headers["Content-Security-Policy"] = (
            headers["Content-Security-Policy"]
            .replace("script-src 'none'", f"script-src 'nonce-{nonce}'")
            .replace("connect-src 'none'", "connect-src 'self'")
        )
        return web.Response(body=body, headers=headers)
