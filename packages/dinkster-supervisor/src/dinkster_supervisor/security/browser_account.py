"""Browser ownership and native-session validity shared with the public entry."""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from typing import Protocol

from aiohttp import web

from .auth import BROWSER_ORIGINS_KEY
from .principals import Principal

ACCOUNT_COOKIE = "dinkster_account"


class NativeSession(Protocol):
    def matches_session(self, session_id: str) -> bool: ...


def same_origin(request: web.Request) -> bool:
    # A private engine sees its proxy's Host rather than the browser origin.
    # WebSocket handshakes lack Sec-Fetch-Site, so allowed origins also count.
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
class BrowserAccount:
    account: NativeSession
    token: str = field(default="", repr=False)
    revision: str = field(default_factory=lambda: secrets.token_hex(16))
    native_session: str | None = field(default=None, repr=False)
    principal: Principal | None = None
    initiator: Principal | None = None

    def owns(self, request: web.Request) -> bool:
        token = request.cookies.get(ACCOUNT_COOKIE, "")
        return bool(self.token) and secrets.compare_digest(token.encode(), self.token.encode())

    def begin(self, principal: Principal) -> None:
        if principal.browser_session_id == self.revision and self.initiator is not None:
            principal = self.initiator
        self.token = secrets.token_urlsafe(32)
        self.revision = secrets.token_hex(16)
        self.native_session = None
        self.principal = None
        self.initiator = principal

    def end(self) -> None:
        self.token = ""
        self.revision = secrets.token_hex(16)
        self.native_session = None
        self.principal = None
        self.initiator = None

    def current(self, principal: Principal) -> bool:
        if principal.browser_session_id != self.revision or self.native_session is None:
            return False
        if not self.account.matches_session(self.native_session):
            self.end()
            return False
        return True

    def authenticate(self, request: web.Request) -> Principal | None:
        if ACCOUNT_COOKIE not in request.cookies:
            return None
        if not same_origin(request):
            raise web.HTTPForbidden(
                text='{"error":"same-origin-required"}', content_type="application/json"
            )
        if self.owns(request) and self.principal is not None and self.current(self.principal):
            return self.principal
        if self.owns(request) and self.principal is None:
            return None
        # Account controls clear a stale binding without granting account authority.
        if request.path in {"/api/account", "/api/account/sign-in", "/api/account/sign-out"}:
            return None
        raise web.HTTPUnauthorized(
            text='{"error":"account-session-ended"}', content_type="application/json"
        )

    def cookie(self, response: web.Response, request: web.Request) -> None:
        response.set_cookie(
            ACCOUNT_COOKIE,
            self.token,
            httponly=True,
            secure=request.secure,
            samesite="Strict",
            path="/",
        )
