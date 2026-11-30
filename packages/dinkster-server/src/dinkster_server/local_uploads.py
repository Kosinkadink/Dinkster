"""Upload-only capabilities proved on a private, non-proxied loopback listener."""

from __future__ import annotations

import hashlib
import secrets
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import cast
from urllib.parse import urlsplit

from aiohttp import web

from .auth import principal_for

SESSION_HEADER = "X-Dinkster-Upload-Session"
PROOF_HEADER = "X-Dinkster-Local-Upload"
_TTL = 60
_LEASE_TTL = 300
_MAX_PENDING = 256
_MAX_LEASES = 256


async def _body(request: web.Request) -> dict[str, object]:
    try:
        value: object = await request.clone(client_max_size=4096).json()
    except ValueError as error:
        raise web.HTTPBadRequest() from error
    if not isinstance(value, dict):
        raise web.HTTPBadRequest()
    return cast("dict[str, object]", value)


@dataclass
class _Challenge:
    binding: tuple[str, ...]
    origin: str
    expires: float
    proof: str | None = None


class LocalUploads:
    def __init__(self, trusted_origins: Sequence[str]) -> None:
        self.port: int | None = None
        self.trusted_origins = frozenset(origin for origin in trusted_origins if origin != "*")
        self.pending: dict[str, _Challenge] = {}
        self.leases: dict[str, tuple[tuple[str, ...], float]] = {}

    def _prune(self) -> None:
        now = time.monotonic()
        self.pending = {key: value for key, value in self.pending.items() if value.expires > now}
        self.leases = {key: value for key, value in self.leases.items() if value[1] > now}

    def _binding(self, request: web.Request) -> tuple[str, ...] | None:
        session = request.headers.get(SESSION_HEADER, "")
        if len(session) != 64 or any(c not in "0123456789abcdef" for c in session):
            return None
        principal = principal_for(request)
        credential = (
            request.headers.get("Authorization", "") + "\0" + request.headers.get("Cookie", "")
        )
        return (
            principal.principal_id,
            principal.session_id or "",
            principal.browser_session_id or "",
            hashlib.sha256(credential.encode()).hexdigest(),
            session,
        )

    def permits(self, request: web.Request) -> bool:
        self._prune()
        lease = self.leases.get(request.headers.get(PROOF_HEADER, ""))
        return lease is not None and lease[0] == self._binding(request)

    async def challenge(self, request: web.Request) -> web.Response:
        self._prune()
        binding = self._binding(request)
        if self.port is None or binding is None:
            raise web.HTTPForbidden()
        if len(self.pending) >= _MAX_PENDING:
            raise web.HTTPTooManyRequests()
        body = await _body(request)
        origin = body.get("origin")
        if not isinstance(origin, str) or len(origin) > 2048:
            raise web.HTTPBadRequest()
        parsed = urlsplit(origin)
        transport = request.transport
        address = transport.get_extra_info("sockname") if transport is not None else None
        direct_origin = None
        if address is not None:
            host = request.url.host
            if host is not None:
                host = f"[{host}]" if ":" in host else host
                direct_origin = f"{request.scheme}://{host}:{address[1]}"
                if address[1] == (443 if request.secure else 80):
                    direct_origin = f"{request.scheme}://{host}"
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
            or parsed.username is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or request.headers.get("Origin", origin) != origin
            or (origin not in self.trusted_origins and origin != direct_origin)
        ):
            raise web.HTTPBadRequest()
        token = secrets.token_urlsafe(32)
        self.pending[token] = _Challenge(binding, origin, time.monotonic() + _TTL)
        return web.json_response(
            {"challenge": token, "port": self.port}, headers={"Cache-Control": "no-store"}
        )

    async def prove(self, request: web.Request) -> web.Response:
        self._prune()
        transport = request.transport
        peer = transport.get_extra_info("peername") if transport is not None else None
        if (
            request.headers.getall("Host", []) != [f"127.0.0.1:{self.port}"]
            or not peer
            or peer[0] != "127.0.0.1"
        ):
            raise web.HTTPForbidden()
        origin = request.headers.get("Origin", "")
        cors = {
            "Access-Control-Allow-Origin": origin,
            "Access-Control-Allow-Methods": "POST",
            "Access-Control-Allow-Headers": "Content-Type",
            "Access-Control-Allow-Private-Network": "true",
            "Cache-Control": "no-store",
            "Vary": "Origin",
        }
        if request.method == "OPTIONS":
            return web.Response(status=204, headers=cors)
        if request.content_type != "application/json":
            raise web.HTTPUnsupportedMediaType()
        body = await _body(request)
        token = body.get("challenge")
        challenge = self.pending.get(token) if isinstance(token, str) else None
        if challenge is None or challenge.origin != origin or challenge.proof is not None:
            raise web.HTTPForbidden()
        challenge.proof = secrets.token_urlsafe(32)
        return web.json_response({"proof": challenge.proof}, headers=cors)

    async def redeem(self, request: web.Request) -> web.Response:
        self._prune()
        body = await _body(request)
        token = body.get("challenge")
        proof = body.get("proof")
        challenge = self.pending.get(token) if isinstance(token, str) else None
        if (
            not isinstance(token, str)
            or challenge is None
            or challenge.binding != self._binding(request)
            or challenge.proof is None
            or not isinstance(proof, str)
            or not secrets.compare_digest(challenge.proof, proof)
            or request.headers.get("Origin", challenge.origin) != challenge.origin
        ):
            raise web.HTTPForbidden()
        if len(self.leases) >= _MAX_LEASES:
            raise web.HTTPTooManyRequests()
        del self.pending[token]
        capability = secrets.token_urlsafe(32)
        self.leases[capability] = (challenge.binding, time.monotonic() + _LEASE_TTL)
        return web.json_response(
            {"capability": capability, "expiresIn": _LEASE_TTL},
            headers={"Cache-Control": "no-store"},
        )

    async def listener(self, _app: web.Application) -> AsyncIterator[None]:
        private = web.Application(client_max_size=4096)
        private.router.add_post("/prove", self.prove)
        private.router.add_options("/prove", self.prove)
        runner = web.AppRunner(private, access_log=None)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            self.port = runner.addresses[0][1]
            yield
        finally:
            self.port = None
            self.pending.clear()
            self.leases.clear()
            await runner.cleanup()


LOCAL_UPLOADS_KEY: web.AppKey[LocalUploads] = web.AppKey("local_uploads")


def install_local_uploads(app: web.Application, trusted_origins: Sequence[str]) -> None:
    uploads = LocalUploads(trusted_origins)
    app[LOCAL_UPLOADS_KEY] = uploads
    app.cleanup_ctx.append(uploads.listener)
    app.router.add_post("/api/assets/local-upload-challenge", uploads.challenge)
    app.router.add_post("/api/assets/local-upload-redeem", uploads.redeem)
