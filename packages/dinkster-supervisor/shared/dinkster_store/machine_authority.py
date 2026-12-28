"""First-ingress machine authority, carried through private proxy connections.

Machine locality grants no remote permissions. Project identities
and owner-backed agents remain the engine authenticator's responsibility.
"""

from __future__ import annotations

import base64
import hashlib
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import cast

from aiohttp import web
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .http_endpoints import EndpointError
from .http_policy import local_browser_request

CALLER_HEADER = "X-Dinkster-Machine-Caller"
TARGET_CONTEXT_HEADER = "X-Dinkster-Target-Context"
SUPERVISOR_KEY_ENV = "DINKSTER_MACHINE_SUPERVISOR_KEY"
_LEVELS = frozenset({"locked", "this-computer-only", "signed-in-people", "open"})
_LIFETIME = 30


@dataclass(frozen=True)
class MachineCaller:
    local: bool
    expires: float
    origin: str | None = None
    target_person: str | None = field(default=None, metadata={"wire_name": "target_person"})
    target_project: str | None = field(default=None, metadata={"wire_name": "target_project"})
    target_issuer: str | None = field(default=None, metadata={"wire_name": "target_issuer"})


CALLER_KEY: web.RequestKey[MachineCaller] = web.RequestKey("machine_caller")
AUTHORITY_KEY: web.AppKey[MachineAuthority] = web.AppKey("machine_authority")


def credential_verifier(request: web.Request | None) -> str:
    # Bind the assertion to the unchanged credentials the engine authenticates.
    values = [
        request.headers.getall(name, []) if request is not None else []
        for name in ("Authorization", "Cookie", "X-Dinkster-Actor-Kind")
    ]
    return hashlib.sha256(json.dumps(values).encode("utf-8")).hexdigest()


class MachineAuthority:
    """One public entry's signing key and independently pinned parent entry."""

    def __init__(self, *, level: str = "this-computer-only") -> None:
        if level not in _LEVELS:
            raise ValueError("unknown machine access level")
        self.level = level
        self._signer = Ed25519PrivateKey.generate()
        self._parent: bytes | None = None

    @property
    def public_key(self) -> str:
        return base64.b64encode(self._signer.public_key().public_bytes_raw()).decode("ascii")

    def bind_entry(self, key: str) -> None:
        """Called only through the OS-owned managed process control directory."""
        public = base64.b64decode(key, validate=True)
        if len(public) != 32 or (self._parent is not None and self._parent != public):
            raise ValueError("managed supervisor already belongs to another entry")
        self._parent = public

    def resolve(self, request: web.Request) -> MachineCaller:
        headers = request.headers.getall(CALLER_HEADER, [])
        if headers:
            if len(headers) != 1 or self._parent is None:
                raise ValueError("no trusted machine entry")
            caller = verify_caller(request, self._parent, headers[0])
        else:
            caller = MachineCaller(
                local_browser_request(request),
                time.time() + _LIFETIME,
                f"{request.scheme}://{request.host}",
            )
        # Locked withdraws even a previously admitted local caller's authority.
        return MachineCaller(
            caller.local and self.level != "locked",
            caller.expires,
            caller.origin,
            caller.target_person,
            caller.target_project,
            caller.target_issuer,
        )

    def forward(self, request: web.Request) -> dict[str, str]:
        caller = request.get(CALLER_KEY)
        if caller is None:
            return {}
        return self.forward_context(
            caller, request.method, request.rel_url.path_qs, credential_verifier(request)
        )

    def forward_context(
        self, caller: MachineCaller, method: str, target: str, verifier: str
    ) -> dict[str, str]:
        """Carry already admitted ingress facts over an owned private proxy seam."""
        payload = json.dumps(
            {
                "format": "dinkster.machine-caller/1",
                "method": method,
                "target": target,
                "credentials": verifier,
                "local": caller.local,
                "expires": min(caller.expires, time.time() + _LIFETIME),
                "origin": caller.origin,
                **(
                    {
                        "targetPerson": caller.target_person,
                        "targetProject": caller.target_project,
                        "targetIssuer": caller.target_issuer,
                    }
                    if caller.target_person is not None
                    else {}
                ),
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("ascii")
        return {
            CALLER_HEADER: base64.b64encode(self._signer.sign(payload) + payload).decode("ascii")
        }


def verify_caller(request: web.Request, key: bytes, header: str) -> MachineCaller:
    """Verify the pinned entry's exact request, never a client-supplied key."""
    if len(header) > 4096:
        raise ValueError("machine caller exceeds size limit")
    message = base64.b64decode(header, validate=True)
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(message[:64], message[64:])
    except InvalidSignature as error:
        raise ValueError("invalid machine caller") from error
    value: object = json.loads(message[64:])
    if not isinstance(value, dict):
        raise ValueError("invalid machine caller")
    record = cast("dict[str, object]", value)
    expires = record.get("expires")
    local = record.get("local")
    fields = {"format", "method", "target", "credentials", "local", "expires", "origin"}
    restrictions = {"targetPerson", "targetProject", "targetIssuer"}
    if (
        set(record) not in (fields, fields | restrictions)
        or record["format"] != "dinkster.machine-caller/1"
        or record["method"] != request.method
        or record["target"] != request.rel_url.path_qs
        or record["credentials"] != credential_verifier(request)
        or type(local) is not bool
        or (record["origin"] is not None and not isinstance(record["origin"], str))
        or any(
            record.get(name) is not None and not isinstance(record[name], str)
            for name in ("targetPerson", "targetProject", "targetIssuer")
        )
        or ((record.get("targetPerson") is None) != (record.get("targetProject") is None))
        or (record.get("targetIssuer") is not None and record.get("targetPerson") is None)
        or type(expires) not in (int, float)
        or not time.time() < cast(float, expires) <= time.time() + _LIFETIME
    ):
        raise ValueError("invalid or expired machine caller")
    return MachineCaller(
        local,
        cast(float, expires),
        record["origin"],
        cast("str | None", record.get("targetPerson")),
        cast("str | None", record.get("targetProject")),
        cast("str | None", record.get("targetIssuer")),
    )


def require_software_authority(request: web.Request) -> None:
    caller = request.get(CALLER_KEY)
    if caller is None or not caller.local or caller.expires <= time.time():
        raise EndpointError(
            403, "local-operator-required", "Pack installation requires local Manage software."
        )


def install_machine_authority(app: web.Application, authority: MachineAuthority) -> None:
    app[AUTHORITY_KEY] = authority

    @web.middleware
    async def admit(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        if request.path.startswith("/api/packs/install/") or CALLER_HEADER in request.headers:
            try:
                request[CALLER_KEY] = authority.resolve(request)
                if request.path.startswith("/api/packs/install/"):
                    require_software_authority(request)
            except ValueError:
                return EndpointError(
                    403, "invalid-machine-caller", "Invalid machine caller."
                ).response()
            except EndpointError as error:
                return error.response()
        return await handler(request)

    app.middlewares.append(admit)


def install_machine_receiver(app: web.Application, public_key: str | None) -> None:
    key = base64.b64decode(public_key, validate=True) if public_key is not None else None
    if key is not None and len(key) != 32:
        raise ValueError("invalid managed supervisor public key")

    @web.middleware
    async def receive(
        request: web.Request,
        handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
    ) -> web.StreamResponse:
        if key is not None and (
            request.path.startswith("/api/packs/install/") or CALLER_HEADER in request.headers
        ):
            headers = request.headers.getall(CALLER_HEADER, [])
            try:
                if len(headers) != 1:
                    raise ValueError("managed supervisor assertion required")
                request[CALLER_KEY] = verify_caller(request, key, headers[0])
            except ValueError:
                return EndpointError(
                    403, "invalid-machine-caller", "Invalid machine caller."
                ).response()
        return await handler(request)

    # Request-bound restrictions must be verified before normal authentication.
    app.middlewares.insert(0, receive)
