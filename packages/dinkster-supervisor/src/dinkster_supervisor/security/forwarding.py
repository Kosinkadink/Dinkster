"""Request-bound caller assertions for a private entry-to-engine connection.

The entry authenticates the visitor. A loopback hop never establishes locality.
This is the caller boundary shared with Home, not a new permission vocabulary.
"""

from __future__ import annotations

import base64
import hashlib
import time
from typing import cast

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .signatures import sign_envelope, verify_envelope

CALLER_HEADER = "X-Dinkster-Caller"
_FORMAT = "dinkster.forwarded-caller/2"
_LIFETIME = 30


def sign_caller(
    key: Ed25519PrivateKey,
    principal: dict[str, object],
    *,
    method: str,
    target: str,
    local_to_machine: bool,
) -> str:
    """Sign an entry-resolved principal, never public client headers."""
    return base64.b64encode(
        sign_envelope(
            {
                "format": _FORMAT,
                "method": method,
                "target": target,
                "principal": principal,
                "localToMachine": local_to_machine,
                "expiresAt": time.time() + _LIFETIME,
            },
            key,
        )
    ).decode("ascii")


def verify_caller(
    public_key: bytes, header: str, *, method: str, target: str
) -> tuple[dict[str, object], bool]:
    """Accept only the independently pinned entry for this exact request."""
    if len(header) > 32_768:
        raise ValueError("invalid forwarded caller")
    payload = verify_envelope(
        base64.b64decode(header, validate=True),
        {"sha256:" + hashlib.sha256(public_key).hexdigest(): public_key},
    )
    expiry, local, principal = (
        payload.get("expiresAt"),
        payload.get("localToMachine"),
        payload.get("principal"),
    )
    now = time.time()
    if (
        set(payload) != {"format", "method", "target", "principal", "localToMachine", "expiresAt"}
        or payload["format"] != _FORMAT
        or payload["method"] != method
        or payload["target"] != target
        or type(expiry) not in (int, float)
        or not now < cast(float, expiry) <= now + _LIFETIME
        or type(local) is not bool
        or not isinstance(principal, dict)
        or cast("dict[str, object]", principal).get("local") is not local
    ):
        raise ValueError("invalid forwarded caller")
    return cast("dict[str, object]", principal), local
