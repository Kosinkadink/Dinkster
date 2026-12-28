"""Bounded partner operations, never worker-selected HTTP or signing authority."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Protocol

PARTNER_OPERATIONS_VERSION = 1
PARTNER_CHUNK_BYTES = 1024 * 1024
PARTNER_DOCUMENT_BYTES = 256 * 1024
PARTNER_MEDIA_BYTES = 64 * 1024 * 1024
PARTNER_OPERATIONS = frozenset({"submit", "poll", "cancel", "upload", "read"})
PARTNER_GENERATION_NODES = frozenset(
    {
        "dinkster.remote.nanobanana3.image",
        "dinkster.remote.kling45.video",
        "dinkster.remote.seedance26.video",
    }
)


class PartnerOperation(Protocol):
    async def __call__(
        self, operation: str, document: Mapping[str, object], payload: bytes = b""
    ) -> tuple[dict[str, object], bytes]: ...


def validate_partner_message(document: Mapping[str, object], payload: bytes) -> None:
    if len(payload) > PARTNER_CHUNK_BYTES:
        raise ValueError("Partner media chunk exceeds the transfer limit")
    try:
        encoded = json.dumps(document, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError):
        raise ValueError("Invalid partner operation document") from None
    if len(encoded) > PARTNER_DOCUMENT_BYTES:
        raise ValueError("Partner document exceeds the transfer limit")
