"""Asset identity: a canonical content digest (DESIGN 3.12).

Identity is a property of bytes - it survives renames, moves, duplicate
copies, and machine hops. The canonical form is ``blake3:<64 hex>``,
deliberately the same form ComfyUI's asset database uses, so digests
interoperate with hashes the existing ecosystem already computed.
"""

from __future__ import annotations

import mmap
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

from dinkster_store.primitives import open_read

if TYPE_CHECKING:
    from blake3 import blake3

DIGEST_PREFIX = "blake3:"
_DIGEST_RE = re.compile(r"^blake3:[0-9a-f]{64}$")

CHUNK_SIZE = 8 * 1024 * 1024
"""Hash files in 8 MiB chunks (matches ComfyUI's scanner) - bounded memory
regardless of file size."""


class AssetError(Exception):
    """An asset could not be identified, cataloged, or materialized."""


def is_digest(text: str) -> bool:
    return _DIGEST_RE.match(text) is not None


def require_digest(text: str) -> str:
    if not is_digest(text):
        raise AssetError(f"not a canonical asset digest (expected 'blake3:<64 hex>'): {text!r}")
    return text


def _blake3() -> type[blake3]:
    """Lazy: hashing happens where Dinkster proper runs (blake3 installed);
    workers that only *resolve* digests - compat children riding a foreign
    interpreter via PYTHONPATH - never need it."""
    try:
        from blake3 import blake3 as hasher
    except ImportError:  # pragma: no cover - environment-specific
        raise AssetError(
            "computing asset digests requires the 'blake3' package, which "
            "is not installed in this interpreter; compute digests where "
            "Dinkster is installed (workers resolve pre-indexed digests only)"
        ) from None
    return hasher


def new_hasher() -> blake3:
    """A fresh incremental hasher for streaming digest computation (vault
    ingest, resumable scans). Same lazy-import posture as digest_file."""
    return _blake3()()


def digest_open_file(handle: BinaryIO) -> str:
    """Digest everything behind an open descriptor in one mapped pass shared by every core.

    Going through the descriptor keeps the digest bound to the file the caller
    holds open, whatever its path names by now. Streamed updates of a mebibyte
    hash on one core, and splitting each of them over the cores is slower than
    that; one pass over the whole file is several times faster. The caller owns
    the file: truncating a mapped file from elsewhere faults the reader."""
    blake3 = _blake3()
    hasher = blake3(max_threads=blake3.AUTO)
    if os.fstat(handle.fileno()).st_size:
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as view:
            hasher.update(view)
    return DIGEST_PREFIX + hasher.hexdigest()


def digest_bytes(data: bytes) -> str:
    return DIGEST_PREFIX + _blake3()(data).hexdigest()


def digest_file(
    path: Path, *, progress: Callable[[], None] | None = None, parallel: bool = False
) -> str:
    blake3 = _blake3()
    hasher = blake3(max_threads=blake3.AUTO) if parallel else blake3()
    with open_read(path, "rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            hasher.update(chunk)
            if progress is not None:
                progress()
    return DIGEST_PREFIX + hasher.hexdigest()
