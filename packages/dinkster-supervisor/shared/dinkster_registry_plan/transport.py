"""Registry transport shared by setup and engine pack operations."""

from __future__ import annotations

import hashlib
import http.client
import logging
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import TYPE_CHECKING

from dinkster_registry import InstallError, LockedPack, artifact_digest

if TYPE_CHECKING:
    from .registry import StaticPackIndex

RegistryFetcher = Callable[[LockedPack], bytes]
DEFAULT_REGISTRY_TIMEOUT = 60.0


def read_registry_response(
    request: urllib.request.Request, *, timeout: float, limit: int | None = None
) -> tuple[bytes, str]:
    """Retry interrupted GETs, leaving HTTP and payload validation to the caller."""
    logger = logging.getLogger(__name__)
    host = urllib.parse.urlsplit(request.full_url).hostname
    attempt = 1
    while True:
        logger.info("Registry GET %s attempt %d/3", host, attempt)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                payload = response.read(limit)
                warning = response.headers.get("Warning", "")
        except urllib.error.HTTPError:
            raise
        except (OSError, urllib.error.URLError, http.client.IncompleteRead) as exc:
            reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            if not isinstance(
                reason, (TimeoutError, ConnectionError, ssl.SSLEOFError, http.client.IncompleteRead)
            ):
                raise
            logger.warning(
                "Registry GET %s attempt %d/3 interrupted (%s); %s",
                host,
                attempt,
                type(reason).__name__,
                "retrying" if attempt < 3 else "exhausted",
            )
            if attempt == 3:
                raise
            time.sleep(attempt)
            attempt += 1
        else:
            if attempt > 1:
                logger.warning("Registry GET %s attempt %d/3 completed", host, attempt)
            return payload, warning


def http_registry_fetcher(
    endpoint: str,
    *,
    token: str = "",
    timeout: float = DEFAULT_REGISTRY_TIMEOUT,
    index: StaticPackIndex | None = None,
) -> RegistryFetcher:
    """Acquire a hash-pinned wheel using only the registry's static prefix."""
    from .registry import NamedRegistry, StaticPackIndex, static_pack_release, static_release_wheel

    base = endpoint.rstrip("/")
    if not base.startswith(("http://", "https://")):
        raise InstallError(f"registry endpoint {endpoint!r} must be an http(s) URL")
    index = index or StaticPackIndex()

    def fetch(entry: LockedPack) -> bytes:
        headers = {"User-Agent": "dinkster-pack"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            registry = NamedRegistry("", base)
            fields = static_pack_release(
                registry, entry.pack, entry.version, timeout=timeout, token=token, index=index
            )
            wheel, digest = static_release_wheel(registry, fields)
            if digest != entry.artifact_digest:
                raise ValueError("wheel.digest-mismatch: index differs from locked release")
            request = urllib.request.Request(wheel.url, headers=headers)
            data, _ = read_registry_response(request, timeout=timeout, limit=wheel.size + 1)
            if len(data) != wheel.size or hashlib.sha256(data).hexdigest() != wheel.sha256:
                raise ValueError("wheel.hash-mismatch: bytes differ from published size or sha256")
            if artifact_digest(data) != entry.artifact_digest:
                raise ValueError("wheel.digest-mismatch: bytes differ from locked release")
            return data
        except (
            OSError,
            urllib.error.URLError,
            http.client.IncompleteRead,
            ValueError,
            InstallError,
        ) as exc:
            raise InstallError(
                f"registry download of {entry.pack}@{entry.version} from {base} failed: {exc}"
            ) from exc

    return fetch
