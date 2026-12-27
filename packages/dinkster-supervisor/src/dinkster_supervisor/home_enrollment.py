"""Home-owned outbound directory presence. This connector cannot forward work."""

from __future__ import annotations

import asyncio
import json
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import cast
from urllib.parse import urlsplit
from uuid import uuid4

import aiohttp
from dinkster_store.primitives import atomic_write, read_text

from .home_remote_access import RemoteAccessConsent


@dataclass(frozen=True)
class EnrollmentBody:
    identity: str
    subject: str
    name: str
    revision: str

    def __post_init__(self) -> None:
        url = urlsplit(self.identity)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or (url.scheme == "http" and url.hostname not in {"127.0.0.1", "::1", "localhost"})
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or url.path not in {"", "/"}
            or not self.subject
            or not 1 <= len(self.name) <= 255
        ):
            raise ValueError("enrollment requires an identity origin, account and Home name")


class HomeEnrollment:
    def __init__(self, home: Path, consent: RemoteAccessConsent) -> None:
        self._path = home / "remote-enrollment.json"
        self.consent = consent
        self.lock = asyncio.Lock()
        self.connection = "offline"
        self.wake = asyncio.Event()

    def _read(self) -> dict[str, str] | None:
        try:
            value: object = json.loads(read_text(self._path))
        except FileNotFoundError:
            return None
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError("invalid Home enrollment")
        data = cast("dict[str, object]", value)
        if set(data) != {"identity", "subject", "name", "revision", "id", "token"} or not all(
            isinstance(item, str) and item for item in data.values()
        ):
            raise ValueError("invalid Home enrollment")
        record = cast("dict[str, str]", value)
        EnrollmentBody(**{key: record[key] for key in ("identity", "subject", "name", "revision")})
        return record

    def _write(self, record: dict[str, str] | None) -> None:
        atomic_write(self._path, json.dumps(record), mode=0o600)

    def active(self, identity: str) -> dict[str, str] | None:
        record = self._read()
        if record and record["identity"] == identity and self.consent.permits(record["revision"]):
            return record
        return None

    async def prepare(self, body: EnrollmentBody) -> dict[str, str]:
        async with self.lock:
            if not self.consent.permits(body.revision):
                raise ValueError("remote consent changed; enable it again before enrollment")
            record = self._read()
            binding = {
                "identity": body.identity.rstrip("/"),
                "subject": body.subject,
                "name": body.name,
                "revision": body.revision,
            }
            if record is not None and any(record[key] != value for key, value in binding.items()):
                raise ValueError("revoke the previous Home enrollment before changing its account")
            if record is None:
                record = {**binding, "id": str(uuid4()), "token": secrets.token_urlsafe(32)}
                self._write(record)
            self.wake.set()
            return record

    def permits(self, record: dict[str, str]) -> bool:
        """A replacement or local withdrawal invalidates even an in-flight relay."""
        try:
            return self._read() == record and self.consent.permits(record["revision"])
        except (OSError, ValueError):
            return False

    def status(self) -> dict[str, object]:
        record = self._read()
        if record is None:
            return {}
        return {
            "connection": self.connection
            if self.consent.permits(record["revision"])
            else "revoking",
            "enrollmentId": record["id"],
            "subject": record["subject"],
            "execution": False,
        }

    async def pulse(self, client: aiohttp.ClientSession) -> None:
        async with self.lock:
            record = self._read()
            if record is None:
                return
            enabled = self.consent.permits(record["revision"])
        # Network delays must never hold up local consent or status requests.
        path = "/presence" if enabled else "/connection"
        async with client.request(
            "POST" if enabled else "DELETE",
            record["identity"] + "/homes/" + record["id"] + path,
            headers={"Authorization": "Bearer " + record["token"]},
            allow_redirects=False,
        ) as response:
            status = response.status
            try:
                await response.content.readexactly(16385)
            except asyncio.IncompleteReadError as error:
                raw = error.partial
            else:
                raise ValueError("identity response exceeds limit")
            value: object = json.loads(raw) if status == 200 else {}
            if not isinstance(value, dict):
                raise ValueError("invalid identity response")
            body = cast("dict[str, object]", value)
        async with self.lock:
            if self._read() != record:
                return
            if enabled and not self.consent.permits(record["revision"]):
                self.wake.set()
                return
            if status != 200:
                self.connection = "denied" if status in {401, 403} else "offline"
                return
            if enabled:
                if (
                    body.get("id") != record["id"]
                    or body.get("subject") != record["subject"]
                    or body.get("execution") is not False
                ):
                    raise ValueError("identity answered for a different Home")
                self.connection = "connected"
            elif body.get("revoked") is True:
                # Keep a durable tombstone until the issuer acknowledges revocation.
                self._write(None)
                self.connection = "offline"

    async def maintain(self) -> None:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=10), trust_env=False
        ) as client:
            while True:
                self.wake.clear()
                try:
                    await self.pulse(client)
                except (aiohttp.ClientError, TimeoutError, OSError, ValueError):
                    self.connection = "offline"
                try:
                    await asyncio.wait_for(self.wake.wait(), timeout=15)
                except TimeoutError:
                    pass
