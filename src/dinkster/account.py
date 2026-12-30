"""Native account consent and project-bound run credentials."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import secrets
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from collections.abc import Callable, Mapping
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import cast
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, unquote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import UUID

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_library import LibraryClient, LibraryError
from dinkster_store.account_session import native_session_expiry
from dinkster_store.primitives import read_bytes, read_text, replace_file

from .services import Services, resolve_services
from .setup import default_project
from .sign_in_page import sign_in_page
from .storelock import hold_lock

_SCOPE = "openid profile email projects:gateway offline_access"
_SETUP_SCOPE = "openid offline_access machines:manage"
_LOCAL_CONFIRM = "dinkster-machine-local-confirm"


class AccountError(ValueError):
    """Sign-in or current project authority is unavailable."""


class AccountResponseLost(AccountError):
    """A request may have reached Identity but no usable response arrived."""


class AccountSignInDenied(AccountError):
    """Identity answered the sign-in with access_denied."""


class AccountSignInExpired(AccountError):
    """The sign-in was not finished before its time ran out."""


class AccountSignIn:
    """Fence cancellation against the native sign-in's final session write."""

    def __init__(self) -> None:
        self.cancelled = threading.Event()
        self.lock = threading.Lock()
        # The single-use code of a pending machine sign-in, for the app to show
        # only when the person asks for it.
        self.code = ""
        # The identity page for that sign-in where the code is typed, without
        # this computer's loopback start.
        self.page = ""

    def cancel(self) -> None:
        with self.lock:
            self.cancelled.set()

    def check(self) -> None:
        if self.cancelled.is_set():
            raise AccountError("Account sign-in cancelled")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _private_write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt":
        path.parent.chmod(0o700)
    fd, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        replace_file(Path(temporary), path, durable=False)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _base64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _text(document: Mapping[str, object], key: str) -> str:
    value = document.get(key)
    if not isinstance(value, str) or not value:
        raise AccountError(f"Identity response requires {key}")
    return value


def _expires(document: Mapping[str, object]) -> float:
    value = document.get("expires_in")
    if type(value) is not int or value < 1:
        raise AccountError("Identity response requires a positive expires_in")
    if _text(document, "token_type").lower() != "bearer":
        raise AccountError("Identity did not issue a bearer token")
    return time.time() + value


class AccountSession:
    """Own OAuth secrets outside projects; expose only run-bound gateway-token files.

    The endpoint/audience key prevents a custom or QA service from reusing a
    production credential. Refresh rotation and project minting serialize across
    the CLI and engine processes, with no automatic retry of ambiguous exchanges.
    """

    def __init__(
        self,
        services: Services,
        *,
        home: Path | None = None,
        install_root: Path | None = None,
        home_setup: bool = False,
    ) -> None:
        if not services.identity_base or not services.gateway_base:
            raise AccountError("Account sign-in requires identity and gateway addresses")
        if home_setup and (services.environment != "qa" or not services.machine_client_id):
            raise AccountError("Home setup requires a QA machine client")
        # The dedicated operator must sign in again after every engine restart.
        self.setup_session: dict[str, object] | None = {} if home_setup else None
        self.services = services
        self.install_root = (install_root or default_project()).expanduser().resolve()
        root = home or Path(os.environ.get("DINKSTER_HOME", Path.home() / ".dinkster"))
        key = hashlib.sha256(
            json.dumps(
                [
                    str(self.install_root),
                    services.identity_base,
                    services.catalog_base,
                    services.gateway_base,
                    services.gateway_audience,
                ],
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        self.state_path = root.expanduser() / "accounts" / key / "session.json"
        self.token_path = root.expanduser() / "gateway-tokens" / key / "access-token"
        self.lock_path = self.state_path.with_suffix(".lock")
        self.machine_key_path = self.state_path.with_name("machine-key.pem")
        self.run_token_directory = self.token_path.parent / "runs"
        self._runs: dict[str, tuple[str, str, float] | None] = {}

    def _request(
        self,
        path: str,
        *,
        token: str | None = None,
        document: Mapping[str, object] | None = None,
        form: Mapping[str, str] | None = None,
        timeout: float = 15,
        method: str | None = None,
        response_limit: int = 1024 * 1024,
        request_headers: Mapping[str, str] | None = None,
        with_status: bool = False,
    ) -> object:
        headers = {"Accept": "application/json"}
        if request_headers is not None:
            headers.update(request_headers)
        data = None
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        if document is not None:
            data = json.dumps(document).encode()
            headers["Content-Type"] = "application/json"
        elif form is not None:
            data = urlencode(form).encode()
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        request = Request(
            self.services.identity_base + path, data=data, headers=headers, method=method
        )
        try:
            with build_opener(_NoRedirect()).open(request, timeout=timeout) as response:
                raw = response.read(response_limit + 1)
                if len(raw) > response_limit:
                    raise AccountError("Identity response exceeds the account response limit")
                value = json.loads(raw)
                return (response.status, value) if with_status else value
        except HTTPError as exc:
            # The body or redirect location may contain credentials. Never log either.
            exc.close()
            if with_status and exc.code == 409:
                return 409, {}
            raise AccountError(f"Identity refused the account request (HTTP {exc.code})") from None
        except (OSError, URLError, ValueError, HTTPException) as exc:
            if isinstance(exc, AccountError):
                raise
            raise AccountResponseLost(
                "Identity account request failed; no exchange was retried"
            ) from None

    def _object(
        self,
        path: str,
        *,
        token: str | None = None,
        document: Mapping[str, object] | None = None,
        form: Mapping[str, str] | None = None,
    ) -> dict[str, object]:
        value = self._request(path, token=token, document=document, form=form)
        if not isinstance(value, dict):
            raise AccountError("Identity response must be an object")
        return cast("dict[str, object]", value)

    def _machine_key(self) -> Ed25519PrivateKey:
        """Load this install's machine key, creating it on first machine sign-in."""
        try:
            key = serialization.load_pem_private_key(read_bytes(self.machine_key_path), None)
        except FileNotFoundError:
            key = Ed25519PrivateKey.generate()
            _private_write(
                self.machine_key_path,
                key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                ).decode("ascii"),
            )
        except (OSError, ValueError):
            raise AccountError("Machine key is unreadable") from None
        if not isinstance(key, Ed25519PrivateKey):
            raise AccountError("Machine key is unreadable")
        return key

    def _read(self) -> dict[str, object]:
        if self.setup_session is not None:
            return self.setup_session.copy()
        try:
            value = json.loads(read_text(self.state_path, encoding="utf-8"))
        except (OSError, ValueError):
            raise AccountError("Sign in to use remote nodes") from None
        if not isinstance(value, dict) or value.get("format") != "dinkster.account/1":
            raise AccountError("Account session is invalid; sign in again")
        return cast("dict[str, object]", value)

    def _save(self, state: Mapping[str, object]) -> None:
        if self.setup_session is not None:
            self.setup_session = dict(state)
            return
        _private_write(self.state_path, json.dumps(state, separators=(",", ":")))

    def _oauth(self, state: dict[str, object]) -> str:
        expiry = state.get("expires_at")
        if not isinstance(expiry, (int, float)) or not math.isfinite(expiry):
            raise AccountError("Account session expiry is invalid; sign in again")
        if expiry > time.time() + 60:
            return _text(state, "access_token")
        try:
            result = self._object(
                "/token",
                form={
                    "grant_type": "refresh_token",
                    "client_id": _text(state, "client_id"),
                    "refresh_token": _text(state, "refresh_token"),
                },
            )
            self._accept_oauth(state, result)
            self._save(state)
        except (AccountError, OSError):
            # A lost reply may already have rotated the refresh family. Never replay it.
            self.token_path.unlink(missing_ok=True)
            self._clear_run_tokens()
            if self.setup_session is not None:
                self.setup_session.clear()
            else:
                self.state_path.unlink(missing_ok=True)
            raise
        return _text(state, "access_token")

    def _accept_oauth(self, state: dict[str, object], result: Mapping[str, object]) -> None:
        scopes = set(_text(result, "scope").split())
        if self.setup_session is not None:
            if scopes != set(_SETUP_SCOPE.split()):
                raise AccountError("Unexpected Home setup permissions")
        elif not {"projects:gateway", "offline_access"}.issubset(scopes):
            raise AccountError("Identity consent lacks projects:gateway or offline_access")
        state.update(
            access_token=_text(result, "access_token"),
            refresh_token=_text(result, "refresh_token"),
            expires_at=_expires(result),
            scope=_text(result, "scope"),
        )

    def authenticated_identity(self, permission: str | None = None) -> tuple[str, str] | None:
        """Bind the current native session to the identity issuer's verified subject.

        None when the session's consent lacks openid, or ``permission`` when given.
        """
        with hold_lock(self.lock_path, timeout=20):
            state = self._read()
            scopes = str(state.get("scope", "")).split()
            if "openid" not in scopes or (permission is not None and permission not in scopes):
                return None
            document = self._object("/userinfo", token=self._oauth(state))
            return _text(state, "session_id"), _text(document, "sub")

    def run_consent_request(
        self, path: str, payload: Mapping[str, object], session_id: str | None
    ) -> tuple[int, dict[str, object], str]:
        """Use the machine grant only at Identity; never forward its bearer to a worker."""
        if path not in {
            "/v1/run-consent/login/start",
            "/v1/run-consent/login/redeem",
            "/v1/run-consent/login/current",
            "/v1/run-consent/private",
            "/v1/run-consent/machine/register",
            "/v1/run-consent/machine/poll",
            "/v1/run-consent/machine/snapshot",
        }:
            raise AccountError("Invalid machine run channel")
        with hold_lock(self.lock_path, timeout=20):
            state = self._read()
            current = _text(state, "session_id")
            if (
                session_id is not None
                and session_id != current
                or "machines:manage" not in str(state.get("scope", "")).split()
            ):
                raise AccountError("The signed-in machine changed")
            nonce, issued = secrets.token_hex(32), str(int(time.time()))
            raw = json.dumps(payload).encode()
            message = json.dumps(
                {
                    "method": "POST",
                    "path": path,
                    "body": hashlib.sha256(raw).hexdigest(),
                    "nonce": nonce,
                    "issued": issued,
                },
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("ascii")
            signature = _base64url(self._machine_key().sign(b"dinkster-run-channel-v1\n" + message))
            token = self._oauth(state)
        # Delivery waits for fresh outbound liveness proofs. Do not hold the
        # account lock while that other request needs the same machine session.
        result = self._request(
            path,
            token=token,
            document=payload,
            with_status=True,
            request_headers={
                "X-Dinkster-Machine-Nonce": nonce,
                "X-Dinkster-Machine-Time": issued,
                "X-Dinkster-Machine-Signature": signature,
            },
        )
        with hold_lock(self.lock_path, timeout=20):
            if _text(self._read(), "session_id") != current:
                raise AccountError("The signed-in machine changed during delivery")
        status, value = cast("tuple[int, object]", result)
        if not isinstance(value, dict):
            raise AccountError("Invalid machine run response")
        return status, value, current

    def homes(self) -> dict[str, object]:
        """Discover owned and explicitly shared Homes; credentials stay at Identity."""
        with hold_lock(self.lock_path, timeout=20):
            state = self._read()
            return self._object("/homes", token=self._oauth(state))

    def compute_request(
        self,
        session: str,
        enrollment: UUID,
        *,
        share: UUID | None = None,
        call: UUID | None = None,
        document: Mapping[str, object] | None = None,
        acknowledge: bool = False,
    ) -> dict[str, object]:
        from .development_home_runs import relay_origin

        if self.services.environment != "qa":
            raise AccountError("Shared compute requires QA services")
        relay_origin(self.services.identity_base)
        with hold_lock(self.lock_path, timeout=20):
            state = self._read()
            if state.get("session_id") != session:
                raise AccountError("Account changed")
            token = self._oauth(state)
        path = f"/homes/{enrollment}/"
        if share and call:
            path += f"compute/{share}/{call}"
        elif not share and not call and document and not acknowledge:
            path += "shares/compute"
        else:
            raise AccountError("Incomplete compute selection")
        result = self._request(
            path,
            token=token,
            document=document,
            method="DELETE" if acknowledge else None,
            response_limit=8 * 1024 * 1024,
        )
        if not isinstance(result, dict) or not self.matches_session(session):
            raise AccountError("Compute account changed")
        return cast("dict[str, object]", result)

    def shared_workflow(
        self,
        enrollment: UUID,
        operation: str,
        *,
        team: UUID | None = None,
        email: str | None = None,
        record: str | None = None,
        share: UUID | None = None,
        job: UUID | None = None,
        expected_session: str | None = None,
        expected_selection: tuple[str, int] | None = None,
    ) -> dict[str, object]:
        """Use one native QA sign-in throughout selection, admission or result lookup."""
        from .development_home_runs import relay_origin

        if self.services.environment != "qa":
            raise AccountError("Sharing requires QA services")
        relay_origin(self.services.identity_base)
        with hold_lock(self.lock_path, timeout=20):
            state = self._read()
            session = _text(state, "session_id")
            if expected_session is not None and session != expected_session:
                raise AccountError("Account changed")
            token = self._oauth(state)

        def request(path: str, data: dict | None = None, *, method: str | None = None) -> dict:
            if not self.matches_session(session):
                raise AccountError("Account changed")
            result = self._request(
                f"/homes/{enrollment}{path}", token=token, document=data, method=method, timeout=30
            )
            if not isinstance(result, dict) or not self.matches_session(session):
                raise AccountError("Home or account changed")
            return result

        if operation == "shares":
            return request("/shares")
        if operation == "unshare" and share:
            return request(f"/shares/{share}", method="DELETE")
        offer = request("/supervisor/status").get("inspection")
        if not isinstance(offer, dict) or not offer.get("runHandle"):
            raise AccountError("No runnable saved workflow selected on this Home")
        project, uid = _text(offer, "project"), _text(offer, "uid")
        if expected_selection is not None and (uid, offer.get("revision")) != expected_selection:
            raise AccountError("Saved workflow changed")
        installation = _text(offer, "handle")
        if operation == "selected":
            return {
                k: offer.get(k)
                for k in ("projectName", "project", "uid", "workflowName", "record", "revision")
            }
        if operation == "share" and team and email and record and record == offer.get("record"):
            return request(
                "/shares",
                dict(
                    team=str(team),
                    email=email,
                    installation=installation,
                    project=project,
                    expectedProjectUid=uid,
                    record=record,
                    revision=offer.get("revision"),
                    generation=_text(offer, "generation"),
                ),
            )
        handle = _text(offer, "runHandle")
        if operation == "shared-result" and job:
            return request(f"/api/jobs/shared/{job}?" + urlencode({"handle": handle}))
        if operation == "run-shared" and job and record and record == offer.get("record"):
            env = request(
                "/api/environment?"
                + urlencode(dict(handle=installation, project=project, expectedProjectUid=uid))
            )
            dest = env.get("runDestination")
            if not isinstance(dest, dict) or env.get("expectedProjectUid") != uid:
                raise AccountError("Destination changed")
            return request(
                "/api/project-runs",
                dict(
                    handle=handle,
                    record=record,
                    revision=offer.get("revision"),
                    project=project,
                    expectedProjectUid=uid,
                    clientId="shared",
                    jobId=str(job),
                    destination=dest,
                    expectedEnvironmentId=_text(dest, "environmentId"),
                ),
            )
        raise AccountError("Missing sharing options or selected workflow changed")

    def development_home_request(
        self,
        enrollment: UUID,
        path: str,
        document: Mapping[str, object] | None = None,
        *,
        handle: str | None = None,
        project: str | None = None,
        expected_project_uid: str | None = None,
        expected_session: str | None = None,
    ) -> dict[str, object]:
        """Use only the selected Home's read and guarded submission routes."""
        from .development_home_runs import JOB_PATH, PROJECT_RUNS, SAVED_WORKFLOWS, relay_origin

        owned = path in {"/supervisor/status", SAVED_WORKFLOWS} and document is None
        relay_origin(
            self.services.identity_base, owned=owned and bool(self.services.machine_client_id)
        )
        discovering = path in {"/api/environment", SAVED_WORKFLOWS} and document is None
        if discovering:
            if not project or not expected_project_uid:
                raise AccountError("Choose the project again")
            path += "?" + urlencode(
                {"project": project, "expectedProjectUid": expected_project_uid}
            )
        elif document is None:
            if path.startswith("/api/jobs/"):
                path = unquote(path)
            if path.startswith("/api/projects?"):
                cursor = parse_qs(urlsplit(path).query).get("cursor", [""])[0]
                path = "/api/projects" + ("?" + urlencode({"cursor": cursor}) if cursor else "")
            if (
                path
                not in {
                    "/supervisor/status",
                    "/api/projects",
                }
                and not path.startswith("/api/projects?")
                and not JOB_PATH.fullmatch(path)
            ):
                raise AccountError("Unsupported Home read")
        elif path != PROJECT_RUNS:
            raise AccountError("Unsupported Home submission")
        if path != "/supervisor/status":
            if not handle:
                raise AccountError("Choose the installation again")
            if document is None:
                path += ("&" if "?" in path else "?") + urlencode({"handle": handle})
            else:
                document = {**document, "handle": handle}
        with hold_lock(self.lock_path, timeout=20):
            state = self._read()
            session = _text(state, "session_id")
            if expected_session is not None and session != expected_session:
                raise AccountError("The signed-in account changed")
            token = self._oauth(state)
        # Sign-out must not wait for a Home to answer.
        result = self._request(
            f"/homes/{enrollment}{path}", token=token, document=document, timeout=30
        )
        if not self.matches_session(session):
            raise AccountError("The signed-in account changed")
        if not isinstance(result, dict):
            raise AccountError("Invalid Home reply")
        if discovering and result.get("expectedProjectUid") != expected_project_uid:
            raise AccountError("Choose the project again")
        return cast("dict[str, object]", result)

    def development_workflow(
        self,
        enrollment: UUID,
        *,
        session: str,
        subject: str,
        handle: str,
        project: str,
        uid: str,
        record: str,
        revision: int,
    ) -> dict[str, object]:
        """Read only the owner-selected root overview, never an editor document."""
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        from .development_home_runs import WORKFLOW_READ, relay_origin
        from .workflow_overview import MAX_OVERVIEW, decode_overview

        relay_origin(self.services.identity_base)
        if self.authenticated_identity() != (session, subject):
            raise AccountError("Account changed")
        with hold_lock(self.lock_path, timeout=20):
            state = self._read()
            if _text(state, "session_id") != session:
                raise AccountError("Account changed")
            token = self._oauth(state)
        path = f"/homes/{enrollment}{WORKFLOW_READ}"
        request = {
            "handle": handle,
            "project": project,
            "expectedProjectUid": uid,
            "record": record,
            "revision": revision,
        }
        first = self._request(path, token=token, document=request, timeout=30)
        if not self.matches_session(session) or not isinstance(first, dict):
            raise AccountError("Workflow unavailable")
        stamp = _text(first, "stamp")
        try:
            sealed = base64.b64decode(_text(first, "document"), validate=True)
            if len(stamp) != 32 or not 28 < len(sealed) <= MAX_OVERVIEW + 28:
                raise ValueError
            last = self._request(
                path, token=token, document={**request, "confirm": stamp}, timeout=30
            )
            if (
                not isinstance(last, dict)
                or last.get("stamp") != stamp
                or not self.matches_session(session)
            ):
                raise ValueError
            key = bytes.fromhex(_text(last, "key"))
            return decode_overview(AESGCM(key).decrypt(sealed[:12], sealed[12:], stamp.encode()))
        except (InvalidTag, ValueError):
            raise AccountError("Workflow unavailable") from None

    def enroll_home(self, record: Mapping[str, str]) -> dict[str, object]:
        """Bind a staged Home credential to the explicitly selected native account."""
        if record["identity"] != self.services.identity_base:
            raise AccountError("Home enrollment belongs to another identity service")
        with hold_lock(self.lock_path, timeout=20):
            state = self._read()
            token = self._oauth(state)
            identity = self._object("/userinfo", token=token)
            if identity.get("sub") != record["subject"]:
                raise AccountError("The signed-in account changed; revoke Home enrollment first")
            return self._object(
                "/homes",
                token=token,
                document={
                    "id": record["id"],
                    "consent_revision": record["revision"],
                    "name": record["name"],
                    "token": record["token"],
                },
            )

    def machine_assertion(
        self, certificate_sha256: str, enrollment_id: str | None = None
    ) -> tuple[str, str, str] | None:
        """Enroll or renew this install's machine key for a served TLS certificate.

        Returns the issuer's assertion, its enrollment ID and the session it
        belongs to, or None when this install is not signed in with machine
        permission. The OAuth token goes only to identity.
        """
        with hold_lock(self.lock_path, timeout=20):
            try:
                state = self._read()
            except AccountError:
                return None
            if "machines:manage" not in str(state.get("scope", "")).split():
                return None
            token = self._oauth(state)
            key = self._machine_key()
            public_key = _base64url(key.public_key().public_bytes_raw())
            challenge = self._object(
                "/machines/challenges",
                token=token,
                document={
                    "public_key": {"kty": "OKP", "crv": "Ed25519", "x": public_key},
                    "certificate_sha256": certificate_sha256,
                    **({"enrollment_id": enrollment_id} if enrollment_id else {}),
                },
            )
            message = _text(challenge, "message")
            prefix, _, body = message.partition("\n")
            try:
                bound = json.loads(body)
            except ValueError:
                bound = None
            # Sign only the enrollment of this key for this certificate.
            if (
                prefix != "dinkster-machine-enrollment-v1"
                or not isinstance(bound, dict)
                or cast("dict[str, object]", bound).get("public_key") != public_key
                or cast("dict[str, object]", bound).get("certificate_sha256") != certificate_sha256
            ):
                raise AccountError("Identity sent an invalid machine challenge")
            result = self._object(
                "/machines/assertions",
                token=token,
                document={
                    "challenge_id": _text(challenge, "challenge_id"),
                    "signature": _base64url(key.sign(message.encode("ascii"))),
                },
            )
            return (
                _text(result, "assertion"),
                _text(result, "enrollment_id"),
                _text(state, "session_id"),
            )

    def machine_signature(self, session_id: str, message: bytes) -> bytes | None:
        """Sign with the machine key only while ``session_id`` is still signed in here."""
        with hold_lock(self.lock_path, timeout=20):
            try:
                state = self._read()
            except AccountError:
                return None
            if (
                state.get("session_id") != session_id
                or "machines:manage" not in str(state.get("scope", "")).split()
            ):
                return None
            return self._machine_key().sign(message)

    def revoke_machine(self, enrollment_id: str) -> None:
        """Revoke one of this account's machine enrollments at identity.

        Identity also ends that machine's refresh family, so it stops proving
        the account. The OAuth token goes only to identity.
        """
        enrollment = str(UUID(enrollment_id))
        with hold_lock(self.lock_path, timeout=20):
            state = self._read()
            self._request(
                f"/machines/enrollments/{enrollment}", token=self._oauth(state), method="DELETE"
            )

    def matches_session(self, session_id: str) -> bool:
        """Check revocation without refreshing credentials or contacting identity."""
        return self.session_expiry(session_id) is not None

    def session_expiry(self, session_id: str) -> float | None:
        """Read the current native lifetime without extending it."""
        try:
            return native_session_expiry(self._read(), session_id)
        except AccountError:
            return None

    def status(self) -> dict[str, object]:
        with hold_lock(self.lock_path, timeout=20):
            if not self.state_path.exists():
                return {"signedIn": False, "profile": None}
            state = self._read()
            token = self._oauth(state)
            if not {"openid", "profile", "email"}.issubset(str(state.get("scope", "")).split()):
                return {"signedIn": True, "profile": None}
            document = self._object("/userinfo", token=token)
            profile: dict[str, object] = {}
            for source, target in (
                ("name", "displayName"),
                ("email", "email"),
            ):
                value = document.get(source)
                profile[target] = (
                    value.strip() or None if isinstance(value, str) and len(value) <= 2048 else None
                )
            return {"signedIn": True, "profile": profile}

    def login(
        self,
        *,
        open_browser: Callable[[str], object] = webbrowser.open,
        timeout: float = 180,
        client_id: str | None = None,
        sign_in: AccountSignIn | None = None,
        return_url: str | None = None,
    ) -> None:
        """Sign this install in through the browser and the loopback callback.

        With a machine client, identity holds the sign-in as a pending request
        bound to this install's machine key. The browser opens the loopback
        /start page, so identity can confirm it on this computer through /confirm
        without a typed code; any other browser needs the code the app shows.
        """
        attempt = sign_in or AccountSignIn()
        attempt.check()
        if not math.isfinite(timeout) or timeout <= 0:
            raise AccountError("Sign-in timeout must be positive and finite")
        machine_client = self.services.machine_client_id
        if machine_client:
            client_id = machine_client
        state_value = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(48)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(
            b"="
        )
        received: dict[str, str] = {}
        issuer = self.services.identity_base
        # The pending machine request this listener answers /start and /confirm for.
        pending: dict[str, str] = {}
        # /start answers only with this sign-in's unguessable token, which only
        # the opened browser receives. /start and /confirm each answer once,
        # /confirm only after /start, so another local process can neither take
        # the request nor have a browser of its own confirmed for it.
        start_token = secrets.token_urlsafe(32)
        served: set[str] = set()
        machine_key: Ed25519PrivateKey | None = None
        allowed_page = sign_in_page("Signed in", "You can close this tab.", return_url)
        denied_page = sign_in_page(
            "Sign-in was not allowed",
            "Nothing was allowed. To sign in, start again from Dinkster.",
            return_url,
        )
        failed_page = sign_in_page(
            "Sign-in failed",
            "This page does not belong to a sign-in that is waiting. Start again from Dinkster.",
        )

        class Callback(BaseHTTPRequestHandler):
            def setup(self) -> None:
                self.request.settimeout(min(1.0, timeout))
                super().setup()

            def log_message(self, format: str, *args: object) -> None:
                pass

            def local_redirect(self, path: str, query: dict[str, list[str]]) -> str | None:
                # Answered without network work, so identity's round trip through
                # this computer stays well under its limit.
                request_uri = pending.get("request_uri")
                if received or not request_uri or machine_key is None:
                    return None
                if path in served or (path == "/confirm" and "/start" not in served):
                    return None
                if path == "/start":
                    token = query.get("token", [""])
                    if len(token) != 1 or not secrets.compare_digest(
                        token[0].encode(), start_token.encode()
                    ):
                        return None
                    served.add(path)
                    return (
                        issuer
                        + "/authorize?"
                        + urlencode(
                            {
                                "client_id": pending["client_id"],
                                "request_uri": request_uri,
                                "local": "1",
                            }
                        )
                    )
                if (
                    path != "/confirm"
                    or query.get("request_uri") != [request_uri]
                    or len(query.get("challenge", [])) != 1
                ):
                    return None
                served.add(path)
                local_challenge = query["challenge"][0]
                signature = machine_key.sign(
                    b"\0".join(
                        value.encode("utf-8")
                        for value in (_LOCAL_CONFIRM, issuer, request_uri, local_challenge)
                    )
                )
                return (
                    issuer
                    + "/authorize/local-confirm?"
                    + urlencode(
                        {
                            "client_id": pending["client_id"],
                            "request_uri": request_uri,
                            "challenge": local_challenge,
                            "signature": _base64url(signature),
                        }
                    )
                )

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                query = parse_qs(parsed.query)
                if parsed.path in {"/start", "/confirm"}:
                    location = self.local_redirect(parsed.path, query)
                    if location:
                        self.send_response(303)
                        self.send_header("Location", location)
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Referrer-Policy", "no-referrer")
                        self.end_headers()
                        return
                    body, headers = failed_page
                    self.send_response(400)
                    for name, value in headers.items():
                        self.send_header(name, value)
                    self.end_headers()
                    try:
                        self.wfile.write(body)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                denied = len(query.get("error", [])) == 1 and "code" not in query
                valid = (
                    parsed.path == "/callback"
                    and query.get("state") == [state_value]
                    and query.get("iss") == [issuer]
                    and (
                        denied
                        or (
                            len(query.get("code", [])) == 1
                            and bool(query["code"][0])
                            and "error" not in query
                        )
                    )
                )
                body, headers = (denied_page if denied else allowed_page) if valid else failed_page
                if valid:
                    received["error" if denied else "code"] = query["error" if denied else "code"][
                        0
                    ]
                self.send_response(200 if valid else 400)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        with HTTPServer(("127.0.0.1", 0), Callback) as server:
            server.timeout = min(1.0, timeout)
            redirect = f"http://127.0.0.1:{server.server_port}/callback"
            with hold_lock(self.lock_path, timeout=20):
                if client_id is None:
                    registered = self._object(
                        "/register",
                        document={
                            "client_name": "Dinkster",
                            "redirect_uris": [redirect],
                            "scope": _SCOPE,
                            "token_endpoint_auth_method": "none",
                            "grant_types": ["authorization_code", "refresh_token"],
                            "response_types": ["code"],
                        },
                    )
                    client_id = _text(registered, "client_id")
                parameters = {
                    "response_type": "code",
                    "client_id": client_id,
                    "redirect_uri": redirect,
                    "scope": _SETUP_SCOPE
                    if self.setup_session is not None
                    else _SCOPE + " machines:manage"
                    if machine_client
                    else _SCOPE,
                    "state": state_value,
                    "nonce": secrets.token_urlsafe(32),
                    "code_challenge": challenge.decode(),
                    "code_challenge_method": "S256",
                    "resource": issuer,
                }
                url = issuer + "/authorize?" + urlencode(parameters)
                if machine_client:
                    machine_key = self._machine_key()
                    attempt.check()
                    created = self._object(
                        "/oauth/machine-requests",
                        form={
                            **parameters,
                            "public_key": _base64url(machine_key.public_key().public_bytes_raw()),
                            "local_port": str(server.server_port),
                            "machine_name": socket.gethostname(),
                        },
                    )
                    lifetime = created.get("expires_in")
                    if type(lifetime) is not int or lifetime < 1:
                        raise AccountError("Identity response requires a positive expires_in")
                    pending.update(client_id=client_id, request_uri=_text(created, "request_uri"))
                    attempt.code = _text(created, "user_code")
                    attempt.page = (
                        issuer
                        + "/authorize?"
                        + urlencode({"client_id": client_id, "request_uri": pending["request_uri"]})
                    )
                    timeout = min(timeout, lifetime)
                    url = f"http://127.0.0.1:{server.server_port}/start?token={start_token}"
                try:
                    attempt.check()
                    open_browser(url)
                    deadline = time.monotonic() + timeout
                    while not received and time.monotonic() < deadline:
                        attempt.check()
                        server.handle_request()
                    attempt.check()
                    if not received:
                        raise AccountSignInExpired("Account sign-in timed out")
                    if "error" in received:
                        if received["error"] == "access_denied":
                            raise AccountSignInDenied("Account consent was refused")
                        raise AccountError("Account consent was refused")
                    result = self._object(
                        "/token",
                        form={
                            "grant_type": "authorization_code",
                            "client_id": client_id,
                            "code": received["code"],
                            "redirect_uri": redirect,
                            "code_verifier": verifier,
                        },
                    )
                    state: dict[str, object] = {
                        "format": "dinkster.account/1",
                        "client_id": client_id,
                        "session_id": secrets.token_hex(32),
                    }
                    self._accept_oauth(state, result)
                    with attempt.lock:
                        attempt.check()
                        self.token_path.unlink(missing_ok=True)
                        self._clear_run_tokens()
                        self._save(state)
                except BaseException:
                    if pending:
                        try:
                            # Best effort: identity also drops the request when it expires.
                            self._request(
                                "/oauth/machine-requests/cancel",
                                form={
                                    "client_id": pending["client_id"],
                                    "request_uri": pending["request_uri"],
                                },
                                timeout=5,
                            )
                        except AccountError:
                            pass
                    raise
                finally:
                    pending.clear()
                    attempt.code = attempt.page = ""

    def projects(self) -> list[dict[str, object]]:
        with hold_lock(self.lock_path, timeout=20):
            state = self._read()
            token = self._oauth(state)
            projects: list[dict[str, object]] = []
            offset = 0
            while True:
                rows = self._request(f"/v1/oauth/projects?limit=100&offset={offset}", token=token)
                if (
                    not isinstance(rows, list)
                    or len(rows) > 100
                    or not all(isinstance(row, dict) for row in rows)
                ):
                    raise AccountError("Identity project list is invalid")
                projects.extend(cast("list[dict[str, object]]", rows))
                if len(rows) < 100:
                    return projects
                offset += len(rows)

    def project_link(self, project_id: str) -> dict[str, str] | None:
        project = str(UUID(project_id))
        for row in self.projects():
            if str(UUID(str(row.get("id", "")))) != project:
                continue
            link = {"issuer": self.services.identity_base, "id": project}
            name = row.get("display_name")
            if isinstance(name, str) and name.strip() and len(name) <= 2048:
                link["displayName"] = name.strip()
            return link
        return None

    def migrate_project_link(
        self, library: LibraryClient, *, library_root: Path, environment: str
    ) -> None:
        """Carry legacy selection only to its uniquely recorded local project."""
        from dinkster_supervisor.environment_state import (
            library_root as configured_library,
        )
        from dinkster_supervisor.environment_state import (
            read_environment_identity,
        )

        with hold_lock(self.lock_path, timeout=20):
            if not self.state_path.exists():
                return
            state = self._read()
            if "project_id" not in state and "legacy_project_link" not in state:
                return
            known = (
                read_environment_identity(self.install_root) == environment
                and Path(configured_library(self.install_root)).resolve() == library_root.resolve()
            )
            if "project_id" in state:
                account_project = str(UUID(_text(state, "project_id")))
                target = None
                if known:
                    page = library.call("projects.list", environment=environment, limit=2)
                    projects = cast("list[dict[str, object]]", page["items"])
                    if len(projects) == 1 and page["cursor"] is None:
                        target = projects[0]
                # Reserve the target revision before the cross-store write. A restart
                # must not choose a different project or undo a later unlink.
                state["legacy_project_link"] = {
                    "library": str(library_root.resolve()),
                    "environment": environment,
                    "project": target["id"] if target else None,
                    "revision": target["revision"] if target else None,
                    "id": account_project,
                }
                state.pop("project_id")
                state.pop("gateway_expires_at", None)
                self._save(state)
            self.token_path.unlink(missing_ok=True)
            pending = state["legacy_project_link"]
            if not isinstance(pending, dict):
                raise AccountError("Invalid legacy project link")
            pending = cast("dict[str, object]", pending)
            if (
                not known
                or pending.get("library") != str(library_root.resolve())
                or pending.get("environment") != environment
                or pending.get("project") is None
            ):
                return
            project = cast(
                "dict[str, object] | None",
                library.call("projects.get", id=pending["project"])["project"],
            )
            link = {"issuer": self.services.identity_base, "id": str(UUID(_text(pending, "id")))}
            if (
                project is None
                or project["deleted"]
                or not isinstance(project["environment"], dict)
                or project["environment"].get("id") != environment
            ):
                return
            if project["accountProject"] != link:
                if project["revision"] != pending.get("revision") or project["accountProject"]:
                    return
                library.call(
                    "projects.patch",
                    id=project["id"],
                    revision=project["revision"],
                    patch={"accountProject": link},
                )
            state.pop("legacy_project_link")
            self._save(state)

    def _gateway(self, state: dict[str, object], project: str) -> tuple[str, float]:
        token = self._oauth(state)
        result = self._object(
            f"/v1/oauth/projects/{project}/gateway-token", token=token, document={}
        )
        return _text(result, "access_token"), _expires(result)

    def _run_token_path(self, job_ref: str) -> Path:
        return self.run_token_directory / hashlib.sha256(job_ref.encode()).hexdigest()

    def prepare_run(self, job_ref: str, link: Mapping[str, object] | None) -> None:
        """Pin a run to its library link, never the install-wide selection."""
        with hold_lock(self.lock_path, timeout=20):
            if job_ref in self._runs:
                raise AccountError("Run account project is already selected")
            self._runs[job_ref] = None
            path = self._run_token_path(job_ref)
            path.unlink(missing_ok=True)
            if link is None:
                return
            if (
                set(link) not in ({"issuer", "id"}, {"issuer", "id", "displayName"})
                or link["issuer"] != self.services.identity_base
            ):
                raise AccountError("Project account issuer does not match the configured service")
            project = str(UUID(_text(link, "id")))
            state = self._read()
            session = _text(state, "session_id" if "session_id" in state else "client_id")
            gateway, expiry = self._gateway(state, project)
            _private_write(path, gateway)
            self._runs[job_ref] = (project, session, expiry)

    def refresh_runs(self) -> None:
        with hold_lock(self.lock_path, timeout=20):
            if not any(self._runs.values()):
                return
            try:
                state = self._read()
                session = _text(state, "session_id" if "session_id" in state else "client_id")
            except (ValueError, OSError):
                self._clear_run_tokens()
                raise
            failed = False
            for job_ref, binding in tuple(self._runs.items()):
                if binding is None:
                    continue
                project, owner, expiry = binding
                path = self._run_token_path(job_ref)
                if owner != session:
                    path.unlink(missing_ok=True)
                    self._runs[job_ref] = None
                    continue
                if expiry > time.time() + 60 and path.is_file():
                    continue
                try:
                    gateway, expiry = self._gateway(state, project)
                    _private_write(path, gateway)
                    self._runs[job_ref] = (project, owner, expiry)
                except (ValueError, OSError):
                    path.unlink(missing_ok=True)
                    self._runs[job_ref] = None
                    if not self.state_path.exists():
                        self._clear_run_tokens()
                        raise
                    failed = True
            if failed:
                raise AccountError("Remote account project credentials are unavailable")

    def finish_run(self, job_ref: str) -> None:
        with hold_lock(self.lock_path, timeout=20):
            self._run_token_path(job_ref).unlink(missing_ok=True)
            self._runs.pop(job_ref, None)

    def _clear_run_tokens(self) -> None:
        for path in self.run_token_directory.glob("*"):
            if len(path.name) == 64 and all(
                character in "0123456789abcdef" for character in path.name
            ):
                path.unlink(missing_ok=True)
        self._runs = dict.fromkeys(self._runs)

    def logout(self) -> None:
        """Revoke the refresh family at identity when it answers, then forget it here.

        Identity also revokes every machine enrollment bound to that family,
        so the install's machines stop being trusted for this account.
        """
        with hold_lock(self.lock_path, timeout=20):
            try:
                state = self._read()
                self._request(
                    "/revoke",
                    form={
                        "token": _text(state, "refresh_token"),
                        "token_type_hint": "refresh_token",
                        "client_id": _text(state, "client_id"),
                    },
                    timeout=5,
                )
            except AccountError:
                pass
            self.token_path.unlink(missing_ok=True)
            self._clear_run_tokens()
            if self.setup_session is not None:
                self.setup_session.clear()
            else:
                self.state_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sign an install into Dinkster remote services")
    parser.add_argument("--root", type=Path, default=default_project(), help="managed install root")
    parser.add_argument("--services", default=os.environ.get("DINKSTER_SERVICES", "production"))
    parser.add_argument("--identity-base", default=os.environ.get("DINKSTER_ACCOUNT_IDENTITY_BASE"))
    parser.add_argument("--gateway-base", default=os.environ.get("DINKSTER_REMOTE_GATEWAY_BASE"))
    parser.add_argument("--catalog-base", default=os.environ.get("DINKSTER_REMOTE_CATALOG_BASE"))
    commands = parser.add_subparsers(dest="operation", required=True)
    login = commands.add_parser("login")
    login.add_argument("--client-id")
    login.add_argument(
        "--machine-client-id",
        default=os.environ.get("DINKSTER_ACCOUNT_MACHINE_CLIENT_ID"),
        help="admin-registered native client that may trust this machine with account secrets",
    )
    login.add_argument("--no-browser", action="store_true")
    commands.add_parser("projects")
    for operation in ("link-project", "unlink-project"):
        link = commands.add_parser(operation)
        link.add_argument("--library-root", type=Path, required=True)
        link.add_argument("--project", required=True, help="existing library project ID")
        link.add_argument(
            "--revision", type=int, required=True, help="current library project revision"
        )
        if operation == "link-project":
            link.add_argument("account_project_id")
    commands.add_parser("logout")
    args = parser.parse_args(argv)
    try:
        session = AccountSession(
            resolve_services(
                args.services,
                identity_base=args.identity_base,
                catalog_base=args.catalog_base,
                gateway_base=args.gateway_base,
                machine_client_id=getattr(args, "machine_client_id", None),
            ),
            install_root=args.root,
        )
        if args.operation == "login":
            attempt = AccountSignIn()

            def opener(url: str) -> None:
                if args.no_browser:
                    print(attempt.page or url)
                else:
                    webbrowser.open(url)
                if attempt.code:
                    print(f"If the page asks for a code, type {attempt.code}")

            session.login(open_browser=opener, client_id=args.client_id, sign_in=attempt)
            print("Signed in. List account projects, then link one to a library project.")
        elif args.operation == "projects":
            for project in session.projects():
                print(f"{project['id']}  {project['display_name']}")
        elif args.operation in {"link-project", "unlink-project"}:
            if not (args.library_root / "records.sqlite").is_file():
                raise AccountError("Project library is unavailable")
            with LibraryClient(args.library_root) as library:
                project = cast(
                    "dict[str, object] | None",
                    library.call("projects.get", id=args.project)["project"],
                )
                if project is None or project["deleted"]:
                    raise AccountError("Library project is unavailable")
                if project["revision"] != args.revision:
                    raise AccountError("Library project changed; read it again before saving")
                account_link = None
                if args.operation == "link-project":
                    account_link = session.project_link(args.account_project_id)
                    if account_link is None:
                        raise AccountError("Account project is unavailable")
                library.call(
                    "projects.patch",
                    id=args.project,
                    revision=args.revision,
                    patch={"accountProject": account_link},
                )
            print("Project account link saved.")
        else:
            session.logout()
            print("Signed out on this install.")
    except (ValueError, OSError, LibraryError) as exc:
        print(f"account: {exc}", file=sys.stderr)
        return 1
    return 0
