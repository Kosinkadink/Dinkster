"""Queue credentials alone do not authorize personal spending or tab return."""

from __future__ import annotations

import asyncio
import socket
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from uuid import UUID

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_server import TokenAuthenticator, create_app
from dinkster_server.journal import JournalStore
from joserfc.jwk import OKPKey
from test_server import SCHEMAS, make_engine
from test_token_authenticator import SCOPE, _claims, _JwksService, _sign

from dinkster.account import AccountError
from dinkster.run_consent import EngineRunConsent, RunConsentConfig
from dinkster.services import Services
from tests.async_scenarios import run_scenario


def test_browser_binding_requires_original_human_cookie_tab_and_token(tmp_path: Path) -> None:
    async def scenario() -> None:
        key = OKPKey.generate_key("Ed25519")
        jwks = _JwksService(key)
        endpoint = await jwks.start()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            private = "http://127.0.0.1:" + str(sock.getsockname()[1])
        origin = "http://localhost:19381"
        services = Services(
            "test",
            "http://127.0.0.1:19383",
            "http://127.0.0.1:19384",
            "http://127.0.0.1:19384",
            "gateway-qa",
            "qa",
            partner_mode="real",
        )
        host = EngineRunConsent(
            RunConsentConfig(origin, private),
            services,
            "machine",
            "ab" * 32,
            JournalStore(tmp_path / "pending.sqlite"),
        )
        app = create_app(
            make_engine,
            SCHEMAS,
            allow_origins=[origin],
            authenticator=TokenAuthenticator(
                endpoint, services.identity_base, "dinkster-session-qa"
            ),
        )
        host.install(app)
        client = TestClient(TestServer(app))
        await client.start_server()

        def token(**changes: object) -> str:
            return _sign(
                key,
                _claims(
                    iss=services.identity_base,
                    aud="dinkster-session-qa",
                    grants={SCOPE: ["jobs:submit"]},
                    **changes,
                ),
            )

        human = token()
        headers = {"Origin": origin, "Authorization": "Bearer " + human}
        try:
            response = await client.get("/api/nodes", headers=headers)
            assert response.status == 200
            catalog = await response.json()
            assert catalog["runConsent"] == {
                "nodeTypes": [],
                "identityOrigin": services.identity_base,
            }
            etag = response.headers["ETag"]
            response = await client.get("/api/nodes", headers={**headers, "If-None-Match": etag})
            assert response.status == 304
            await response.read()
            host.services = host.runs.services = replace(services, partner_mode="fake")
            response = await client.get("/api/nodes", headers={**headers, "If-None-Match": etag})
            assert response.status == 200
            assert "runConsent" not in await response.json()
            assert response.headers["ETag"] != etag
            host.services = host.runs.services = services
            for kind in ("agent", "human"):
                credential = token(
                    sub=f"k_{UUID(int=9)}",
                    kind=kind,
                    key=str(UUID(int=9)),
                    key_scopes=["api:execute"],
                )
                response = await client.post(
                    "/api/run-consent/browser",
                    headers={**headers, "Authorization": "Bearer " + credential},
                )
                assert response.status == 403
                await response.read()
            response = await client.post("/api/run-consent/browser", headers=headers)
            assert response.status == 200, await response.text()
            tab = (await response.json())["tab"]
            cookie = response.cookies["dinkster_run_requester"]
            assert cookie["secure"] and cookie["httponly"] and cookie["samesite"] == "strict"
            original = {
                **headers,
                "Cookie": "dinkster_run_requester=" + cookie.value,
                "X-Dinkster-Run-Tab": tab,
            }
            for changed in (
                {"Cookie": ""},
                {"X-Dinkster-Run-Tab": ""},
                {"X-Dinkster-Run-Tab": "cd" * 32},
                {"Origin": "http://localhost:19385"},
                {"Authorization": "Bearer " + token(jti=str(UUID(int=10)))},
            ):
                response = await client.post(
                    "/api/run-consent/confirm",
                    headers={**original, **changed},
                    json={"challenge": "ef" * 32},
                )
                assert response.status == 403
                await response.read()
            # All original proofs reach the pending-job check, not a tab refusal.
            response = await client.post(
                "/api/run-consent/confirm", headers=original, json={"challenge": "ef" * 32}
            )
            assert response.status == 409
            await response.read()
            host.services = replace(services, partner_mode="fake")
            response = await client.post("/api/run-consent/browser", headers=headers)
            assert response.status == 403
            await response.read()
        finally:
            await client.close()
            await jwks.close()

    run_scenario(scenario())


@pytest.mark.parametrize("change", ["revocation", "relink", "account", "scope", "project_uid"])
def test_editor_cookie_requires_one_use_tab_and_live_project_session(
    tmp_path: Path, change: str
) -> None:
    async def scenario() -> None:
        key = OKPKey.generate_key("Ed25519")
        jwks = _JwksService(key)
        endpoint = await jwks.start()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            private = "http://127.0.0.1:" + str(sock.getsockname()[1])
        origin = "http://localhost:19381"
        services = Services(
            "test",
            "http://127.0.0.1:19383",
            "http://127.0.0.1:19384",
            "http://127.0.0.1:19384",
            "gateway-qa",
            "qa",
            partner_mode="real",
        )
        host = EngineRunConsent(
            RunConsentConfig(origin, private),
            services,
            "machine",
            "ab" * 32,
            JournalStore(tmp_path / "pending.sqlite"),
        )
        snapshot: dict[str, object] = {
            "id": "linked",
            "uid": "original-project",
            "revision": 1,
            "accountProject": {"issuer": services.identity_base, "id": SCOPE[8:]},
        }
        scope = SCOPE
        live = True
        attestation: dict[str, object] = {
            "login_id": "cd" * 32,
            "sub": "u_" + str(UUID(int=17)),
            "project_id": SCOPE[8:],
            "grants": ["jobs:submit", "jobs:read"],
            "expires_at": int(time.time()) + 600,
            "iss": services.identity_base,
        }

        async def project(
            app: web.Application, slug: str, uid: str | None
        ) -> tuple[dict[str, object], str]:
            if slug != "linked":
                raise AccountError("unmapped")
            return dict(snapshot), scope

        async def issuer(action: str, payload: Mapping[str, object]) -> dict[str, object]:
            if not live:
                raise AccountError("Identity session ended")
            return {} if action == "start" else dict(attestation)

        host.login._project, host.login._private = project, issuer
        app = create_app(
            make_engine,
            SCHEMAS,
            allow_origins=[origin],
            authenticator=TokenAuthenticator(
                endpoint, services.identity_base, "dinkster-session-qa"
            ),
        )
        host.install(app)
        client = TestClient(TestServer(app))
        await client.start_server()
        headers = {"Origin": origin}
        try:
            response = await client.get("/api/nodes")
            assert response.status == 401
            await response.read()
            response = await client.post(
                "/api/run-consent/login/start",
                headers={"Origin": "http://other.invalid"},
                json={"project": "linked"},
            )
            assert response.status == 403
            await response.read()
            response = await client.post(
                "/api/run-consent/login/start", headers=headers, json={"project": "linked"}
            )
            assert response.status == 200
            start = await response.json()
            cookie = response.cookies["dinkster_editor_login"].value
            bound = {
                **headers,
                "Cookie": "dinkster_editor_login=" + cookie,
                "X-Dinkster-Run-Tab": start["tab"],
            }
            response = await client.post(
                "/api/run-consent/login/finish",
                headers={**bound, "X-Dinkster-Run-Tab": "ef" * 32},
                json={"code": "ab" * 32},
            )
            assert response.status == 403
            await response.read()
            results = await asyncio.gather(
                *(
                    client.post(
                        "/api/run-consent/login/finish", headers=bound, json={"code": "ab" * 32}
                    )
                    for _ in range(2)
                )
            )
            assert sorted(r.status for r in results) == [200, 403]
            response = next(r for r in results if r.status == 200)
            assert await response.json() == {"project": "linked"}
            auth_cookie = response.cookies["dinkster_editor"]
            assert auth_cookie["secure"] and auth_cookie["httponly"]
            for result in results:
                await result.read()
            authenticated = {**headers, "Cookie": "dinkster_editor=" + auth_cookie.value}
            response = await client.get("/api/auth/authority", headers=authenticated)
            assert response.status == 200, await response.text()
            authority = await response.json()
            assert authority["grants"] == {SCOPE: ["jobs:read", "jobs:submit"]}
            assert authority["local"] is False
            response = await client.post("/api/run-consent/browser", headers=authenticated)
            assert response.status == 200
            await response.read()
            # Completing a run records environment metadata without changing authority.
            snapshot.update(
                revision=2,
                modified="2026-12-31T05:00:00Z",
                environment={"id": "managed", "lastSnapshot": "successor", "lastRunAt": "now"},
            )
            response = await client.get("/api/auth/authority", headers=authenticated)
            assert response.status == 200, await response.text()
            assert (await response.json()) == authority
            if change == "revocation":
                live = False
            elif change == "relink":
                snapshot["accountProject"] = {
                    "issuer": services.identity_base,
                    "id": str(UUID(int=71)),
                }
            elif change == "account":
                attestation["sub"] = "u_" + str(UUID(int=72))
            elif change == "scope":
                scope = "project:" + str(UUID(int=73))
            else:
                snapshot["uid"] = "replacement-project"
            response = await client.get("/api/auth/authority", headers=authenticated)
            assert response.status == 401
            await response.read()
            live = True
            scope = SCOPE
            snapshot.update(
                uid="original-project",
                accountProject={"issuer": services.identity_base, "id": SCOPE[8:]},
            )
            attestation["sub"] = "u_" + str(UUID(int=17))
            response = await client.get("/api/nodes", headers=authenticated)
            assert response.status == 401
            await response.read()
        finally:
            await client.close()
            await jwks.close()

    run_scenario(scenario())
