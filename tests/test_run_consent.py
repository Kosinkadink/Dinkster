"""Queue credentials alone do not authorize personal spending or tab return."""

from __future__ import annotations

import socket
from dataclasses import replace
from pathlib import Path
from uuid import UUID

from aiohttp.test_utils import TestClient, TestServer
from dinkster_server import TokenAuthenticator, create_app
from dinkster_server.journal import JournalStore
from joserfc.jwk import OKPKey
from test_server import SCHEMAS, make_engine
from test_token_authenticator import SCOPE, _claims, _JwksService, _sign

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
