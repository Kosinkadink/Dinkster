"""The private hop uses the entry identity, never the loopback socket's authority."""

from dataclasses import fields

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_security.forwarding import CALLER_HEADER, sign_caller
from dinkster_server.auth import Principal, install_auth
from dinkster_store.http_endpoints import Routes, install_routes

from tests.async_scenarios import run_scenario


def test_loopback_forwarding_requires_entry_identity_and_preserves_local_use() -> None:
    async def scenario() -> None:
        key = Ed25519PrivateKey.generate()
        remote = Principal("visitor", {"project:one": frozenset({"jobs:read"})})
        record = {field.name: getattr(remote, field.name) for field in fields(remote)}
        record["grants"] = {scope: sorted(grants) for scope, grants in remote.grants.items()}
        path = "/api/auth/authority"
        assertion = sign_caller(key, record, method="GET", target=path, local_to_machine=False)
        app = web.Application()
        install_auth(app, forwarded_by=key.public_key().public_bytes_raw())
        routes = Routes("test")

        @routes.post("/operator", audience={"operator"}, capability="settings:write")
        async def operator(request: web.Request) -> web.Response:
            return web.json_response({"changed": True})

        install_routes(app, routes)
        async with TestClient(TestServer(app)) as client:
            for headers in ({}, {"Authorization": "Bearer unrelated"}, {CALLER_HEADER: "bad"}):
                assert (await client.get(path, headers=headers)).status == 403
            response = await client.get(path, headers={CALLER_HEADER: assertion})
            assert response.status == 200
            result = await response.json()
            assert result["principalId"] == "visitor"
            assert result["local"] is False
            assert result["grants"] == {"project:one": ["jobs:read"]}
            # A valid entry identity does not acquire operator capabilities.
            endpoint = "/operator"
            headers = {
                CALLER_HEADER: sign_caller(
                    key, record, method="POST", target=endpoint, local_to_machine=False
                )
            }
            denied = await client.post(endpoint, headers=headers, json={})
            assert denied.status == 403
            assert (
                await client.get(path + "?other=1", headers={CALLER_HEADER: assertion})
            ).status == 403
            # An authenticated entry can explicitly represent an anonymous visitor.
            anonymous = {**record, "principal_id": "anonymous", "grants": {}}
            response = await client.get(
                path,
                headers={
                    CALLER_HEADER: sign_caller(
                        key, anonymous, method="GET", target=path, local_to_machine=False
                    )
                },
            )
            assert (await response.json())["grants"] == {}

        direct = web.Application()
        install_auth(direct)
        async with TestClient(TestServer(direct)) as client:
            response = await client.get(path)
            assert response.status == 200
            assert (await response.json())["principalId"] == "local"
            assert (await client.get(path, headers={CALLER_HEADER: assertion})).status == 403

    run_scenario(scenario())
