"""Home enrollment survives restart and cannot outlive its captured consent."""

import asyncio
import json
from dataclasses import dataclass, replace
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from dinkster_store.http_endpoints import Routes, install_routes
from dinkster_supervisor.home_enrollment import EnrollmentBody, HomeEnrollment
from dinkster_supervisor.home_remote_access import RemoteAccessConsent

from tests.async_scenarios import run_scenario


@dataclass(frozen=True)
class HomeParams:
    identifier: str


def test_home_enrollment_reconnect_and_offline_revocation(tmp_path: Path) -> None:
    async def scenario() -> None:
        received: list[tuple[str, str]] = []
        identity = web.Application()
        routes = Routes("test")
        subject = "account-one"
        unavailable = False
        entered = asyncio.Event()
        release = asyncio.Event()
        release.set()

        @routes.post(
            "/homes/{identifier}/presence",
            audience={"operator"},
            capability=None,
            params=HomeParams,
        )
        @routes.delete(
            "/homes/{identifier}/connection",
            audience={"operator"},
            capability=None,
            params=HomeParams,
        )
        async def answer(request: web.Request, *, params: HomeParams) -> web.Response:
            if unavailable:
                raise web.HTTPServiceUnavailable()
            received.append((request.method, request.headers["Authorization"]))
            if request.method == "DELETE":
                return web.json_response({"revoked": True})
            entered.set()
            await release.wait()
            return web.json_response(
                {"id": params.identifier, "subject": subject, "execution": False}
            )

        install_routes(identity, routes)
        async with TestServer(identity) as server, aiohttp.ClientSession() as client:
            consent = RemoteAccessConsent(tmp_path)
            choice = consent.set_enabled(True)
            assert choice.revision is not None
            connector = HomeEnrollment(tmp_path, consent)
            body = EnrollmentBody(
                str(server.make_url("")).rstrip("/"), subject, "Home", choice.revision
            )
            record = await connector.prepare(body)
            await connector.pulse(client)
            assert connector.status()["connection"] == "connected"
            assert connector.status()["execution"] is False
            assert record["token"] not in json.dumps(connector.status())
            # Another installation or restarted Home uses the same credential and id.
            restarted = HomeEnrollment(tmp_path, consent)
            assert await restarted.prepare(body) == record
            await restarted.pulse(client)
            assert received == [("POST", "Bearer " + record["token"])] * 2
            with pytest.raises(ValueError, match="previous Home enrollment"):
                await restarted.prepare(replace(body, subject="other-account"))
            # Revocation completes while a presence response is still blocked.
            entered.clear()
            release.clear()
            pending = asyncio.create_task(restarted.pulse(client))
            await entered.wait()
            try:
                async with restarted.lock:
                    consent.set_enabled(False)
                assert restarted.status()["connection"] == "revoking"
            finally:
                release.set()
                await pending
            assert restarted.status()["connection"] == "revoking"
            # Revocation stays durable while identity is unavailable, including on restart.
            unavailable = True
            await restarted.pulse(client)
            assert restarted.status()["connection"] == "revoking"
            final = HomeEnrollment(tmp_path, consent)
            unavailable = False
            await final.pulse(client)
            assert received[-1][0] == "DELETE"
            assert final.status() == {}
            with pytest.raises(ValueError, match="consent changed"):
                await final.prepare(body)
            assert not consent.permits(record["revision"])

    run_scenario(scenario())
