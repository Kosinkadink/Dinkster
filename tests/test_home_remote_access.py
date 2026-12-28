"""Consent uses Home's real HTTP boundary, not an engine or account setting."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_supervisor.home import Home, OpenTarget, create_home_app, running_status, stop_running
from dinkster_supervisor.home_remote_access import RemoteAccessConsent

from tests.async_scenarios import run_scenario
from tests.test_home import make_engine, wait_for

CONSENT_PATH = "/supervisor/remote-access"


def test_consent_follows_home_across_engine_and_installation_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = Path(os.environ["DINKSTER_HOME"])
    first, second = tmp_path / "first", tmp_path / "second"
    roots = {first}

    async def scenario() -> None:
        engine_state = {"state": "ready", "restarts": 0}
        async with TestServer(make_engine("engine", supervisor=engine_state)) as engine:

            async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
                return str(engine.make_url("")).rstrip("/")

            home = Home(installations=lambda: frozenset(roots), start=start, stop=lambda _: None)
            async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
                response = await client.get(CONSENT_PATH)
                assert response.headers["Cache-Control"] == "no-store"
                assert await response.json() == {
                    "enabled": False,
                    "revision": None,
                    "connection": "not-configured",
                }
                assert not (folder / "remote-access.json").exists()
                response = await client.post(CONSENT_PATH, json={"enabled": True})
                assert response.status == 200
                enabled = await response.json()
                revision = enabled["revision"]
                assert enabled["enabled"] and enabled["connection"] == "not-configured"
                assert home.remote_access.permits(revision)
                assert (
                    await (await client.post(CONSENT_PATH, json={"enabled": True})).json()
                    == enabled
                )
                for root in (first, second):
                    roots.add(root)
                    response = await client.post("/supervisor/engine", json={"root": str(root)})
                    assert response.status == 200
                    await wait_for(client, lambda status: status["state"] == "ready")
                    assert (await client.post("/supervisor/engine/restart")).status == 200
                    assert await (await client.get(CONSENT_PATH)).json() == enabled
                    await wait_for(client, lambda status: status["state"] == "ready")
                    assert await (await client.get("/api/nodes")).json() == {"engine": "engine"}
                assert engine_state["restarts"] == 2

            # A new Home process/object reads the same choice, not the old homeId.
            restarted = Home(installations=lambda: frozenset(roots))
            assert restarted.home_id != home.home_id
            async with TestClient(TestServer(create_home_app(restarted, frontend=None))) as client:
                assert await (await client.get(CONSENT_PATH)).json() == enabled
                monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "independent-home"))
                independent = Home(installations=lambda: frozenset(roots))
                async with TestClient(
                    TestServer(create_home_app(independent, frontend=None))
                ) as other:
                    assert not (await (await other.get(CONSENT_PATH)).json())["enabled"]
                    revoked = await (
                        await client.post(CONSENT_PATH, json={"enabled": False})
                    ).json()
                    assert not revoked["enabled"] and revoked["revision"] != revision
                    assert not home.remote_access.permits(revision)
                    assert not restarted.remote_access.permits(revision)
                    assert not independent.remote_access.permits(revision)
                    assert (await other.post(CONSENT_PATH, json={"enabled": True})).status == 200
                    assert await (await client.get(CONSENT_PATH)).json() == revoked
                renewed = await (await client.post(CONSENT_PATH, json={"enabled": True})).json()
                assert renewed["revision"] != revision
                assert not home.remote_access.permits(revision)
                assert home.remote_access.permits(renewed["revision"])

    run_scenario(scenario())


def test_consent_refuses_remote_peers_and_invalid_or_unreadable_state(tmp_path: Path) -> None:
    async def scenario() -> None:
        @web.middleware
        async def peer(request: web.Request, handler: Any) -> web.StreamResponse:
            remote = request.headers.get("X-Test-Peer")
            return await handler(request.clone(remote=remote) if remote else request)

        home = Home(installations=frozenset)
        app = create_home_app(home, frontend=None, allow_origins=("https://allowed.example",))
        app.middlewares.insert(0, peer)
        async with TestClient(TestServer(app)) as client:
            for remote in ("192.0.2.4", "2001:db8::1", "unknown"):
                headers = {
                    "X-Test-Peer": remote,
                    "X-Forwarded-For": "127.0.0.1",
                    "Forwarded": "for=127.0.0.1",
                    "Origin": "https://allowed.example",
                }
                for method in (client.get, client.post):
                    response = await method(CONSENT_PATH, headers=headers)
                    assert response.status == 403
                    assert (await response.json())["error"] == "forbidden"
            for body in ({}, {"enabled": "true"}, {"enabled": 1}, {"enabled": True, "root": "/x"}):
                assert (await client.post(CONSENT_PATH, json=body)).status == 400
            assert not home.remote_access.read().enabled
            assert (await client.post(CONSENT_PATH, json={"enabled": True})).status == 200
            revision = home.remote_access.read().revision
            assert revision is not None
            path = Path(os.environ["DINKSTER_HOME"]) / "remote-access.json"
            path.write_text("broken consent")
            assert not home.remote_access.permits(revision)
            assert (await client.get(CONSENT_PATH)).status == 503
            assert (await client.post(CONSENT_PATH, json={"enabled": True})).status == 503
            revoked = await client.post(CONSENT_PATH, json={"enabled": False})
            assert revoked.status == 200 and not (await revoked.json())["enabled"]
            assert not home.remote_access.permits(revision)

    run_scenario(scenario())


def test_cli_uses_running_home_and_persists_across_process_restart(tmp_path: Path) -> None:
    def cli(operation: str) -> dict[str, object]:
        result = subprocess.run(
            [sys.executable, "-m", "dinkster", "remote-access", operation],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    def launch() -> subprocess.Popen[str]:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "dinkster_supervisor.home",
                "--port",
                "0",
                "--installation-frontend-port",
                "0",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        deadline = time.monotonic() + 20
        while process.poll() is None and time.monotonic() < deadline:
            if running_status() is not None:
                return process
            time.sleep(0.05)
        process.terminate()
        output, _ = process.communicate(timeout=10)
        pytest.fail(f"Home did not start: {output}")

    def stop(process: subprocess.Popen[str]) -> None:
        try:
            reply = stop_running()
            assert reply is not None and reply["status"] == "stopped", reply
            output, _ = process.communicate(timeout=20)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)
        assert process.returncode == 0, output

    process = launch()
    try:
        assert cli("status") == {"enabled": False, "revision": None, "connection": "not-configured"}
        enabled = cli("enable")
        assert enabled["enabled"] is True
    finally:
        stop(process)
    process = launch()
    try:
        assert cli("status") == enabled
        revoked = cli("revoke")
        assert revoked["enabled"] is False and revoked["revision"] != enabled["revision"]
    finally:
        stop(process)
    process = launch()
    try:
        assert cli("status") == revoked
    finally:
        stop(process)
    offline = subprocess.run(
        [sys.executable, "-m", "dinkster", "remote-access", "enable"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert offline.returncode == 1 and "not running" in offline.stderr
    assert not RemoteAccessConsent(Path(os.environ["DINKSTER_HOME"])).read().enabled
