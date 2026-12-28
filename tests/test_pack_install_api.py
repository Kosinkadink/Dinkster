"""Public browser install authority and manager ownership boundaries."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_registry import InstallError, Lockfile
from dinkster_server import PathRedactor, create_app
from dinkster_server.auth import Principal, StaticBearerAuthenticator
from dinkster_shared_routes.pack_jobs import TARGET_RESOLVER_KEY, PackJobManager, PackTargetRequest
from dinkster_store.http_endpoints import Routes, install_routes
from dinkster_store.machine_authority import (
    CALLER_HEADER,
    SUPERVISOR_KEY_ENV,
    MachineAuthority,
    MachineCaller,
    credential_verifier,
)
from dinkster_supervisor import EngineLink, create_supervisor_app
from dinkster_supervisor.environment_state import write_document
from dinkster_supervisor.home import Home, OpenTarget, create_home_app

import dinkster.pack_install_api as routes
from dinkster.compose import ServingComposer
from dinkster.installer import Installer, lock_local_pack
from tests.async_scenarios import run_scenario
from tests.project_routes import add_library_project_routes


def test_pack_install_uses_first_ingress_authority_without_replacing_agent_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    managed_authority = MachineAuthority()
    monkeypatch.setenv(SUPERVISOR_KEY_ENV, managed_authority.public_key)
    manager_path = tmp_path / "manager.json"

    async def scenario() -> None:
        composer = ServingComposer()
        composition = composer.composition
        app = create_app(
            composition.make_engine,
            composition.schemas,
            allow_origins=["*"],
            authenticator=StaticBearerAuthenticator(
                {
                    "owner": Principal("owner", grants={"local": frozenset({"settings:write"})}),
                    "reader": Principal("reader", grants={"local": frozenset({"nodes:read"})}),
                    "delegate": Principal(
                        "delegate",
                        delegation_id="delegated",
                        grants={"local": frozenset({"settings:write"})},
                    ),
                    "agent": Principal(
                        "agent:owner",
                        grants={"local": frozenset({"settings:write"})},
                        kind="agent",
                        owner_id="owner",
                        operates=True,
                    ),
                }
            ),
        )
        routes.add_pack_install_routes(app, manager_path=manager_path, redactor=PathRedactor())
        home = Home(installations=lambda: frozenset({tmp_path}))
        home.target = OpenTarget(tmp_path, "main")
        path = "/api/packs/install/apply"
        apply = {"preparation": "unknown", "confirmation": "unused", "scope": "every-project"}
        selection = {
            "packs": [{"pack": "demo", "version": "1.0.0"}],
            "project": "film",
            "revision": 2,
            "scope": "every-project",
        }
        try:
            async with TestServer(app) as engine:
                link = EngineLink(state="ready", base_url=str(engine.make_url("")).rstrip("/"))
                supervisor = create_supervisor_app(link, machine_authority=managed_authority)
                async with TestServer(supervisor) as managed:
                    target = str(managed.make_url("")).rstrip("/")
                    home.link.state, home.link.base_url = "ready", target

                    def connection(
                        root: Path,
                        name: str,
                        *,
                        entry_public_key: str | None = None,
                        manager: PackJobManager | None = None,
                    ) -> dict[str, str]:
                        assert (root, name) == (tmp_path, "main")
                        if entry_public_key is not None:
                            managed_authority.bind_entry(entry_public_key)
                        if manager is not None:
                            write_document(
                                manager_path,
                                {"url": manager.url, "authorization": manager.authorization},
                            )
                        return {"url": target, "instance": "test-instance"}

                    # Real OS mailbox transfer has separate process acceptance.
                    monkeypatch.setattr(
                        "dinkster_supervisor.home_pack_jobs.engine_connection", connection
                    )
                    await home.pack_jobs.bind(tmp_path, "main")
                    async with (
                        TestServer(create_home_app(home, frontend=None)) as entry,
                        aiohttp.ClientSession(headers={"Authorization": "Bearer owner"}) as client,
                    ):
                        for base in (target, str(entry.make_url("")).rstrip("/")):
                            response = await client.post(base + path, json=apply)
                            assert response.status == 404, await response.text()
                            assert (await response.json())["error"] == "preparation-not-found"
                            for invalid in (
                                {"packs": selection["packs"]},
                                {**selection, "revision": 0},
                                {**selection, "root": "/other"},
                                {**selection, "destination": "/other"},
                                {**selection, "scope": "unknown"},
                                {key: value for key, value in selection.items() if key != "scope"},
                                {**selection, "packs": [{"pack": "./demo", "version": "1.0.0"}]},
                                {**selection, "packs": [{"pack": "demo", "version": "latest"}]},
                            ):
                                refusal = await client.post(
                                    base + "/api/packs/install/prepare", json=invalid
                                )
                                assert refusal.status == 400
                            for headers in (
                                {"Forwarded": "for=203.0.113.10"},
                                {"X-Forwarded-For": "203.0.113.10"},
                                {CALLER_HEADER: "forged"},
                                {"Authorization": "Bearer agent"},
                                {"Authorization": "Bearer reader"},
                                {"Authorization": "Bearer delegate"},
                                {"X-Dinkster-Actor-Kind": "agent"},
                            ):
                                refused = await client.post(
                                    base + path, json=apply, headers=headers
                                )
                                assert refused.status == 403
                            managed_authority.level = "locked"
                            refused = await client.post(base + path, json=apply)
                            assert refused.status == 403
                            managed_authority.level = "this-computer-only"
                        # A loopback socket to the child carries no authority itself.
                        refused = await client.post(engine.make_url(path), json=apply)
                        assert refused.status == 403
            with monkeypatch.context() as isolated:
                isolated.delenv(SUPERVISOR_KEY_ENV)
                standalone = create_app(composition.make_engine, composition.schemas)
                routes.add_pack_install_routes(
                    standalone, manager_path=None, redactor=PathRedactor()
                )
            async with TestClient(TestServer(standalone)) as child:
                refused = await child.post(path, json=apply)
                assert refused.status == 403
        finally:
            await home.close()
            await composer.close()

    run_scenario(scenario())


def test_installed_target_uses_its_own_authentication_and_keeps_home_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    authority = MachineAuthority()
    monkeypatch.setenv(SUPERVISOR_KEY_ENV, authority.public_key)

    async def scenario() -> None:
        composer = ServingComposer()
        composition = composer.composition
        app = create_app(
            composition.make_engine,
            composition.schemas,
            allow_origins=["*"],
            authenticator=StaticBearerAuthenticator(
                {
                    "owner": Principal(
                        "owner",
                        grants={"local": frozenset({"nodes:read", "assets:read", "assets:write"})},
                        issuer="https://identity.test",
                    ),
                    "other": Principal(
                        "other", grants={"local": frozenset({"nodes:read", "assets:write"})}
                    ),
                    "reader": Principal(
                        "owner",
                        grants={"local": frozenset({"nodes:read"})},
                        issuer="https://identity.test",
                    ),
                    "same-name": Principal(
                        "owner",
                        grants={"local": frozenset({"nodes:read"})},
                        issuer="https://other.test",
                    ),
                }
            ),
        )
        routes.add_pack_install_routes(app, manager_path=None, redactor=PathRedactor())
        add_library_project_routes(app, tmp_path / "library", engine_version="0.0.21")
        edits: list[str] = []
        probe = Routes("target-probe")

        @probe.post("/api/target-edit", audience={"frontend"}, capability="assets:write")
        async def edit(request: web.Request) -> web.Response:
            edits.append("saved")
            return web.json_response({"saved": True})

        @probe.get("/api/target-events", audience={"frontend"}, capability="nodes:read")
        async def events(request: web.Request) -> web.WebSocketResponse:
            socket = web.WebSocketResponse()
            await socket.prepare(request)
            async for message in socket:
                await socket.send_str(message.data)
            return socket

        install_routes(app, probe)
        home = Home(installations=lambda: frozenset({tmp_path}))
        authority.bind_entry(home.machine_authority.public_key)
        try:
            async with TestServer(app) as engine:
                async with aiohttp.ClientSession(
                    headers={"Authorization": "Bearer owner"}
                ) as setup:
                    for project in ("film", "sibling"):
                        response = await setup.post(
                            engine.make_url("/api/projects"), json={"id": project}
                        )
                        assert response.status == 200, await response.text()
                target = create_supervisor_app(
                    EngineLink(state="ready", base_url=str(engine.make_url("")).rstrip("/")),
                    machine_authority=authority,
                )
                async with TestServer(target) as managed:
                    home_app = create_home_app(home, frontend=None)

                    async def resolve(
                        request: web.Request, body: PackTargetRequest
                    ) -> dict[str, object]:
                        assert body.preparation == "reviewed"
                        caller = replace(
                            body.caller,
                            target_person="owner",
                            target_project="film",
                            target_issuer="https://identity.test",
                        )
                        return {
                            "url": str(managed.make_url("")).rstrip("/"),
                            "headers": home.machine_authority.forward_context(
                                caller, body.method, body.path, body.verifier
                            ),
                        }

                    home_app[TARGET_RESOLVER_KEY] = resolve
                    async with TestClient(TestServer(home_app)) as client:
                        prefix = "/api/packs/install/targets/reviewed"
                        for credential, expected in (
                            (None, 401),
                            ("other", 401),
                            ("same-name", 401),
                            ("owner", 200),
                        ):
                            headers = (
                                {"Authorization": "Bearer " + credential} if credential else {}
                            )
                            response = await client.get(prefix + "/api/nodes", headers=headers)
                            assert response.status == expected, await response.text()
                        response = await client.post(
                            prefix + "/api/target-edit", headers={"Authorization": "Bearer reader"}
                        )
                        assert response.status == 403, await response.text()
                        response = await client.post(
                            prefix + "/api/target-edit", headers={"Authorization": "Bearer owner"}
                        )
                        assert response.status == 200, await response.text()
                        assert await response.json() == {"saved": True}
                        assert edits == ["saved"]
                        owner_headers = {"Authorization": "Bearer owner"}
                        for project, expected in (("film", 200), ("sibling", 403)):
                            response = await client.patch(
                                prefix + "/api/projects/" + project,
                                headers=owner_headers,
                                json={"revision": 1, "patch": {"name": "Edited project"}},
                            )
                            assert response.status == expected, await response.text()
                        response = await client.session.get(
                            engine.make_url("/api/projects/sibling"), headers=owner_headers
                        )
                        assert response.status == 200, await response.text()
                        assert (await response.json())["project"]["revision"] == 1
                        async with client.ws_connect(
                            prefix + "/api/target-events",
                            headers={"Authorization": "Bearer owner"},
                        ) as socket:
                            for changed in home._on_change:
                                await changed()
                            await socket.send_str("target still open")
                            assert await socket.receive_str(timeout=5) == "target still open"
                        for path in ("/supervisor/shutdown", "/api/packs/install/apply"):
                            response = await client.post(prefix + path)
                            assert response.status == 404, await response.text()
                        authority.level = "locked"
                        response = await client.get(
                            prefix + "/api/nodes", headers={"Authorization": "Bearer owner"}
                        )
                        assert response.status == 403, await response.text()
                        authority.level = "this-computer-only"
                        response = await client.get(
                            prefix + "/api/nodes", headers={CALLER_HEADER: "forged"}
                        )
                        assert response.status == 403
                        assert home.target is None and home.link.state == "stopped"
                        response = await client.get("/api/nodes")
                        assert response.status == 503
        finally:
            await home.close()
            await composer.close()

    run_scenario(scenario())


def test_installed_target_does_not_authenticate_as_unsigned_local_operator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    authority = MachineAuthority()
    monkeypatch.setenv(SUPERVISOR_KEY_ENV, authority.public_key)

    async def scenario() -> None:
        composer = ServingComposer()
        composition = composer.composition
        app = create_app(composition.make_engine, composition.schemas)
        routes.add_pack_install_routes(app, manager_path=None, redactor=PathRedactor())
        try:
            async with TestClient(TestServer(app)) as client:
                response = await client.get("/api/nodes")
                assert response.status == 200, await response.text()
                caller = MachineCaller(
                    True, time.time() + 30, target_person="local", target_project="film"
                )
                response = await client.get(
                    "/api/nodes",
                    headers=authority.forward_context(
                        caller, "GET", "/api/nodes", credential_verifier(None)
                    ),
                )
                assert response.status == 401, await response.text()
                assert (await response.json())["error"] == "target-sign-in-required"
        finally:
            await composer.close()

    run_scenario(scenario())


def test_reviewed_base_rechecked_after_writer_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import contextmanager

    installer = Installer(tmp_path / "root", accelerator="cpu")
    source = tmp_path / "source"
    (source / "demo").mkdir(parents=True)
    (source / "demo" / "__init__.py").write_text("NODES = []\n")
    (source / "dinkster-pack.toml").write_text(
        '[pack]\nname = "demo"\n[pack.entry]\nnodes = "demo:NODES"\n'
    )
    entry, _ = lock_local_pack(source, installer.artifacts_dir)
    original = installer._locked
    competitor = Installer(installer.root, accelerator="cpu")

    @contextmanager
    def changed_before_lock():
        competitor.apply(Lockfile.of([entry]), venvs=False)
        with original():
            yield

    monkeypatch.setattr(installer, "_locked", changed_before_lock)
    with pytest.raises(InstallError, match="plan is stale"):
        installer.apply(Lockfile(), venvs=False, expected_base=None)
    assert installer.current_lockfile() == Lockfile.of([entry])
