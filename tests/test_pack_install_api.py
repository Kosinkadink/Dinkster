"""Managed HTTP previews never grant installation authority."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_registry import InstallError, Lockfile
from dinkster_server import PathRedactor, create_app
from dinkster_server.auth import Principal, StaticBearerAuthenticator
from dinkster_store.machine_authority import CALLER_HEADER, SUPERVISOR_KEY_ENV, MachineAuthority
from dinkster_supervisor import EngineLink, create_supervisor_app
from dinkster_supervisor.home import Home, OpenTarget, create_home_app

import dinkster.pack_install_api as routes
import dinkster.pack_preparation as preparation_state
from dinkster.compose import ServingComposer
from dinkster.installer import Installer, lock_local_pack
from tests.async_scenarios import run_scenario


@pytest.fixture
def managed_authority(monkeypatch: pytest.MonkeyPatch) -> MachineAuthority:
    authority = MachineAuthority()
    monkeypatch.setenv(SUPERVISOR_KEY_ENV, authority.public_key)
    return authority


async def managed_client(
    server: TestServer, authority: MachineAuthority, *, headers: dict[str, str] | None = None
) -> TestClient:
    await server.start_server()
    link = EngineLink(state="ready", base_url=str(server.make_url("")).rstrip("/"))
    app = create_supervisor_app(link, machine_authority=authority)

    async def close_engine(_: web.Application) -> None:
        await server.close()

    app.on_cleanup.append(close_engine)
    client = TestClient(TestServer(app), headers=headers or {})
    await client.start_server()
    return client


@pytest.mark.parametrize("authenticated", [False, True])
def test_managed_preview_and_terminal_commands_never_apply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    authenticated: bool,
    managed_authority: MachineAuthority,
) -> None:
    project = tmp_path / "project with ' quotes"
    project.mkdir()
    (project / "current").write_text("7")
    monkeypatch.setattr(routes.tempfile, "gettempdir", lambda: str(tmp_path))

    def plan(root: Path, selections: tuple[str, ...], output: Path) -> dict[str, object]:
        assert root == project
        assert selections == ("demo@1.0.0",)
        output.mkdir()
        return {"packPlan": {"current": 7}, "plan": ["add demo@1.0.0"], "expiresInSeconds": 900}

    monkeypatch.setattr("dinkster_supervisor.environment_pack_install.plan_pack_install", plan)

    async def scenario() -> list[str]:
        composer = ServingComposer()
        composition = composer.composition
        principals = {
            "operator": Principal("operator", grants={"local": frozenset({"settings:write"})}),
            "reader": Principal("reader", grants={"local": frozenset({"nodes:read"})}),
            "agent": Principal(
                "agent", kind="agent", grants={"local": frozenset({"settings:write"})}
            ),
            "delegate": Principal(
                "delegate",
                delegation_id="delegated",
                grants={"local": frozenset({"settings:write"})},
            ),
        }
        app = create_app(
            composition.make_engine,
            composition.schemas,
            authenticator=StaticBearerAuthenticator(principals) if authenticated else None,
        )
        routes.add_pack_install_routes(app, project, redactor=PathRedactor())
        client = await managed_client(
            TestServer(app),
            managed_authority,
            headers={"Authorization": "Bearer operator"} if authenticated else {},
        )
        try:
            selection = {"packs": [{"pack": "demo", "version": "1.0.0"}]}
            if authenticated:
                for token in ("reader", "agent", "delegate"):
                    for endpoint, body in (
                        ("prepare", selection),
                        ("apply", {"confirmation": "x"}),
                    ):
                        response = await client.post(
                            f"/api/packs/install/{endpoint}",
                            json=body,
                            headers={"Authorization": f"Bearer {token}"},
                        )
                        assert response.status == 403
            for invalid in (
                {"packs": []},
                {"packs": [{"pack": "./demo", "version": "1.0.0"}]},
                {"packs": [{"pack": "demo", "version": "latest"}]},
                {"packs": [{"pack": "demo", "version": "1.0.0", "source": "file:///x"}]},
                {**selection, "root": "/other"},
            ):
                refusal = await client.post("/api/packs/install/prepare", json=invalid)
                assert refusal.status == 400
                assert (await refusal.json())["error"] == "invalid-request"
            assert (
                await client.post(
                    "/api/packs/install/prepare",
                    json=selection,
                    headers={"X-Dinkster-Actor-Kind": "agent"},
                )
            ).status == 403
            assert (await client.post("/api/packs/install/plan", json=selection)).status == 404
            response = await client.post("/api/packs/install/prepare", json=selection)
            assert response.status == 202, await response.text()
            identity = {"preparation": (await response.json())["preparation"]}
            async with asyncio.timeout(10):
                while True:
                    response = await client.post(
                        "/api/packs/install/preparation/status", json=identity
                    )
                    snapshot = await response.json()
                    if snapshot["state"] != "preparing":
                        break
                    await asyncio.sleep(0)
            assert snapshot["state"] == "ready"
            result = snapshot["result"]
            assert result["plan"] == {"current": 7}
            assert result["review"] == "add demo@1.0.0"
            assert result["expiresInSeconds"] == 900
            assert "confirmation" not in result
            response = await client.post(
                "/api/packs/install/apply", json={"confirmation": "anything"}
            )
            assert response.status == 409
            refusal = await response.json()
            assert refusal["error"] == "managed-generation-required"
            assert (
                refusal["message"]
                == "Run packs-plan, review it, then run packs-apply in the terminal."
            )
            assert refusal["commands"] == result["commands"]
            assert (project / "current").read_text() == "7"
            return result["commands"]
        finally:
            await client.close()
            await composer.close()

    commands = run_scenario(scenario())
    # The native shell must surface planning failure, even with parseable output.
    script = tmp_path / "cli.py"
    script.write_text(
        "import json,os,sys\nfrom pathlib import Path\n"
        "args=sys.argv[1:]\nassert args[:2]==['--root', " + repr(str(project)) + "]\n"
        "if args[2]=='packs-plan':\n"
        " assert args[3]=='demo@1.0.0'\n"
        " print(json.dumps({'approval':'sha256:new-cli-plan'}))\n"
        " if os.environ.get('PLAN_EXIT'): sys.exit(int(os.environ['PLAN_EXIT']))\n"
        " Path(args[args.index('--output')+1]).mkdir()\n"
        "else:\n"
        " assert args[2]=='packs-apply'\n"
        " assert args[args.index('--approval')+1]=='sha256:new-cli-plan'\n"
    )
    if os.name == "nt":
        (tmp_path / "dinkster-env.cmd").write_text(
            f'@echo off\n"{sys.executable}" "%~dp0cli.py" %*\n'
        )
        shell = shutil.which("pwsh") or shutil.which("powershell")
        assert shell is not None, "Windows command coverage requires PowerShell"
        arguments = [shell, "-NoProfile", "-NonInteractive", "-Command"]
    else:
        cli = tmp_path / "dinkster-env"
        cli.write_text("#!/usr/bin/env python3\n" + script.read_text())
        cli.chmod(0o755)
        arguments = ["sh", "-c"]
    env = {**os.environ, "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    for command in commands:
        subprocess.run([*arguments, command], env=env, check=True, capture_output=True)
    failed = subprocess.run(
        [*arguments, commands[0]], env={**env, "PLAN_EXIT": "17"}, capture_output=True
    )
    assert failed.returncode != 0
    assert failed.stdout == b""


@pytest.mark.parametrize("outcome", ["ready", "cancelled", "stalled", "expired", "failed"])
def test_preparation_status_outlives_metadata_deadline_without_resurrecting_cancelled_review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    managed_authority: MachineAuthority,
) -> None:
    from dinkster_supervisor.environment_progress import preparation_progress

    started, finish = threading.Event(), threading.Event()
    scratch: list[Path] = []
    clock = [0.0]
    monkeypatch.setattr(preparation_state, "monotonic", lambda: clock[0])

    def plan(_root: Path, _selections: tuple[str, ...], output: Path) -> dict[str, object]:
        output.mkdir()
        scratch.append(output)
        preparation_progress("checking-software", 128, 256)
        started.set()
        assert finish.wait(10)
        if outcome == "failed":
            raise OSError("private host path must not leak")
        return {"packPlan": {"current": 7}, "plan": ["add demo@1.0.0"], "expiresInSeconds": 900}

    monkeypatch.setattr("dinkster_supervisor.environment_pack_install.plan_pack_install", plan)

    async def scenario() -> None:
        composer = ServingComposer()
        app = create_app(
            composer.composition.make_engine,
            composer.composition.schemas,
            authenticator=StaticBearerAuthenticator(
                {
                    name: Principal(name, grants={"local": frozenset({"settings:write"})})
                    for name in ("operator", "other")
                }
            ),
        )
        routes.add_pack_install_routes(app, tmp_path, redactor=PathRedactor())
        client = await managed_client(
            TestServer(app), managed_authority, headers={"Authorization": "Bearer operator"}
        )
        try:
            selection = {"packs": [{"pack": "demo", "version": "1.0.0"}]}
            response = await client.post("/api/packs/install/prepare", json=selection)
            assert response.status == 202
            identity = {"preparation": (await response.json())["preparation"]}
            assert await asyncio.to_thread(started.wait, 10)
            assert (await client.post("/api/packs/install/prepare", json=selection)).status == 409
            denied = await client.post(
                "/api/packs/install/preparation/status",
                json=identity,
                headers={"Authorization": "Bearer other"},
            )
            assert denied.status == 404
            clock[0] = 45
            status = await client.post("/api/packs/install/preparation/status", json=identity)
            snapshot = await status.json()
            assert snapshot["state"] == "preparing"
            assert snapshot["progress"] == {
                "sequence": 1,
                "stage": "checking-software",
                "completed": 128,
                "total": 256,
            }
            assert "result" not in snapshot
            if outcome == "cancelled":
                status = await client.post("/api/packs/install/preparation/cancel", json=identity)
                assert (await status.json())["state"] == "cancelled"
                assert (
                    await client.post("/api/packs/install/prepare", json=selection)
                ).status == 409
            elif outcome in {"stalled", "expired"}:
                clock[0] = 120 if outcome == "stalled" else 1800
                status = await client.post("/api/packs/install/preparation/status", json=identity)
                assert (await status.json())["error"] == f"preparation-{outcome}"
            finish.set()
            async with asyncio.timeout(10):
                while True:
                    status = await client.post(
                        "/api/packs/install/preparation/status", json=identity
                    )
                    snapshot = await status.json()
                    if snapshot["state"] != "preparing" and not scratch[0].exists():
                        break
                    await asyncio.sleep(0)
            if outcome == "ready":
                assert snapshot["result"]["plan"] == {"current": 7}
                assert "confirmation" not in snapshot["result"]
                assert len(snapshot["result"]["commands"]) == 2
            else:
                assert snapshot["state"] == ("cancelled" if outcome == "cancelled" else "failed")
                assert "result" not in snapshot
                assert "private host path" not in str(snapshot)
        finally:
            finish.set()
            await client.close()
            await composer.close()

    run_scenario(scenario())


def test_shutdown_keeps_preview_scratch_alive_until_worker_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, managed_authority: MachineAuthority
) -> None:
    started, finish = threading.Event(), threading.Event()
    scratch: list[Path] = []

    def plan(_root: Path, _selections: tuple[str, ...], output: Path) -> dict[str, object]:
        output.mkdir()
        scratch.append(output)
        started.set()
        assert finish.wait(20)
        assert output.is_dir()
        return {"packPlan": {}, "plan": ["add demo@1.0.0"], "expiresInSeconds": 900}

    monkeypatch.setattr("dinkster_supervisor.environment_pack_install.plan_pack_install", plan)

    async def scenario() -> None:
        composer = ServingComposer()
        composition = composer.composition
        app = create_app(composition.make_engine, composition.schemas)
        routes.add_pack_install_routes(app, tmp_path, redactor=PathRedactor())
        cleanup_started = asyncio.Event()

        async def begin_cleanup(_: web.Application) -> None:
            cleanup_started.set()

        app.on_cleanup.insert(0, begin_cleanup)
        server = TestServer(app)
        await server.start_server(shutdown_timeout=0.001)
        client = await managed_client(server, managed_authority)
        selection = {"packs": [{"pack": "demo", "version": "1.0.0"}]}
        response = await client.post("/api/packs/install/prepare", json=selection)
        assert response.status == 202
        try:
            assert await asyncio.to_thread(started.wait, 10)
            cleanup = asyncio.create_task(server.close())
            await asyncio.wait_for(cleanup_started.wait(), timeout=10)
            assert not cleanup.done()
            assert scratch[0].is_dir()
            finish.set()
            await cleanup
            assert not scratch[0].exists()
        finally:
            finish.set()
            await client.close()
            await composer.close()

    run_scenario(scenario())


def test_pack_install_uses_first_ingress_authority_without_replacing_agent_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, managed_authority: MachineAuthority
) -> None:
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
        routes.add_pack_install_routes(app, tmp_path, redactor=PathRedactor())
        home = Home(installations=lambda: frozenset({tmp_path}))
        home.target = OpenTarget(tmp_path, "main")
        path = "/api/packs/install/apply"
        try:
            async with TestServer(app) as engine:
                link = EngineLink(state="ready", base_url=str(engine.make_url("")).rstrip("/"))
                supervisor = create_supervisor_app(link, machine_authority=managed_authority)
                async with TestServer(supervisor) as managed:
                    target = str(managed.make_url("")).rstrip("/")
                    home.link.state, home.link.base_url = "ready", target

                    def connection(
                        root: Path, name: str, *, entry_public_key: str
                    ) -> dict[str, str]:
                        assert (root, name) == (tmp_path, "main")
                        managed_authority.bind_entry(entry_public_key)
                        return {"url": target, "instance": "test-instance"}

                    # Registry discovery is outside this HTTP contract. Production
                    # binds through the identity-checked OS lifecycle directory.
                    monkeypatch.setattr("dinkster_supervisor.home.engine_connection", connection)
                    async with (
                        TestServer(create_home_app(home, frontend=None)) as entry,
                        aiohttp.ClientSession(headers={"Authorization": "Bearer owner"}) as client,
                    ):
                        for base in (target, str(entry.make_url("")).rstrip("/")):
                            response = await client.post(
                                base + path, json={"confirmation": "unused"}
                            )
                            assert response.status == 409, await response.text()
                            assert (await response.json())["error"] == "managed-generation-required"
                            for headers in (
                                {"Forwarded": "for=203.0.113.10"},
                                {"X-Forwarded-For": "203.0.113.10"},
                                {CALLER_HEADER: "forged"},
                                {"Authorization": "Bearer agent"},
                            ):
                                refused = await client.post(
                                    base + path, json={"confirmation": "unused"}, headers=headers
                                )
                                assert refused.status == 403
                            managed_authority.level = "locked"
                            refused = await client.post(
                                base + path, json={"confirmation": "unused"}
                            )
                            assert refused.status == 403
                            managed_authority.level = "this-computer-only"
                        # A loopback socket to the child carries no authority itself.
                        refused = await client.post(
                            engine.make_url(path), json={"confirmation": "unused"}
                        )
                        assert refused.status == 403
            with monkeypatch.context() as isolated:
                isolated.delenv(SUPERVISOR_KEY_ENV)
                standalone = create_app(composition.make_engine, composition.schemas)
                routes.add_pack_install_routes(standalone, tmp_path, redactor=PathRedactor())
            async with TestClient(TestServer(standalone)) as child:
                refused = await child.post(path, json={"confirmation": "unused"})
                assert refused.status == 403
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
