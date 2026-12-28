"""Home enrollment survives restart and cannot outlive its captured consent."""

import asyncio
import json
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import UUID, uuid4

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from dinkster_store.http_endpoints import Routes, install_routes
from dinkster_supervisor.home_enrollment import EnrollmentBody, HomeEnrollment
from dinkster_supervisor.home_remote_access import RemoteAccessConsent

from tests.async_scenarios import run_scenario


def cpu_installation(root: Path, store: Path) -> None:
    from dinkster_registry import LockedPack, Lockfile, build_artifact
    from dinkster_supervisor.environment_state import content_digest, interpreter
    from dinkster_supervisor.environment_stores import register_project
    from dinkster_workers.manifest import load_manifest
    from test_environment_runtime import free_port, make_generation

    from dinkster.generation_packs import stage_generation_packs

    build = root / "builds/1"
    build.mkdir(parents=True)
    source = Path(__file__).parents[1] / "packages/dinkster-nodes-dev"
    manifest = load_manifest(source / "dinkster-pack.toml")
    archive = root / "dev.zip"
    digest = build_artifact(source, archive)
    assert manifest.compatibility
    entry = LockedPack(
        manifest.name,
        manifest.compatibility.version,
        digest,
        "dinkster",
        ("dev",),
        source=f"local:{source}",
    )
    stage_generation_packs(build, Lockfile.of([entry]), {entry.pack: archive})
    make_generation(root)
    (root / "environment.json").write_text(
        json.dumps(
            {
                "format": "dinkster.project/1",
                "channel": "nightly",
                "port": free_port(),
                "variant": "linux-cpu",
                "mirrors": [str(root / "mirror")],
            }
        )
    )
    (root / "store").write_text(str(store))
    pack = build / "pack-sources" / entry.pack
    metadata = build / "build.json"
    data = json.loads(metadata.read_text())
    for path in (interpreter(build), build / "dinkster.lock", *pack.rglob("*")):
        if path.is_file():
            data["files"][path.relative_to(build).as_posix()] = content_digest(path)
    metadata.write_text(json.dumps(data))
    register_project(root, store)


def test_cpu_selection_requires_live_owned_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dinkster_supervisor.environment_stores import register_project, unregister_project
    from dinkster_supervisor.home import Home
    from dinkster_supervisor.home_compute import HomeCpuSelection

    for name in ("DINKSTER_HOME", "XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(tmp_path / "user"))
    root, store = tmp_path / "installation", tmp_path / "store"
    store.mkdir()
    cpu_installation(root, store)

    async def scenario() -> None:
        home = Home()
        issuer = "https://identity.test"
        revision = home.remote_access.set_enabled(True).revision
        assert revision
        record = await home.enrollment.prepare(EnrollmentBody(issuer, "owner", "Home", revision))
        enrollment = UUID(record["id"])
        try:
            await home.open(root, "main")
            async with asyncio.timeout(60):
                while home.link.state == "starting":
                    await asyncio.sleep(0.05)
            assert home.link.state == "ready", home.link.detail
            with pytest.raises(PermissionError):
                HomeCpuSelection(home, issuer, "other")
            choice = await asyncio.to_thread(HomeCpuSelection, home, issuer, "owner")
            assert choice.eligible(uuid4()) is None
            handles = choice.eligible(enrollment)
            assert handles
            build = root / "builds/1"
            python, manifest = choice.probe_files(enrollment, handles)
            assert python.is_relative_to(build) and manifest.is_relative_to(build)
            with pytest.raises(PermissionError):
                choice.probe_files(enrollment, (handles[0], uuid4()))
            schema = manifest.parent / "settings.schema.json"
            original = schema.read_bytes()
            schema.write_bytes(original + b" ")
            assert choice.eligible(enrollment) is None
            schema.write_bytes(original)
            metadata = build / "build.json"
            saved = metadata.read_text()
            metadata.write_text(json.dumps(json.loads(saved) | {"variant": "linux-cuda"}))
            with pytest.raises(PermissionError):
                HomeCpuSelection(home, issuer, "owner")
            metadata.write_text(saved)
            choice = HomeCpuSelection(home, issuer, "owner")
            unregister_project(root, store)
            assert choice.eligible(enrollment) is None
            register_project(root, store)
            assert choice.eligible(enrollment) is None
            choice = HomeCpuSelection(home, issuer, "owner")
            home.remote_access.set_enabled(False)
            assert choice.eligible(enrollment) is None
        finally:
            await home.shutdown()
            await home.close()

    asyncio.run(scenario())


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
