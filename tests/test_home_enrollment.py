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
from dinkster_registry import ArtifactError, InstallError, LockedPack, Lockfile, build_artifact
from dinkster_store.http_endpoints import Routes, install_routes
from dinkster_supervisor.environment_runtime import engine_provenance
from dinkster_supervisor.environment_state import (
    Generation,
    content_digest,
    interpreter,
    read_current,
    update_selection_identity,
)
from dinkster_supervisor.environment_stores import (
    installation_id,
    register_project,
    unregister_project,
)
from dinkster_supervisor.home import Home, known_installations
from dinkster_supervisor.home_context import installation_context
from dinkster_supervisor.home_enrollment import EnrollmentBody, HomeEnrollment
from dinkster_supervisor.home_remote_access import RemoteAccessConsent
from dinkster_workers import ManifestError, load_manifest

from dinkster.composition_error import CompositionError
from dinkster.generation_packs import load_generation_packs, stage_generation_packs
from tests.async_scenarios import run_scenario


def cpu_installation(root: Path, store: Path) -> LockedPack:
    from test_environment_runtime import free_port, make_generation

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
    metadata = build / "build.json"
    files = tuple(
        (path.relative_to(build).as_posix(), content_digest(path))
        for path in build.rglob("*")
        if path.is_file() and path != metadata and "__pycache__" not in path.parts
    )
    replace(
        Generation.read(metadata),
        constraints=content_digest(build / "constraints.txt"),
        files=files,
        in_process_packs=(entry.pack,),
    ).write(metadata)
    register_project(root, store)
    return entry


class HomeCpuSelection:
    """The development image fixture is the only workload this test allows."""

    def __init__(self, home: Home, issuer: str, owner: str, pack: LockedPack) -> None:
        target = home.target
        record = home.enrollment.active(issuer)
        if not target or target.engine != "main" or not record or record["subject"] != owner:
            raise PermissionError
        self.home, self.target, self.epoch = home, target, home.selection_epoch
        self.record, self.pack = record, pack
        root = target.root
        if installation_context(root) is not None or root not in known_installations():
            raise PermissionError
        number = read_current(root)
        if number is None or pack.pack != "dinkster-nodes-dev":
            raise PermissionError
        self.pointer = installation_id(root)
        self.selection = update_selection_identity(root)
        self.runtime = engine_provenance(root, target.engine, owner=home.home_id)
        self.build = root / "builds" / str(number)
        self.manifest = self.build / "pack-sources" / pack.pack / "dinkster-pack.toml"
        self.handles = uuid4(), uuid4()
        self.withdrawn = False
        if not self.runtime or not self.eligible(UUID(record["id"])):
            raise PermissionError

    def eligible(self, enrollment: UUID) -> tuple[UUID, UUID] | None:
        if self.withdrawn or str(enrollment) != self.record["id"]:
            return None
        try:
            if self._current():
                return self.handles
        except (OSError, ValueError, ArtifactError, InstallError, ManifestError, CompositionError):
            pass
        self.withdrawn = True
        return None

    def _current(self) -> bool:
        home, root, build = self.home, self.target.root, self.build
        if (
            home.target != self.target
            or home.selection_epoch != self.epoch
            or root not in known_installations()
            or installation_id(root) != self.pointer
            or update_selection_identity(root) != self.selection
        ):
            return False
        snapshot = Generation.read(build / "build.json")
        if (
            str(snapshot.number) != build.name
            or snapshot.variant not in {"linux-cpu", "win-cpu"}
            or any(
                (build / name).resolve(strict=True) != build / name for name, _ in snapshot.files
            )
            or snapshot.drift(build)
        ):
            return False
        lock = Lockfile.from_record_json((build / "dinkster.lock").read_text())
        if lock.packs != (self.pack,):
            return False
        variant, specs = load_generation_packs(build)
        return (
            variant == snapshot.variant
            and len(specs) == 1
            and specs[0].manifest == self.manifest
            and interpreter(build).is_file()
            and engine_provenance(root, self.target.engine, owner=home.home_id) == self.runtime
            and update_selection_identity(root) == self.selection
            and home.enrollment.permits(self.record)
            and home.link.state == "ready"
            and home.target == self.target
            and home.selection_epoch == self.epoch
        )

    def probe_files(self, enrollment: UUID, handles: tuple[UUID, UUID]) -> tuple[Path, Path]:
        current = self.eligible(enrollment)
        if current is None or current != handles:
            raise PermissionError
        return interpreter(self.build), self.manifest


def test_cpu_selection_requires_live_owned_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("DINKSTER_HOME", "XDG_DATA_HOME", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(tmp_path / "user"))
    root, store = tmp_path / "installation", tmp_path / "store"
    store.mkdir()
    pack = cpu_installation(root, store)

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
            assert engine_provenance(root, "main", owner=uuid4().hex) is None
            with pytest.raises(PermissionError):
                HomeCpuSelection(home, issuer, "other", pack)
            choice = await asyncio.to_thread(HomeCpuSelection, home, issuer, "owner", pack)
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
            metadata = build / "build.json"
            saved = metadata.read_text()
            # A rewritten local seal cannot replace the approved pack archive.
            resealed = json.loads(saved)
            resealed["files"][schema.relative_to(build).as_posix()] = content_digest(schema)
            metadata.write_text(json.dumps(resealed))
            with pytest.raises(PermissionError):
                HomeCpuSelection(home, issuer, "owner", pack)
            schema.write_bytes(original)
            metadata.write_text(json.dumps(json.loads(saved) | {"variant": "linux-cuda"}))
            with pytest.raises(PermissionError):
                HomeCpuSelection(home, issuer, "owner", pack)
            metadata.write_text(saved)
            choice = HomeCpuSelection(home, issuer, "owner", pack)
            unregister_project(root, store)
            assert choice.eligible(enrollment) is None
            register_project(root, store)
            assert choice.eligible(enrollment) is None
            choice = HomeCpuSelection(home, issuer, "owner", pack)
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
