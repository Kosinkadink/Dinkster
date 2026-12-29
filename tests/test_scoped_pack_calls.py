"""Real pack calls retain only their selected resources and live authority."""

from __future__ import annotations

import asyncio
import json
import shutil
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request
from dinkster_assets import AssetRef, AssetVault, LibraryStore, MountDef, MountTable
from dinkster_protocol.pack_functions import PackFunctionRequest
from dinkster_server import Principal, ServerLibrary, StaticBearerAuthenticator, create_app
from dinkster_server.pack_call_context import PACK_CALL_CONTEXT_KEY
from dinkster_store.machine_authority import (
    MachineAuthority,
    MachineCaller,
    credential_verifier,
    install_machine_receiver,
)
from dinkster_workers import SandboxPolicy, detect_bubblewrap

from dinkster.compose import PackSpec, ServingComposer
from dinkster.mounts_api import MountService
from dinkster.retained_pack_calls import retained_pack_context
from dinkster.scoped_pack_calls import ScopedPackResources
from tests.async_scenarios import run_scenario


@pytest.fixture
def scoped_manifest(tmp_path: Path) -> Path:
    if sys.platform != "linux":
        pytest.skip("requires Linux process containment")
    capability = detect_bubblewrap()
    if not capability.available:
        pytest.skip(capability.detail)
    pack = tmp_path / "pack"
    pack.mkdir()
    manifest = pack / "dinkster-pack.toml"
    manifest.write_text(
        '[pack]\nname="scoped-probe"\npublisher="fixture"\nnamespaces=["scoped-probe"]\n'
        '[pack.entry]\nnodes="scoped_probe:NODES"\n',
        encoding="ascii",
    )
    (pack / "scoped_probe.py").write_text(
        "from pathlib import Path\n"
        "from dinkster_api.v1 import (\n"
        "    ASSET_TYPE, AssetRef, CORE_STRING, TypeExpr, Input, Node, NodeSchema,\n"
        "    Note, Lookup, lookup, asset_selection_names, StringWidget, TextCompletionSource)\n"
        "@lookup(watches=('model/embedding',))\n"
        "def embedding_names() -> list[str]:\n"
        "    return list(asset_selection_names('model/embedding'))\n"
        "count = 0\n"
        "@lookup\n"
        "def read(path: str) -> str:\n"
        "    global count\n"
        "    count += 1\n"
        "    try:\n"
        "        value = Path(path).read_text()\n"
        "    except OSError:\n"
        "        value = 'unavailable'\n"
        "    return str(count) + ':' + value\n"
        "@lookup\n"
        "def read_asset(asset: AssetRef) -> str:\n"
        "    with asset.open() as handle:\n"
        "        return handle.read().decode('ascii')\n"
        "class Probe(Node):\n"
        "    @classmethod\n"
        "    def define_schema(cls):\n"
        "        return NodeSchema(node_type='scoped-probe.read', body=(\n"
        "            Input('path', TypeExpr.concrete(CORE_STRING), default=''),\n"
        "            Input('asset', TypeExpr.concrete(ASSET_TYPE)),\n"
        "            Note('read', Lookup(read, args=('path',))),\n"
        "            Input('prompt', TypeExpr.concrete(CORE_STRING), default='',\n"
        "                widget=StringWidget(completions=(TextCompletionSource(\n"
        "                    Lookup(embedding_names), opening='embedding:',\n"
        "                    prefix='embedding:', detail='Embedding'),))),\n"
        "            Note('asset_text', Lookup(read_asset, args=('asset',)))))\n"
        "NODES = (Probe,)\n",
        encoding="ascii",
    )
    return manifest


def test_scoped_calls_use_separate_grants_and_revoke_running_code(
    tmp_path: Path, scoped_manifest: Path
) -> None:
    manifest = scoped_manifest
    pack = manifest.parent
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    first.write_text("first project", encoding="ascii")
    second.write_text("second project", encoding="ascii")

    async def scenario() -> None:
        composer = ServingComposer()
        try:
            await composer.add_pack(PackSpec(manifest, env={"PYTHONPATH": str(pack)}))

            async def current() -> None:
                pass

            for selected, other in ((first, second), (second, first)):
                resources = ScopedPackResources(
                    SandboxPolicy(ro_binds=(str(selected),)), {}, current
                )
                assert await composer.call_lookup(
                    "scoped-probe.read", "scoped_probe.read", (str(selected),), resources=resources
                ) == "1:" + selected.read_text(encoding="ascii")
                assert (
                    await composer.call_lookup(
                        "scoped-probe.read", "scoped_probe.read", (str(other),), resources=resources
                    )
                    == "1:unavailable"
                )

            dev = Path(__file__).parents[1] / "packages/dinkster-nodes-dev/dinkster-pack.toml"
            await composer.add_pack(PackSpec(dev))
            started = asyncio.Event()
            ended = False

            async def recheck() -> None:
                if ended:
                    raise RuntimeError("authority ended")

            def progress(_fraction: float, _text: str) -> None:
                started.set()

            resources = ScopedPackResources(SandboxPolicy(), {}, recheck)
            running = asyncio.create_task(
                composer.call_pack_function(
                    PackFunctionRequest(
                        "dev.buttons.call_probe",
                        "dinkster_nodes_dev.buttons.call_probe",
                        ("answer", 1.5),
                        ("first", "second"),
                    ),
                    progress,
                    resources=resources,
                )
            )
            try:
                async with asyncio.timeout(30):
                    await started.wait()
                    ended = True
                    with pytest.raises(RuntimeError, match="authority ended"):
                        await running
            finally:
                if not running.done():
                    running.cancel()
                    await asyncio.gather(running, return_exceptions=True)
        finally:
            await composer.close()

    run_scenario(scenario())


def test_retained_http_calls_use_project_assets_and_real_declared_handlers(
    tmp_path: Path, scoped_manifest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path(__file__).parents[1]
    preview = tmp_path / "preview"
    shutil.copytree(
        root / "packages/dinkster-video-runtime/preview",
        preview,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    authority = MachineAuthority()
    library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(tmp_path / "library.db"))
    assets: list[Path] = []
    refs: list[AssetRef] = []
    for project, text in (("film", b"film text"), ("other", b"other text"), (None, b"unrecorded")):
        digest = library.vault.publish_generated((text,))
        library.store.grant_asset("local", digest, text)
        path = library.vault.resolve(digest)
        assert path is not None
        assets.append(path)
        refs.append(AssetRef(digest, "note.txt", len(text), "text/plain"))
        if project is not None:
            library.store.record_asset(
                "local",
                AssetRef(digest, "note.txt", len(text), "text/plain"),
                original_name="note.txt",
                kind="text/plain",
                origin={"kind": "upload"},
                project=project,
            )
    table = MountTable(tmp_path / "mounts.json")
    for identifier in ("shared", "private"):
        folder = tmp_path / identifier
        folder.mkdir()
        (folder / "selected.txt").write_bytes(identifier.encode("ascii"))
        (folder / "not-granted.txt").write_bytes(b"not granted")
        table.add(MountDef(identifier, folder))
        table.scan(identifier)
        ref = table.ref(f"mounts/{identifier}/selected.txt")
        library.store.grant_asset(
            "local", ref.digest, ref, mount=(identifier, str(folder.resolve()))
        )
        assets.extend((folder / "selected.txt", folder / "not-granted.txt"))
        refs.append(ref)
    for identifier in ("embeddings", "other-embeddings", "empty-embeddings", "pending-embeddings"):
        folder = tmp_path / identifier
        folder.mkdir()
        names = (
            ("approved.safetensors", "ungranted.bin", "ignore.txt")
            if identifier == "embeddings"
            else ("private.safetensors",)
            if identifier == "other-embeddings"
            else ()
        )
        for name in names:
            header = json.dumps(
                {
                    "__metadata__": {"name": name},
                    "emb_params": {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]},
                }
            ).encode("ascii")
            header += b" " * (-len(header) % 8)
            (folder / name).write_bytes(
                len(header).to_bytes(8, "little") + header + b"\x00\x00\x80\x3e"
            )
        table.add(MountDef(identifier, folder), kind="model/embedding")
        if identifier != "pending-embeddings":
            table.scan(identifier)
        for name in names:
            if name != "ungranted.bin":
                ref = table.ref(f"mounts/{identifier}/{name}")
                library.store.grant_asset(
                    "local", ref.digest, ref, mount=(identifier, str(folder.resolve()))
                )
    mounts = MountService(table)
    mounts.projects.update("film", ["shared"], available=("shared", "private"), output=None)
    assert mounts.project_context("film").mounts == ("shared",)
    library = replace(library, resolver=table, mount_access=table.asset_access)

    def headers(method: str, path: str, *, person: str = "owner") -> dict[str, str]:
        credentials = {"Authorization": "Bearer owner"}
        return {
            **credentials,
            **authority.forward_context(
                MachineCaller(True, time.time() + 60, target_person=person, target_project="film"),
                method,
                path,
                credential_verifier(make_mocked_request(method, path, headers=credentials)),
            ),
        }

    async def scenario() -> None:
        composer = ServingComposer()
        try:
            for spec in (
                PackSpec(scoped_manifest, env={"PYTHONPATH": str(scoped_manifest.parent)}),
                PackSpec(root / "packages/dinkster-nodes-dev/dinkster-pack.toml"),
                PackSpec(preview / "dinkster-pack.toml", env={"PYTHONPATH": str(preview / "src")}),
            ):
                await composer.add_pack(spec)
            composition = composer.composition
            app = create_app(
                composition.make_engine,
                composition.schemas,
                packs=composition.packs,
                node_packs=composition.node_packs,
                choices=composition.choices,
                lazy_choices=composition.lazy_choices,
                schema_owners=composition.schema_owners,
                choice_owners=composition.choice_owners,
                library=library,
                lookup_dispatch=composer.call_lookup,
                pack_function_dispatch=composer.call_pack_function,
                pack_route_dispatch=composer.call_pack_route,
                authenticator=StaticBearerAuthenticator(
                    {
                        "owner": Principal(
                            "owner",
                            {
                                "local": frozenset(
                                    {"nodes:read", "jobs:read", "jobs:submit", "assets:read"}
                                )
                            },
                            expires_at=time.time() + 300,
                        )
                    }
                ),
            )
            install_machine_receiver(app, authority.public_key)
            app[PACK_CALL_CONTEXT_KEY] = lambda request: retained_pack_context(
                request, composer, mounts, ()
            )
            async with TestClient(TestServer(app)) as client:
                lookup_path = "/api/lookups"
                for selected, expected in (
                    ("embeddings", ["approved.safetensors"]),
                    ("empty-embeddings", []),
                    ("pending-embeddings", None),
                    (None, None),
                    ("embeddings", ["approved.safetensors"]),
                ):
                    mounts.projects.update(
                        "film",
                        ["shared", *([selected] if selected else [])],
                        available=mounts.mount_ids(),
                        output=None,
                    )
                    response = await client.post(
                        lookup_path,
                        headers=headers("POST", lookup_path),
                        json={
                            "nodeType": "scoped-probe.read",
                            "function": "scoped_probe.embedding_names",
                            "args": [],
                        },
                    )
                    if expected is None:
                        assert response.status == 502, await response.text()
                    else:
                        assert response.status == 200, await response.text()
                        assert (await response.json())["answer"] == expected
                for path, expected in zip(
                    assets,
                    (
                        "1:film text",
                        "1:unavailable",
                        "1:unavailable",
                        "1:shared",
                        "1:unavailable",
                        "1:unavailable",
                        "1:unavailable",
                    ),
                    strict=True,
                ):
                    response = await client.post(
                        lookup_path,
                        headers=headers("POST", lookup_path),
                        json={
                            "nodeType": "scoped-probe.read",
                            "function": "scoped_probe.read",
                            "args": [str(path)],
                        },
                    )
                    assert response.status == 200, await response.text()
                    assert (await response.json())["answer"] == expected
                for ref, expected, text in zip(
                    refs,
                    (200, 502, 502, 200, 502),
                    ("film text", "", "", "shared", ""),
                    strict=True,
                ):
                    response = await client.post(
                        lookup_path,
                        headers=headers("POST", lookup_path),
                        json={
                            "nodeType": "scoped-probe.read",
                            "function": "scoped_probe.read_asset",
                            "args": [ref.to_wire()],
                        },
                    )
                    assert response.status == expected, await response.text()
                    if expected == 200:
                        assert (await response.json())["answer"] == text
                response = await client.post(
                    lookup_path,
                    headers=headers("POST", lookup_path),
                    json={
                        "nodeType": "dev.lookups.note",
                        "function": "dinkster_nodes_dev.lookups.quick_note",
                        "args": [],
                    },
                )
                assert response.status == 200, await response.text()
                assert (await response.json())["answer"] == "Answered at once."
                function_path = "/api/node-functions/call"
                response = await client.post(
                    function_path,
                    headers=headers("POST", function_path),
                    json=PackFunctionRequest(
                        "dev.buttons.call_probe",
                        "dinkster_nodes_dev.buttons.call_probe",
                        ("answer", 0.0),
                        ("first", "second"),
                    ).to_wire(),
                )
                assert response.status == 200, await response.text()
                assert json.loads((await response.text()).splitlines()[-1])["answer"] == {
                    "first": "one",
                    "second": 2,
                }
                policy = "/api/extensions/dinkster-video-preview/routes/preview-policy"
                response = await client.get(policy, headers=headers("GET", policy))
                assert response.status == 200, await response.text()
                assert await response.json() == {
                    "defaultFps": 24.0,
                    "maxFrames": 120,
                    "maxWidth": 512,
                }
                response = await client.get(policy, headers=headers("GET", policy, person="other"))
                assert response.status == 401
                response = await client.get(
                    "/api/composition", headers=headers("GET", "/api/composition")
                )
                assert response.status == 403
                response = await client.post(
                    function_path,
                    headers=headers("POST", function_path),
                    json=PackFunctionRequest(
                        "dev.buttons.call_probe",
                        "dinkster_nodes_dev.buttons.call_probe",
                        ("answer", 1.5),
                        ("first", "second"),
                    ).to_wire(),
                )
                assert "progress" in json.loads(await response.content.readline())
                scanning = asyncio.Event()
                finish_scan = threading.Event()
                loop = asyncio.get_running_loop()

                def scan_progress(_update: object) -> None:
                    loop.call_soon_threadsafe(scanning.set)
                    assert finish_scan.wait(30)

                scan = asyncio.create_task(
                    asyncio.to_thread(table.scan, "shared", on_progress=scan_progress)
                )
                try:
                    async with asyncio.timeout(30):
                        await scanning.wait()
                        lines = [json.loads(line) for line in (await response.text()).splitlines()]
                    assert lines[-1]["answer"] == {"first": "one", "second": 2}
                finally:
                    finish_scan.set()
                    await scan
                for revoke in ("folder", "expiry"):
                    response = await client.post(
                        function_path,
                        headers=headers("POST", function_path),
                        json=PackFunctionRequest(
                            "dev.buttons.call_probe",
                            "dinkster_nodes_dev.buttons.call_probe",
                            ("answer", 1.5),
                            ("first", "second"),
                        ).to_wire(),
                    )
                    first = json.loads(await response.content.readline())
                    assert "progress" in first
                    expired = time.time() + 3600
                    with monkeypatch.context() as clock:
                        if revoke == "expiry":
                            clock.setattr(time, "time", lambda expired=expired: expired)
                        else:
                            table.remove("shared")
                        lines = [json.loads(line) for line in (await response.text()).splitlines()]
                    assert lines[-1]["error"] == "failed"
                    assert not any("answer" in line for line in lines)
        finally:
            await composer.close()
            await mounts.close()

    try:
        run_scenario(scenario())
    finally:
        library.store.close()
