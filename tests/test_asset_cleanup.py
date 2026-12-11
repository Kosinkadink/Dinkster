"""Produced publication recovery and storage route safety."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import AssetError, AssetVault, LibraryStore, digest_bytes
from dinkster_assets.declared import produced_output_scratch, use_produced_output_job
from dinkster_assets.scratch import ProducedScratchState, hold_produced_job
from dinkster_server import Principal, ServerLibrary, create_app
from dinkster_server.auth import StaticBearerAuthenticator
from dinkster_server.cleanup import grant_produced_publications, recover_produced_publications
from test_server import SCHEMAS, make_engine

from tests.async_scenarios import run_scenario


@pytest.mark.parametrize("temporary", [False, True])
def test_recovery_adopts_only_offered_publications(tmp_path: Path, temporary: bool) -> None:
    scratch = tmp_path / "scratch"
    vault = AssetVault(tmp_path / "vault")
    preview = AssetVault(tmp_path / "preview") if temporary else None
    offered_data, unoffered_data = b"offered", b"unoffered"
    offered, unoffered = digest_bytes(offered_data), digest_bytes(unoffered_data)

    with closing(hold_produced_job(scratch, "finished")), use_produced_output_job("finished", 1):
        source = produced_output_scratch(
            {"DINKSTER_PACK_SCRATCH": str(scratch / "packs" / "media")}
        )
        assert source is not None
        for digest, data in ((offered, offered_data), (unoffered, unoffered_data)):
            with source.writer(digest) as writer:
                writer.write(data)
                writer.commit()
        ProducedScratchState(source.root).offer([offered])

        unrelated = source.root.parent / "unrelated"
        unrelated.write_bytes(b"not a job directory")
        with closing(LibraryStore(tmp_path / "library")) as store:
            grant_produced_publications(scratch, store, job="other", attempt=1, scope="local")
            grant_produced_publications(scratch, store, job="finished", attempt=2, scope="local")
            assert not store.has_asset_grant("local", offered)
            grant_produced_publications(scratch, store, job="finished", attempt=1, scope="local")
            assert store.has_asset_grant("local", offered)
            assert not store.has_asset_grant("local", unoffered)
            assert not store.has_asset_grant("other", offered)
        unrelated.unlink()

    result = recover_produced_publications(
        vault, scratch, preview_vaults=(preview,) if preview is not None else ()
    )
    assert result["verifiedPublications"] == 1
    destination = preview if preview is not None else vault
    path = destination.resolve(offered)
    assert path is not None and path.read_bytes() == offered_data
    assert destination.resolve(unoffered) is None
    if preview is not None:
        assert vault.resolve(offered) is None


def test_recovery_preserves_corrupt_source_for_a_retry(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    vault = AssetVault(tmp_path / "vault")
    data = b"offered"
    digest = digest_bytes(data)

    with closing(hold_produced_job(scratch, "finished")), use_produced_output_job("finished", 1):
        source = produced_output_scratch(
            {"DINKSTER_PACK_SCRATCH": str(scratch / "packs" / "media")}
        )
        assert source is not None
        with source.writer(digest) as writer:
            writer.write(data)
            path = writer.commit()
        ProducedScratchState(source.root).offer([digest])
    path.write_bytes(b"changed!")

    with closing(LibraryStore(tmp_path / "library")) as store:
        with pytest.raises(AssetError):
            grant_produced_publications(scratch, store, job="finished", attempt=1, scope="local")
        assert not store.has_asset_grant("local", digest)

    result = recover_produced_publications(vault, scratch)
    assert result == {"verifiedPublications": 0, "blockedInspections": 1}
    assert path.read_bytes() == b"changed!"
    assert vault.resolve(digest) is None


def test_storage_routes_are_operator_only_and_reject_paths(tmp_path: Path) -> None:
    async def scenario() -> None:
        library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(tmp_path / "library"))
        principal = Principal(
            "reader", {"local": frozenset({"assets:read", "assets:write"})}, kind="human"
        )
        client = TestClient(
            TestServer(
                create_app(
                    make_engine,
                    SCHEMAS,
                    library=library,
                    authenticator=StaticBearerAuthenticator({"reader": principal}),
                )
            )
        )
        await client.start_server()
        try:
            headers = {"Authorization": "Bearer reader"}
            assert (await client.get("/api/library/storage")).status == 401
            assert (await client.get("/api/library/storage", headers=headers)).status == 403
            response = await client.post("/api/library/storage/clear", json={}, headers=headers)
            assert response.status == 403
        finally:
            await client.close()

    run_scenario(scenario())


def test_storage_routes_reject_filesystem_targets(tmp_path: Path) -> None:
    async def scenario() -> None:
        library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(tmp_path / "library"))
        client = TestClient(TestServer(create_app(make_engine, SCHEMAS, library=library)))
        await client.start_server()
        try:
            assert (await client.get("/api/library/storage?path=/")).status == 400
            assert (
                await client.post("/api/library/storage/clear", json={"path": "/"})
            ).status == 400
            assert (
                await client.put("/api/library/storage/policy?path=/", json={"limitBytes": None})
            ).status == 400
        finally:
            await client.close()

    run_scenario(scenario())


def test_storage_machine_permissions_preserve_cleanup_boundaries(tmp_path: Path) -> None:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from dinkster_security.forwarding import CALLER_HEADER, sign_caller

    async def scenario() -> None:
        signer = Ed25519PrivateKey.generate()
        vault = AssetVault(tmp_path / "vault")
        data = b"saved document"
        digest = digest_bytes(data)
        with vault.writer(digest) as writer:
            writer.write(data)
            writer.commit()
        library = ServerLibrary(vault, LibraryStore(tmp_path / "library"))
        app = create_app(
            make_engine,
            SCHEMAS,
            library=library,
            forwarded_by=signer.public_key().public_bytes_raw(),
        )
        async with TestClient(TestServer(app)) as client:
            for permissions in ({"see-machine-details"}, {"manage-storage"}, set()):
                principal = Principal(
                    "person",
                    {"local": frozenset({"assets:read", "assets:write"})},
                    machine_permissions=frozenset(permissions),
                )
                for method, path, body in (
                    ("GET", "/api/library/storage", None),
                    ("PUT", "/api/library/storage/policy", {"limitBytes": 37}),
                    ("POST", "/api/library/storage/clear", {}),
                    ("PUT", "/api/library/storage/policy", {"limitBytes": 0}),
                    ("POST", "/api/library/storage/clear", {"path": "/"}),
                ):
                    before = library.storage_policy.cleanup_limit()
                    response = await client.request(
                        method,
                        path,
                        json=body,
                        headers={
                            CALLER_HEADER: sign_caller(
                                signer,
                                principal,
                                method=method,
                                target=path,
                                local_to_machine=False,
                                machine_access_enabled=True,
                            )
                        },
                    )
                    allowed = (
                        "see-machine-details" if method == "GET" else "manage-storage"
                    ) in permissions
                    valid = body not in ({"limitBytes": 0}, {"path": "/"})
                    expected_status = (200 if valid else 400) if allowed else 403
                    assert response.status == expected_status, await response.text()
                    expected = 37 if allowed and valid and method == "PUT" else before
                    assert library.storage_policy.cleanup_limit() == expected
                    if method == "GET" and allowed:
                        assert (await response.json())["limitBytes"] == before
                    saved = vault.resolve(digest)
                    assert saved is not None and saved.read_bytes() == data

    run_scenario(scenario())


def test_storage_clear_without_temporary_vaults_keeps_durable_assets(tmp_path: Path) -> None:
    async def scenario() -> None:
        vault = AssetVault(tmp_path / "vault")
        data = b"saved document"
        digest = digest_bytes(data)
        with vault.writer(digest) as writer:
            writer.write(data)
            writer.commit()
        library = ServerLibrary(vault, LibraryStore(tmp_path / "library"))
        client = TestClient(TestServer(create_app(make_engine, SCHEMAS, library=library)))
        await client.start_server()
        try:
            response = await client.post("/api/library/storage/clear", json={})
            assert response.status == 200
            assert vault.resolve(digest) is not None
        finally:
            await client.close()

    run_scenario(scenario())
