"""Saved workflow editing over Home's real HTTP listener and library helper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from aiohttp.test_utils import TestClient, TestServer
from dinkster_library import LibraryClient
from dinkster_library.asset_identity import digest_bytes
from dinkster_supervisor.home import Home, create_home_app

from tests.async_scenarios import run_scenario


def test_stopped_home_saves_and_reopens_only_local_workflows(tmp_path: Path) -> None:
    library = tmp_path / "library"
    media_type = "application/x-dinkster-workflow+json"
    with LibraryClient(library) as helper:
        foreign = helper.call(
            "records.create",
            scope="other",
            record={"name": "Private", "digest": "blake3:" + "a" * 64, "mediaType": media_type},
        )["record"]
        unrelated = helper.call(
            "records.create",
            scope="local",
            record={"name": "Image", "digest": "blake3:" + "b" * 64, "mediaType": "image/png"},
        )["record"]
    document = {
        "format": "dinkster-workflow",
        "formatVersion": 1,
        "lineage": "portable",
        "root": "g0",
        "graphs": {"g0": {"nodes": {"n1": {"type": "missing.special", "values": {"seed": 41}}}}},
        "ext": {"unknown": [1, {"retained": True}]},
    }
    original = json.dumps(document, indent=2).encode()

    async def scenario() -> None:
        home = Home(installations=frozenset)
        async with TestClient(
            TestServer(create_home_app(home, frontend=None, library=library))
        ) as client:
            assert (await (await client.get("/supervisor/status")).json())["state"] == "stopped"
            uploaded = await client.post("/api/assets", data=original)
            assert uploaded.status == 201, await uploaded.text()
            digest = (await uploaded.json())["digest"]
            assert digest == digest_bytes(original)
            assert (await client.post("/api/assets?scope=local", data=original)).status == 200
            # Unpublished bytes cannot be read just by knowing the digest.
            assert (await client.get(f"/api/assets/{digest}")).status == 404
            record_body = {
                "scope": "local",
                "name": "Unresolved workflow",
                "digest": digest,
                "mediaType": media_type,
                "labels": ["workflow"],
                "project": "default",
            }
            created = await client.post("/api/library", json=record_body)
            assert created.status == 201, await created.text()
            saved = await created.json()
            path = f"/api/library/{saved['id']}"
            assert saved["revision"] == 1 and saved["project"] == "default"
            assert await (await client.get(path, params={"scope": "local"})).json() == saved
            assert await (await client.get(f"/api/assets/{digest}")).read() == original
            document["graphs"]["g0"]["nodes"]["n1"]["values"]["seed"] = 73
            edited = json.dumps(document, indent=2).encode()
            changed = await client.post("/api/assets", data=edited)
            assert changed.status == 201
            new_digest = (await changed.json())["digest"]
            patch = {"scope": "local", "revision": 1, "digest": new_digest, "name": "Edited"}
            updated = await client.patch(path, json=patch)
            assert updated.status == 200, await updated.text()
            saved = await updated.json()
            assert saved["digest"] == new_digest and saved["revision"] == 2
            assert (await client.patch(path, json=patch)).status == 409
            assert await (await client.get(path, params={"scope": "local"})).json() == saved
            assert await (await client.get(f"/api/assets/{new_digest}")).read() == edited
            listed = await (await client.get("/api/library?scope=local&project=default")).json()
            assert saved in listed["records"]
            for request in (
                client.post("/api/assets?scope=other", data=original),
                client.post("/api/library", json={**record_body, "scope": "other"}),
                client.get(path, params={"scope": "other"}),
                client.patch(path, json={**patch, "scope": "other"}),
                client.post("/api/library", json={**record_body, "mediaType": "image/png"}),
                client.patch(path, json={**patch, "mediaType": "image/png"}),
                client.post(
                    "/api/assets", data=original, headers={"Authorization": "Bearer unrelated"}
                ),
                client.get(
                    path, params={"scope": "local"}, headers={"Authorization": "Bearer unrelated"}
                ),
                client.post(
                    "/api/assets", data=original, headers={"Origin": "https://untrusted.example"}
                ),
            ):
                async with request as refused:
                    assert refused.status == 403, await refused.text()
            for identifier in (cast(dict, foreign)["id"], cast(dict, unrelated)["id"]):
                assert (await client.get(f"/api/library/{identifier}?scope=local")).status == 404
                assert (await client.patch(f"/api/library/{identifier}", json=patch)).status == 404
            for payload in (b"not workflow bytes", b"{}", b"[]"):
                assert (await client.post("/api/assets", data=payload)).status == 400
            assert (await client.post("/api/assets?name=import.json", data=original)).status == 400
            assert (
                await client.post(
                    "/api/assets",
                    data=original,
                    headers={"X-Dinkster-Digest": "blake3:" + "f" * 64},
                )
            ).status == 400
            assert (
                await client.post(
                    "/api/library", json={**record_body, "digest": "blake3:" + "c" * 64}
                )
            ).status == 409
            assert (await client.post("/api/jobs", json={})).status == 503
            assert (await client.post("/api/assets/media", data=b"media")).status == 503
            assert home.target is None
        # Reopening Home proves the saved record and exact opaque document survive.
        async with TestClient(
            TestServer(
                create_home_app(Home(installations=frozenset), frontend=None, library=library)
            )
        ) as client:
            reopened = await (await client.get(path, params={"scope": "local"})).json()
            assert reopened == saved
            assert await (await client.get(f"/api/assets/{new_digest}")).read() == edited
            assert json.loads(edited)["ext"] == {"unknown": [1, {"retained": True}]}

    run_scenario(scenario())
