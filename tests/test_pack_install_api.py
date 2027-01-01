"""Public browser install authority and manager ownership boundaries."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_assets import AssetVault, LibraryStore, MountDef, MountTable, ProvenanceStore
from dinkster_graph import Graph
from dinkster_library import LibraryClient
from dinkster_registry import InstallError, Lockfile
from dinkster_server import (
    ExecutionJournal,
    HistoryStore,
    JournalStore,
    PathRedactor,
    ServerLibrary,
    create_app,
)
from dinkster_server.app import STATE_KEY
from dinkster_server.auth import Principal, StaticBearerAuthenticator
from dinkster_server.history import record_from_job
from dinkster_server.projects import add_project_routes
from dinkster_shared_routes.pack_jobs import TARGET_RESOLVER_KEY, PackJobManager, PackTargetRequest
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
from dinkster import __version__
from dinkster.compose import ServingComposer
from dinkster.installer import Installer, lock_local_pack
from dinkster.model_downloads import ModelDownloads
from dinkster.model_downloads_api import add_model_download_routes
from dinkster.mounts_api import MountService, add_mount_routes
from tests.async_scenarios import run_scenario


def test_browser_pack_space_refusal_preserves_retry_but_not_consumed_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import time

    from dinkster_supervisor import home_setup

    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path / "home"))
    authority = MachineAuthority()
    monkeypatch.setenv(SUPERVISOR_KEY_ENV, authority.public_key)
    manager_path = tmp_path / "manager.json"
    entered, release = asyncio.Event(), asyncio.Event()
    failure = "pack-space-refused"

    async def command(root: Path, *arguments: str, owner: str | None = None) -> dict[str, object]:
        assert owner is None
        if arguments[0] == "packs-plan":
            return {
                "status": "planned",
                "approval": "reviewed",
                "packPlan": {"expires": time.time() + 300},
                "plan": ["Install the reviewed pack"],
            }
        entered.set()
        await release.wait()
        raise home_setup.SetupRefused(failure, "Installation refused")

    monkeypatch.setattr(home_setup, "environment_command", command)

    async def scenario() -> None:
        composer = ServingComposer()
        app = create_app(composer.composition.make_engine, composer.composition.schemas)
        routes.add_pack_install_routes(app, manager_path=manager_path, redactor=PathRedactor())
        home = Home(installations=lambda: frozenset({tmp_path}))
        try:
            async with TestServer(app) as engine:
                link = EngineLink(state="ready", base_url=str(engine.make_url("")).rstrip("/"))
                async with TestServer(
                    create_supervisor_app(link, machine_authority=authority)
                ) as entry:

                    def connection(root: Path, name: str, **values: object) -> dict[str, str]:
                        manager = values.get("manager")
                        if isinstance(manager, PackJobManager):
                            write_document(
                                manager_path,
                                {
                                    "url": manager.url,
                                    "authorization": manager.authorization,
                                },
                            )
                        return {"url": str(entry.make_url("")), "instance": "test-instance"}

                    monkeypatch.setattr(
                        "dinkster_supervisor.home_pack_jobs.engine_connection", connection
                    )
                    await home.pack_jobs.bind(tmp_path, "main")
                    async with aiohttp.ClientSession() as client:
                        base = str(entry.make_url("/api/packs/install"))

                        async def settled(preparation: str) -> dict[str, object]:
                            async with asyncio.timeout(5):
                                while True:
                                    response = await client.post(
                                        base + "/preparation/status",
                                        json={
                                            "preparation": preparation,
                                        },
                                    )
                                    assert response.status == 200, await response.text()
                                    job = await response.json()
                                    if job["state"] not in {"preparing", "applying"}:
                                        return job
                                    await asyncio.sleep(0)

                        response = await client.post(
                            base + "/prepare",
                            json={
                                "packs": [{"pack": "demo", "version": "1.0.0"}],
                                "project": "film",
                                "revision": 2,
                                "scope": "every-project",
                            },
                        )
                        assert response.status == 202, await response.text()
                        preparation = (await response.json())["preparation"]
                        assert (await settled(preparation))["state"] == "ready"
                        approval = {
                            "preparation": preparation,
                            "confirmation": "reviewed",
                            "scope": "every-project",
                        }
                        response = await client.post(base + "/apply", json=approval)
                        assert response.status == 202, await response.text()
                        await asyncio.wait_for(entered.wait(), 5)
                        duplicate = await client.post(base + "/apply", json=approval)
                        assert duplicate.status == 409
                        release.set()
                        assert (await settled(preparation))["state"] == "failed"
                        # The locked space refusal permits retry with the same confirmation.
                        nonlocal failure
                        failure = "packs-apply-failed"
                        retry = await client.post(base + "/apply", json=approval)
                        assert retry.status == 202, await retry.text()
                        assert (await settled(preparation))["state"] == "failed"
                        # A later failure may have consumed inputs and must remain single-use.
                        retry = await client.post(base + "/apply", json=approval)
                        assert retry.status == 409
                        assert (await retry.json())["error"] == "plan-consumed"
        finally:
            release.set()
            await home.close()
            await composer.close()

    run_scenario(scenario())


def test_pack_install_uses_first_ingress_authority_without_replacing_agent_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_installer import _serve_artifacts

    managed_authority = MachineAuthority()
    monkeypatch.setenv(SUPERVISOR_KEY_ENV, managed_authority.public_key)
    monkeypatch.delenv("DINKSTER_REGISTRY", raising=False)
    monkeypatch.delenv("DINKSTER_REGISTRIES", raising=False)
    manager_path = tmp_path / "manager.json"

    async def scenario() -> None:
        queries: list[tuple[str, str | None]] = []
        current = {"packName": "new-core", "version": "1.0.0"}
        former = {"packName": "retired", "version": "9.0.0"}
        files = {
            f"/v1/nodes/{node}/providers?dinksterVersion={quote(__version__)}": json.dumps(
                {"nodeType": node, "providers": rows}
            ).encode()
            for node, rows in (
                ("models.load", [current]),
                ("models.shared", [former, current]),
                ("models.none", []),
                ("models.bad", [current, current]),
            )
        }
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
        routes.add_pack_install_routes(
            app, manager_path=manager_path, redactor=PathRedactor(), root=tmp_path
        )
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
        index = _serve_artifacts(files, queries)
        try:
            async with TestServer(app) as engine:
                (tmp_path / "registries.toml").write_text(
                    f'[registries.official]\nendpoint="http://127.0.0.1:{index.server_port}"\ndefault=true\n'
                )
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
                            lookup = base + "/api/packs/install/providers"
                            for node in ("models.load", "models.shared"):
                                answer = await client.post(lookup, json={"nodeType": node})
                                assert answer.status == 200, await answer.text()
                                expected = [{"pack": "new-core", "version": "1.0.0"}]
                                if node == "models.shared":
                                    expected.append({"pack": "retired", "version": "9.0.0"})
                                assert await answer.json() == {
                                    "nodeType": node,
                                    "providers": expected,
                                }
                            empty = await client.post(lookup, json={"nodeType": "models.none"})
                            assert (await empty.json())["providers"] == []
                            assert (
                                await client.post(lookup, json={"nodeType": "models.bad"})
                            ).status == 503
                            for payload in (
                                {"nodeType": "models.load", "source": "https://untrusted.invalid"},
                                {"nodeType": "../other"},
                            ):
                                assert (await client.post(lookup, json=payload)).status == 400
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
                                {**selection, "packs": [{"pack": "./demo", "version": None}]},
                                {**selection, "packs": [{"pack": "demo", "version": "compatible"}]},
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
                                refused = await client.post(
                                    lookup, json={"nodeType": "models.load"}, headers=headers
                                )
                                assert refused.status == 403
                            managed_authority.level = "locked"
                            refused = await client.post(base + path, json=apply)
                            assert refused.status == 403
                            managed_authority.level = "this-computer-only"
                        # A loopback socket to the child carries no authority itself.
                        assert [url for url, _ in queries] == list(files) * 2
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
            index.shutdown()
            index.server_close()
            await home.close()
            await composer.close()

    run_scenario(scenario())


def test_installed_target_uses_its_own_authentication_and_keeps_home_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    authority = MachineAuthority()
    monkeypatch.setenv(SUPERVISOR_KEY_ENV, authority.public_key)

    async def scenario() -> None:
        composer = ServingComposer()
        composition = composer.composition
        prior = LibraryClient(tmp_path / "library")
        prior.call("references.engine.attach", engine="34" * 16)
        old_store = LibraryStore(prior)
        monkeypatch.setenv(
            "DINKSTER_RESULT_SOURCES",
            json.dumps(
                {
                    "publisher": "12" * 16,
                    "sources": ["34" * 16],
                    "library": str((tmp_path / "library").resolve()),
                }
            ),
        )
        helper = LibraryClient(tmp_path / "library")
        helper.call("references.engine.attach", engine="12" * 16)
        library = ServerLibrary(AssetVault(tmp_path / "vault"), LibraryStore(helper))
        history = HistoryStore(helper, accepted_path=tmp_path / "accepted.sqlite")
        journal = ExecutionJournal(JournalStore(tmp_path / "journal.sqlite"))
        app = create_app(
            composition.make_engine,
            composition.schemas,
            allow_origins=["*"],
            library=library,
            history=history,
            execution_journal=journal,
            authenticator=StaticBearerAuthenticator(
                {
                    "owner": Principal(
                        "owner",
                        grants={
                            "local": frozenset(
                                {
                                    "nodes:read",
                                    "assets:read",
                                    "assets:write",
                                    "jobs:submit",
                                    "jobs:read",
                                    "jobs:cancel",
                                    "history:read",
                                    "settings:read",
                                    "settings:write",
                                    "queue:control",
                                }
                            )
                        },
                        operates=True,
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
        add_project_routes(app, helper, engine_version="0.0.21")
        table = MountTable(index_root=tmp_path / "indexes")
        for project in ("film", "sibling"):
            folder = tmp_path / (project + "-folder")
            folder.mkdir()
            (folder / "source.txt").write_text(project)
            table.add(MountDef(project + "-folder", folder))
            table.scan(project + "-folder")
        mounts = MountService(table, tmp_path / "mounts.toml", allow_changes=True)
        for project in ("film", "sibling"):
            mounts.update_project(project, [project + "-folder"], None)
        add_mount_routes(app, mounts)
        add_model_download_routes(app, ModelDownloads(mounts, ProvenanceStore(helper)))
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
                    response = await setup.post(
                        engine.make_url("/api/assets"), data=b"shared bytes"
                    )
                    assert response.status == 201, await response.text()
                    digest = (await response.json())["digest"]
                    records = {}
                    for project in ("film", "sibling"):
                        response = await setup.post(
                            engine.make_url("/api/library"),
                            json={
                                "scope": "local",
                                "project": project,
                                "digest": digest,
                                "name": project,
                                "mediaType": "text/plain",
                            },
                        )
                        assert response.status == 201, await response.text()
                        records[project] = await response.json()
                state = app[STATE_KEY]
                state.queue.pause()
                client_id = "dinkster-editor:/api/packs/install/targets/reviewed"
                jobs = {}
                run_resources = []
                for project in ("film", "sibling"):
                    job = state.queue.submit(
                        client_id, project, Graph(nodes={}), (), project=project
                    )
                    jobs[project] = job
                    document = record_from_job(
                        replace(job, state="completed", finished_at=2.0)
                    ).to_wire()
                    helper.call(
                        "history.append",
                        scope="local",
                        project=project,
                        record=dict(document, assetDigests=[]),
                    )
                    for run_id in (job.run_id, "retired-" + job.run_id):
                        if run_id != job.run_id:
                            helper.call(
                                "history.append",
                                scope="local",
                                project=project,
                                record=dict(document, runId=run_id, jobRef=run_id, assetDigests=[]),
                            )
                        journal.observe(
                            {"type": "job_state", "jobRef": run_id, "state": "completed"},
                            scope="local",
                        )
                        store = library.store if run_id == job.run_id else old_store
                        offer = store.offer_result_assets(
                            "local", run_id, 1, "n", "out", 1, [], complete=True
                        )
                        store.publish_terminal_result(
                            "local",
                            run_id,
                            1,
                            [offer.token],
                            state="completed",
                            identity={"clientId": client_id, "jobId": project},
                            artifacts_complete=True,
                        )
                        run_resources.append((project, run_id, offer.token))
                prior.close()
                await journal.flush()
                target = create_supervisor_app(
                    EngineLink(state="ready", base_url=str(engine.make_url("")).rstrip("/")),
                    machine_authority=authority,
                )
                async with TestServer(target) as managed:
                    home_app = create_home_app(home, frontend=None)
                    target_project = "film"

                    async def resolve(
                        request: web.Request, body: PackTargetRequest
                    ) -> dict[str, object]:
                        assert body.preparation == "reviewed"
                        caller = replace(
                            body.caller,
                            target_person="owner",
                            target_project=target_project,
                            target_issuer="https://identity.test",
                        )
                        return {
                            "url": str(managed.make_url("")).rstrip("/"),
                            "instance": "target-supervisor",
                            "selection": {
                                "role": "home",
                                "homeId": "retained-target",
                                "selectionEpoch": 1,
                                "open": {"root": str(tmp_path), "engine": "main"},
                            },
                            "headers": home.machine_authority.forward_context(
                                caller, body.method, body.path, body.verifier
                            ),
                        }

                    home_app[TARGET_RESOLVER_KEY] = resolve
                    async with TestClient(TestServer(home_app)) as client:
                        prefix = "/api/packs/install/targets/reviewed"
                        response = await client.get(prefix + "/supervisor/status")
                        status = await response.json()
                        assert status["state"] == "ready"
                        assert status["homeId"] == "retained-target"
                        assert status["open"]["root"] == str(tmp_path)
                        assert status["instance"] == "target-supervisor"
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
                        response = await client.patch(
                            prefix + "/api/projects/film",
                            headers={"Authorization": "Bearer reader"},
                            json={"revision": 1, "patch": {"name": "Forbidden edit"}},
                        )
                        assert response.status == 403, await response.text()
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
                        response = await client.get(
                            prefix + "/api/history?scope=local", headers=owner_headers
                        )
                        assert response.status == 200, await response.text()
                        assert {
                            record["jobRef"] for record in (await response.json())["records"]
                        } == {jobs["film"].run_id, "retired-" + jobs["film"].run_id}
                        for project, run_id, token in run_resources:
                            expected = 200 if project == "film" else 404
                            for suffix, key in (
                                ("/api/runs/" + run_id + "/journal?scope=local", "records"),
                                (
                                    "/api/library/terminal-results/" + run_id + "?scope=local",
                                    "jobRef",
                                ),
                                ("/api/library/result-offers/" + token + "?scope=local", "jobRef"),
                            ):
                                response = await client.get(prefix + suffix, headers=owner_headers)
                                assert response.status == expected, (suffix, await response.text())
                                if expected == 200:
                                    value = (await response.json())[key]
                                    if key == "records":
                                        assert value[0]["payload"]["jobRef"] == run_id
                                    else:
                                        assert value == run_id
                        for project, expected in (("film", 200), ("sibling", 404)):
                            for suffix in (
                                "/api/jobs/" + quote(client_id, safe="") + "/" + project,
                                "/api/jobs/by-ref/" + jobs[project].run_id,
                                "/api/history/" + jobs[project].run_id + "?scope=local",
                            ):
                                response = await client.get(prefix + suffix, headers=owner_headers)
                                assert response.status == expected, (suffix, await response.text())
                        response = await client.get(
                            prefix
                            + "/api/values?clientId="
                            + quote(client_id, safe="")
                            + "&jobId=sibling&nodeId=x&outputId=y",
                            headers=owner_headers,
                        )
                        assert response.status == 404, await response.text()
                        response = await client.get(
                            prefix + "/api/library?scope=local", headers=owner_headers
                        )
                        assert response.status == 200, await response.text()
                        assert [
                            record["name"] for record in (await response.json())["records"]
                        ] == ["film"]
                        for suffix in (
                            "/api/library?scope=local&project=sibling",
                            "/api/library/" + records["sibling"]["id"] + "?scope=local",
                            "/api/nodes?project=sibling",
                            "/api/assets/catalog?project=sibling",
                            "/api/assets/catalog?source=unrecorded",
                            "/api/projects",
                            "/api/mounts?project=sibling",
                            "/api/mounts?project=default",
                            "/api/mounts/locations?project=sibling",
                            "/api/composition",
                        ):
                            response = await client.get(prefix + suffix, headers=owner_headers)
                            assert response.status == 403, (suffix, await response.text())
                        for suffix in ("/api/mounts", "/api/mounts/locations"):
                            response = await client.get(prefix + suffix, headers=owner_headers)
                            assert response.status == 200, await response.text()
                            folders = await response.json()
                            assert [row["id"] for row in folders["mounts"]] == ["film-folder"]
                            assert "sibling-folder" not in str(folders)
                            assert "pendingRemovals" not in folders
                            assert folders["mountChangesAllowed"] is False
                        for project, expected in (("film", 200), ("sibling", 403)):
                            response = await client.get(
                                prefix + "/api/mounts/entries?project=" + project,
                                headers=owner_headers,
                            )
                            assert response.status == expected, await response.text()
                            response = await client.post(
                                prefix + "/api/models/presence",
                                headers=owner_headers,
                                json={
                                    "scope": "local",
                                    "project": project,
                                    "models": [{"name": "missing.bin", "kind": "model/vae"}],
                                },
                            )
                            assert response.status == expected, await response.text()
                            if expected == 200:
                                assert (await response.json())["models"][0]["status"] == "missing"
                            response = await client.post(
                                prefix + "/api/mounts/locations",
                                headers=owner_headers,
                                json={"scope": "local", "project": project, "digests": [digest]},
                            )
                            assert response.status == expected, await response.text()
                        response = await client.get(
                            prefix + "/api/mounts/sibling-folder/entries?project=film",
                            headers=owner_headers,
                        )
                        assert response.status == 403, await response.text()
                        response = await client.patch(
                            prefix + "/api/library/" + records["sibling"]["id"],
                            headers=owner_headers,
                            json={"scope": "local", "revision": 1, "name": "Forbidden"},
                        )
                        assert response.status == 403, await response.text()
                        response = await client.get(
                            prefix + "/api/assets/" + digest, headers=owner_headers
                        )
                        assert response.status == 200, await response.text()
                        assert await response.read() == b"shared bytes"
                        response = await client.post(
                            prefix + "/api/assets/access",
                            headers=owner_headers,
                            json={"scope": "local", "digests": [digest]},
                        )
                        assert response.status == 200, await response.text()
                        assert (await response.json())["assets"] == [
                            {"digest": digest, "status": "available"}
                        ]
                        response = await client.post(
                            prefix + "/api/assets",
                            data=b"film addition",
                            headers=owner_headers,
                        )
                        assert response.status == 201, await response.text()
                        added_digest = (await response.json())["digest"]
                        response = await client.post(
                            prefix + "/api/library",
                            headers=owner_headers,
                            json={
                                "scope": "local",
                                "project": "film",
                                "digest": added_digest,
                                "name": "Addition",
                                "mediaType": "text/plain",
                            },
                        )
                        assert response.status == 201, await response.text()
                        response = await client.get(
                            prefix + "/api/library?scope=local", headers=owner_headers
                        )
                        assert {
                            record["name"] for record in (await response.json())["records"]
                        } == {"film", "Addition"}
                        response = await client.get(
                            prefix + "/api/assets/catalog?project=film", headers=owner_headers
                        )
                        assert response.status == 200, await response.text()
                        response = await client.post(
                            prefix + "/api/jobs", json={}, headers=owner_headers
                        )
                        assert response.status == 403, await response.text()
                        async with client.ws_connect(
                            prefix + "/api/events",
                            headers={"Authorization": "Bearer owner"},
                            autoping=False,
                        ) as socket:
                            for changed in home._on_change:
                                await changed()
                            for project in ("sibling", "film"):
                                state.hub.publish(
                                    {"type": "job_state", "jobRef": jobs[project].run_id},
                                    client_id=client_id,
                                    droppable=False,
                                )
                            event = await socket.receive_json(timeout=5)
                            assert event["jobRef"] == jobs["film"].run_id
                        for project, expected in (("sibling", 404), ("film", 204)):
                            retired = "retired-" + jobs[project].run_id
                            response = await client.delete(
                                prefix + "/api/history/" + retired + "?scope=local",
                                headers=owner_headers,
                            )
                            assert response.status == expected, await response.text()
                        # Removing durable provenance cannot expose the remaining log/result.
                        for suffix in (
                            "/api/runs/retired-" + jobs["film"].run_id + "/journal?scope=local",
                            "/api/library/terminal-results/retired-"
                            + jobs["film"].run_id
                            + "?scope=local",
                        ):
                            response = await client.get(prefix + suffix, headers=owner_headers)
                            assert response.status == 404, await response.text()
                        target_project = "default"
                        response = await client.get(
                            prefix + "/api/assets/catalog?project=default", headers=owner_headers
                        )
                        assert response.status == 200, await response.text()
                        response = await client.get(
                            prefix + "/api/assets/catalog?source=unrecorded", headers=owner_headers
                        )
                        assert response.status == 403, await response.text()
                        target_project = "film"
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
            await mounts.close()
            await composer.close()
            helper.close()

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
