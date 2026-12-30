"""The selected Home, not the relay, binds remote project requests."""

import asyncio
import base64
import json
import os
import threading
from contextlib import AsyncExitStack
from dataclasses import replace
from pathlib import Path
from typing import cast
from uuid import uuid4

import aiohttp
import pytest
from aiohttp.test_utils import TestServer
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from dinkster_assets import AssetVault, LibraryStore, MountTable, digest_bytes
from dinkster_library import LibraryClient
from dinkster_library._workflows import WORKFLOW_MEDIA_TYPE
from dinkster_server import STATE_KEY, HistoryStore, Principal, create_app
from dinkster_server.auth import load_authenticator
from dinkster_server.projects import add_project_routes
from dinkster_store.http_endpoints import EndpointError
from dinkster_supervisor import home_workflows
from dinkster_supervisor.environment_stores import (
    installation_environment_ids,
    installation_id,
    installation_name,
    installation_roots,
    register_installation,
)
from dinkster_supervisor.home import Home, OpenTarget, create_home_app
from dinkster_supervisor.home_enrollment import EnrollmentBody
from dinkster_supervisor.routes.home import SELECTED_WORKFLOW
from dinkster_supervisor.supervisor import EngineLink, create_supervisor_app

from dinkster import remote_home
from dinkster.account_api import add_account_routes
from dinkster.development_home_runs import DevelopmentHomeRuns, InstalledHome
from dinkster.development_home_workflow import (
    DevelopmentWorkflow,
    OwnerSelection,
    read_selected_workflow,
)
from dinkster.home_setup import add_home_setup
from dinkster.installed_home_runs import InstalledRuns
from dinkster.mounts_api import MountService
from dinkster.services import resolve_services
from dinkster.workflow_overview import decode_overview, project_overview
from tests.async_scenarios import run_scenario
from tests.platform_support import symlink_or_skip
from tests.test_history import SCHEMAS, make_engine


def _studios(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path))
    monkeypatch.delenv("DINKSTER_LIBRARY_ROOT", raising=False)
    store = tmp_path / "store"
    store.mkdir()
    active, old, other = (tmp_path / label for label in ("active", "old", "other"))
    for root, letter in ((active, "a"), (old, "b"), (other, "c")):
        root.mkdir()
        (root / "environment-id").write_text(letter * 32)
        (root / "current").write_bytes(b"3\n")
        (root / "store").write_text(str(store))
        (root / "environment.json").write_text(
            json.dumps({"libraryRoot": str(tmp_path / "library")})
        )
    (store / "projects.json").write_text(
        json.dumps({"format": "dinkster.store/1", "projects": list(map(str, (active, old, other)))})
    )
    for pointer, members in ((tmp_path / "first", [active, old]), (tmp_path / "second", [other])):
        symlink_or_skip(pointer, members[0], target_is_directory=True)
        register_installation(store, pointer, members)
        installation_name(members[0], name="Studio")
    assert installation_id(old) == installation_id(active)
    assert "b" * 32 in installation_environment_ids(active)
    return store, active, other


async def _enroll(home: Home) -> dict[str, str]:
    revision = home.remote_access.set_enabled(True).revision
    assert revision
    return await home.enrollment.prepare(
        EnrollmentBody("http://127.0.0.1:1", "alice", "Studio", revision)
    )


def test_installed_binding_ends_on_consent_loss_or_supervisor_shutdown(tmp_path, monkeypatch):
    store, active, _ = _studios(tmp_path, monkeypatch)
    monkeypatch.setenv("DINKSTER_HOME_RUN_ROOT", str(active))

    async def scenario():
        home = Home(installations=lambda: frozenset(installation_roots(store)), stop=lambda _: None)
        home.target = OpenTarget(active, "main")
        home.link.state = "ready"
        record = await _enroll(home)
        assert home.enrollment.active(record["identity"]) == record
        assert home.enrollment.active("http://127.0.0.1:2") is None
        async with TestServer(create_home_app(home, frontend=None)) as listener:
            async with aiohttp.ClientSession() as client:
                async with client.get(listener.make_url("/supervisor/status")) as response:
                    status = await response.json()
            installed = InstalledHome(
                status["homeId"],
                status["selectionEpoch"],
                home.target,
                home.enrollment,
                lambda _: None,
            )
            assert installed.ready()
            monkeypatch.setattr(remote_home, "running_status", lambda: ("http://localhost", status))
            monkeypatch.setenv("DINKSTER_SERVICES", "qa")
            monkeypatch.setenv("DINKSTER_ACCOUNT_IDENTITY_BASE", record["identity"])
            monkeypatch.setenv("DINKSTER_REMOTE_CATALOG_BASE", record["identity"])
            with LibraryClient(tmp_path / "library") as library:
                uid = cast(dict, library.call("projects.register", id="film")["project"])["uid"]
            subject = "bob"
            monkeypatch.setattr(
                remote_home.AccountSession,
                "authenticated_identity",
                lambda *_: ("session", subject),
            )
            args = ["allow-project", "--root", str(active), "--project", "film", "--uid"]
            assert remote_home.main([*args, uid]) == 1
            subject = "alice"
            assert remote_home.main([*args, "replaced"]) == 1
            acl = active / "remote-run.toml"
            assert not acl.exists()
            assert remote_home.main([*args, uid]) == 0
            principal = load_authenticator(acl).principal(subject)
            assert principal and set(principal.grants) == {"project:" + uid}
            home.remote_access.set_enabled(False)
            assert home.enrollment.active(record["identity"]) is None
            assert remote_home.main([*args, uid]) == 1
            assert remote_home.main(["withdraw-run", "--root", str(active)]) == 0
            assert not acl.exists()
        await home.close()
        assert not installed.ready()

    run_scenario(scenario())


def test_owned_workflow_listing_excludes_other_projects_and_execution(tmp_path, monkeypatch):
    from aiohttp import web
    from dinkster_store.run_selection import hold_selection

    from dinkster import installed_home_runs

    _, root, _ = _studios(tmp_path, monkeypatch)
    monkeypatch.setenv("DINKSTER_SERVICES", "production")
    monkeypatch.delenv("DINKSTER_ACCOUNT_IDENTITY_BASE", raising=False)
    monkeypatch.setenv("DINKSTER_REMOTE_GATEWAY_BASE", "http://127.0.0.1:1")
    monkeypatch.setenv("DINKSTER_ACCOUNT_MACHINE_CLIENT_ID", "registered")
    monkeypatch.setattr(
        remote_home.AccountSession, "authenticated_identity", lambda *_: ("session", "alice")
    )
    status = dict(
        homeId="studio", selectionEpoch=1, state="ready", open=dict(root=str(root), engine="main")
    )
    for module in (remote_home, installed_home_runs):
        monkeypatch.setattr(module, "running_status", lambda: ("http://127.0.0.1:1", status))

    async def scenario():
        with LibraryClient(tmp_path / "library") as library, hold_selection("studio", 1):
            uid = cast(dict, library.call("projects.register", id="film")["project"])["uid"]
            library.call("projects.register", id="private")
            records = LibraryStore(library)
            for project, media in (
                ("private", WORKFLOW_MEDIA_TYPE),
                ("film", "image/png"),
                ("film", WORKFLOW_MEDIA_TYPE),
            ):
                saved = records.create(
                    "local", "Opening", "blake3:" + "a" * 64, media, project=project
                )
            issuer = resolve_services().identity_base
            runs = InstalledRuns(root, issuer, library)
            revision = runs.enrollment.consent.set_enabled(True).revision
            assert revision
            await runs.enrollment.prepare(EnrollmentBody(issuer, "alice", "Studio", revision))
            assert (
                remote_home.main(
                    ["allow-workflows", "--root", str(root), "--project", "film", "--uid", uid]
                )
                == 0
            )
            requests = asyncio.Queue()
            replies = asyncio.Queue()
            proof = {}

            async def mailbox(relay, path, body=None, **kwargs):
                if path == "/next":
                    handle = relay.inventory(frozenset({root}), "grant")[0]["handle"]
                    proof.clear()
                    proof.update(
                        subject="alice", grant="grant", handle=handle, **(await requests.get())
                    )
                    return dict(operation="op", **proof)
                if path.endswith("/reply"):
                    replies.put_nowait(body)
                    return {}
                return proof

            monkeypatch.setattr(DevelopmentHomeRuns, "mailbox", mailbox)
            app = web.Application()
            app.cleanup_ctx.append(runs.lifetime)
            async with TestServer(app), asyncio.timeout(10):
                read = dict(read="/api/saved-workflows", project="film", expectedProjectUid=uid)
                await requests.put(read)
                assert await replies.get() == {
                    "status": 200,
                    "body": {
                        "expectedProjectUid": uid,
                        "workflows": [{"id": saved.id, "name": "Opening", "revision": 1}],
                    },
                }
                for denied in (
                    read | {"project": "private"},
                    read | {"expectedProjectUid": "replaced"},
                    {"compute": {}},
                    {"jobId": "run"},
                ):
                    await requests.put(denied)
                    assert (await replies.get())["status"] == 403

    run_scenario(scenario())


def test_compute_rechecks_local_consent_before_releasing_a_result(tmp_path, monkeypatch):
    import hashlib

    from dinkster_schema import elaborate, schema_signature

    from dinkster.shared_compute import dispatch_compute, installation_pin
    from tests.test_engine import make_engine as compute_engine

    store, active, _ = _studios(tmp_path, monkeypatch)
    monkeypatch.setenv("DINKSTER_HOME_RUN_ROOT", str(active))

    async def scenario():
        home = Home(installations=lambda: frozenset(installation_roots(store)), stop=lambda _: None)
        home.target = OpenTarget(active, "main")
        home.link.state = "ready"
        record = await _enroll(home)
        async with TestServer(create_home_app(home, frontend=None)) as listener:
            async with aiohttp.ClientSession() as client:
                async with client.get(listener.make_url("/supervisor/status")) as response:
                    status = await response.json()
            installed = InstalledHome(
                status["homeId"],
                status["selectionEpoch"],
                home.target,
                home.enrollment,
                lambda _: None,
            )
            relay = DevelopmentHomeRuns(
                installed,
                record["identity"],
                record,
                authorize=lambda: None,
                authorized_installations=frozenset,
                job_for_run=lambda _: None,
                offline_nodes=frozenset(),
            )
            pin = installation_pin(active, record, installed.home_id, installed.selection_epoch)
            grant = str(uuid4())
            approval = active / "remote-compute" / grant
            approval.parent.mkdir()
            node = "dev.execution.add"
            approval.write_text(json.dumps({"pin": pin, "nodes": [node]}))
            engine = compute_engine()
            schemas = engine.pin_execution().schemas
            assert schemas is not None
            state = create_app(lambda _: engine, {node: schemas[node]})[STATE_KEY]
            inputs = {"value": 13, "amount": -5}
            signature = schema_signature(elaborate(schemas[node], inputs))
            work = dict(
                installation=pin,
                node=node,
                inputs=inputs,
                schemaHash=hashlib.sha256(signature.encode()).hexdigest(),
            )
            message = {"compute": work, "shareId": grant}

            async def check(path):
                return message

            monkeypatch.setattr(relay, "mailbox", check)
            assert await dispatch_compute(relay, installed, state, "first", message) == {
                "outputs": {"value": 8}
            }
            original = state.engine.pin_execution().worker.invoke

            async def withdraw(invocation):
                result = await original(invocation)
                assert (
                    remote_home.main(
                        ["withdraw-compute", "--root", str(active), "--share-id", grant]
                    )
                    == 0
                )
                return result

            monkeypatch.setattr(engine.pin_execution().worker, "invoke", withdraw)
            with pytest.raises(EndpointError, match="Shared computation unavailable"):
                await dispatch_compute(relay, installed, state, "second", message)
            assert not approval.exists()
        await home.close()

    run_scenario(scenario())


def test_home_setup_session_is_local_separate_and_lost_on_restart(tmp_path, monkeypatch):
    store, active, _ = _studios(tmp_path, monkeypatch)
    monkeypatch.setenv("DINKSTER_HOME_RUN_ROOT", str(active))
    services = resolve_services("qa", identity_base="http://127.0.0.1:1", machine_client_id="qa")
    subject = "alice"

    def login(self, *, open_browser, sign_in):
        open_browser("http://127.0.0.1:1/start")

    async def bearer(self, token):
        return (
            Principal("alice", {"project:film": frozenset({"jobs:read"})})
            if token == "relay"
            else None
        )

    monkeypatch.setattr(remote_home.AccountSession, "login", login)
    monkeypatch.setattr(remote_home.AccountSession, "matches_session", lambda *_: True)
    monkeypatch.setattr(
        remote_home.AccountSession, "authenticated_identity", lambda *_: ("session", subject)
    )
    monkeypatch.setattr(InstalledRuns, "authenticate", bearer)

    async def scenario():
        nonlocal subject
        home = Home(installations=lambda: frozenset(installation_roots(store)), stop=lambda _: None)
        home.target = OpenTarget(active, "main")
        home.link.state = "ready"
        await _enroll(home)
        link = EngineLink(state="ready")
        async with (
            TestServer(create_home_app(home, frontend=None)) as listener,
            TestServer(
                create_supervisor_app(link, runtime_offline=True, validate_origins=True)
            ) as supervisor,
            aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as client,
        ):
            home.link.base_url = str(supervisor.make_url("/")).rstrip("/")
            url = str(listener.make_url("/")).rstrip("/")
            (tmp_path / "home.json").write_text(json.dumps(dict(url=url, pid=os.getpid())))
            headers = {"Origin": url}
            path = url + "/api/account/home-setup"

            async def post(operation, **extra):
                return await client.post(
                    path, json={"operation": operation}, headers=headers | extra
                )

            with LibraryClient(tmp_path / "library") as library:
                library.call("projects.register", id="film")
                for restarted in (False, True):
                    runs = InstalledRuns(active, services.identity_base, library)
                    app = create_app(make_engine, SCHEMAS, authenticator=runs, runtime_offline=True)
                    add_account_routes(app, None)
                    add_home_setup(app, runs, services)
                    async with TestServer(app) as engine:
                        link.base_url = str(engine.make_url("/")).rstrip("/")
                        status = await post("status")
                        assert status.status == 200, await status.text()
                        assert not (await status.json())["signedIn"]
                        assert (
                            await post("status", **{"Sec-Fetch-Site": "same-origin"})
                        ).status == 200
                        rejected = await client.post(
                            supervisor.make_url("/api/account/home-setup"),
                            headers={"Origin": home.link.base_url, "Sec-Fetch-Site": "same-origin"},
                            json={"operation": "status"},
                        )
                        assert rejected.status == 403
                        assert (await rejected.json())["error"] == "origin-not-allowed"
                        assert (
                            await client.get(
                                supervisor.make_url("/supervisor/status"), headers=headers
                            )
                        ).status == 403
                        assert (await post("projects")).status == 403
                        if restarted:
                            assert (await post("withdraw-run")).status == 200
                            break
                        assert (await post("sign-in")).status == 200
                        async with asyncio.timeout(5):
                            while (await (await post("status")).json())["pending"]:
                                await asyncio.sleep(0.01)
                        projects = (await (await post("projects")).json())["projects"]
                        assert any(p["project"] == "film" for p in projects)
                        assert (await (await post("status")).json())["signedIn"]
                        assert (await post("revoke", Authorization="Bearer relay")).status == 403
                        assert (
                            await post("projects", Origin="https://elsewhere.example")
                        ).status == 403
                        assert (await post("projects", Forwarded="for=127.0.0.1")).status == 403
                        for other in (
                            "/api/jobs",
                            "/api/account",
                            "/api/projects",
                            "/supervisor/remote-access",
                        ):
                            assert (await client.get(url + other, headers=headers)).status == 403
                        assert (await client.get(url + "/api/account")).status == 401
                        subject = "bob"
                        assert (await post("projects")).status == 403
                        subject = "alice"
        await home.close()

    run_scenario(scenario())


@pytest.mark.parametrize(
    "engine_id", ["a" * 32, "b" * 32, "c" * 32], ids=["first", "historical", "second"]
)
def test_inventory_uses_live_home_selection_and_project_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_id: str
) -> None:
    store, active, other = _studios(tmp_path, monkeypatch)
    selected = other if engine_id == "c" * 32 else active
    monkeypatch.setenv(
        "DINKSTER_ENGINE_IDENTITY",
        json.dumps({"identityVersion": 1, "environment": engine_id, "snapshot": "3"}),
    )

    async def scenario() -> None:
        allowed = frozenset({installation_id(active), installation_id(other)})
        home = Home(installations=lambda: frozenset(installation_roots(store)), stop=lambda _: None)
        home.target = OpenTarget(selected, "main")
        home.link.state = "ready"
        with LibraryClient(tmp_path / "library") as library:
            project = library.call("projects.register", id="visible")["project"]
            assert isinstance(project, dict)
            library.call("projects.register", id="private")
            scope = "project:" + project["uid"]
            person = Principal("alice", {scope: frozenset({"assets:read", "jobs:submit"})})
            async with TestServer(create_home_app(home, frontend=None)) as listener:
                async with aiohttp.ClientSession() as client:
                    async with client.post(
                        listener.make_url(SELECTED_WORKFLOW), json={}
                    ) as response:
                        assert response.status == 404
                relay = DevelopmentHomeRuns(
                    home,
                    str(listener.make_url("/")),
                    await _enroll(home),
                    authorize=lambda: person,
                    authorized_installations=lambda: allowed,
                    job_for_run=lambda _: None,
                    offline_nodes=frozenset(),
                )
                app = create_app(make_engine, SCHEMAS, authenticator=relay)
                add_project_routes(app, library, engine_version="development")
                async with TestServer(app) as engine:
                    home.link.base_url = str(engine.make_url("/")).rstrip("/")
                    inventory = {"read": "/supervisor/status", "grant": "alice-grant"}
                    status = await relay.read(inventory)
                    assert str(tmp_path) not in str(status)
                    rows = status["installations"]
                    assert isinstance(rows, list) and len(rows) == 2
                    first, second = sorted(rows, key=lambda item: not item["selected"])
                    assert first["name"] == second["name"] == "Studio"
                    assert first["selected"] and not second["selected"]
                    assert first["handle"] != second["handle"]
                    selection = {"grant": "alice-grant", "handle": first["handle"]}
                    listing = {**selection, "read": "/api/projects"}
                    for invalid in ({"handle": second["handle"]}, {"grant": "other-grant"}):
                        with pytest.raises(EndpointError) as refused:
                            await relay.read({**listing, **invalid})
                        assert refused.value.status == 409
                    page = await relay.read(listing)
                    assert isinstance(page["items"], list)
                    assert [row["uid"] for row in page["items"]] == [project["uid"]]
                    chosen = page["items"][0]
                    discovery = {
                        **selection,
                        "read": "/api/environment",
                        "project": chosen["id"],
                        "expectedProjectUid": chosen["uid"],
                    }
                    if engine_id == "b" * 32:
                        with pytest.raises(EndpointError) as historical:
                            await relay.read(discovery)
                        assert historical.value.status == 409
                        await home.close()
                        return
                    library.call("projects.delete", id="visible", revision=project["revision"])
                    replacement = library.call("projects.register", id="visible")["project"]
                    assert isinstance(replacement, dict) and replacement["uid"] != chosen["uid"]
                    new_scope = "project:" + replacement["uid"]
                    person = Principal(
                        "alice", {scope: person.grants[scope], new_scope: person.grants[scope]}
                    )
                    with pytest.raises(EndpointError) as changed:
                        await relay.read(discovery)
                    assert changed.value.status == 409
                    discovery["expectedProjectUid"] = replacement["uid"]
                    environment = await relay.read(discovery)
                    assert environment["expectedProjectUid"] == replacement["uid"]
                    assert environment["runDestination"] == {
                        "homeId": home.home_id,
                        "selection": str(home.selection_epoch),
                        "principalId": "alice",
                        "ownerId": "alice",
                        "environmentId": engine_id,
                        "snapshot": "3",
                    }
                    assert "open" not in status
                    person = Principal("alice", {new_scope: frozenset({"assets:read"})})
                    page = await relay.read(listing)
                    assert isinstance(page["items"], list)
                    assert [row["uid"] for row in page["items"]] == [replacement["uid"]]
                    with pytest.raises(EndpointError) as denied:
                        await relay.read(discovery)
                    assert denied.value.status == 403
                    person = Principal(
                        "alice", {new_scope: frozenset({"assets:read", "jobs:submit"})}
                    )
                    (selected / "current").write_bytes(b"4\n")
                    with pytest.raises(EndpointError) as updated:
                        await relay.read(listing)
                    assert updated.value.status == 409
                    (selected / "current").write_bytes(b"3\n")
                    allowed = allowed - {installation_id(selected)}
                    with pytest.raises(EndpointError) as revoked:
                        await relay.read(listing)
                    assert revoked.value.status == 409
                    allowed = allowed | {installation_id(selected)}
                    await home.stop_open()
                    with pytest.raises(EndpointError) as stale:
                        await relay.read(discovery)
                    assert stale.value.status == 409
        await home.close()

    run_scenario(scenario())


def test_overview_refuses_partial_or_non_geometry_payloads() -> None:
    nodes = {str(i): {"type": "a" * 1900} for i in range(4)}
    positions = {key: {"position": {"x": 1, "y": 2}} for key in nodes}
    document = {
        "root": "r",
        "graphs": {"r": {"nodes": nodes, "links": {}}},
        "view": {"graphs": {"r": {"nodes": positions}}},
    }
    with pytest.raises(ValueError):
        project_overview(json.dumps(document).encode())
    nodes["0"]["type"] = "short"
    view = decode_overview(project_overview(json.dumps(document).encode()))
    assert len(cast(list, view["nodes"])) == 4
    del positions["2"]
    with pytest.raises(ValueError):
        project_overview(json.dumps(document).encode())
    with pytest.raises(ValueError):
        decode_overview(json.dumps({**view, "prompt": "private"}).encode())


@pytest.mark.parametrize("studio", [0, 1], ids=["first", "second"])
def test_owner_selected_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, studio: int
) -> None:
    store, first, second = _studios(tmp_path, monkeypatch)
    selected = (first, second)[studio]
    root = selected / "library"
    (selected / "environment.json").write_text(json.dumps({"libraryRoot": str(root)}))
    media = b"private media bytes"
    document = json.dumps(
        {
            "format": "dinkster-workflow",
            "formatVersion": 1,
            "root": "root",
            "graphs": {
                "root": {"nodes": {"private": {"type": "#nested"}}, "links": {}},
                "nested": {"prompt": "private" * 1100},
            },
            "view": {"graphs": {"root": {"nodes": {"private": {"position": {"x": -8, "y": 5}}}}}},
            "title": selected.name,
            "image": digest_bytes(media),
        }
    ).encode()

    async def scenario() -> None:
        home = Home(installations=lambda: frozenset(installation_roots(store)), stop=lambda _: None)
        home.target = OpenTarget(selected, "main")
        home.link.state = "ready"
        async with AsyncExitStack() as stack:
            library = stack.enter_context(LibraryClient(root))
            project = cast(dict, library.call("projects.register", id="film")["project"])
            sibling = cast(dict, library.call("projects.register", id="other")["project"])
            grants = {
                "project:" + row["uid"]: frozenset({"assets:read"}) for row in (project, sibling)
            }
            person = Principal("alice", grants)
            relay = DevelopmentHomeRuns(
                home,
                "http://127.0.0.1:1",
                await _enroll(home),
                authorize=lambda: person,
                authorized_installations=lambda: frozenset(
                    {installation_id(first), installation_id(second)}
                ),
                job_for_run=lambda _: None,
                offline_nodes=frozenset(),
            )
            inventory = await relay.resolve({"grant": "fixture", "read": "/supervisor/status"})
            current, other = sorted(inventory, key=lambda row: not row["selected"])
            assert current["name"] == other["name"] == "Studio"
            vault, records = AssetVault(root / "vault"), LibraryStore(library)
            for data in (media, document):
                with vault.writer(digest_bytes(data)) as writer:
                    writer.write(data)
                    writer.commit()
                records.grant_asset("local", digest_bytes(data), data)
            saved, private = (
                records.create(
                    "local", "Saved", digest_bytes(document), WORKFLOW_MEDIA_TYPE, project=name
                )
                for name in ("film", "other")
            )
            handle = str(current["handle"])
            chosen = OwnerSelection(
                "alice",
                home.home_id,
                installation_id(selected),
                "film",
                project["uid"],
                saved.id,
                saved.revision,
                saved.digest,
                "fixture",
                handle,
            )
            reader = DevelopmentWorkflow(relay, library)
            listener = await stack.enter_async_context(
                TestServer(create_home_app(home, frontend=None, development_workflow=reader.answer))
            )
            origin = str(listener.make_url("/"))
            token = relay.bearer

            async def read(handle: str, identifier: str) -> bytes:
                return await read_selected_workflow(origin, token, handle, identifier)

            before = library.call("changes")
            files = set(tmp_path.rglob("*"))
            with pytest.raises(PermissionError):
                await read(handle, saved.id)
            issued = reader.select(chosen)
            with pytest.raises(PermissionError):
                await read(handle, saved.id)
            token = issued
            assert await read(handle, saved.id) == document
            relay.listener = origin.rstrip("/")
            request = {
                "subject": "alice",
                "grant": "fixture",
                "handle": handle,
                "project": "film",
                "expectedProjectUid": project["uid"],
                "record": saved.id,
                "revision": saved.revision,
            }
            for changed in (
                {"record": private.id},
                {"revision": saved.revision + 1},
                {"grant": "other"},
            ):
                with pytest.raises(EndpointError):
                    await reader.deliver({**request, **changed})
            transfer = await reader.deliver(request)
            assert "key" not in transfer
            confirmation = {**request, "confirm": transfer["stamp"]}
            release_key = await reader.deliver(confirmation)
            sealed = base64.b64decode(str(transfer["document"]))
            key = bytes.fromhex(str(release_key["key"]))
            plain = AESGCM(key).decrypt(sealed[:12], sealed[12:], str(transfer["stamp"]).encode())
            assert json.loads(plain) == {
                "nodes": [{"label": "Subgraph", "x": -8, "y": 5}],
                "links": [],
            }
            with pytest.raises(EndpointError):
                await reader.deliver(confirmation)
            transfer = await reader.deliver(request)
            token = reader.select(chosen)
            with pytest.raises(EndpointError):
                await reader.deliver({**request, "confirm": transfer["stamp"]})
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    listener.make_url(SELECTED_WORKFLOW),
                    headers={"Authorization": "Bearer " + token},
                    json={"handle": handle, "record": saved.id, "digest": digest_bytes(media)},
                ) as response:
                    assert response.status == 400
            person = Principal("alice", {"project:" + sibling["uid"]: frozenset({"assets:read"})})
            with pytest.raises(PermissionError):
                await read(handle, saved.id)
            person = Principal("alice", grants)
            with pytest.raises(PermissionError):
                await read(str(other["handle"]), saved.id)
            for substitute in (private.id, digest_bytes(media), saved.digest):
                with pytest.raises(PermissionError):
                    await read(handle, substitute)
            for wrong in (
                replace(chosen, account="bob"),
                replace(chosen, home="another"),
                replace(chosen, installation=installation_id((second, first)[studio])),
                replace(chosen, record=private.id),
                replace(chosen, digest=digest_bytes(media)),
            ):
                token = reader.select(wrong)
                with pytest.raises(PermissionError):
                    await read(handle, wrong.record)

            loaded, release = threading.Event(), threading.Event()
            original = home_workflows._document

            def paused(path: Path, digest: str) -> bytes:
                result = original(path, digest)
                loaded.set()
                assert release.wait(10)
                return result

            monkeypatch.setattr(home_workflows, "_document", paused)
            token = reader.select(chosen)
            for revoke in ("account", "selection"):
                loaded.clear()
                release.clear()
                pending = asyncio.create_task(read(handle, saved.id))
                try:
                    assert await asyncio.to_thread(loaded.wait, 5)
                    if revoke == "account":
                        person = Principal("bob", grants)
                    else:
                        reader.select(None)
                finally:
                    release.set()
                with pytest.raises(PermissionError):
                    await pending
                person = Principal("alice", grants)
            assert library.call("changes") == before
            assert set(tmp_path.rglob("*")) == files
            refreshed = reader.select(chosen)
            with pytest.raises(PermissionError):
                await read(handle, saved.id)
            token = refreshed
            assert await read(handle, saved.id) == document
            # Substitute another valid document under the original digest, without changing
            # the record. The verified Home reader must reject it before returning bytes.
            blob = vault.resolve(saved.digest)
            assert blob is not None
            blob.write_bytes(document.replace(selected.name.encode(), b"substitute"))
            with pytest.raises(PermissionError):
                await read(handle, saved.id)
            blob.write_bytes(document)
            library.call(
                "records.patch",
                scope="local",
                id=saved.id,
                revision=saved.revision,
                patch={"name": "New"},
            )
            with pytest.raises(PermissionError):
                await read(handle, saved.id)
            library.call("projects.delete", id="film", revision=project["revision"])
            replacement = cast(dict, library.call("projects.register", id="film")["project"])
            assert replacement["uid"] != chosen.uid
            person = Principal(
                "alice", grants | {"project:" + replacement["uid"]: frozenset({"assets:read"})}
            )
            new = records.create(
                "local", "Saved", saved.digest, WORKFLOW_MEDIA_TYPE, project="film"
            )
            token = reader.select(replace(chosen, record=new.id, revision=new.revision))
            with pytest.raises(PermissionError):
                await read(handle, new.id)
            assert await relay.resolve({"grant": "fixture", "handle": handle})
            home.remote_access.set_enabled(False)
            home.remote_access.set_enabled(True)
            with pytest.raises(EndpointError) as withdrawn:
                await relay.resolve({"grant": "fixture", "handle": handle})
            assert withdrawn.value.status == 403
        await home.close()

    run_scenario(scenario())


def test_saved_run_checks_owner_record_and_live_dispatch_grant(tmp_path, monkeypatch):
    store, active, _ = _studios(tmp_path, monkeypatch)
    monkeypatch.setenv(
        "DINKSTER_ENGINE_IDENTITY",
        json.dumps(dict(identityVersion=1, environment="a" * 32, snapshot="3")),
    )
    acl = tmp_path / "owner.toml"
    root = tmp_path / "library"
    data = json.dumps(
        {
            "format": "dinkster-workflow",
            "formatVersion": 1,
            "root": "r",
            "graphs": {
                "r": {
                    "nodes": {
                        "a": {"id": "a", "type": "test.echo", "values": {"text": "chosen"}},
                        "b": {"id": "b", "type": "test.echo"},
                    },
                    "links": {
                        "l": {
                            "from": {"node": "a", "port": "out"},
                            "to": {"node": "b", "port": "text"},
                        }
                    },
                }
            },
        }
    ).encode()

    async def scenario():
        home = Home(installations=lambda: frozenset(installation_roots(store)), stop=lambda _: None)
        home.target = OpenTarget(active, "main")
        home.link.state = "ready"
        with LibraryClient(root) as library:
            library.call("references.engine.attach", engine="a" * 32)
            uid = cast(dict, library.call("projects.register", id="film")["project"])["uid"]
            grants = (
                'version=1\n[[tokens]]\ntoken="test"\nprincipalId="alice"\n[tokens.grants]\n'
                f'"project:{uid}"=["assets:read","jobs:read","jobs:submit"]'
            )
            acl.write_text(grants)
            records = LibraryStore(library)
            digest = digest_bytes(data)
            with AssetVault(root / "vault").writer(digest) as writer:
                writer.write(data)
                writer.commit()
            records.grant_asset("local", digest, data)
            saved = records.create("local", "Saved", digest, WORKFLOW_MEDIA_TYPE, project="film")
            relay = DevelopmentHomeRuns(
                home,
                "http://127.0.0.1:1",
                await _enroll(home),
                authorize=lambda: load_authenticator(acl).principal("alice"),
                authorized_installations=lambda: frozenset({installation_id(active)}),
                job_for_run=lambda rid: app[STATE_KEY].queue.job_for_run(rid),
                offline_nodes=frozenset({"test.echo"}),
            )
            reader = DevelopmentWorkflow(relay, library)
            app = create_app(
                make_engine,
                SCHEMAS,
                authenticator=relay,
                runtime_offline=True,
                secret_execution_available=False,
                history=HistoryStore(library, accepted_path=root / "accepted.sqlite"),
                prepare_remote_run=relay.prepare_remote_run,
            )
            add_project_routes(app, library, engine_version="development")
            async with (
                TestServer(app) as engine,
                TestServer(
                    create_home_app(home, frontend=None, development_workflow=reader.answer)
                ) as listener,
            ):
                home.link.base_url = str(engine.make_url("/")).rstrip("/")
                relay.listener = str(listener.make_url("/")).rstrip("/")
                output = tmp_path / "renders"
                output.mkdir()
                library.call(
                    "folders.grants.patch",
                    revision=cast(dict, library.call("folders.grants.get")["folders"])["revision"],
                    patch={
                        "mounts": {"renders": {"path": str(output), "mode": "readwrite"}},
                        "settings": {"output-mount": "renders"},
                    },
                )
                mounts = MountService(MountTable(tmp_path / "snapshot.json"), library=library)
                assert home.bind_selection() == home.selection_epoch
                relay.home = InstalledHome(
                    home.home_id,
                    home.selection_epoch,
                    home.target,
                    home.enrollment,
                    mounts.home_output_guard(),
                )

                def assign(enabled: bool):
                    folders = cast(dict, library.call("folders.projects.get")["folders"])
                    library.call(
                        "folders.projects.patch",
                        revision=folders["revision"],
                        patch={
                            "projects": {"film": ["renders"] if enabled else []},
                            "excluded": {"film": [] if enabled else ["renders"]},
                            "outputs": {"film": "renders" if enabled else None},
                        },
                    )

                assign(True)
                await reader.select_run("grant", saved.id, ("b",), acl)
                offer = await reader.offer("grant")
                assert offer and offer["runHandle"] != offer["handle"]
                common = dict(
                    grant="grant", subject="alice", project="film", expectedProjectUid=uid
                )
                destination = await relay.read(
                    dict(common, read="/api/environment", handle=offer["handle"])
                )
                proof = dict(
                    common,
                    handle=offer["runHandle"],
                    clientId="client",
                    jobId="job",
                    destination=destination["runDestination"],
                    expectedEnvironmentId="a" * 32,
                    record=saved.id,
                    revision=saved.revision,
                )
                checks = {}

                async def mailbox(path):
                    return checks[path]

                monkeypatch.setattr(relay, "mailbox", mailbox)
                for change in (
                    {"handle": offer["handle"]},
                    {"record": "c" * 32},
                    {"revision": saved.revision + 1},
                    {"targets": ["a"]},
                    {"graph": {"nodes": {"b": {"nodeType": "paid", "inputs": {}}}}},
                ):
                    checks["/operations/bad/check"] = dict(proof, **change)
                    with pytest.raises(EndpointError):
                        await relay.submit("bad", checks["/operations/bad/check"])
                queue = app[STATE_KEY].queue

                async def terminal(key):
                    job = queue.get("client", key)
                    assert job
                    async with asyncio.timeout(5):
                        while job.state in ("queued", "running"):
                            await asyncio.sleep(0.01)
                    return job.state

                checks["/operations/one/check"] = proof
                await relay.submit("one", proof)
                assert await terminal("job") == "completed"
                lookup = dict(common, read="/api/jobs/client/job", handle=offer["runHandle"])
                assert await relay.read(lookup) == dict(
                    clientId="client",
                    jobId="job",
                    state="completed",
                    outputs={"b": {"out": "chosen"}},
                )
                share = dict(
                    id="share",
                    owner="alice",
                    installation=offer["handle"],
                    generation=offer["generation"],
                    project="film",
                    expectedProjectUid=uid,
                    record=saved.id,
                    revision=offer["revision"],
                )
                guest = dict(common, grant="guest-login", subject="bob", share=share)
                for field in ("installation", "expectedProjectUid", "record", "generation"):
                    with pytest.raises(EndpointError):
                        await reader.shared_offer(dict(guest, share={**share, field: "other"}))
                shared = await reader.shared_offer(guest)
                assert (
                    shared["handle"] != offer["handle"]
                    and shared["runHandle"] != offer["runHandle"]
                )
                guest_run = dict(
                    guest,
                    handle=shared["runHandle"],
                    record=saved.id,
                    revision=offer["revision"],
                    clientId="client",
                    jobId="guest",
                    destination=destination["runDestination"],
                    expectedEnvironmentId="a" * 32,
                )
                assert shared["workflowName"] == "Saved" and "runFingerprint" not in shared
                for change in ({"revision": 999}, {"graph": {}}, {"targets": ["b"]}):
                    checks["/operations/bad/check"] = dict(guest_run, **change)
                    with pytest.raises(EndpointError):
                        await relay.submit("bad", checks["/operations/bad/check"])
                checks["/operations/guest/check"] = guest_run
                await relay.submit("guest", guest_run)
                assert await terminal("guest") == "completed"
                own = dict(guest, read="/api/jobs/client/guest", handle=shared["runHandle"])
                assert (await relay.read(own))["outputs"] == {"b": {"out": "chosen"}}
                with pytest.raises(EndpointError):
                    await relay.read(dict(own, grant="another-login"))
                with pytest.raises(EndpointError):
                    await relay.read(dict(own, read=lookup["read"]))
                queue.pause()
                checks["/operations/output/check"] = dict(proof, jobId="output")
                await relay.submit("output", checks["/operations/output/check"])
                assign(False)
                queue.resume()
                assert await terminal("output") == "failed"
                checks["/operations/denied/check"] = dict(proof, jobId="denied")
                with pytest.raises(EndpointError, match="Project output unavailable"):
                    await relay.submit("denied", checks["/operations/denied/check"])
                assert queue.get("client", "denied") is None
                assign(True)
                queue.pause()
                checks["/operations/two/check"] = dict(proof, jobId="second")
                await relay.submit("two", checks["/operations/two/check"])
                acl.write_text(grants.replace(',"jobs:submit"', ""))
                queue.resume()
                assert await terminal("second") == "failed"
                with pytest.raises(EndpointError):
                    await relay.read(lookup)
        await home.close()

    run_scenario(scenario())
