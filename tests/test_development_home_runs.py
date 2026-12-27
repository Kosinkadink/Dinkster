"""The selected Home, not the relay, binds remote project requests."""

import asyncio
import json
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import pytest
from aiohttp.test_utils import TestServer
from dinkster_assets import AssetVault, LibraryStore, digest_bytes
from dinkster_library import LibraryClient
from dinkster_library._workflows import WORKFLOW_MEDIA_TYPE
from dinkster_server import Principal, create_app
from dinkster_server.projects import add_project_routes
from dinkster_store.http_endpoints import EndpointError
from dinkster_supervisor import home_workflows
from dinkster_supervisor.environment_state import library_root
from dinkster_supervisor.environment_stores import (
    installation_environment_ids,
    installation_id,
    installation_name,
    installation_roots,
    register_installation,
)
from dinkster_supervisor.home import Home, OpenTarget, create_home_app

from dinkster.development_home_runs import DevelopmentHomeRuns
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
                relay = DevelopmentHomeRuns(
                    home,
                    str(listener.make_url("/")),
                    {
                        "subject": "alice",
                        "identity": "http://127.0.0.1:1",
                        "id": "home",
                        "token": "test",
                    },
                    authorize=lambda: person,
                    authorized_installations=lambda: allowed,
                    job_for_run=lambda _: None,
                    local_model_node="test.local",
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


@dataclass(frozen=True)
class _OwnerSelection:
    account: str
    home: str
    installation: str
    project: str
    uid: str
    record: str
    revision: int
    digest: str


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
            "graphs": {"root": {"nodes": {}}},
            "title": selected.name,
            "image": digest_bytes(media),
        }
    ).encode()

    async def scenario() -> None:
        home = Home(installations=lambda: frozenset(installation_roots(store)), stop=lambda _: None)
        home.target = OpenTarget(selected, "main")
        home.link.state = "ready"
        with LibraryClient(root) as library:
            project = cast(dict, library.call("projects.register", id="film")["project"])
            sibling = cast(dict, library.call("projects.register", id="other")["project"])
            grants = {
                "project:" + row["uid"]: frozenset({"assets:read"}) for row in (project, sibling)
            }
            person = Principal("alice", grants)
            relay = DevelopmentHomeRuns(
                home,
                "http://127.0.0.1:1",
                {
                    "subject": "alice",
                    "identity": "http://127.0.0.1:1",
                    "id": "fixture",
                    "token": "fixture",
                },
                authorize=lambda: person,
                authorized_installations=lambda: frozenset(
                    {installation_id(first), installation_id(second)}
                ),
                job_for_run=lambda _: None,
                local_model_node="test.local",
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
            chosen = _OwnerSelection(
                "alice",
                home.home_id,
                installation_id(selected),
                "film",
                project["uid"],
                saved.id,
                saved.revision,
                saved.digest,
            )
            consent: _OwnerSelection | None = None

            # Only this disposable Home holds a selection. The reader cannot supply a scope,
            # path, digest, project, or permission, and no operation is installed on a listener.
            async def read(handle: object, identifier: str) -> bytes:
                permit = consent
                if permit is None or identifier != permit.record:
                    raise PermissionError

                async def check() -> None:
                    await relay.resolve({"grant": "fixture", "handle": handle})
                    principal = relay.principal()
                    if (
                        consent is not permit
                        or principal.principal_id != permit.account
                        or home.home_id != permit.home
                        or installation_id(relay.target.root) != permit.installation
                        or Path(library_root(relay.target.root)) != root
                        or not principal.allows_in("project:" + permit.uid, "assets:read")
                    ):
                        raise PermissionError
                    owner = library.call("projects.get", id=permit.project)["project"]
                    row = library.call("records.get", scope="local", id=permit.record)["record"]
                    if (
                        not isinstance(owner, dict)
                        or owner.get("deleted")
                        or owner.get("uid") != permit.uid
                        or not isinstance(row, dict)
                        or row.get("project") != permit.project
                        or row.get("mediaType") != WORKFLOW_MEDIA_TYPE
                        or row.get("revision") != permit.revision
                        or row.get("digest") != permit.digest
                        or not records.has_asset_grant("local", permit.digest)
                    ):
                        raise PermissionError

                await check()
                result = await asyncio.to_thread(home_workflows._document, root, permit.digest)
                await check()
                return result

            handle = current["handle"]
            before = library.call("changes")
            files = set(tmp_path.rglob("*"))
            with pytest.raises(PermissionError):
                await read(handle, saved.id)
            consent = chosen
            assert await read(handle, saved.id) == document
            person = Principal("alice", {"project:" + sibling["uid"]: frozenset({"assets:read"})})
            with pytest.raises(PermissionError):
                await read(handle, saved.id)
            person = Principal("alice", grants)
            with pytest.raises(EndpointError):
                await read(other["handle"], saved.id)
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
                consent = wrong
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
            consent = chosen
            pending = asyncio.create_task(read(handle, saved.id))
            try:
                assert await asyncio.to_thread(loaded.wait, 5)
                consent = None
            finally:
                release.set()
            with pytest.raises(PermissionError):
                await pending
            assert library.call("changes") == before
            assert set(tmp_path.rglob("*")) == files
            consent = chosen
            # Substitute another valid document under the original digest, without changing
            # the record. The verified Home reader must reject it before returning bytes.
            blob = vault.resolve(saved.digest)
            assert blob is not None
            blob.write_bytes(document.replace(selected.name.encode(), b"substitute"))
            with pytest.raises(EndpointError) as corrupted:
                await read(handle, saved.id)
            assert corrupted.value.status == 409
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
            consent = replace(chosen, record=new.id, revision=new.revision)
            with pytest.raises(PermissionError):
                await read(handle, new.id)
        await home.close()

    run_scenario(scenario())
