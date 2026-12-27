"""The selected Home, not the relay, binds remote project requests."""

import json
from pathlib import Path

import pytest
from aiohttp.test_utils import TestServer
from dinkster_library import LibraryClient
from dinkster_server import Principal, create_app
from dinkster_server.projects import add_project_routes
from dinkster_store.http_endpoints import EndpointError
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


@pytest.mark.parametrize(
    "engine_id", ["a" * 32, "b" * 32, "c" * 32], ids=["first", "historical", "second"]
)
def test_inventory_uses_live_home_selection_and_project_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine_id: str
) -> None:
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
