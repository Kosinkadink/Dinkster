"""The selected Home, not the relay, binds remote project requests."""

import json
from pathlib import Path

import pytest
from aiohttp.test_utils import TestServer
from dinkster_library import LibraryClient
from dinkster_server import Principal, create_app
from dinkster_server.projects import add_project_routes
from dinkster_store.http_endpoints import EndpointError
from dinkster_supervisor.home import Home, OpenTarget, create_home_app

from dinkster.development_home_runs import DevelopmentHomeRuns
from tests.async_scenarios import run_scenario
from tests.test_history import SCHEMAS, make_engine


def test_inventory_uses_live_home_selection_and_project_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path))
    monkeypatch.setenv(
        "DINKSTER_ENGINE_IDENTITY",
        json.dumps({"identityVersion": 1, "environment": "a" * 32, "snapshot": "3"}),
    )

    async def scenario() -> None:
        home = Home(installations=lambda: frozenset({tmp_path}), stop=lambda _: None)
        home.target = OpenTarget(tmp_path, "main")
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
                    job_for_run=lambda _: None,
                    local_model_node="test.local",
                )
                app = create_app(make_engine, SCHEMAS, authenticator=relay)
                add_project_routes(app, library, engine_version="development")
                async with TestServer(app) as engine:
                    home.link.base_url = str(engine.make_url("/")).rstrip("/")
                    status = await relay.read({"read": "/supervisor/status"})
                    assert str(tmp_path) not in str(status)
                    page = await relay.read({"read": "/api/projects"})
                    assert isinstance(page["items"], list)
                    assert [row["uid"] for row in page["items"]] == [project["uid"]]
                    chosen = page["items"][0]
                    discovery = {
                        "read": "/api/environment",
                        "project": chosen["id"],
                        "expectedProjectUid": chosen["uid"],
                    }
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
                        "environmentId": "a" * 32,
                        "snapshot": "3",
                    }
                    assert "open" not in status
                    person = Principal("alice", {new_scope: frozenset({"assets:read"})})
                    page = await relay.read({"read": "/api/projects"})
                    assert isinstance(page["items"], list)
                    assert [row["uid"] for row in page["items"]] == [replacement["uid"]]
                    with pytest.raises(EndpointError) as denied:
                        await relay.read(discovery)
                    assert denied.value.status == 403
                    person = Principal(
                        "alice", {new_scope: frozenset({"assets:read", "jobs:submit"})}
                    )
                    await home.stop_open()
                    with pytest.raises(EndpointError) as stale:
                        await relay.read(discovery)
                    assert stale.value.status == 409
        await home.close()

    run_scenario(scenario())
