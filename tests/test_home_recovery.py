"""Recovery across Home listeners, stopped and running engines, and process restarts."""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_supervisor.home import Home, OpenTarget, create_home_app
from test_home import make_engine, wait_for

from tests.async_scenarios import run_scenario

LIST = "/supervisor/projects/film/recovery/list"
READ = "/supervisor/projects/film/recovery/read"
WRITE = "/supervisor/projects/film/recovery/write"


def origin(client: TestClient) -> dict[str, str]:
    return {"Origin": str(client.make_url("")).rstrip("/")}


def test_shared_drafts_survive_restart_and_reject_stale_tabs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path))
    library = tmp_path / "library"

    def listener(home: Home, installation: bool = False) -> TestClient:
        return TestClient(
            TestServer(
                create_home_app(
                    home,
                    frontend=None,
                    installation=installation,
                    library=None if installation else library,
                    allow_origins=("http://localhost:9999",),
                )
            )
        )

    async def scenario() -> None:
        home = Home(installations=frozenset)
        async with listener(home) as first, listener(home, True) as second:
            created = await first.post("/api/projects", json={"id": "film"})
            uid = (await created.json())["project"]["uid"]
            project = {"personId": "local", "projectUid": uid}
            scope = {**project, "slot": ""}
            assert (await second.get("/api/projects/film")).status == 503
            for headers in (
                {},
                origin(second),
                {"Origin": "http://localhost:9999"},
                {**origin(first), "X-Forwarded-For": "192.0.2.1"},
                {**origin(first), "Sec-Fetch-Site": "cross-site"},
                {**origin(first), "X-Dinkster-Actor-Kind": "agent"},
                {**origin(first), "Authorization": "Bearer invalid"},
            ):
                assert (await first.post(READ, headers=headers, json=scope)).status == 403
                assert (await first.post(LIST, headers=headers, json=project)).status == 403
            for change in ({"personId": "other"}, {"projectUid": "reused"}):
                assert (
                    await first.post(READ, headers=origin(first), json={**scope, **change})
                ).status == 409
            initial = await first.post(READ, headers=origin(first), json=scope)
            empty = await initial.json()
            assert empty["bindingId"]
            bound = {**scope, "bindingId": empty["bindingId"]}
            assert empty == {**bound, "revision": None, "draft": None}
            responses = await asyncio.gather(
                *(
                    client.post(
                        WRITE,
                        headers=origin(client),
                        json={**bound, "expectedRevision": None, "draft": value},
                    )
                    for client, value in ((first, "left"), (second, "right"))
                )
            )
            assert sorted(r.status for r in responses) == [200, 409]
            winner = await next(r for r in responses if r.status == 200).json()
            assert winner["draft"] == ("left" if responses[0].status == 200 else "right")
            assert winner["revision"]
            assert winner["bindingId"] == bound["bindingId"]
            other = await second.post(
                READ, headers=origin(second), json={**scope, "slot": "second"}
            )
            second_slot = await other.json()
            assert second_slot["draft"] is None
            large = "x" * (8 * 1024 * 1024)
            second_write = await second.post(
                WRITE,
                headers=origin(second),
                json={
                    **project,
                    "slot": "second",
                    "bindingId": second_slot["bindingId"],
                    "expectedRevision": None,
                    "draft": large,
                },
            )
            second_revision = (await second_write.json())["revision"]
            listed = await first.post(LIST, headers=origin(first), json=project)
            assert listed.headers["Cache-Control"] == "no-store"
            page = await listed.json()
            assert [{**project, **row} for row in page["slots"]] == [winner]
            assert page["next"] is not None
            continuation = {**project, "after": page["next"]}
        async with listener(Home(installations=frozenset)) as reopened:
            headers = origin(reopened)
            last = await (await reopened.post(LIST, headers=headers, json=continuation)).json()
            assert last == {
                **project,
                "slots": [
                    {
                        "slot": "second",
                        "bindingId": second_slot["bindingId"],
                        "revision": second_revision,
                        "draft": large,
                    }
                ],
                "next": None,
            }
            saved = await reopened.post(READ, headers=headers, json=scope)
            assert saved.headers["Cache-Control"] == "no-store"
            assert await saved.json() == winner
            update = {**bound, "expectedRevision": winner["revision"]}
            assert (await reopened.post(WRITE, headers=headers, json=update)).status == 400
            changed = await reopened.post(WRITE, headers=headers, json={**update, "draft": "newer"})
            revision = (await changed.json())["revision"]
            assert (
                await reopened.post(WRITE, headers=headers, json={**update, "draft": None})
            ).status == 409
            cleared = await reopened.post(
                WRITE, headers=headers, json={**bound, "expectedRevision": revision, "draft": None}
            )
            assert (await cleared.json())["revision"] not in (None, revision)
            assert await (await reopened.post(LIST, headers=headers, json=project)).json() == last
            assert (
                await reopened.post(
                    WRITE, headers=headers, json={**bound, "expectedRevision": None, "draft": "old"}
                )
            ).status == 409

        # Distinct WSL guest paths may differ only by case, even on Windows Home.
        destination = tmp_path / "Library"
        copy = shutil.copytree(library, tmp_path / "copy" if destination.exists() else destination)
        app = create_home_app(Home(installations=frozenset), frontend=None, library=copy)
        async with TestClient(TestServer(app)) as copied:
            headers = origin(copied)
            assert (await copied.post(LIST, headers=headers, json=continuation)).status == 409
            assert (await (await copied.post(LIST, headers=headers, json=project)).json())[
                "slots"
            ] == []
            other = await (await copied.post(READ, headers=headers, json=scope)).json()
            assert other["revision"] is None and other["bindingId"] != bound["bindingId"]
            stale = {**bound, "expectedRevision": None, "draft": "wrong library"}
            assert (await copied.post(WRITE, headers=headers, json=stale)).status == 409
            assert await (await copied.post(READ, headers=headers, json=scope)).json() == other

    run_scenario(scenario())


def test_recovery_requires_the_open_engines_human_and_project_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DINKSTER_HOME", str(tmp_path))
    root = tmp_path / "installation"
    root.mkdir()

    async def principals(request: web.Request) -> web.Response:
        return web.json_response(
            [{"principalId": request.cookies.get("user"), "self": True, "kind": "human"}]
        )

    async def project(request: web.Request) -> web.Response:
        if request.cookies.get("user") not in {"alice", "bob"}:
            raise web.HTTPForbidden()
        return web.json_response({"project": {"id": "film", "uid": "unique", "deleted": False}})

    async def scenario() -> None:
        app = make_engine("main")
        app.router.add_get("/api/principals", principals)
        app.router.add_get("/api/projects/film", project)
        async with TestServer(app) as engine:

            async def start(target: OpenTarget, found: Callable[[str], None]) -> str:
                return str(engine.make_url("")).rstrip("/")

            home = Home(installations=lambda: frozenset({root}), start=start, stop=lambda _: None)
            async with TestClient(TestServer(create_home_app(home, frontend=None))) as client:
                await home.open(root, "main")
                await wait_for(client, lambda status: status["state"] == "ready")
                scope = {"personId": "alice", "projectUid": "unique", "slot": ""}
                headers = {**origin(client), "Cookie": "user=alice"}
                initial = await (await client.post(READ, headers=headers, json=scope)).json()
                write = await client.post(
                    WRITE,
                    headers=headers,
                    json={
                        **scope,
                        "bindingId": initial["bindingId"],
                        "expectedRevision": None,
                        "draft": "private",
                    },
                )
                assert write.status == 200, await write.text()
                headers["Cookie"] = "user=bob"
                assert (await client.post(READ, headers=headers, json=scope)).status == 409
                listed = await client.post(
                    LIST, headers=headers, json={"personId": "bob", "projectUid": "unique"}
                )
                assert (await listed.json())["slots"] == []
                other = await client.post(READ, headers=headers, json={**scope, "personId": "bob"})
                assert (await other.json())["draft"] is None
                headers["Cookie"] = "user=denied"
                assert (
                    await client.post(READ, headers=headers, json={**scope, "personId": "denied"})
                ).status == 403

    run_scenario(scenario())
