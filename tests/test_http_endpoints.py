"""Declared routes preserve tolerant peers and opt-in strict operations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from dinkster_server.auth import Principal, StaticBearerAuthenticator, install_auth
from dinkster_store.http_endpoints import Routes, install_routes
from dinkster_supervisor.supervisor import install_gates

from tests.async_scenarios import run_scenario


@dataclass(frozen=True)
class SelectionQuery:
    folder_path: str
    tag: list[str] = field(default_factory=list[str])


@dataclass(frozen=True)
class SelectionBody:
    selection: list[SelectionQuery]


def test_operator_authority_precedes_decoding_without_restricting_contextual_reads() -> None:
    async def scenario() -> None:
        routes = Routes("test", error_headers={"Cache-Control": "no-store"})

        @routes.post(
            "/select",
            audience={"frontend"},
            capability="assets:read",
            operator=True,
            body=SelectionBody,
        )
        async def select(request: web.Request, *, body: SelectionBody) -> web.Response:
            return web.json_response(asdict(body))

        @routes.get("/visible", audience={"frontend"}, capability="assets:read")
        async def visible(request: web.Request) -> web.Response:
            return web.json_response({"visible": True})

        app = web.Application()
        install_auth(
            app,
            StaticBearerAuthenticator(
                {
                    "reader": Principal("reader", {"local": frozenset({"assets:read"})}),
                    "operator": Principal(
                        "operator", {"local": frozenset({"assets:read", "settings:write"})}
                    ),
                    "ungranted": Principal("ungranted", {}),
                }
            ),
        )
        install_routes(app, routes)
        assert {
            endpoint.path: endpoint.catalog_entry("engine")["operator"] for endpoint in routes
        } == {
            "/select": True,
            "/visible": False,
        }
        async with TestClient(TestServer(app)) as client:
            for token, status, code in (
                ("ungranted", 403, "capability-required"),
                ("reader", 403, "operator-required"),
                ("operator", 400, "invalid-request"),
            ):
                response = await client.post(
                    "/select", data="not JSON", headers={"Authorization": f"Bearer {token}"}
                )
                assert response.status == status
                assert (await response.json())["error"] == code
                if token != "ungranted":
                    assert response.headers["Cache-Control"] == "no-store"
            response = await client.post(
                "/select", json={"selection": []}, headers={"Authorization": "Bearer operator"}
            )
            assert response.status == 200
            assert await response.json() == {"selection": []}
            response = await client.get("/visible", headers={"Authorization": "Bearer reader"})
            assert response.status == 200
            assert await response.json() == {"visible": True}

    run_scenario(scenario())


def test_supervisor_refuses_unenforced_operator_authority() -> None:
    routes = Routes("test")

    @routes.get("/operator", audience={"operator"}, capability=None, operator=True)
    async def operator(request: web.Request) -> web.Response:
        return web.json_response({"ok": True})

    app = web.Application()
    install_routes(app, routes)
    with pytest.raises(ValueError, match="no supervisor gate enforces operator authority"):
        install_gates(app)


@pytest.mark.parametrize("strict", (False, True))
def test_declared_operations_refuse_extra_fields_only_when_strict(strict: bool) -> None:
    async def scenario() -> None:
        routes = Routes("test", error_headers={"Cache-Control": "no-store"})

        @routes.post(
            "/select",
            audience={"operator"},
            capability=None,
            query=SelectionQuery,
            body=SelectionBody,
            strict=strict,
        )
        async def select(
            request: web.Request, *, query: SelectionQuery, body: SelectionBody
        ) -> web.Response:
            return web.json_response({"query": asdict(query), "body": asdict(body)})

        @routes.delete("/clear", audience={"operator"}, capability=None, strict=strict)
        async def clear(request: web.Request) -> web.Response:
            return web.json_response({"cleared": True})

        app = web.Application()
        install_routes(app, routes)
        async with TestClient(TestServer(app)) as client:
            query = [("folderPath", "images"), ("tag", "red"), ("tag", "blue")]
            body = {"selection": [{"folderPath": "outputs", "tag": ["green"]}]}
            response = await client.post("/select", params=query, json=body)
            assert response.status == 200
            assert await response.json() == {
                "query": {"folder_path": "images", "tag": ["red", "blue"]},
                "body": {"selection": [{"folder_path": "outputs", "tag": ["green"]}]},
            }
            for invalid_query, invalid_body in (
                (query + [("unknown", "value")], body),
                (query + [("folderPath", "different")], body),
                (query, {**body, "unknown": True}),
                (query, {"selection": [{"folderPath": "outputs", "unknown": True}]}),
            ):
                response = await client.post("/select", params=invalid_query, json=invalid_body)
                assert response.status == (400 if strict else 200)
                if strict:
                    refusal = await response.json()
                    assert refusal["error"] == "invalid-request"
                    assert isinstance(refusal["message"], str)
                    assert response.headers["Cache-Control"] == "no-store"
                else:
                    assert (await response.json())["query"]["folder_path"] == "images"
            response = await client.delete("/clear")
            assert response.status == 200
            assert await response.json() == {"cleared": True}
            for payload in (b"", b"{}", b"x"):
                for chunked in (None, True):
                    response = await client.delete("/clear", data=payload, chunked=chunked)
                    refused = strict and bool(payload)
                    assert response.status == (400 if refused else 200)
                    assert await response.json() == (
                        {"error": "invalid-request", "message": "request body is not accepted"}
                        if refused
                        else {"cleared": True}
                    )
                    if refused:
                        assert response.headers["Cache-Control"] == "no-store"
            response = await client.delete("/clear", params={"unknown": "value"})
            assert response.status == (400 if strict else 200)
            assert (await response.json()) == (
                {"error": "invalid-request", "message": "query fields are not accepted"}
                if strict
                else {"cleared": True}
            )

    run_scenario(scenario())
