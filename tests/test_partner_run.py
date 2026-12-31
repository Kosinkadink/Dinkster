"""Partner consent cannot keep cancelled queue work or shutdown alive."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from dinkster_assets import digest_bytes
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, ExecutionError
from dinkster_graph import Graph, GraphNode, Link, TypedLiteral, graph_to_wire
from dinkster_protocol import Invocation, NodeError
from dinkster_protocol.partner_operations import PartnerMetadata
from dinkster_schema import (
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    build_node_types,
    build_schemas,
)
from dinkster_server.journal import JournalStore
from dinkster_server.partner_runs import partner_call_plan
from dinkster_server.queue import Job, JobQueue
from dinkster_values import (
    CORE_COMBO,
    CORE_INT,
    CORE_STRING,
    MASK_TYPE,
    TypeRegistry,
    register_core_types,
)
from dinkster_workers import InProcessWorker

from dinkster.account import AccountError
from dinkster.partner_operations import BoundPartnerOperation
from dinkster.partner_run import PartnerRuns, _PartnerRun
from dinkster.pending_run import PendingRunActions, PendingRunContext, PendingRunRequest
from dinkster.services import Services
from tests.async_scenarios import run_scenario


@pytest.mark.parametrize(
    ("environment", "selection", "expected"),
    [("qa", "", "fake"), ("qa", "real", "real"), ("production", "", "real")],
)
def test_partner_mode_is_engine_selected_and_signed(
    environment: str, selection: str, expected: str
) -> None:
    async def scenario() -> None:
        def decode(value: str) -> bytes:
            return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))

        async def submit(request: web.Request) -> web.Response:
            protected, payload, signature = request.headers["X-Dinkster-Run-Proof"].split(".")
            Ed25519PublicKey.from_public_bytes(decode(run._public)).verify(
                decode(signature), f"{protected}.{payload}".encode("ascii")
            )
            claims = json.loads(decode(payload))
            assert request.headers.getall("X-Dinkster-Partner-Mode") == [expected]
            assert claims["headers"]["x-dinkster-partner-mode"] == expected
            assert claims["headers"]["idempotency-key"] == "original-invocation"
            assert claims["body_sha256"] == hashlib.sha256(await request.read()).hexdigest()
            return web.json_response({"accepted": True})

        app = web.Application()
        app.router.add_post("/v1/jobs", submit)
        async with TestServer(app) as server:
            base = str(server.make_url("")).rstrip("/")
            run = _PartnerRun(
                Services("test", base, base, base, "gateway", environment, partner_mode=selection),
                str(uuid4()),
                str(uuid4()),
            )
            run._token = "synthetic-authority"
            run._expiry = int(time.time()) + 60
            assert await run.gateway_request(
                "POST",
                "/v1/jobs",
                {"prompt": "local fixture"},
                headers={
                    "x-Dinkster-Partner-Mode": "real" if expected == "fake" else "fake",
                    "Idempotency-Key": "original-invocation",
                },
            ) == {"accepted": True}

    run_scenario(scenario())


def test_new_gateway_model_pins_quality_presence_and_native_transport(tmp_path: Path) -> None:
    from aiohttp.test_utils import TestClient
    from dinkster_assets import register_asset_type
    from dinkster_engine import ExecutionRuntime
    from dinkster_inference_wire.media_wire import register_media_types
    from dinkster_registry import artifact_digest
    from dinkster_schema import ComboWidget, schema_signature, schema_to_wire
    from dinkster_server import PackInfo, create_app
    from dinkster_values import CORE_COMBO, IMAGE_TYPE, MASK_TYPE
    from dinkster_workers import load_manifest

    from dinkster.partner_catalog import load_partner_catalog

    async def scenario() -> None:
        schema = NodeSchema(
            "dinkster.remote.prism.image",
            version=7,
            body=(
                Input(
                    "quality",
                    TypeExpr.concrete(CORE_COMBO),
                    default="fine",
                    widget=ComboWidget(options=("draft", "fine")),
                ),
                Input("prompt", TypeExpr.concrete(CORE_STRING), default="private prompt"),
                Input(
                    "source_image", TypeExpr.asset_of(TypeExpr.concrete(IMAGE_TYPE)), required=False
                ),
                Input("stencil", TypeExpr.asset_of(TypeExpr.concrete(MASK_TYPE)), required=False),
                Output("result", TypeExpr.concrete(CORE_STRING)),
            ),
            io_bound=True,
            idempotent=False,
        )
        local = replace(schema, input_values=False)
        metadata: dict[str, object] = {
            "version": 1,
            "generation": True,
            "selectors": ["quality"],
            "presence": ["source_image", "stencil"],
            "nativeAssetInputs": {"source_image": IMAGE_TYPE, "stencil": MASK_TYPE},
            "unit": "image",
        }
        selected: dict[str, object] = {
            "schema": schema_to_wire(schema, wire_version=2),
            "signature": schema_signature(schema),
            "partner": metadata,
        }
        announcement = {"epoch": 3, "nodes": {schema.node_type: selected}}

        manifest_path = tmp_path / "dinkster-pack.toml"
        manifest_path.write_text(
            '[pack]\nname="dinkster-nodes-remote"\npublisher="dinkster"\n'
            'node-source="remote-gateway-catalog"\nnamespaces=["dinkster.remote"]\n'
            '[pack.capabilities]\n"remote.native-png-inputs"="1.0.0"\n'
            '"remote.partner-catalog"="1.0.0"\n'
            '[pack.entry]\nnodes="unused:NODES"\n'
        )
        manifest = load_manifest(manifest_path)
        info = PackInfo(
            "Remote", publisher="dinkster", artifact_digest=artifact_digest(b"installed")
        )
        schemas = {local.node_type: local}
        partners = load_partner_catalog(manifest, schemas, info, announcement, trusted=True)
        assert partners[local.node_type].to_wire() == metadata
        for options in (
            {"trusted": False},
            {"manifest": replace(manifest, name="foreign")},
            {"manifest": replace(manifest, capabilities=())},
            {"info": replace(info, artifact_digest="")},
            {"announcement": None},
        ):
            args = {
                "manifest": manifest,
                "schemas": schemas,
                "info": info,
                "announcement": announcement,
                "trusted": True,
                **options,
            }
            assert load_partner_catalog(**args) == {}
        for bad in (
            {**metadata, "selectors": ["undeclared"]},
            {**metadata, "presence": ["missing"]},
            {**metadata, "nativeAssetInputs": {"quality": IMAGE_TYPE}},
            {**metadata, "version": 2},
        ):
            selected["partner"] = bad
            assert load_partner_catalog(manifest, schemas, info, announcement, trusted=True) == {}
        selected["partner"] = metadata
        selected["signature"] = "wrong"
        assert load_partner_catalog(manifest, schemas, info, announcement, trusted=True) == {}
        selected["signature"] = schema_signature(schema)
        assert (
            load_partner_catalog(
                manifest,
                {local.node_type: replace(local, version=8)},
                info,
                announcement,
                trusted=True,
            )
            == {}
        )
        assert partners[local.node_type].to_wire() == metadata

        rule_schema = NodeSchema(
            schema.node_type,
            body=(
                *schema.body,
                Input(
                    "images",
                    TypeExpr.asset_of(TypeExpr.concrete(IMAGE_TYPE)),
                    required=False,
                    accepts_list=True,
                ),
                Input(
                    "reference_images",
                    TypeExpr.list_of(TypeExpr.asset_of(TypeExpr.concrete(IMAGE_TYPE))),
                    required=False,
                ),
                Input(
                    "first_frame", TypeExpr.asset_of(TypeExpr.concrete(IMAGE_TYPE)), required=False
                ),
                Input(
                    "last_frame", TypeExpr.asset_of(TypeExpr.concrete(IMAGE_TYPE)), required=False
                ),
            ),
            io_bound=True,
            idempotent=False,
        )
        rules = {
            "limits": {"images": 14, "reference_images": 30},
            "excludes": {"reference_images": ["first_frame", "last_frame"]},
            "requiresSingle": {"stencil": "images"},
            "overrides": {"stencil": {"quality": "draft"}},
        }
        rule_metadata = {**metadata, "presence": ["stencil"], **rules}
        assert PartnerMetadata.from_wire(rule_metadata, rule_schema).to_wire() == rule_metadata
        with pytest.raises(ValueError, match="presence"):
            PartnerMetadata.from_wire({**rule_metadata, "presence": []}, rule_schema)
        for malformed in (
            {"limits": {"missing": 14}},
            {"limits": {"images": True}},
            {"limits": {"source_image": 14}},
            {"excludes": {"reference_images": ["missing"]}},
            {"requiresSingle": {"stencil": "source_image"}},
            {"overrides": {"stencil": {"quality": "unlisted"}}},
            {"overrides": {"stencil": {"prompt": "must not leak"}}},
        ):
            with pytest.raises(ValueError):
                PartnerMetadata.from_wire({**rule_metadata, **malformed}, rule_schema)

        asset = {
            "digest": digest_bytes(b"abc"),
            "name": "source.png",
            "size": 3,
            "mediaType": "image/png",
        }
        graph = Graph(
            {
                "new": GraphNode(
                    local.node_type,
                    {
                        "quality": "fine",
                        "source_image": TypedLiteral("asset<IMAGE>", asset),
                        "stencil": TypedLiteral("asset<MASK>", {**asset, "name": "stencil.png"}),
                    },
                )
            }
        )
        plan = partner_call_plan(graph, ["new"], schemas, partner_nodes=partners)
        assert plan["problems"] == []
        calls = cast(list[Mapping[str, object]], plan["calls"])
        assert calls[0]["inputs"] == {"quality": "fine"}
        assert calls[0]["providedInputs"] == {"source_image": True, "stencil": True}
        assert "private prompt" not in json.dumps(plan)
        assert partner_call_plan(graph, ["new"], schemas)["problems"]
        registry = TypeRegistry()
        register_core_types(registry)
        register_asset_type(registry)
        register_media_types(registry)
        worker = InProcessWorker({}, registry)
        runtime = ExecutionRuntime(
            worker=worker,
            schemas=schemas,
            partner_nodes=partners,
            native_asset_inputs={local.node_type: partners[local.node_type].native_asset_inputs},
        )
        engine = Engine(
            schemas=schemas,
            registry=registry,
            worker=worker,
            cache=MemoryLRUCache(),
            pin_execution=lambda: runtime,
        )
        schemas["test.native-source"] = NodeSchema(
            "test.native-source",
            body=(
                Output("image", TypeExpr.concrete(IMAGE_TYPE)),
                Output("mask", TypeExpr.concrete(MASK_TYPE)),
            ),
        )
        native_graph = Graph(
            {
                "source": GraphNode("test.native-source"),
                "new": GraphNode(
                    local.node_type,
                    {"source_image": Link("source", "image"), "stencil": Link("source", "mask")},
                ),
            }
        )
        assert not partner_call_plan(
            native_graph,
            ["new"],
            schemas,
            partner_nodes=partners,
            native_asset_inputs=runtime.native_asset_inputs,
        )["problems"]
        await engine.compile_for_execution(native_graph, ["new"])
        async with TestClient(TestServer(create_app(lambda event: engine, schemas))) as client:
            entry = (await (await client.get("/api/nodes")).json())["nodes"][local.node_type]
            assert entry["partner"] == metadata
            assert entry["nativeAssetInputs"] == metadata["nativeAssetInputs"]
        run = _PartnerRun(
            Services(
                "test", "http://127.0.0.1:1", "http://127.0.0.1:1", "http://127.0.0.1:1", "gateway"
            ),
            str(uuid4()),
            str(uuid4()),
        )
        run._calls = list(calls)
        run._token, run._expiry = "synthetic", int(time.time()) + 60
        invocation = Invocation(
            "inv",
            "new",
            local.node_type,
            {
                "quality": registry.wrap(CORE_COMBO, "fine"),
                "source_image": registry.wrap(f"asset<{IMAGE_TYPE}>", asset),
                "stencil": registry.wrap(f"asset<{MASK_TYPE}>", {**asset, "name": "stencil.png"}),
            },
            local,
            job_ref=run.run_id,
        )
        # Ordinary JSON asset descriptors suffice here; native byte binding has its own regression.
        assert await run.bind(invocation) is not None
        with pytest.raises(AccountError, match="selectors"):
            await run.bind(
                replace(
                    invocation,
                    inputs={**invocation.inputs, "quality": registry.wrap(CORE_COMBO, "draft")},
                )
            )
        with pytest.raises(AccountError, match="presence"):
            await run.bind(
                replace(
                    invocation,
                    inputs={
                        key: value for key, value in invocation.inputs.items() if key != "stencil"
                    },
                )
            )
        with pytest.raises(AccountError, match="outside"):
            await run.bind(replace(invocation, node_id="undeclared"))
        with pytest.raises(AccountError, match="schema"):
            await run.bind(replace(invocation, effective_schema=replace(local, version=8)))

    run_scenario(scenario())


def test_legacy_reference_lists_stay_in_authenticated_non_generation_plans() -> None:
    schema = NodeSchema(
        "dinkster.remote.future.legacy",
        body=(
            Input("owned_ids", TypeExpr.list_of(TypeExpr.concrete(CORE_STRING)), required=False),
            Input("previous_job", TypeExpr.concrete(CORE_STRING), default="", required=False),
            Output("result", TypeExpr.concrete(CORE_STRING)),
        ),
        io_bound=True,
        idempotent=False,
    )
    partner = PartnerMetadata(False, ("owned_ids", "previous_job"), (), {}, None)
    ids = [str(uuid4()), str(uuid4())]
    graph = Graph({"legacy": GraphNode(schema.node_type, {"owned_ids": ids})})
    plan = partner_call_plan(
        graph, ["legacy"], {schema.node_type: schema}, partner_nodes={schema.node_type: partner}
    )
    assert not plan["problems"]
    assert cast(list[dict[str, object]], plan["calls"])[0]["inputs"] == {
        "owned_ids": ids,
        "previous_job": "",
    }
    with pytest.raises(ValueError):
        partner.validate_settings(schema, partner.selectors, {"owned_ids": ids})
    generated = partner_call_plan(
        graph,
        ["legacy"],
        {schema.node_type: schema},
        partner_nodes={schema.node_type: replace(partner, generation=True)},
    )
    assert generated["calls"] == []
    assert (
        cast(list[dict[str, object]], generated["problems"])[0]["code"]
        == "partner-invalid-selector"
    )
    graph = Graph(
        {"legacy": GraphNode(schema.node_type, {"owned_ids": [{"id": ids[0], "kind": "image"}]})}
    )
    refused = partner_call_plan(
        graph, ["legacy"], {schema.node_type: schema}, partner_nodes={schema.node_type: partner}
    )
    assert refused["calls"] == [] and refused["problems"]


@pytest.mark.parametrize(
    ("node_type", "default_resolution", "selected_resolution"),
    [
        ("dinkster.remote.nanobanana3.image", "1K", "2K"),
        ("dinkster.remote.kling45.video", "480p", "1080p"),
        ("dinkster.remote.seedance26.video", "720p", "4K"),
    ],
)
def test_paid_generation_admission_pins_resolution_and_refuses_executed_selectors(
    node_type: str, default_resolution: str, selected_resolution: str
) -> None:
    text = TypeExpr.concrete(CORE_STRING)
    schema = NodeSchema(
        node_type,
        version=1,
        body=(
            Input(
                "resolution",
                TypeExpr.concrete(CORE_COMBO),
                default=default_resolution,
                required=False,
                widget=ComboWidget(options=(default_resolution, selected_resolution)),
            ),
            Input("mask", TypeExpr.asset_of(TypeExpr.concrete("MASK")), required=False),
            *(
                (
                    Input(
                        "duration",
                        TypeExpr.concrete(CORE_INT),
                        default=5,
                        required=False,
                        widget=NumberWidget(min=1, max=45),
                    ),
                )
                if node_type.endswith(".video")
                else ()
            ),
            Output("video", text),
        ),
        io_bound=True,
        idempotent=False,
    )
    source = NodeSchema("test.resolution", body=(Output("value", TypeExpr.concrete(CORE_COMBO)),))
    mask_source = NodeSchema(
        "test.mask", body=(Output("value", TypeExpr.asset_of(TypeExpr.concrete(MASK_TYPE))),)
    )
    schemas = {
        schema.node_type: schema,
        source.node_type: source,
        mask_source.node_type: mask_source,
    }
    duration = {"duration": 7} if node_type.endswith(".video") else {}
    draft = partial(
        partner_call_plan,
        partner_nodes={
            node_type: PartnerMetadata(
                True, ("resolution", *(("duration",) if duration else ())), ("mask",), {}, "image"
            )
        },
    )
    graph = Graph(
        {"video": GraphNode(schema.node_type, {"resolution": selected_resolution, **duration})}
    )
    plan = draft(graph, ["video"], schemas)
    assert plan == {
        "calls": [
            {
                "id": hashlib.sha256(b"video").hexdigest(),
                "path": "video",
                "nodeType": schema.node_type,
                "schemaVersion": 1,
                "inputs": {"resolution": selected_resolution, **duration},
                "providedInputs": {"mask": False},
                "maxInvocations": 1,
            }
        ],
        "problems": [],
    }
    default = draft(Graph({"video": GraphNode(schema.node_type)}), ["video"], schemas)
    assert cast(list[dict[str, object]], default["calls"])[0]["inputs"] == {
        "resolution": default_resolution,
        **({"duration": 5} if duration else {}),
    }
    masked = Graph(
        {
            "mask": GraphNode(mask_source.node_type),
            "video": GraphNode(
                schema.node_type,
                {"resolution": selected_resolution, "mask": Link("mask", "value")},
            ),
        }
    )
    masked_call = cast(list[dict[str, object]], draft(masked, ["video"], schemas)["calls"])[0]
    assert masked_call["providedInputs"] == {"mask": True}
    assert cast(dict[str, object], masked_call["inputs"])["resolution"] == selected_resolution
    unmasked = Graph({"video": GraphNode(schema.node_type, {"resolution": selected_resolution})})
    assert cast(list[dict[str, object]], draft(unmasked, ["video"], schemas)["calls"])[0][
        "providedInputs"
    ] == {"mask": False}
    graph = Graph(
        {
            "resolution": GraphNode(source.node_type),
            "video": GraphNode(schema.node_type, {"resolution": Link("resolution", "value")}),
        }
    )
    assert draft(graph, ["video"], schemas) == {
        "calls": [],
        "problems": [
            {"code": "partner-executed-selector", "nodeId": "video", "inputId": "resolution"}
        ],
    }
    if duration:
        duration_source = NodeSchema(
            "test.duration", body=(Output("value", TypeExpr.concrete(CORE_INT)),)
        )
        schemas[duration_source.node_type] = duration_source
        graph = Graph(
            {
                "duration": GraphNode(duration_source.node_type),
                "video": GraphNode(schema.node_type, {"duration": Link("duration", "value")}),
            }
        )
        assert draft(graph, ["video"], schemas)["problems"] == [
            {"code": "partner-executed-selector", "nodeId": "video", "inputId": "duration"}
        ]
    unknown = NodeSchema("dinkster.remote.unknown", body=(Output("value", text),))
    assert partner_call_plan(
        Graph({"other": GraphNode(unknown.node_type)}), ["other"], {unknown.node_type: unknown}
    ) == {
        "calls": [],
        "problems": [{"code": "partner-unsupported-operation", "nodeId": "other", "inputId": ""}],
    }


def test_partner_media_is_private_and_reads_only_owned_verified_bytes() -> None:
    async def scenario() -> None:
        job_id = str(uuid4())
        content = b"owned-media"
        digest = digest_bytes(content)
        downloads: list[str] = []

        async def download(request: web.Request) -> web.Response:
            assert "Authorization" not in request.headers and "Cookie" not in request.headers
            assert request.query["signature"] == "private-canary"
            downloads.append(request.path)
            return web.Response(body=content)

        app = web.Application()
        app.router.add_get("/v1/downloads/{job}/{output}", download)
        async with TestServer(app) as server:
            base = str(server.make_url("")).rstrip("/")
            descriptor = {
                "digest": digest,
                "size": len(content),
                "mediaType": "image/png",
                "downloadUrl": f"{base}/v1/downloads/{job_id}/images.0?signature=private-canary",
                "expiresAt": "private-expiry",
                "signature": "private-canary",
                "extra": {"url": "private-canary"},
                "width": 7,
            }

            async def gateway_request(*args: object, **kwargs: object) -> object:
                return {
                    "job": {
                        "jobId": job_id,
                        "previews": [descriptor],
                        "outputs": {"nested": [{"image": descriptor}]},
                    }
                }

            run = cast(
                _PartnerRun,
                SimpleNamespace(
                    run_id=str(uuid4()),
                    services=Services("test", base, base, base, "gateway"),
                    require_live=lambda: None,
                    gateway_request=gateway_request,
                    _manifest={"steps": [{"id": "step", "schema_signature": "schema"}]},
                ),
            )
            schema = NodeSchema("dinkster.remote.image")
            invocation = Invocation("invocation", "image", schema.node_type, {}, schema)
            operation = BoundPartnerOperation(run, invocation, "step")
            request = {
                "gateway": base,
                "submission": {
                    "nodeType": schema.node_type,
                    "schemaVersion": schema.version,
                    "schemaSignature": "schema",
                    "inputs": {},
                    "routing": {"mode": "pooled"},
                    "resultDelivery": "client",
                },
            }
            reply, _ = await operation("submit", request)
            safe = {"digest": digest, "size": len(content), "mediaType": "image/png", "width": 7}
            assert reply == {
                "job": {
                    "jobId": job_id,
                    "previews": [safe],
                    "outputs": {"nested": [{"image": safe}]},
                }
            }
            assert "private-canary" not in json.dumps(reply)
            read = {"gateway": base, "digest": digest, "offset": 2}
            metadata, data = await operation("read", read)
            assert metadata == {"size": len(content)} and data == content[2:]
            with pytest.raises(AccountError, match="no owned"):
                await operation("read", {**read, "digest": digest_bytes(b"other-invocation")})
            with pytest.raises(AccountError, match="offset"):
                await operation("read", {**read, "offset": len(content) + 1})
            assert len(downloads) == 1
            for changes in (
                {"downloadUrl": f"{base}/v1/downloads/{uuid4()}/images.0"},
                {"downloadUrl": f"{base}/v1/downloads/{job_id}/%2e%2e"},
                {"downloadUrl": "https://other.example/private"},
                {"digest": "invalid"},
                {"size": True},
                {"size": -1},
                {"size": len(content) + 1},
            ):
                previous = dict(descriptor)
                descriptor.update(changes)
                with pytest.raises(AccountError):
                    await operation("poll", {"gateway": base, "jobId": job_id})
                descriptor.clear()
                descriptor.update(previous)
            descriptor["digest"] = digest_bytes(b"wrong-content")
            await operation("poll", {"gateway": base, "jobId": job_id})
            with pytest.raises(AccountError, match="does not match"):
                await operation("read", {**read, "digest": descriptor["digest"]})

    run_scenario(scenario())


def test_native_partner_admission_is_host_scoped_and_revocable(tmp_path: Path) -> None:
    from dataclasses import replace

    import numpy as np
    from aiohttp.test_utils import TestClient
    from dinkster_engine import ExecutionRuntime, GraphCompileError, GraphValidationError
    from dinkster_inference_wire.media_wire import register_media_types
    from dinkster_schema import schema_signature, schema_to_wire
    from dinkster_server import create_app
    from dinkster_values import IMAGE_TYPE, MASK_TYPE

    class Source(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "test.native",
                body=(
                    Output("image", TypeExpr.concrete(IMAGE_TYPE)),
                    Output("mask", TypeExpr.concrete(MASK_TYPE)),
                    Output("images", TypeExpr.list_of(TypeExpr.concrete(IMAGE_TYPE))),
                ),
            )

        @classmethod
        def execute(cls) -> dict[str, object]:
            return {
                "image": np.ones((2, 3, 3), dtype=np.float32),
                "mask": np.ones((2, 3), dtype=np.float32),
                "images": [np.ones((2, 3, 3), dtype=np.float32)] * 2,
            }

    class Remote(Node):
        @classmethod
        def define_schema(cls) -> NodeSchema:
            return NodeSchema(
                "dinkster.remote.nanobanana3.image",
                body=(
                    Input(
                        "images",
                        TypeExpr.asset_of(TypeExpr.concrete(IMAGE_TYPE)),
                        accepts_list=True,
                    ),
                    Input("mask", TypeExpr.asset_of(TypeExpr.concrete(MASK_TYPE))),
                    Input(
                        "other", TypeExpr.asset_of(TypeExpr.concrete(IMAGE_TYPE)), required=False
                    ),
                    Output("pixels", TypeExpr.concrete(CORE_INT)),
                ),
            )

        @classmethod
        def execute(cls, images: object, mask: object, other: object = None) -> dict[str, object]:
            return {"pixels": int(np.asarray(images).sum() + np.asarray(mask).sum())}

    async def scenario() -> None:
        schemas = build_schemas([Source, Remote])
        remote = Remote.define_schema().node_type
        before = schema_to_wire(schemas[remote]), schema_signature(schemas[remote])
        partners = {
            remote: PartnerMetadata(
                True, (), (), {"images": IMAGE_TYPE, "mask": MASK_TYPE}, "image"
            )
        }
        allowed = {remote: partners[remote].native_asset_inputs}
        registry = TypeRegistry()
        register_core_types(registry)
        register_media_types(registry)
        worker = InProcessWorker(build_node_types([Source, Remote]), registry)
        runtime = ExecutionRuntime(
            worker=worker, schemas=schemas, partner_nodes=partners, native_asset_inputs=allowed
        )
        engine = Engine(
            schemas=schemas,
            registry=registry,
            worker=worker,
            cache=MemoryLRUCache(),
            on_event=lambda event: None,
            pin_execution=lambda: runtime,
        )
        graph = Graph(
            {
                "source": GraphNode("test.native"),
                "remote": GraphNode(
                    remote, {"images": Link("source", "image"), "mask": Link("source", "mask")}
                ),
            }
        )
        assert (
            partner_call_plan(
                graph, ["remote"], schemas, partner_nodes=partners, native_asset_inputs=allowed
            )["problems"]
            == []
        )
        assert partner_call_plan(graph, ["remote"], schemas)["problems"]
        async with TestClient(
            TestServer(
                create_app(
                    lambda event: engine,
                    schemas,
                )
            )
        ) as client:
            catalog = await (await client.get("/api/nodes")).json()
            assert catalog["nodes"][remote]["nativeAssetInputs"] == allowed[remote]
            compiled = await engine.compile_for_execution(graph, ["remote"])
            result = await engine.run(compiled.graph, ["remote"])
            assert result.outputs["remote"]["pixels"].resolve() == 24
            listed = Graph(
                {
                    **graph.nodes,
                    "remote": GraphNode(
                        remote, {"images": Link("source", "images"), "mask": Link("source", "mask")}
                    ),
                }
            )
            compiled_list = await engine.compile_for_execution(listed, ["remote"])
            result = await engine.run(compiled_list.graph, ["remote"])
            assert result.outputs["remote"]["pixels"].resolve() == 42
            for input_id, output_id in (("mask", "image"), ("images", "mask"), ("other", "image")):
                bad = Graph(
                    {
                        **graph.nodes,
                        "remote": GraphNode(
                            remote,
                            {
                                **cast(GraphNode, graph.nodes["remote"]).inputs,
                                input_id: Link("source", output_id),
                            },
                        ),
                    }
                )
                with pytest.raises(GraphCompileError, match="host-approved"):
                    await engine.compile_for_execution(bad, ["remote"])
                refused = await client.post(
                    "/api/jobs",
                    json={
                        "clientId": "native",
                        "jobId": "denied",
                        "graph": graph_to_wire(bad),
                        "targets": ["remote"],
                    },
                )
                assert refused.status == 400
                assert (await refused.json())["error"] == "native-asset-encoder"
            runtime = replace(runtime, native_asset_inputs={})
            withdrawn = await (await client.get("/api/nodes")).json()
            assert "nativeAssetInputs" not in withdrawn["nodes"][remote]
            encoded = Graph(
                {
                    "remote": GraphNode(
                        remote,
                        {
                            name: TypedLiteral(
                                f"asset<{kind}>",
                                {
                                    "digest": "sha256:" + "a" * 64,
                                    "name": name + ".png",
                                    "size": 1,
                                    "mediaType": "image/png",
                                },
                            )
                            for name, kind in (("images", IMAGE_TYPE), ("mask", MASK_TYPE))
                        },
                    )
                }
            )
            assert (await engine.compile_for_execution(encoded, ["remote"])).graph == encoded
            with pytest.raises(GraphCompileError, match="host-approved"):
                await engine.compile_for_execution(graph, ["remote"])
            with pytest.raises(GraphValidationError):
                await engine.run(graph, ["remote"])
        assert before == (schema_to_wire(schemas[remote]), schema_signature(schemas[remote]))

    run_scenario(scenario())


@pytest.mark.parametrize("deferred", [False, True])
def test_native_partner_references_bind_exact_uploads_and_submission(deferred: bool) -> None:
    from dataclasses import replace

    import numpy as np
    from dinkster_inference_wire.media_wire import register_media_types
    from dinkster_values import IMAGE_TYPE, MASK_TYPE, EncodedPayload, Value
    from dinkster_values.image_codec import annotate_mask, render_image_png, render_mask_png

    async def scenario() -> None:
        registry = TypeRegistry()
        register_media_types(registry)
        image = np.array([[[1, 0, 0], [0, 0.5, 1]]], dtype=np.float32)
        mask = annotate_mask(
            np.array([[0.25, 0.75]], dtype=np.float32),
            polarity="coverage",
            semantic="selection",
        )
        base, job_id = "http://127.0.0.1:1", str(uuid4())
        uploaded: dict[str, bytes] = {}

        async def gateway_request(
            method: str, path: str, *args: object, **kwargs: object
        ) -> object:
            if path == "/v1/uploads":
                data = cast(bytes, kwargs["payload"])
                digest = digest_bytes(data)
                uploaded[digest] = data
                return {"digest": digest}
            return {"job": {"jobId": job_id}}

        run = cast(
            _PartnerRun,
            SimpleNamespace(
                run_id=str(uuid4()),
                services=Services("test", base, base, base, "gateway"),
                require_live=lambda: None,
                gateway_request=gateway_request,
                _manifest={"steps": [{"id": "step", "schema_signature": "schema"}]},
                _calls=[
                    {
                        "id": "step",
                        "path": "image",
                        "nodeType": "dinkster.remote.references",
                        "schemaVersion": 1,
                        "inputs": {},
                    }
                ],
                _operations={},
            ),
        )
        schema = NodeSchema(
            "dinkster.remote.references",
            body=(
                Input(
                    "images", TypeExpr.asset_of(TypeExpr.concrete(IMAGE_TYPE)), accepts_list=True
                ),
                Input("mask", TypeExpr.asset_of(TypeExpr.concrete(MASK_TYPE))),
            ),
        )

        def reference(kind: str, value: object) -> Value:
            wrapped = registry.wrap(kind, value)
            if not deferred:
                return wrapped
            spec = registry.spec(kind)
            data = spec.encode(value)

            async def read(_profile: object) -> bytes:
                return data

            return replace(
                wrapped,
                payload=EncodedPayload.from_deferred(
                    kind, kind, "image-worker", len(data), spec.decode, read, lambda: None
                ),
            )

        operation = await _PartnerRun.bind(
            run,
            Invocation(
                "invocation",
                "image",
                schema.node_type,
                {
                    "images": registry.wrap(f"list<{IMAGE_TYPE}>", [reference(IMAGE_TYPE, image)]),
                    "mask": reference(MASK_TYPE, mask),
                },
                schema,
                job_ref=run.run_id,
            ),
        )
        assert operation is not None
        expected = {"images": [render_image_png(image)], "mask": render_mask_png(mask)}
        descriptors = {
            name: [
                {
                    "digest": digest_bytes(data),
                    "name": f"{name}.png",
                    "size": len(data),
                    "mediaType": "image/png",
                }
                for data in (values if isinstance(values, list) else [values])
            ]
            for name, values in expected.items()
        }
        inputs = {"images": descriptors["images"], "mask": descriptors["mask"][0]}
        submission = {
            "nodeType": schema.node_type,
            "schemaVersion": schema.version,
            "schemaSignature": "schema",
            "inputs": inputs,
            "routing": {"mode": "pooled"},
            "resultDelivery": "client",
        }
        request = {"gateway": base, "submission": submission}
        with pytest.raises(AccountError, match="actual invocation"):
            await operation("submit", request)
        for values in expected.values():
            for data in values if isinstance(values, list) else [values]:
                upload = {"gateway": base, "digest": digest_bytes(data), "offset": 0, "final": True}
                await operation("upload", upload, data)
                with pytest.raises(AccountError, match="retry changed bytes"):
                    await operation("upload", upload, bytes([data[0] ^ 1]) + data[1:])
        assert uploaded == {
            digest_bytes(data): data
            for values in expected.values()
            for data in (values if isinstance(values, list) else [values])
        }
        with pytest.raises(AccountError, match="actual invocation"):
            await operation("submit", {**request, "submission": {**submission, "inputs": {}}})
        assert (await operation("submit", request))[0] == {"job": {"jobId": job_id}}

    run_scenario(scenario())


@pytest.mark.parametrize(
    "delivery",
    [
        "late",
        "unrelated",
        "unrelated-timely",
        "cancelled",
        "cancelled-unrelated",
        "expired",
        "crossing",
        "ambiguous",
        "timely",
        "acknowledged",
        "ack-lost",
        "ack-mismatch",
        "ack-cancelled",
        "ack-stale",
        "ack-historical",
        "ack-past-pending",
    ],
)
def test_pending_return_cutoff_prevents_preparation_and_preserves_revocation(
    tmp_path: Path, delivery: str
) -> None:
    async def scenario() -> None:
        now = 100.0
        entered = asyncio.Event()
        release = asyncio.Event()
        registered: list[str] = []
        gateway_ended: list[str] = []
        dispatched: list[str] = []
        revoked: set[str] = set()
        acknowledgements: list[str] = []
        stale = False
        pass_id = str(uuid4())
        claims: dict[str, object] = {}
        manifest: dict[str, object] = {"steps": []}
        journal = JournalStore(tmp_path / "pending.sqlite")

        class PartnerNode(Node):
            @classmethod
            def define_schema(cls) -> NodeSchema:
                return NodeSchema(
                    "dinkster.remote.seedance.asset_group",
                    body=(Output("group", TypeExpr.concrete("STRING")),),
                )

            @classmethod
            async def execute(cls) -> dict[str, object]:
                dispatched.append("partner")
                return {"group": "completed"}

        async def introspect(request: web.Request) -> web.Response:
            if delivery == "expired" or pass_id in revoked:
                return web.Response(status=401)
            return web.json_response(claims)

        async def register(request: web.Request) -> web.Response:
            nonlocal now
            registered.append(request.match_info["run_id"])
            if delivery == "crossing":
                now = 120.0
            if delivery == "ambiguous":
                assert request.transport is not None
                request.transport.abort()
            return web.Response(status=204)

        async def derive(request: web.Request) -> web.Response:
            return web.json_response({"manifest": manifest})

        async def end_run(request: web.Request) -> web.Response:
            gateway_ended.append(request.match_info["run_id"])
            return web.Response(status=204)

        async def end_pass(request: web.Request) -> web.Response:
            assert request.headers["Authorization"] == "Bearer synthetic-renewal"
            revoked.add(request.match_info["pass_id"])
            return web.Response(status=204)

        async def current(job: Job) -> PendingRunContext:
            return PendingRunContext(
                "requester",
                "browser",
                "machine",
                "workflow",
                "changed-link" if stale else "link",
                base,
                "user",
                "payer",
                7300,
                may_submit=True,
                account_id="account",
            )

        async def handoff(
            request: PendingRunRequest,
        ) -> tuple[Mapping[str, object], Mapping[str, object]]:
            nonlocal now
            document = json.loads(request.document)
            issued = int(time.time())
            claims.update(
                {
                    **document["binding"],
                    "pass_id": pass_id,
                    "iss": base,
                    "aud": "gateway:run",
                    "purpose": "partner-run",
                    "sub": "account",
                    "payer_type": "user",
                    "payer_id": "payer",
                    "max_cost_uc": 7300,
                    "iat": issued,
                    "exp": issued + 600,
                    "deadline": issued + 86400,
                    "manifest_digest": hashlib.sha256(
                        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("ascii")
                    ).hexdigest(),
                }
            )
            if delivery in {"late", "unrelated"}:
                now = 120.0
            else:
                now = 119.999
            if "unrelated" in delivery:
                claims["run_id"] = str(uuid4())
            entered.set()
            if delivery.startswith("cancelled"):
                await release.wait()
            return {
                "id": pass_id,
                "access_token": "synthetic-access",
                "renewal_token": "synthetic-renewal",
            }, manifest

        async def acknowledge(binding: Mapping[str, object]) -> Mapping[str, object]:
            nonlocal stale, now
            assert binding == {
                key: value for key, value in claims.items() if key not in {"iat", "exp"}
            }
            records = journal.read("pending-partner-run/" + str(binding["run_id"])).records
            assert [record.name for record in records] == ["pending", "consumed"]
            assert dispatched == []
            acknowledgements.append(pass_id)
            if delivery == "ack-lost":
                raise AccountError("Acknowledgement result was lost")
            if delivery == "ack-stale":
                stale = True
            if delivery == "ack-historical":
                revoked.add(pass_id)
            if delivery == "ack-past-pending":
                now = 120.0
            if delivery == "ack-cancelled":
                queue.cancel("client", "pending")
            return {
                "id": str(uuid4()) if delivery == "ack-mismatch" else pass_id,
                "acknowledged": True,
            }

        identity = web.Application()
        identity.router.add_post("/v1/run-passes/introspect", introspect)
        identity.router.add_delete("/v1/run-passes/{pass_id}", end_pass)
        identity.router.add_put("/v1/runs/{run_id}", register)
        identity.router.add_delete("/v1/runs/{run_id}", end_run)
        identity.router.add_post("/v1/run-manifests", derive)
        try:
            async with TestServer(identity) as server:
                base = str(server.make_url("")).rstrip("/")
                actions = PendingRunActions(
                    journal, current, handoff, lifetime=20, clock=lambda: now
                )
                manager = PartnerRuns(
                    Services("test", base, base, base, "gateway"),
                    lambda *_: handoff(PendingRunRequest("", "")),
                    pending_actions=actions,
                    acknowledge=acknowledge if delivery.startswith("ack") else None,
                )
                registry = TypeRegistry()
                register_core_types(registry)
                engine = Engine(
                    schemas=build_schemas([PartnerNode]),
                    registry=registry,
                    worker=InProcessWorker(build_node_types([PartnerNode]), registry),
                    cache=MemoryLRUCache(),
                )
                runtime = replace(
                    engine.pin_execution(),
                    partner_nodes={
                        PartnerNode.schema().node_type: PartnerMetadata(False, (), (), {}, None)
                    },
                )
                engine._pin_execution = lambda: runtime

                async def prepare(job: Job) -> None:
                    await manager.prepare_run(job, {"issuer": base, "id": str(uuid4())})

                queue = JobQueue(engine, prepare_job=prepare, finish_run=manager.finish_run)
                queue.start()
                try:
                    job = queue.submit(
                        "client",
                        "pending",
                        Graph({"group": GraphNode(PartnerNode.define_schema().node_type)}),
                        ["group"],
                        principal_id="requester",
                    )
                    await asyncio.wait_for(entered.wait(), 10)
                    assert job.task is not None
                    if delivery.startswith("cancelled"):
                        queue.cancel("client", "pending")
                        await asyncio.sleep(0)
                        release.set()
                    done, _ = await asyncio.wait({job.task}, timeout=10)
                    assert done, "consent did not settle"
                    completed = delivery in {"timely", "acknowledged", "ack-past-pending"}
                    attempted = delivery in {
                        "crossing",
                        "ambiguous",
                        "timely",
                    } or delivery.startswith("ack")
                    expected = (
                        "cancelled"
                        if delivery.startswith("cancelled") or delivery == "ack-cancelled"
                        else "completed"
                        if completed
                        else "failed"
                    )
                    assert job.state == expected
                    assert dispatched == (["partner"] if completed else [])
                    assert set(registered) == ({str(claims["run_id"])} if attempted else set())
                    if delivery != "ambiguous":
                        assert len(registered) == int(attempted)
                    assert revoked == (
                        set() if "unrelated" in delivery or delivery == "expired" else {pass_id}
                    )
                    assert set(gateway_ended) == set(registered)
                    assert acknowledgements == ([pass_id] if delivery.startswith("ack") else [])
                finally:
                    release.set()
                    await queue.close()
        finally:
            journal.close()

    run_scenario(scenario())


@pytest.mark.parametrize("action", ["cancel", "shutdown"])
@pytest.mark.parametrize("delivery", ["abandoned", "late", "cancel-return"])
def test_queue_cancellation_drains_consent_without_dispatch(action: str, delivery: str) -> None:
    async def scenario() -> None:
        entered = asyncio.Event()
        release = asyncio.Event()
        stopped = asyncio.Event()
        dispatched: list[str] = []
        revoked: set[str] = set()
        handoffs: list[asyncio.Task[object]] = []
        pass_id = str(uuid4())
        claims: dict[str, object] = {}

        class PartnerNode(Node):
            @classmethod
            def define_schema(cls) -> NodeSchema:
                return NodeSchema(
                    "dinkster.remote.seedance.asset_group",
                    body=(Output("group", TypeExpr.concrete("STRING")),),
                )

            @classmethod
            async def execute(cls) -> dict[str, object]:
                dispatched.append("partner")
                return {"group": "must not run"}

        async def end_pass(request: web.Request) -> web.Response:
            assert request.headers["Authorization"] == "Bearer synthetic-renewal"
            revoked.add(request.match_info["pass_id"])
            return web.Response(status=204)

        async def introspect(request: web.Request) -> web.Response:
            return web.json_response(claims)

        async def receive_grant(
            binding: Mapping[str, str], calls: Sequence[Mapping[str, object]]
        ) -> tuple[Mapping[str, object], Mapping[str, object]]:
            assert binding["run_id"] and len(calls) == 1
            task = asyncio.current_task()
            assert task is not None
            handoffs.append(task)
            issued = int(time.time())
            claims.update(
                {
                    **binding,
                    "pass_id": pass_id,
                    "iss": base,
                    "aud": "gateway:run",
                    "purpose": "partner-run",
                    "iat": issued,
                    "exp": issued + 600,
                    "deadline": issued + 86400,
                    "manifest_digest": hashlib.sha256(b"{}").hexdigest(),
                }
            )
            entered.set()
            try:
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    if delivery != "cancel-return":
                        raise
                if delivery == "abandoned":
                    raise asyncio.CancelledError
                return {
                    "id": pass_id,
                    "access_token": "synthetic-access",
                    "renewal_token": "synthetic-renewal",
                }, {}
            finally:
                stopped.set()

        identity = web.Application()
        identity.router.add_post("/v1/run-passes/introspect", introspect)
        identity.router.add_delete("/v1/run-passes/{pass_id}", end_pass)
        async with TestServer(identity) as server:
            base = str(server.make_url("")).rstrip("/")
            manager = PartnerRuns(Services("test", base, base, base, "gateway"), receive_grant)
            registry = TypeRegistry()
            register_core_types(registry)
            engine = Engine(
                schemas=build_schemas([PartnerNode]),
                registry=registry,
                worker=InProcessWorker(build_node_types([PartnerNode]), registry),
                cache=MemoryLRUCache(),
            )
            from dataclasses import replace

            runtime = replace(
                engine.pin_execution(),
                partner_nodes={
                    PartnerNode.schema().node_type: PartnerMetadata(False, (), (), {}, None)
                },
            )
            engine._pin_execution = lambda: runtime

            async def prepare(job: Job) -> None:
                await manager.prepare_run(job, {"issuer": base, "id": str(uuid4())})

            queue = JobQueue(engine, prepare_job=prepare, finish_run=manager.finish_run)
            queue.start()
            job = queue.submit(
                "client",
                "pending",
                Graph({"group": GraphNode(PartnerNode.define_schema().node_type)}),
                ["group"],
            )
            closing: asyncio.Task[None] | None = None
            try:
                await asyncio.wait_for(entered.wait(), 10)
                assert job.task is not None
                if action == "cancel":
                    queue.cancel("client", "pending")
                    completion = job.task
                else:
                    closing = asyncio.create_task(queue.close())
                    completion = closing
                if delivery == "late":
                    # Queue shutdown must enter cancellation before consent returns.
                    await asyncio.sleep(0)
                    release.set()
                done, _ = await asyncio.wait({completion}, timeout=20)
                assert done, "cancelled consent blocked queue cancellation or shutdown"
                assert job.state == "cancelled"
                assert stopped.is_set()
                assert dispatched == []
                assert revoked == (set() if delivery == "abandoned" else {pass_id})
                assert all(task.done() for task in handoffs)
            finally:
                # Release the broken implementation too, so a failed regression cannot hang pytest.
                release.set()
                await queue.close()
                if closing is not None:
                    await closing

    run_scenario(scenario())


@pytest.mark.parametrize("cleanup_failed", [False, True])
def test_duplicate_cancel_preserves_cleanup_failure(cleanup_failed: bool) -> None:
    async def scenario() -> None:
        entered, finishing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def prepare(job: Job) -> None:
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if cleanup_failed:
                    raise ExecutionError(
                        NodeError("node", "test.node", "cleanup unconfirmed")
                    ) from None
                raise

        async def finish(run_id: str) -> None:
            finishing.set()
            await release.wait()

        registry = TypeRegistry()
        register_core_types(registry)
        engine = Engine(
            schemas={},
            registry=registry,
            worker=InProcessWorker({}, registry),
            cache=MemoryLRUCache(),
        )
        queue = JobQueue(engine, prepare_job=prepare, finish_run=finish)
        queue.start()
        try:
            job = queue.submit("client", "pending", Graph({}), [])
            await asyncio.wait_for(entered.wait(), 5)
            queue.cancel("client", "pending")
            await asyncio.wait_for(finishing.wait(), 5)
            queue.cancel("client", "pending")
            await asyncio.sleep(0)
            release.set()
            assert job.task is not None
            await asyncio.gather(job.task, return_exceptions=True)
            assert job.state == ("failed" if cleanup_failed else "cancelled")
            assert (job.error or {}).get("message") == (
                "cleanup unconfirmed" if cleanup_failed else None
            )
        finally:
            release.set()
            await queue.close()

    run_scenario(scenario())
