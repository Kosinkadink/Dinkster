"""Exercise repeat regions through HTTP with first-party CPU image nodes.

Run through scripts/develop.py run, with isolated DINKSTER_HOME,
XDG_DATA_HOME and TMPDIR. Supply an existing lane data directory, an unused
port and a dinkster-nodes checkout. No model weights or GPU are needed.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from pathlib import Path

from aiohttp import ClientSession, web
from dinkster_api.v1 import CORE_BOOLEAN, CORE_INT, IMAGE_TYPE, register_media_types
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import (
    PORTS_NODE_ID,
    Graph,
    GraphNode,
    Link,
    RegionNode,
    RegionOutput,
    TypedLiteral,
    graph_to_wire,
)
from dinkster_library import LibraryClient
from dinkster_schema import (
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    build_node_types,
    build_schemas,
)
from dinkster_server import HistoryStore, create_app
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--nodes-root", required=True, type=Path)
parser.add_argument("--data", required=True, type=Path)
parser.add_argument("--port", required=True, type=int)
ARGS = parser.parse_args()
PACKS = ARGS.nodes_root / "packages"


for package in ("dinkster-pack-helpers", "dinkster-nodes-media", "dinkster-nodes-utilities"):
    sys.path.insert(0, str(PACKS / package / "src"))
image = importlib.import_module("dinkster_media.image.ported.image_core")
size = importlib.import_module("dinkster_media.image.size")
math = importlib.import_module("dinkster_utilities.math")
INT = TypeExpr.concrete(CORE_INT)
IMAGE = TypeExpr.concrete(IMAGE_TYPE)


class SeedProbe(Node):
    @classmethod
    def define_schema(cls):
        return NodeSchema(
            node_type="acceptance.seed",
            body=(
                Input("value", INT, widget=NumberWidget(min=0, max=65535), seed=True),
                Input("index", INT, default=0),
                Input("fail", TypeExpr.concrete(CORE_BOOLEAN), default=False),
                Output("value", INT),
            ),
        )

    @classmethod
    def execute(cls, *, value, index, fail):
        if fail and index == 2:
            raise ValueError("Intentional later-round failure")
        return cls.outputs(value=value)


NODES = (
    image.EmptyImage,
    size.Resize,
    size.ImageInfo,
    math.ComfyMathExpression,
    SeedProbe,
)
SCHEMAS = build_schemas(NODES)


def port(name):
    return Link(PORTS_NODE_ID, name)


def make_engine(on_event):
    registry = TypeRegistry()
    register_core_types(registry)
    register_media_types(registry)
    return Engine(
        schemas=SCHEMAS,
        registry=registry,
        worker=InProcessWorker(build_node_types(NODES), registry),
        cache=MemoryLRUCache(),
        on_event=on_event,
    )


def expression(text, value):
    return GraphNode(
        "dinkster.utilities.math_expression",
        {
            "expression": text,
            "values.a": TypedLiteral(CORE_INT, value) if isinstance(value, int) else value,
        },
    )


def image_graph(factor, *, times=None, until=None, limit=None, wired=False):
    if limit is not None:
        assert times is None
        times = limit
    body = Graph(
        nodes={
            "resize": GraphNode(
                "dinkster.image.resize",
                {"input": port("image"), "method": "nearest-exact", "to.scale": factor},
                slot_variants={"to": "scale"},
            ),
            "size": GraphNode("dinkster.image.info", {"image": Link("resize", "output")}),
        }
    )
    if until is not None:
        body.nodes["stop"] = expression(f"a < {until}", Link("size", "width"))
    ports = {"image": IMAGE}
    inputs = {"image": Link("start", "IMAGE")}
    if times is not None:
        ports["times"] = INT
        inputs["times"] = Link("count", "INT") if wired else times
    repeat = RegionNode(
        kind="repeat",
        body=body,
        ports=ports,
        inputs=inputs,
        state_ports=("image",),
        count_port="times" if times is not None else None,
        until_source=Link("stop", "BOOL") if until is not None else None,
        outputs={
            "image": RegionOutput(Link("resize", "output"), "state"),
            "widths": RegionOutput(Link("size", "width")),
            "width": RegionOutput(Link("size", "width"), "last"),
        },
    )
    return Graph(
        nodes={
            "start": GraphNode(
                "dinkster.image.empty_image", {"width": 16, "height": 8, "color": 0xCC3300}
            ),
            "count": expression("a + 1", 2),
            "loop": repeat,
            "after": expression("a + 1000", Link("loop", "width")),
        }
    )


async def main():
    helper = LibraryClient(ARGS.data / "repeat-http-library")
    history = HistoryStore(helper, accepted_path=ARGS.data / "repeat-http-accepted.sqlite")
    runner = web.AppRunner(create_app(make_engine, SCHEMAS, history=history))
    await runner.setup()
    await web.TCPSite(runner, "0.0.0.0", ARGS.port).start()
    origin = f"http://127.0.0.1:{ARGS.port}"
    cases = [
        ("three-upscales", image_graph(2.0, times=3), [32, 64, 128], False),
        ("executing-wired-count", image_graph(2.0, times=3, wired=True), [32, 64, 128], False),
        ("until-image-under-size", image_graph(0.5, until=5, limit=6), [8, 4], False),
        ("until-limit", image_graph(0.5, until=1, limit=2), [8, 4], True),
    ]
    each = RegionNode(
        kind="repeat",
        body=Graph(
            nodes={
                "value": expression("a + 1", port("item")),
                "stop": expression("a == 4", Link("value", "INT")),
            }
        ),
        ports={"item": INT},
        inputs={"item": [2, 3, 8]},
        element_ports=("item",),
        until_source=Link("stop", "BOOL"),
        outputs={"widths": RegionOutput(Link("value", "INT"))},
    )
    cases.append(("until-each-item", Graph(nodes={"loop": each}), [3, 4], False))
    try:
        async with ClientSession() as client:
            for name, graph, expected, at_limit in cases:
                async with client.post(
                    f"{origin}/api/jobs",
                    json={
                        "clientId": "loop-1763",
                        "jobId": name,
                        "graph": graph_to_wire(graph),
                        "cacheEnabled": False,
                        "targets": ["loop", "after"] if "after" in graph.nodes else ["loop"],
                    },
                ) as response:
                    accepted = await response.json()
                    assert response.status == 202, accepted
                ref = accepted["jobRef"]
                async with asyncio.timeout(120):
                    while True:
                        async with client.get(f"{origin}/api/jobs/by-ref/{ref}") as response:
                            job = await response.json()
                        if job["state"] not in ("queued", "running"):
                            break
                        await asyncio.sleep(0.05)
                assert job["state"] == "completed", job
                outputs = job["outputs"]["loop"]
                actual = [element["value"] for element in outputs["widths"]["elements"]]
                assert actual == expected, (actual, expected)
                assert not job["cached"], job
                if "after" in graph.nodes:
                    assert job["outputs"]["after"]["INT"]["value"] == expected[-1] + 1000
                    width = expected[-1]
                    assert outputs["image"]["meta"]["shape"] == [1, width // 2, width, 3]
                if name == "executing-wired-count":
                    assert "count" in job["executed"], job
                async with client.get(f"{origin}/api/jobs/by-ref/{ref}/events?after=0") as response:
                    events = (await response.json())["events"]
                finished = [e["detail"] for e in events if e["type"] == "region_finished"]
                assert len(finished) == 1, finished
                assert finished[0]["iterations"] == len(expected), finished
                assert finished[0]["stoppedAtLimit"] is at_limit, finished
                print(
                    json.dumps({"case": name, "job": job, "regionFinished": finished}), flush=True
                )
            for nested, fail in ((False, False), (True, False), (False, True)):
                inner = RegionNode(
                    kind="repeat",
                    body=Graph(
                        nodes={
                            "source": GraphNode(
                                "acceptance.seed",
                                {"value": 7, "index": port("index"), "fail": fail},
                            ),
                            "receiver": GraphNode(
                                "acceptance.seed", {"value": Link("source", "value")}
                            ),
                            "fixed": GraphNode(
                                "acceptance.seed", {"value": 7}, fixed_seed_inputs=("value",)
                            ),
                        }
                    ),
                    ports={"times": INT, "state": INT},
                    inputs={"times": 3 if nested else 4, "state": 0},
                    count_port="times",
                    state_ports=("state",),
                    outputs={
                        **{
                            name: RegionOutput(Link(name, "value"))
                            for name in ("source", "receiver", "fixed")
                        },
                        "state": RegionOutput(port("state"), "state"),
                    },
                )
                loop = (
                    RegionNode(
                        kind="repeat",
                        body=Graph(nodes={"inner": inner}),
                        ports={"times": INT},
                        inputs={"times": 2},
                        count_port="times",
                        outputs={
                            name: RegionOutput(Link("inner", name), "flatten")
                            for name in ("source", "receiver", "fixed")
                        },
                    )
                    if nested
                    else inner
                )
                expected = (
                    [7, 7569, 17525, 19150, 64960, 15374] if nested else [7, 37824, 26238, 20600]
                )
                for rerun in range(2 if not fail else 1):
                    name = f"seed-nested-{nested}-fail-{fail}-run-{rerun}"
                    async with client.post(
                        f"{origin}/api/jobs",
                        json={
                            "clientId": "loop-1763",
                            "jobId": name,
                            "scope": "local",
                            "graph": graph_to_wire(Graph(nodes={"loop": loop})),
                            "cacheEnabled": False,
                            "targets": ["loop"],
                        },
                    ) as response:
                        accepted = await response.json()
                        assert response.status == 202, accepted
                    ref = accepted["jobRef"]
                    async with asyncio.timeout(120):
                        while True:
                            async with client.get(f"{origin}/api/jobs/by-ref/{ref}") as response:
                                job = await response.json()
                            if job["state"] not in ("queued", "running"):
                                break
                            await asyncio.sleep(0.05)
                    assert job["state"] == ("failed" if fail else "completed"), job
                    records = [r for r in job["automaticValues"] if r.get("source") == "round-seed"]
                    paths = (
                        [(i, j) for i in range(2) for j in range(3)]
                        if nested
                        else [(i,) for i in range(3 if fail else 4)]
                    )
                    assert sorted((tuple(r["roundNumbers"]), r["value"]) for r in records) == list(
                        zip(paths, expected[: len(paths)], strict=True)
                    ), records
                    if not fail:
                        for output in ("source", "receiver", "fixed"):
                            values = [
                                v["value"] for v in job["outputs"]["loop"][output]["elements"]
                            ]
                            assert values == (
                                [7] * len(expected) if output == "fixed" else expected
                            ), values
                    async with client.get(
                        f"{origin}/api/history/{job['runId']}?scope=local"
                    ) as response:
                        detail = await response.json()
                        assert response.status == 200, detail
                    assert detail["automaticValues"] == job["automaticValues"], detail
                    print(
                        json.dumps(
                            {
                                "case": name,
                                "state": job["state"],
                                "records": records,
                                "historyRetained": True,
                            }
                        ),
                        flush=True,
                    )
    finally:
        await runner.cleanup()
        helper.close()


asyncio.run(main())
