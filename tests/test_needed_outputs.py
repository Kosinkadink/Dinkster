"""Run-selected outputs are recoverable across worker boundaries and cache hits."""

from collections.abc import Mapping
from pathlib import Path

import pytest
from dinkster_api.v1 import CORE_INT, Input, Node, NodeSchema, Output, TypeExpr, needed_outputs
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, EngineEvent
from dinkster_graph import Graph, GraphNode, Link, RegionNode, RegionOutput
from dinkster_schema import build_node_types, build_schemas
from dinkster_values import TypeRegistry, list_children, register_core_types
from dinkster_workers import InProcessWorker, IsolatedWorker, RemoteWorker

from tests.async_scenarios import run_scenario


class Components(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        integer = TypeExpr.concrete(CORE_INT)
        return NodeSchema(
            node_type="demand.components",
            body=(Output("cheap", integer), Output("expensive", integer)),
        )

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        needed = needed_outputs()
        return cls.outputs(
            **{
                name: value
                for name, value in {"cheap": 17, "expensive": 83}.items()
                if needed is None or name in needed
            }
        )


class Consume(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        integer = TypeExpr.concrete(CORE_INT)
        return NodeSchema(
            node_type="demand.consume", body=(Input("value", integer), Output("result", integer))
        )

    @classmethod
    def execute(cls, value: int) -> Mapping[str, object]:
        return cls.outputs(result=value * 3)


NODES = [Components, Consume]


@pytest.mark.parametrize("worker_kind", ["in-process", "isolated", "remote"])
def test_later_run_makes_previously_unneeded_output(tmp_path: Path, worker_kind: str) -> None:
    from test_remote import TOKEN, start_service, stop_service

    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        service = None
        worker: InProcessWorker | IsolatedWorker | RemoteWorker
        if worker_kind == "in-process":
            worker = InProcessWorker(build_node_types(NODES), registry)
        else:
            manifest = tmp_path / "dinkster-pack.toml"
            manifest.write_text(
                '[pack]\nname = "demand"\nnamespaces = ["demand"]\n'
                '[pack.entry]\nnodes = "tests.test_needed_outputs:NODES"\n',
                encoding="ascii",
            )
            root = Path(__file__).resolve().parent.parent
            if worker_kind == "isolated":
                worker = IsolatedWorker(manifest, registry, extra_env={"PYTHONPATH": str(root)})
            else:
                service, host, port = await start_service(manifest, tmp_path, pythonpath=(root,))
                worker = RemoteWorker(host, port, TOKEN, registry, name="demand")
        try:
            await worker.start()
            events: list[EngineEvent] = []
            engine = Engine(
                schemas=build_schemas(NODES),
                worker=worker,
                registry=registry,
                cache=MemoryLRUCache(),
                on_event=events.append,
            )
            graph = Graph(
                {
                    "source": GraphNode("demand.components"),
                    "cheap": GraphNode("demand.consume", {"value": Link("source", "cheap")}),
                    "expensive": GraphNode(
                        "demand.consume", {"value": Link("source", "expensive")}
                    ),
                }
            )
            first = await engine.run(graph, ["cheap"])
            assert first.outputs["cheap"]["result"].resolve() == 51
            assert set(first.executed) == {"source", "cheap"}
            source = next(
                event
                for event in events
                if event.node_id == "source" and event.kind == "node_finished"
            )
            assert source.detail["unmadeOutputs"] == ["expensive"]
            replay = await engine.run(graph, ["cheap"])
            assert replay.outputs["cheap"]["result"].resolve() == 51
            assert set(replay.cached) == {"source", "cheap"}
            later = await engine.run(graph, ["expensive"])
            assert later.outputs["expensive"]["result"].resolve() == 249
            assert set(later.executed) == {"source", "expensive"}
            direct = await engine.run(graph, ["source"])
            assert {name: value.resolve() for name, value in direct.outputs["source"].items()} == {
                "cheap": 17,
                "expensive": 83,
            }
            smaller = await engine.run(graph, ["cheap"])
            assert smaller.outputs["cheap"]["result"].resolve() == 51
            assert set(smaller.cached) == {"source", "cheap"}
        finally:
            await worker.close()
            if service is not None:
                await stop_service(service)

    run_scenario(scenario())


def test_caller_and_region_bindings_select_only_needed_outputs() -> None:
    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        worker = InProcessWorker(build_node_types(NODES), registry)
        events: list[EngineEvent] = []
        engine = Engine(
            schemas=build_schemas(NODES),
            worker=worker,
            registry=registry,
            cache=MemoryLRUCache(),
            on_event=events.append,
        )
        direct = await engine.run(
            Graph({"source": GraphNode("demand.components")}),
            ["source"],
            requested_outputs={"source": ["cheap"]},
        )
        assert {name: value.resolve() for name, value in direct.outputs["source"].items()} == {
            "cheap": 17
        }
        region = RegionNode(
            kind="map",
            body=Graph({"source": GraphNode("demand.components")}),
            ports={"item": TypeExpr.concrete(CORE_INT)},
            inputs={"item": [3, 5]},
            element_ports=("item",),
            outputs={
                "rates": RegionOutput(Link("source", "cheap")),
                "frames": RegionOutput(Link("source", "expensive")),
            },
        )
        result = await engine.run(
            Graph({"region": region}), ["region"], requested_outputs={"region": ["rates"]}
        )
        assert set(result.outputs["region"]) == {"rates"}
        children = list_children(result.outputs["region"]["rates"])
        assert children is not None
        assert [child.resolve() for child in children] == [17, 17]
        observations = [
            event.detail["unmadeOutputs"]
            for event in events
            if event.kind == "node_finished"
            and event.node_id is not None
            and event.node_id.startswith("region[")
        ]
        assert observations == [["expensive"], ["expensive"]]

    run_scenario(scenario())
