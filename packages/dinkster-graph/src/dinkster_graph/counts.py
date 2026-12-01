"""Known workflow list counts, without execution or held run/file estimates."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from typing import cast

from dinkster_schema import NodeSchema, OutputListCount, TypeExpr
from dinkster_schema.automatic import work_out_automatic
from dinkster_schema.body import Count, Formula, Group, scope_rows
from dinkster_schema.flatten import Flattened, FlattenError, flatten_body, site_evaluator
from dinkster_schema.formula import UNKNOWN, FormulaRefused

from .model import Graph, GraphNode, Link, RegionNode, TypedLiteral, is_link, literal_value


class _CountDependency(Exception):
    def __init__(self, key: tuple[str, str, str]) -> None:
        self.key = key


class ListCounts:
    def __init__(
        self,
        graph: Graph,
        schemas: Mapping[str, NodeSchema],
        *,
        on_input_read: Callable[[str, str], None] | None = None,
    ) -> None:
        self.graph = graph
        self.schemas = schemas
        self.on_input_read = on_input_read
        # Whole-node flattening must not report unrelated membership dependencies.
        self.structure_counts = self if on_input_read is None else ListCounts(graph, schemas)
        self.children: dict[str, ListCounts] = {}
        self.flat: dict[str, Flattened | None] = {}
        self.reading: set[tuple[str, str, str]] = set()
        self.counts: dict[tuple[str, str, str], int | None] = {}

    @cached_property
    def output_types(self) -> dict[str, dict[str, TypeExpr]]:
        from .validate import graph_output_types

        return graph_output_types(self.graph, self.schemas)

    def _flat(self, node_id: str, node: GraphNode) -> Flattened | None:
        if node_id not in self.flat:
            schema = self.schemas.get(node.node_type)
            self.flat[node_id] = None
            if schema is not None:
                try:
                    self.flat[node_id] = flatten_body(
                        schema.body or schema.inputs,
                        node.inputs,
                        node.output_members,
                        node.slot_variants,
                        tables=schema.tables,
                        derived=schema.derived,
                        linked=is_link,
                        literal=literal_value,
                    )
                    # Keep the declared inputs available while group counts read
                    # this same node's incoming wires.
                    self.flat[node_id] = flatten_body(
                        schema.body or schema.inputs,
                        node.inputs,
                        node.output_members,
                        node.slot_variants,
                        tables=schema.tables,
                        derived=schema.derived,
                        linked=is_link,
                        literal=literal_value,
                        list_count_of=lambda path: self.structure_counts.input(node_id, path),
                    )
                except FlattenError:
                    self.flat[node_id] = None
                except _CountDependency:
                    del self.flat[node_id]
                    raise
        return self.flat[node_id]

    def input(self, path: str, input_id: str) -> int | None:
        node_id, separator, rest = path.partition("/")
        node = self.graph.nodes.get(node_id)
        if separator:
            if not isinstance(node, RegionNode):
                return None
            if node_id not in self.children:

                def read(child: str, port: str) -> None:
                    if self.on_input_read is not None:
                        self.on_input_read(f"{node_id}/{child}", port)

                self.children[node_id] = ListCounts(node.body, self.schemas, on_input_read=read)
            return self.children[node_id].input(rest, input_id)
        if not isinstance(node, GraphNode) or (flat := self._flat(node_id, node)) is None:
            return None
        spec = next((item for item in flat.inputs if item.id == input_id), None)
        if spec is None:
            return None
        cardinality = spec.type.cardinality()
        if cardinality == "unknown":
            value = node.inputs.get(input_id)
            if isinstance(value, Link):
                expr = self.output_types.get(value.node_id, {}).get(value.output_id)
                cardinality = "unknown" if expr is None else expr.cardinality()
            elif isinstance(value, TypedLiteral):
                cardinality = TypeExpr.runtime_cardinality(value.type_id)
        if cardinality != "list":
            return None
        return self._count(node_id, "input", input_id)

    def _count(self, node_id: str, side: str, port: str) -> int | None:
        key = (node_id, side, port)
        if key in self.counts:
            return self.counts[key]
        if key in self.reading:
            return None
        if self.reading:
            raise _CountDependency(key)
        pending = [key]
        try:
            while pending:
                current = pending[-1]
                self.reading.add(current)
                try:
                    count = self._read(*current)
                except _CountDependency as dependency:
                    pending.append(dependency.key)
                    continue
                self.counts[current] = (
                    count if type(count) is int and 0 <= count <= 2**53 - 1 else None
                )
                if current[1] == "input":
                    # Membership flattened while this input was pending used
                    # its fallback; rebuild it with the settled count.
                    self.flat.pop(current[0], None)
                pending.pop()
                self.reading.remove(current)
            return self.counts[key]
        finally:
            self.reading.clear()

    def _read(self, node_id: str, side: str, port: str) -> int | None:
        node = self.graph.nodes.get(node_id)
        if not isinstance(node, GraphNode):
            return None
        if self.on_input_read is not None and (schema := self.schemas.get(node.node_type)):
            evaluator = site_evaluator(
                node.inputs,
                node.output_members,
                node.slot_variants,
                {},
                tables=schema.tables,
                derived=schema.derived,
                linked=is_link,
                literal=literal_value,
                in_use={},
            )
            for dependency in evaluator.port_dependencies(schema.body or schema.inputs, port):
                self.on_input_read(node_id, dependency)
                self.input(node_id, dependency)
        flat = self._flat(node_id, node)
        if flat is None:
            return None
        if side == "input":
            spec = next((item for item in flat.inputs if item.id == port), None)
            if spec is None:
                return None
            if self.on_input_read is not None:
                self.on_input_read(node_id, port)
            value = node.inputs.get(port, spec.default)
            if isinstance(value, Link):
                return self._count(value.node_id, "output", value.output_id)
            if is_link(value) or (port not in node.inputs and spec.automatic is not None):
                return None
            cardinality = (
                TypeExpr.runtime_cardinality(value.type_id)
                if isinstance(value, TypedLiteral)
                else spec.type.cardinality()
            )
            value = literal_value(value)
            if value is None:
                return None
            if cardinality == "list" or spec.accepts_list and isinstance(value, (list, tuple)):
                return (
                    len(cast("Sequence[object]", value))
                    if isinstance(value, (list, tuple))
                    else None
                )
            return 1 if cardinality == "scalar" else None
        output = next((item for item in flat.outputs if item.id == port), None)
        if output is None or output.optional:
            return None
        expr = self.output_types.get(node_id, {}).get(port, output.type)
        if expr.cardinality() == "scalar":
            return 1
        if expr.cardinality() != "list":
            return None
        source = output.list_count
        if type(source) is int:
            return source
        if isinstance(source, OutputListCount):
            if source.group is None:
                return self.input(node_id, source.input)
            schema = self.schemas[node.node_type]
            group = next(
                (
                    row
                    for row in scope_rows(schema.body)
                    if isinstance(row, Group) and row.id == source.group
                ),
                None,
            )
            if group is None:
                return None
            if isinstance(group.grows, Count):
                size = self._formula(node_id, node, flat, port, group.grows.formula)
                if type(size) is not int or size < 0:
                    return None
            members = dict(flat.members).get(source.group, ())
            total = 0
            for member in members:
                path = f"{source.group}.{member}" + (
                    f".{source.input}" if group.value is None else ""
                )
                spec = next((item for item in flat.inputs if item.id == path), None)
                if (
                    spec is not None
                    and not spec.required
                    and path not in node.inputs
                    and spec.default is None
                ):
                    continue
                count = self._count(node_id, "input", path)
                if count is None:
                    return None
                total += count
            return total if len(members) >= group.min_members else None
        if isinstance(source, Formula):
            return self._formula(node_id, node, flat, port, source)
        return None

    def _formula(
        self, node_id: str, node: GraphNode, flat: Flattened, port: str, formula: Formula
    ) -> int | None:
        schema = self.schemas[node.node_type]
        site = next((site for site in flat.output_sites if site.output.id == port), None)
        if site is None:
            return None
        try:
            declared_automatic = {
                site.input.id for site in flat.sites if site.input.automatic is not None
            }
            stored = dict(node.inputs)
            for key in node.automatic_inputs:
                if key in declared_automatic:
                    stored.pop(key, None)
                else:
                    # A replacement can copy a run value to a non-automatic field.
                    stored[key] = UNKNOWN
            in_use: dict[str, object] = {}
            evaluator = site_evaluator(
                stored,
                node.output_members,
                node.slot_variants,
                dict(flat.choices),
                tables=schema.tables,
                derived=schema.derived,
                linked=is_link,
                literal=literal_value,
                in_use=in_use,
                list_count_of=lambda path: self.input(node_id, path),
                known_only=True,
            )
            dependencies = evaluator.dependencies(formula, site)
            outcomes = work_out_automatic(
                schema.body or schema.inputs,
                stored,
                node.output_members,
                node.slot_variants,
                tables=schema.tables,
                derived=schema.derived,
                linked=is_link,
                literal=literal_value,
                list_count_of=lambda path: self.input(node_id, path),
                known_only=True,
                input_ids=dependencies,
            )
            in_use.update(
                (
                    key,
                    outcome.value
                    if outcome.worked_out
                    and (
                        key not in node.automatic_inputs
                        or outcome.value == literal_value(node.inputs.get(key))
                    )
                    else UNKNOWN,
                )
                for key, outcome in outcomes.items()
            )
            if self.on_input_read is not None:
                # A correction can select another branch before this count is used.
                for dependency in dependencies:
                    self.on_input_read(node_id, dependency)
                    self.input(node_id, dependency)
            evaluated = evaluator.formula(formula, site)
            return evaluated if type(evaluated) is int else None
        except (FlattenError, FormulaRefused):
            return None
