"""A schema declaration is decoded again whenever it is not the one decoded before."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from dinkster_schema import Input, NodeSchema, Output, TypeExpr, schema_to_wire
from dinkster_workers.decoded_schemas import decode_schema


def test_only_an_identical_declaration_reuses_an_earlier_decoding() -> None:
    wire = schema_to_wire(
        NodeSchema(
            "test.decoded_once",
            body=(
                Input("count", TypeExpr.concrete("INT"), default=1),
                Output("out", TypeExpr.concrete("INT")),
            ),
        )
    )
    first = decode_schema(wire)

    def default(schema: NodeSchema) -> object:
        count = schema.body[0]
        assert isinstance(count, Input)
        return count.default

    assert default(first) == 1

    # The same declaration with its keys in another order, as a catalog writes it.
    reordered = json.loads(json.dumps(wire, sort_keys=True))
    assert list(reordered) != list(wire) and decode_schema(reordered) is first

    def with_default(value: object) -> dict[str, Any]:
        changed: dict[str, Any] = copy.deepcopy(dict(wire))
        changed["body"][0]["default"] = value
        return changed

    assert default(decode_schema(with_default(2))) == 2
    # Equal in Python, different as declarations.
    assert type(default(decode_schema(with_default(1.0)))) is float
    assert type(default(decode_schema(with_default(1)))) is int
    # A tuple has the text of a list without being that JSON value.
    assert type(default(decode_schema(with_default([1, 2])))) is list
    assert type(default(decode_schema(with_default((1, 2))))) is tuple

    # A declaration that does not decode is refused every time it is offered.
    broken = copy.deepcopy(wire)
    broken["schemaVersion"] = "3"
    for _ in range(2):
        with pytest.raises(ValueError, match="unsupported schemaVersion"):
            decode_schema(broken)
