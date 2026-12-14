"""Unlabelled external-pack rows for real editor presentation checks."""

from __future__ import annotations

from collections.abc import Mapping

from dinkster_api.v1 import (
    Group,
    Input,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    TypeExpr,
)


class RowNames(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        number = TypeExpr.concrete("FLOAT")
        widget = NumberWidget(step=0.1)
        return NodeSchema(
            node_type="example-row-names.names",
            display_name="Fixture row names",
            category="examples",
            body=(
                Input("noise_seed", number, default=7.0, widget=widget),
                Input("Strength", number, default=0.5, widget=widget),
                Input("VAE", number, default=1.0, widget=widget),
                Input("Blur_Radius_px", number, default=2.0, widget=widget),
                Input(
                    "a_very_long_raw_input_name_that_needs_truncation"
                    "_at_the_default_node_width_without_changing_the_stored_name",
                    number,
                    default=3.0,
                    widget=widget,
                ),
                Group(
                    "advanced",
                    value=Input("extra_value", number, default=4.0, widget=widget),
                    keys=Numbered("item"),
                    min_members=1,
                ),
                Output("FLOAT", number),
            ),
        )

    @classmethod
    def execute(cls, **inputs: object) -> Mapping[str, object]:
        return cls.outputs(FLOAT=inputs["Strength"])


NODES = [RowNames]
