"""Points preserve frame order, visibility and source-pixel meaning in transport."""

import json

from dinkster_values import POINTS_TYPE, Point, Points, TypeRegistry
from dinkster_values.registry import register_core_types


def test_points_transport_preserves_frames_and_scales_each_axis() -> None:
    registry = TypeRegistry()
    register_core_types(registry)
    source = Points(320, 80, ((Point(12, 30), Point(200, 40, False)), (), (Point(16, 20),)))
    spec = registry.spec(POINTS_TYPE)
    received = spec.decode(spec.encode(source))
    assert isinstance(received, Points)
    scaled = received.scaled(160, 240)
    assert scaled.frames == ((Point(6, 90), Point(100, 120, False)), (), (Point(8, 60),))
    preview = registry.render(registry.wrap(POINTS_TYPE, scaled), "points")
    assert json.loads(preview.data) == {
        "width": 160,
        "height": 240,
        "frames": [
            [{"x": 6, "y": 90, "visible": True}, {"x": 100, "y": 120, "visible": False}],
            [],
            [{"x": 8, "y": 60, "visible": True}],
        ],
    }
