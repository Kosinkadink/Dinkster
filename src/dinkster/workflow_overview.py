"""Bounded root geometry for the development Home inspection relay."""

from __future__ import annotations

import json
import re

MAX_OVERVIEW = 7168
OVERVIEW_FORMAT = "root-overview-v1"


def _validate(view: dict) -> None:
    nodes, links = view["nodes"], view["links"]
    if (
        set(view) != {"nodes", "links"}
        or not isinstance(nodes, list)
        or not 1 <= len(nodes) <= 256
        or not isinstance(links, list)
        or len(links) > 256
    ):
        raise ValueError
    for node in nodes:
        if (
            not isinstance(node, dict)
            or set(node) != {"label", "x", "y"}
            or not isinstance(node["label"], str)
            or not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,2048}", node["label"])
            or not all(type(n) in (int, float) and abs(n) <= 1e7 for n in (node["x"], node["y"]))
        ):
            raise ValueError
    for link in links:
        if (
            not isinstance(link, dict)
            or set(link) != {"from", "to"}
            or not all(type(i) is int and 0 <= i < len(nodes) for i in link.values())
        ):
            raise ValueError


def project_overview(data: bytes) -> bytes:
    """Project only the verified local original. Never serialize nested graph names."""
    try:
        doc = json.loads(data)
        root = doc["root"]
        graph = doc["graphs"][root]
        positions = doc["view"]["graphs"][root]["nodes"]
        if len(graph["nodes"]) > 256 or len(graph["links"]) > 256:
            raise ValueError
        nodes = []
        indices: dict[str, int] = {}
        for key, node in graph["nodes"].items():
            position = positions[key]["position"]
            kind = node["type"]
            indices[key] = len(nodes)
            nodes.append(
                {
                    "label": "Subgraph" if kind.startswith("#") else kind,
                    "x": position["x"],
                    "y": position["y"],
                }
            )
        links = [
            {"from": indices[link["from"]["node"]], "to": indices[link["to"]["node"]]}
            for link in graph["links"].values()
        ]
        view = {"nodes": nodes, "links": links}
        _validate(view)
        encoded = json.dumps(view, separators=(",", ":")).encode()
        if len(encoded) > MAX_OVERVIEW:
            raise ValueError
        return encoded
    except (KeyError, AttributeError, TypeError, ValueError, RecursionError):
        raise ValueError("Unsupported workflow overview") from None


def decode_overview(data: bytes) -> dict[str, object]:
    try:
        view = json.loads(data)
        _validate(view)
        return view
    except (KeyError, TypeError, ValueError, RecursionError):
        raise ValueError("Invalid workflow overview") from None
