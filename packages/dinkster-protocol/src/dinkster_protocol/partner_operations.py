"""Bounded partner operations, never worker-selected HTTP or signing authority."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol, cast

from dinkster_schema import ComboOption, ComboWidget, NodeSchema, NumberWidget
from dinkster_values import (
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    MASK_TYPE,
)

PARTNER_OPERATIONS_VERSION = 1
PARTNER_CHUNK_BYTES = 1024 * 1024
PARTNER_DOCUMENT_BYTES = 256 * 1024
PARTNER_MEDIA_BYTES = 64 * 1024 * 1024
PARTNER_OPERATIONS = frozenset({"submit", "poll", "cancel", "upload", "read"})


@dataclass(frozen=True)
class PartnerMetadata:
    """Validated host policy from the configured Gateway, never a worker claim."""

    generation: bool
    selectors: tuple[str, ...]
    presence: tuple[str, ...]
    native_asset_inputs: Mapping[str, str]
    unit: str | None
    rules: Mapping[str, object] = field(default_factory=dict[str, object])

    @classmethod
    def from_wire(cls, value: object, schema: NodeSchema) -> PartnerMetadata:
        if not isinstance(value, dict):
            raise ValueError("Partner metadata must be an object")
        document = cast(dict[str, object], value)
        required = {
            "version",
            "generation",
            "selectors",
            "presence",
            "nativeAssetInputs",
            "unit",
        }
        optional = {"limits", "excludes", "requiresSingle", "overrides"}
        if required - set(document) or set(document) - required - optional:
            raise ValueError("Invalid partner metadata fields")
        if type(document["version"]) is not int or document["version"] != 1:
            raise ValueError("Unsupported partner metadata version")
        generation, unit = document["generation"], document["unit"]
        if type(generation) is not bool or unit not in ("image", "video", None):
            raise ValueError("Invalid partner generation policy")
        groups: list[tuple[str, ...]] = []
        for name in ("selectors", "presence"):
            items = document[name]
            if not isinstance(items, list):
                raise ValueError("Partner metadata names undeclared inputs")
            names: list[str] = []
            for item in cast(list[object], items):
                if not isinstance(item, str) or schema.input(item) is None or item in names:
                    raise ValueError("Partner metadata names undeclared inputs")
                names.append(item)
            groups.append(tuple(names))
        if set(groups[0]) & set(groups[1]):
            raise ValueError("Partner selectors and presence must be disjoint")
        native = document["nativeAssetInputs"]
        if not isinstance(native, dict):
            raise ValueError("Invalid partner native inputs")
        accepted: dict[str, str] = {}
        for name, kind in cast(dict[object, object], native).items():
            if (
                not isinstance(name, str)
                or not isinstance(kind, str)
                or kind not in (IMAGE_TYPE, MASK_TYPE)
            ):
                raise ValueError("Invalid partner native input type")
            spec = schema.input(name)
            target = spec.type if spec is not None else None
            if target is not None and target.kind == "list":
                target = target.element
            if (
                target is None
                or target.kind != "asset"
                or target.element is None
                or (target.element.runtime_type_id() != kind)
            ):
                raise ValueError("Partner native input does not match its asset schema")
            accepted[name] = kind
        rules: dict[str, object] = {}
        for rule in optional & set(document):
            raw = document[rule]
            if not isinstance(raw, dict):
                raise ValueError("Partner rules must be objects")
            values: dict[str, object] = {}
            for name, item in cast(dict[object, object], raw).items():
                if not isinstance(name, str) or schema.input(name) is None:
                    raise ValueError("Partner rule must name a declared input")
                spec = schema.input(name)
                if rule == "limits":
                    if (
                        type(item) is not int
                        or item < 1
                        or spec is None
                        or not (spec.type.kind == "list" or spec.accepts_list)
                    ):
                        raise ValueError("Partner limit must bound a list input")
                elif rule == "excludes":
                    if (
                        not isinstance(item, list)
                        or not item
                        or any(
                            not isinstance(port, str) or schema.input(port) is None or port == name
                            for port in cast(list[object], item)
                        )
                        or len(set(cast(list[str], item))) != len(cast(list[object], item))
                    ):
                        raise ValueError("Partner excludes must name other declared inputs")
                    item = tuple(cast(list[str], item))
                elif rule == "requiresSingle":
                    target = schema.input(item) if isinstance(item, str) else None
                    if (
                        item == name
                        or not isinstance(item, str)
                        or target is None
                        or not (target.type.kind == "list" or target.accepts_list)
                    ):
                        raise ValueError("Partner requiresSingle must name another list input")
                else:
                    if name not in groups[1]:
                        raise ValueError("Partner override must name a presence input")
                    if not isinstance(item, dict) or not item:
                        raise ValueError("Partner overrides must contain selector values")
                    overrides = cast(dict[str, object], item)
                    cls.validate_settings(schema, groups[0], overrides)
                    item = MappingProxyType(dict(overrides))
                values[name] = item
            rules[rule] = MappingProxyType(values)
        return cls(
            generation,
            groups[0],
            groups[1],
            MappingProxyType(accepted),
            cast(str | None, unit),
            MappingProxyType(rules),
        )

    @staticmethod
    def validate_settings(
        schema: NodeSchema,
        selectors: tuple[str, ...],
        settings: Mapping[str, object],
        *,
        authenticated_legacy: bool = False,
    ) -> None:
        """Keep prices scalar; authenticated legacy plans may carry declared string lists."""
        domains = {
            CORE_INT: (int,),
            CORE_FLOAT: (int, float),
            CORE_BOOLEAN: (bool,),
            CORE_STRING: (str,),
            CORE_COMBO: (str, int, float, bool),
        }
        for name, value in settings.items():
            spec = schema.input(name)
            if (
                authenticated_legacy
                and name in selectors
                and spec is not None
                and spec.type.kind == "list"
                and spec.type.element is not None
                and spec.type.element.runtime_type_id() == CORE_STRING
                and isinstance(value, list)
                and all(type(item) is str for item in cast(list[object], value))
            ):
                continue
            domain = domains.get(spec.type.runtime_type_id() or "") if spec is not None else None
            if (
                name not in selectors
                or domain is None
                or type(cast(object, value)) not in domain
                or (isinstance(value, float) and not math.isfinite(value))
            ):
                raise ValueError("Invalid partner selector value")
            widget = spec.widget if spec is not None else None
            if type(cast(object, value)) is int and abs(cast(int, value)) > 2**53 - 1:
                raise ValueError("Partner integer must be JSON-safe")
            if (
                isinstance(widget, ComboWidget)
                and isinstance(widget.options, tuple)
                and widget.options
            ):
                choices = (
                    option.value if isinstance(option, ComboOption) else option
                    for option in widget.options
                )
                if not any(
                    type(cast(object, value)) is type(choice) and value == choice
                    for choice in choices
                ):
                    raise ValueError("Partner selector is outside its declared choices")
            elif not authenticated_legacy:
                if spec is not None and spec.type.runtime_type_id() == CORE_BOOLEAN:
                    continue
                if (
                    spec is None
                    or spec.type.runtime_type_id() != CORE_INT
                    or not isinstance(widget, NumberWidget)
                    or type(widget.min) is not int
                    or type(widget.max) is not int
                    or not (
                        -(2**53) + 1 <= widget.min <= cast(int, value) <= widget.max <= 2**53 - 1
                    )
                ):
                    raise ValueError(
                        "Public partner selector requires finite choices or a bounded integer"
                    )

    def to_wire(self) -> dict[str, object]:
        return {
            "version": 1,
            "generation": self.generation,
            "selectors": list(self.selectors),
            "presence": list(self.presence),
            "nativeAssetInputs": dict(self.native_asset_inputs),
            "unit": self.unit,
            **{
                rule: {
                    name: dict(cast(Mapping[str, object], value))
                    if isinstance(value, Mapping)
                    else list(cast(tuple[object, ...], value))
                    if isinstance(value, tuple)
                    else value
                    for name, value in cast(Mapping[str, object], entries).items()
                }
                for rule, entries in self.rules.items()
            },
        }


class PartnerOperation(Protocol):
    async def __call__(
        self, operation: str, document: Mapping[str, object], payload: bytes = b""
    ) -> tuple[dict[str, object], bytes]: ...


def validate_partner_message(document: Mapping[str, object], payload: bytes) -> None:
    if len(payload) > PARTNER_CHUNK_BYTES:
        raise ValueError("Partner media chunk exceeds the transfer limit")
    try:
        encoded = json.dumps(document, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, UnicodeError):
        raise ValueError("Invalid partner operation document") from None
    if len(encoded) > PARTNER_DOCUMENT_BYTES:
        raise ValueError("Partner document exceeds the transfer limit")
