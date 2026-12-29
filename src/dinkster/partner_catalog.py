"""Host validation of a trusted remote pack's single catalog snapshot."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from types import MappingProxyType
from typing import cast

from dinkster_protocol.partner_operations import PartnerMetadata
from dinkster_registry import validate_artifact_digest
from dinkster_schema import NodeSchema, schema_from_wire, schema_signature
from dinkster_server import PackInfo
from dinkster_workers import PackManifest

log = logging.getLogger(__name__)


def load_partner_catalog(
    manifest: PackManifest,
    schemas: Mapping[str, NodeSchema],
    info: PackInfo,
    announcement: object,
    *,
    trusted: bool,
) -> Mapping[str, PartnerMetadata]:
    """Bind policy to the same snapshot as the worker's schemas, without HTTP.

    Only installed first-party bytes may supply these declarations. Gateway
    remains authoritative for paid admission; this policy grants host planning
    behavior, never credit or permission to execute. A replacement announcement
    is composed atomically with its schemas, including metadata-only changes.
    """
    if not (
        trusted
        and manifest.name == "dinkster-nodes-remote"
        and manifest.publisher == info.publisher == "dinkster"
        and validate_artifact_digest(info.artifact_digest) is None
        and manifest.node_source == "remote-gateway-catalog"
        and any(
            cap.id == "remote.partner-catalog" and cap.version == "1.0.0"
            for cap in manifest.capabilities
        )
    ):
        return MappingProxyType({})
    if not isinstance(announcement, dict):
        return MappingProxyType({})
    snapshot = cast(dict[str, object], announcement)
    epoch, nodes = snapshot.get("epoch"), snapshot.get("nodes")
    if type(epoch) is not int or epoch < 0 or not isinstance(nodes, dict):
        return MappingProxyType({})
    entries = cast(dict[str, object], nodes)
    encodes_native = any(
        cap.id == "remote.native-png-inputs" and cap.version == "1.0.0"
        for cap in manifest.capabilities
    )
    accepted: dict[str, PartnerMetadata] = {}
    for node_type, schema in schemas.items():
        try:
            entry = entries.get(node_type)
            if not isinstance(entry, dict):
                continue
            selected = cast(dict[str, object], entry)
            wire = selected.get("schema")
            if not isinstance(wire, dict) or "partner" not in selected:
                continue
            published = schema_from_wire(cast(dict[str, object], wire))
            if (
                not node_type.startswith("dinkster.remote.")
                or published.node_type != node_type
                or published.version != schema.version
                or not published.io_bound
                or published.idempotent
                or published.occupies
                or schema_signature(published) != selected.get("signature")
                or schema_signature(replace(published, input_values=False))
                != schema_signature(schema)
            ):
                raise ValueError("Gateway policy differs from the installed schema")
            partner = PartnerMetadata.from_wire(selected["partner"], published)
            if partner.native_asset_inputs and not encodes_native:
                raise ValueError("Installed pack lacks the declared native encoder")
            accepted[node_type] = partner
        except (KeyError, TypeError, ValueError) as error:
            log.warning("Ignoring invalid Gateway partner policy for %s: %s", node_type, error)
    return MappingProxyType(accepted)
