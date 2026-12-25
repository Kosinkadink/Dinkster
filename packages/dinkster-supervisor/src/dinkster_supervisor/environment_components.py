"""Bind independent component compatibility to the authenticated channel selection."""

from __future__ import annotations

from typing import cast

from packaging.specifiers import InvalidSpecifier, SpecifierSet

from .environment_state import Channel, EnvironmentError


def validate_component_compatibility(
    engine: dict[str, object],
    channel: dict[str, object],
    component: str,
    sha256: str,
    *,
    version: str | None = None,
) -> None:
    """The channel signature authorizes exact artifacts, bounded ranges and base locks."""
    proof = channel.get("componentCompatibility")
    if not isinstance(proof, dict):
        raise EnvironmentError("independent components require signed channel compatibility")
    proof = cast("dict[str, object]", proof)
    selected = Channel.parse(channel)
    dependencies = cast("dict[str, dict[str, object]]", engine.get("dependencies", {}))
    locks = dict(selected.bases)
    if (
        proof.get("engineRelease") != selected.engine_release
        or selected.engine_version != engine.get("version")
        or not locks
        or proof.get("bases") != locks
        or {variant: row.get("base") for variant, row in dependencies.items()} != locks
        or proof.get(component) != sha256
    ):
        raise EnvironmentError("component compatibility differs from selected artifacts or locks")
    versions = [("engineVersions", engine["version"])]
    if component == "tools":
        versions.append(("toolsVersions", version))
    for field, selected_version in versions:
        try:
            value = proof.get(field)
            if not isinstance(value, str):
                raise ValueError("missing range")
            specifiers = SpecifierSet(value)
            if (
                not any(row.operator in {">", ">="} for row in specifiers)
                or not any(row.operator in {"<", "<="} for row in specifiers)
                or not specifiers.contains(str(selected_version), prereleases=True)
            ):
                raise ValueError("unbounded or incompatible range")
        except (InvalidSpecifier, ValueError) as exc:
            raise EnvironmentError(
                f"component compatibility requires a covering bounded {field}"
            ) from exc
