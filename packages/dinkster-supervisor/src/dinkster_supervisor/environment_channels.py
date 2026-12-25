"""Build channel documents from the publishers' verified, unchanged release inputs."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from dinkster_store.primitives import read_bytes

from .environment_artifacts import (
    artifact_rows,
    engine_constraints,
    parse_metadata,
    supports_base_protocol,
    validate_dependency_base,
    validate_manifest,
)
from .environment_constraints import effective_constraints
from .environment_frontend import select_frontend, verify_compiler_wheel
from .environment_state import (
    Channel,
    EnvironmentError,
    content_digest,
    relative_file,
    write_document,
)


def engine_publication_names(
    engine: dict[str, object], identity: str, channel: str
) -> tuple[str, str]:
    """Derive external names only after the engine manifest bytes are final."""
    label = engine.get("label")
    if label is None:
        return identity[7:], relative_file(engine.get("tag"))
    if (
        not isinstance(label, str)
        or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9][A-Za-z0-9._+\-]*", label) is None
    ):
        raise EnvironmentError("engine label must be a portable dated version")
    name = f"{label}-{identity[7:15]}"
    tag = f"v{engine['version']}" if channel == "stable" else f"main-{name}"
    return name, tag


def write_channel(
    release: Path,
    bases: Sequence[Path],
    *,
    channel: str,
    output_root: Path,
    minimum_desktop_version: str,
    frontend: dict[str, object] | None = None,
    compiler: dict[str, object] | None = None,
    compiler_wheel: Path | None = None,
    component_compatibility: dict[str, object] | None = None,
    tools: dict[str, object] | None = None,
    tools_manifest: bytes | None = None,
) -> dict[str, object]:
    """Validate all inputs before atomically replacing one local channel document."""
    if channel not in {"stable", "nightly"}:
        raise EnvironmentError("channel must be stable or nightly")
    data = read_bytes(release / "release-manifest.json")
    engine_id = "sha256:" + hashlib.sha256(data).hexdigest()
    engine = validate_manifest(data, engine_id, None)
    if engine.get("repository") != "Kosinkadink/Dinkster":
        raise EnvironmentError("channel engine must come from Kosinkadink/Dinkster")
    engine_name, tag = engine_publication_names(engine, engine_id, channel)
    for row in artifact_rows(engine["artifacts"], "name"):
        artifact = release / cast("str", row["name"])
        if artifact.stat().st_size != row["size"] or content_digest(artifact) != "sha256:" + cast(
            "str", row["sha256"]
        ):
            raise EnvironmentError(f"engine artifact {artifact.name} differs from release manifest")
    constraints = read_bytes(release / "constraints.txt")
    selected: dict[str, object] = {}
    manifests: dict[str, dict[str, object]] = {}
    for path in bases:
        base_data = read_bytes(path)
        raw = parse_metadata(base_data)
        variant, base_id = raw.get("variant"), raw.get("id")
        if not isinstance(variant, str) or not isinstance(base_id, str):
            raise EnvironmentError("base manifest must name its variant and id")
        base = validate_manifest(base_data, base_id, variant)
        manifests[variant] = base
        if variant in selected:
            raise EnvironmentError(f"duplicate selected base variant: {variant}")
        if not supports_base_protocol(engine, base):
            raise EnvironmentError(f"workerProtocol mismatch for selected base {variant}")
        if "dependencies" in engine:
            selection = cast("dict[str, object]", engine["dependencies"]).get(variant)
            validate_dependency_base(selection, base)
            effective_constraints(engine_constraints(engine, variant), base, strict=True)
        else:
            effective_constraints(constraints.decode("utf-8"), base)
        base_name = base.get("label", base_id[7:])
        selected[variant] = {
            "id": base_id,
            "locations": [{"type": "mirror", "path": f"base/{variant}/{base_name}/manifest.json"}],
        }
    document: dict[str, object] = {
        "format": "dinkster.channel/1",
        "engine": {
            "version": engine["version"],
            "release": engine_id,
            "tag": tag,
            "locations": [
                {"type": "mirror", "path": f"engine/{engine_name}/release-manifest.json"},
                {
                    "type": "github",
                    "repository": "Kosinkadink/Dinkster",
                    "tag": tag,
                    "asset": "release-manifest.json",
                },
            ],
        },
        "base": selected,
        "minimumDesktopVersion": minimum_desktop_version,
        "signature": None,
    }
    if compiler is not None:
        document["compiler"] = compiler
    if component_compatibility is not None:
        document["componentCompatibility"] = component_compatibility
    if frontend is not None:
        document["frontend"] = frontend
    select_frontend(engine, document)
    if compiler is not None:
        if compiler_wheel is None:
            raise EnvironmentError("channel compiler requires verified wheel bytes")
        verify_compiler_wheel(compiler_wheel, engine, document, manifests)
    if tools is not None:
        from .environment_tools import tools_reference, validate_tools_selection

        document["tools"] = tools_reference(tools)
        if tools_manifest is None:
            raise EnvironmentError("channel tools require verified manifest bytes")
        validate_tools_selection(engine, tools_manifest, document)
    Channel.parse(document)
    write_document(output_root / "channels" / f"{channel}.json", document)
    return document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--base-manifest", type=Path, action="append", required=True)
    parser.add_argument("--channel", choices=("stable", "nightly"), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--minimum-desktop-version", required=True)
    parser.add_argument("--frontend", type=Path, help="optional published frontend reference JSON")
    parser.add_argument("--compiler", type=Path, help="matching immutable compiler reference JSON")
    parser.add_argument("--compiler-wheel", type=Path)
    parser.add_argument(
        "--component-compatibility", type=Path, help="exact reviewed compatibility JSON"
    )
    parser.add_argument("--tools", type=Path, help="immutable tools reference JSON")
    parser.add_argument("--tools-manifest", type=Path)
    args = parser.parse_args()
    try:
        write_channel(
            args.release,
            cast("list[Path]", args.base_manifest),
            channel=args.channel,
            output_root=args.output_root,
            minimum_desktop_version=args.minimum_desktop_version,
            frontend=parse_metadata(read_bytes(args.frontend))
            if args.frontend is not None
            else None,
            compiler=parse_metadata(read_bytes(args.compiler)) if args.compiler else None,
            compiler_wheel=args.compiler_wheel,
            component_compatibility=parse_metadata(read_bytes(args.component_compatibility))
            if args.component_compatibility
            else None,
            tools=parse_metadata(read_bytes(args.tools)) if args.tools else None,
            tools_manifest=read_bytes(args.tools_manifest) if args.tools_manifest else None,
        )
    except (OSError, ValueError) as exc:
        print(f"channel refused: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
