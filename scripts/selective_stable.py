"""Plan selective Stable sets and rehearse them in disposable local storage only.

This module has no network, workflow or production signing adapter. Planning
uses production editor install-lock, engine/tools pairing and offline Registry
consumers. Compatibility receipts do not replace native startup/update/restore
tests. Missing consumer companions are refused, never reported as ready.

The selection names an exact predecessor envelope digest, signed baseline
digest, explicit signed component changes, minimum Desktop and signed
compatibility receipt. The baseline binds that channel digest to the complete
component set, including original retained source and object identities.
Receipts bind every resulting component digest and startup/update/restore plus
editor/compiler checks on Linux x64, Windows x64 and Apple Silicon. All trust
roots are caller-pinned disposable public keys, never keys supplied by a proof.
The returned channel remains dinkster.channel/1; packs and approval records
stay outside it. Pack proofs bind the exact active-version API response, static
catalog, release and canonical lock bytes at the approved Registry identity.
A pack-only rehearsal writes its receipt, never Stable or Registry state.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import re
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, cast

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_registry import Lockfile, artifact_digest
from dinkster_registry_plan.compatibility import target_markers
from dinkster_registry_plan.registry import (
    NamedRegistry,
    RegistryConfig,
    StaticPackIndex,
    read_registry_pack_locks,
    resolve_release,
)
from dinkster_store.primitives import atomic_write, lock_file, read_bytes
from dinkster_supervisor.environment_artifacts import (
    artifact_rows,
    dependency_wheels,
    engine_constraints,
    engine_package_versions,
    parse_metadata,
    supports_base_protocol,
    validate_dependency_base,
    validate_manifest,
)
from dinkster_supervisor.environment_channel_signatures import (
    CHANNEL_KEYS,
    sign_channel,
    verify_channel,
)
from dinkster_supervisor.environment_constraints import (
    effective_constraints,
    selected_wheel_rows,
    validate_base_requirements,
)
from dinkster_supervisor.environment_frontend import (
    compiler_filename,
    frontend_requirements,
    select_compiler,
    select_frontend,
    verify_compiler_wheel,
    verify_frontend_wheel,
)
from dinkster_supervisor.environment_state import Channel, relative_file
from dinkster_supervisor.environment_tools import tools_reference, validate_tools_manifest
from dinkster_supervisor.security.signatures import canonical, sign_envelope, verify_envelope
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

from scripts.publish_environment_channel import validate_channel_tools

PLATFORMS = {"linux-x86_64", "windows-x86_64", "macos-arm64"}
CHECKS = {"startup", "update", "restore", "editor-compiler"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _proof(raw: bytes, keys: dict[str, bytes], format: str) -> dict[str, Any]:
    if canonical(parse_metadata(raw)) != raw:
        raise ValueError("proof must be canonical JSON")
    value = verify_envelope(raw, keys)
    if value.get("format") != format:
        raise ValueError(f"expected {format} proof")
    return value


def _inventory(groups: dict[str, Any], objects: dict[str, bytes]) -> dict[str, Any]:
    inventory: dict[str, Any] = {}
    for name, group in groups.items():
        if group.get("format") != "dinkster.stable-component/1" or group.get("name") != name:
            raise ValueError("component proof name or format differs")
        if re.fullmatch(r"[0-9a-f]{40}", str(group.get("commit"))) is None:
            raise ValueError("component must bind its exact source commit")
        version = Version(group["version"])
        if version.is_prerelease or version.is_devrelease or version.local:
            raise ValueError("Stable components cannot select prerelease or development versions")
        rows = group.get("objects")
        if not isinstance(rows, dict) or not rows:
            raise ValueError("component must bind a complete immutable inventory")
        for path, row in rows.items():
            relative_file(path)
            if re.fullmatch(r"[A-Za-z0-9._/+-]+", path) is None or path.split("/")[0] not in {
                "engine",
                "base",
                "tools",
                "objects",
                "packs",
            }:
                raise ValueError(f"unsafe immutable object path: {path}")
            if (
                set(row) != {"sha256", "size"}
                or re.fullmatch(r"[0-9a-f]{64}", str(row["sha256"])) is None
                or type(row["size"]) is not int
                or row["size"] <= 0
            ):
                raise ValueError("object requires SHA256 and positive length")
            if path in inventory and inventory[path] != row:
                raise ValueError("components disagree on an immutable object")
            data = objects[path]
            if len(data) != row["size"] or sha256(data) != row["sha256"]:
                raise ValueError(f"object bytes differ: {path}")
            inventory[path] = row
    return inventory


def _artifact(group: dict[str, Any], path: str, row: dict[str, Any]) -> None:
    expected = {"sha256": row["sha256"], "size": row["size"]}
    if group["objects"].get(path) != expected:
        raise ValueError(f"manifest artifact is absent from component inventory: {path}")


def _validate_registry(
    group: dict[str, Any], engine: dict[str, Any], bases: dict[str, Any], objects: dict[str, bytes]
) -> None:
    """Consume exact active API and static snapshots, without Registry transport."""
    if "activation" not in group:
        raise ValueError("pack selection requires exact Registry activation snapshots")
    proof = group["activation"]
    registry = NamedRegistry("", proof["registry"])
    if registry.endpoint != "https://registry.dinkster.org":
        raise ValueError("activation proof requires the approved official Registry identity")
    pack = group["name"].removeprefix("pack:")
    archive = objects[group["archive"]]
    digest = artifact_digest(archive)
    active = cast("dict[str, Any]", parse_metadata(objects[proof["active"]]))
    if (
        active.get("state") != "active"
        or active.get("packName") != pack
        or active.get("version") != group["version"]
        or active.get("artifact", {}).get("digest") != digest
        or proof["activePath"] != f"/v1/packs/{pack}/versions/{group['version']}"
    ):
        raise ValueError("exact active Registry version response differs")
    if any(
        re.fullmatch(r"/static/locks/blake3/[0-9a-f]{64}\.json", path) is None
        for path in proof["locks"]
    ):
        raise ValueError("activation snapshot must bind exact static lock paths")
    snapshots = {
        "/static/packs/index.json": proof["catalog"],
        f"/static/packs/{pack}/index.json": proof["releases"],
        **proof["locks"],
    }
    if not {proof["active"], *snapshots.values()} <= group["objects"].keys():
        raise ValueError("activation snapshot absent from signed immutable inventory")
    with tempfile.TemporaryDirectory(prefix="stable-registry-") as directory:
        root = Path(directory)
        for path, object_path in snapshots.items():
            suffix = ".json" if path.endswith("index.json") else ".lock"
            cache_key = sha256(json.dumps((registry.endpoint, "", path)).encode())
            atomic_write(root / (cache_key + suffix), objects[object_path])
        index = StaticPackIndex(root, offline=True, read_only=True)
        entry = resolve_release(
            registry, pack, group["version"], engine_version=engine["version"], index=index
        )
        catalog = next(row for row in index.catalog(registry) if row["name"] == pack)
        release = cast(
            "dict[str, Any]",
            next(
                row for row in index.releases(registry, pack) if row["version"] == group["version"]
            ),
        )
        (wheel,) = release["wheels"]
        if (
            entry.artifact_digest != digest
            or entry.publisher != "dinkster"
            or catalog["publisher"] != "dinkster"
            or catalog["latestVersion"] != group["version"]
            or wheel["filename"] != PurePosixPath(group["archive"]).name
            or wheel["sha256"] != sha256(archive)
            or wheel["size"] != len(archive)
            or release["installLocks"].keys() != bases.keys()
        ):
            raise ValueError("active API and static Registry selection disagree")
        for variant, base in bases.items():
            markers = target_markers(base)
            packages = engine_package_versions(engine, variant, base)
            resolve_release(
                registry,
                pack,
                group["version"],
                engine_version=engine["version"],
                engine_packages=packages,
                markers=markers,
                index=index,
            )
            binding = release["installLocks"][variant]
            path = "/static/" + binding["url"]
            if path not in snapshots:
                raise ValueError("Registry activation lock snapshot missing")
            raw = objects[snapshots[path]]
            if raw != canonical(parse_metadata(raw)) or binding != {
                "baseId": base["id"],
                "artifactDigest": digest,
                "digest": artifact_digest(raw),
                "size": len(raw),
                "url": "locks/" + artifact_digest(raw).replace(":", "/") + ".json",
            }:
                raise ValueError("Registry activation lock binding differs")
            (lock,) = read_registry_pack_locks(
                RegistryConfig((registry,)),
                Lockfile((entry,)),
                variant=variant,
                base_id=base["id"],
                index=index,
                engine_packages=packages,
                markers=markers,
            )
            selected = group["locks"][variant]
            if {package.name for package in lock.packages} != {pack, *group["helpers"]} or not {
                pack,
                *group["helpers"],
            } <= selected.keys():
                raise ValueError("Registry helper closure differs from selection")
            requirements = [Requirement(text) for text in lock.requirements]
            required = {
                canonicalize_name(requirement.name)
                for requirement in requirements
                if requirement.marker is None or requirement.marker.evaluate(markers)
            }
            if required & set(group["helpers"]) != set(group["helpers"]):
                raise ValueError("Registry helper requirements omit selected helpers")
            for requirement in requirements:
                name = canonicalize_name(requirement.name)
                if name in group["helpers"] and (
                    requirement.url or selected[name]["version"] not in requirement.specifier
                ):
                    raise ValueError("Registry helper requirement differs from selected version")
            for package in lock.packages:
                (locked,) = package.wheels
                row = selected[package.name]
                if (package.version, locked.sha256, locked.size, locked.filename) != (
                    row["version"],
                    row["sha256"],
                    row["size"],
                    PurePosixPath(row["path"]).name,
                ):
                    raise ValueError("Registry helper wheel differs from selection")


def _validate_set(
    channel: dict[str, Any], groups: dict[str, Any], objects: dict[str, bytes]
) -> dict[str, Any]:
    if not {"engine", "editor", "tools"} <= groups.keys() or any(
        name not in {"engine", "editor", "tools"} and not name.startswith("pack:")
        for name in groups
    ):
        raise ValueError("set requires engine, editor, tools and named packs only")
    Channel.parse(channel)
    engine_group = groups["engine"]
    reference = engine_group["reference"]
    if reference != channel["engine"]:
        raise ValueError("engine proof differs from signed channel")
    manifest_path = engine_group["manifest"]
    _artifact(
        engine_group,
        manifest_path,
        {"sha256": reference["release"][7:], "size": len(objects[manifest_path])},
    )
    if {"type": "mirror", "path": manifest_path} not in reference["locations"]:
        raise ValueError("engine manifest location differs")
    engine = cast(
        "dict[str, Any]", validate_manifest(objects[manifest_path], reference["release"], None)
    )
    if (
        engine["commit"] != engine_group["commit"]
        or engine["version"] != engine_group["version"]
        or engine["version"] != reference["version"]
        or engine.get("repository") != "Kosinkadink/Dinkster"
    ):
        raise ValueError("engine source or version differs")
    prefix = manifest_path.rsplit("/", 1)[0]
    for row in artifact_rows(engine["artifacts"], "name"):
        _artifact(engine_group, f"{prefix}/{row['name']}", row)
    wheel_versions: dict[str, str] = {
        str(parse_wheel_filename(row["name"])[0]): str(parse_wheel_filename(row["name"])[1])
        for row in engine["artifacts"]
        if row["name"].endswith(".whl")
    }
    if (
        any(
            wheel_versions.get(name) != engine["version"]
            for name in ("dinkster", "dinkster-api", "dinkster-engine")
        )
        or "dinkster-supervisor" not in wheel_versions
    ):
        raise ValueError("engine requires matching CLI/API/engine and exact supervisor wheels")
    if engine_group["bases"].keys() != channel["base"].keys():
        raise ValueError("all selected base variants require exact manifests")
    platforms = set()
    for variant, path in engine_group["bases"].items():
        selected = channel["base"][variant]
        if {"type": "mirror", "path": path} not in selected["locations"]:
            raise ValueError("base manifest location differs")
        base = cast("dict[str, Any]", validate_manifest(objects[path], selected["id"], variant))
        if path not in engine_group["objects"]:
            raise ValueError("base manifest missing from engine inventory")
        base_prefix = path.rsplit("/", 1)[0]
        for part in base["archive"]["parts"]:
            _artifact(engine_group, f"{base_prefix}/{part['filename']}", part)
        if not supports_base_protocol(engine, base):
            raise ValueError("engine and base worker protocols differ")
        selection = engine["dependencies"][variant]
        validate_dependency_base(selection, base)
        effective_constraints(engine_constraints(engine, variant), base, strict=True)
        platform = base["platform"]
        platforms.add(f"{platform['os']}-{platform['arch']}")
    if platforms != PLATFORMS:
        raise ValueError("selected bases must cover all three primary platforms")
    editor = groups["editor"]
    if editor["reference"] != select_frontend(engine, channel):
        raise ValueError("editor proof differs from selected frontend")
    if editor["version"] != editor["reference"]["version"]:
        raise ValueError("editor version differs")
    _artifact(editor, editor["wheel"], editor["reference"])
    wheel_bytes = objects[editor["wheel"]]
    with zipfile.ZipFile(io.BytesIO(wheel_bytes)) as wheel:
        metadata = parse_metadata(wheel.read("dinkster_frontend/manifest.json"))
    if metadata.get("commit") != editor["commit"]:
        raise ValueError("editor source commit differs")
    if editor["workflow"].keys() != PLATFORMS:
        raise ValueError("editor requires three platform compiler wheels")
    for path in editor["workflow"].values():
        if path not in editor["objects"]:
            raise ValueError("compiler wheel missing from editor inventory")
        name, version, _, tags = parse_wheel_filename(PurePosixPath(path).name)
        if name != "dinkster-workflow" or str(version) != editor["version"]:
            raise ValueError("editor and compiler versions differ")
        if {str(tag) for tag in tags} != {"py3-none-any"}:
            raise ValueError("compiler wheel platform differs")
    if len(set(editor["workflow"].values())) != 1:
        raise ValueError("all platforms must select the same universal compiler wheel")
    for variant in channel["base"]:
        locked = dependency_wheels(engine["dependencies"][variant])
        independent = select_compiler(engine, channel)
        compiler = (
            {**independent, "filename": compiler_filename(independent)}
            if independent is not None
            else next((row for row in locked if row["name"] == "dinkster-workflow"), None)
        )
        if compiler is None or compiler["version"] != editor["version"]:
            raise ValueError("editor selection requires its engine compiler lock companion")
        paths = set(editor["workflow"].values())
        if not any(
            PurePosixPath(path).name == compiler["filename"]
            and editor["objects"][path] == {"sha256": compiler["sha256"], "size": compiler["size"]}
            for path in paths
        ):
            raise ValueError("compiler lock differs from selected editor wheel inventory")
        requirements = frontend_requirements(engine_constraints(engine, variant), engine, channel)
        editor_requirements = "\n".join(
            line
            for line in requirements.splitlines()
            if line.startswith(("dinkster-workflow==", "dinkster-frontend=="))
        )
        selected_wheel_rows(
            editor_requirements,
            [
                {**editor["reference"], "filename": PurePosixPath(editor["wheel"]).name},
                {**compiler, "filename": compiler["filename"]},
            ],
            {"tags": ["py3-none-any"], "markers": {}},
        )
    with tempfile.TemporaryDirectory(prefix="stable-editor-") as directory:
        wheel_paths = []
        for path in {editor["wheel"], *editor["workflow"].values()}:
            target = Path(directory) / PurePosixPath(path).name
            atomic_write(target, objects[path])
            wheel_paths.append(target)
        verify_frontend_wheel(
            Path(directory) / PurePosixPath(editor["wheel"]).name, editor["reference"]
        )
        independent = select_compiler(engine, channel)
        if independent is not None:
            verify_compiler_wheel(
                Path(directory) / compiler_filename(independent),
                engine,
                channel,
                {
                    variant: parse_metadata(objects[path])
                    for variant, path in engine_group["bases"].items()
                },
            )
        for path in engine_group["bases"].values():
            validate_base_requirements(tuple(wheel_paths), parse_metadata(objects[path]))
    tools = groups["tools"]
    tools_ref = tools_reference(channel["tools"])
    if tools_ref != tools["reference"]:
        raise ValueError("tools proof differs from selected tools")
    tools_data = objects[tools["manifest"]]
    _artifact(tools, tools["manifest"], {"sha256": tools_ref["sha256"], "size": len(tools_data)})
    manifest = validate_tools_manifest(tools_data, tools_ref["sha256"])
    validate_channel_tools(engine, tools_data, channel)
    if (
        manifest["commit"] != tools["commit"]
        or manifest["version"] != tools["version"]
        or tools_ref["label"] != f"{manifest['label']}-{sha256(tools_data)[:8]}"
        or not tools_ref["manifest"].endswith("/" + tools["manifest"])
    ):
        raise ValueError("tools source, version or location differs")
    prefix = tools["manifest"].rsplit("/", 1)[0]
    for row in artifact_rows(manifest["artifacts"], "name"):
        _artifact(tools, f"{prefix}/{row['name']}", row)
    identities = {name: sha256(canonical(group)) for name, group in groups.items()}
    for group in groups.values():
        if group["name"].startswith("pack:"):
            _validate_registry(
                group,
                engine,
                {
                    variant: parse_metadata(objects[path])
                    for variant, path in engine_group["bases"].items()
                },
                objects,
            )
        for name, expected in group["requires"].items():
            if identities.get(name) != expected:
                raise ValueError(f"missing or incompatible companion: {name}")
    return engine


def plan(
    predecessor: bytes,
    baseline: bytes,
    selection: dict[str, Any],
    objects: dict[str, bytes],
    *,
    keys: dict[str, bytes],
) -> dict[str, Any]:
    """Return a complete, digest-bound proposal; never infer latest artifacts."""
    if set(keys) & CHANNEL_KEYS.keys() or set(keys.values()) & set(CHANNEL_KEYS.values()):
        raise ValueError("offline rehearsal requires disposable keys, never live trust roots")
    if (
        set(selection)
        != {
            "format",
            "predecessor",
            "baselineSha256",
            "changes",
            "minimumDesktopVersion",
            "compatibility",
        }
        or selection["format"] != "dinkster.stable-selection/1"
    ):
        raise ValueError("unsupported selection fields or format")
    original = cast("dict[str, Any]", verify_channel(predecessor, "stable", keys=keys))
    if selection["predecessor"] != sha256(predecessor):
        raise ValueError("stale Stable predecessor")
    if selection["baselineSha256"] != sha256(baseline):
        raise ValueError("baseline proof digest differs")
    previous = _proof(baseline, keys, "dinkster.stable-set/1")
    if previous["channelSha256"] != sha256(predecessor):
        raise ValueError("baseline proof belongs to a different signed channel")
    old_groups = previous["groups"]
    _inventory(old_groups, objects)
    old_engine = _validate_set(original, old_groups, objects)
    groups = copy.deepcopy(old_groups)
    changes = selection["changes"]
    if not isinstance(changes, dict) or not changes:
        raise ValueError("select explicit component changes")
    for name, envelope in changes.items():
        if name not in groups:
            raise ValueError("selection cannot introduce an unreviewed component")
        group = _proof(canonical(envelope), keys, "dinkster.stable-component/1")
        if group["name"] != name or group == groups[name]:
            raise ValueError("changed component name differs or has no change")
        if Version(group["version"]) <= Version(groups[name]["version"]):
            raise ValueError("Stable component versions must increase")
        groups[name] = group
    inventory = _inventory(groups, objects)
    candidate = copy.deepcopy(original)
    for name, field in (("engine", "engine"), ("editor", "frontend"), ("tools", "tools")):
        if name in changes:
            candidate[field] = groups[name]["reference"]
    if "editor" in changes:
        candidate.pop("compiler", None)
        if "compiler" in groups["editor"]:
            candidate["compiler"] = groups["editor"]["compiler"]
    receipt = _proof(canonical(selection["compatibility"]), keys, "dinkster.stable-compatibility/1")
    if "componentCompatibility" in receipt:
        candidate["componentCompatibility"] = receipt["componentCompatibility"]
    minimum = selection["minimumDesktopVersion"]
    if Version(minimum) < Version(original["minimumDesktopVersion"]):
        raise ValueError("minimum Desktop cannot decrease")
    candidate["minimumDesktopVersion"] = minimum
    engine = _validate_set(candidate, groups, objects)
    if groups["engine"]["bases"] != old_groups["engine"]["bases"]:
        raise ValueError("base selection changes require a separately approved release")
    if engine.get("inferenceCommit") != old_engine.get("inferenceCommit") or any(
        [
            row
            for row in engine["dependencies"][variant]["wheels"]
            if row["name"] == "dinkster-inference"
        ]
        != [
            row
            for row in old_engine["dependencies"][variant]["wheels"]
            if row["name"] == "dinkster-inference"
        ]
        for variant in candidate["base"]
    ):
        raise ValueError("inference pin changes require a separately approved release")
    if (
        receipt["groups"] != {name: sha256(canonical(group)) for name, group in groups.items()}
        or receipt["minimumDesktopVersion"] != minimum
        or receipt["checks"].keys() != PLATFORMS
        or any(set(checks) != CHECKS for checks in receipt["checks"].values())
    ):
        raise ValueError("compatibility receipt must bind exact set and three-platform checks")
    for name, group in groups.items():
        if not name.startswith("pack:"):
            continue
        if Version(engine["version"]) not in SpecifierSet(group["engineVersions"]) or not (
            group["schemaApi"]["min"] <= engine["schemaApi"] <= group["schemaApi"]["max"]
        ):
            raise ValueError("pack engine/API constraints differ")
        if group["locks"].keys() != candidate["base"].keys():
            raise ValueError("pack requires every selected base lock")
        allowed = {name.removeprefix("pack:"), *group["helpers"]}
        previous_locks = old_groups[name]["locks"]
        for variant, locked in group["locks"].items():
            old = previous_locks[variant]
            if any(
                old.get(row) != locked.get(row)
                for row in old.keys() | locked.keys()
                if row not in allowed
            ):
                raise ValueError("pack change modifies unrelated lock rows")
            if not allowed <= locked.keys():
                raise ValueError("pack lock omits helper closure")
            pack = locked[name.removeprefix("pack:")]
            if pack["version"] != group["version"] or pack["path"] != group["archive"]:
                raise ValueError("pack lock must name its exact selected version and archive")
            for distribution, row in locked.items():
                _artifact(group, row["path"], row)
                if distribution in group["helpers"]:
                    package, version, _, _ = parse_wheel_filename(PurePosixPath(row["path"]).name)
                    if package != distribution or str(version) != row["version"]:
                        raise ValueError("helper wheel identity differs from pack lock")
        _artifact(group, group["archive"], group["objects"][group["archive"]])
    pack_only = all(name.startswith("pack:") for name in changes)
    if pack_only and candidate != original:
        raise ValueError("pack-only selection cannot rewrite a channel")
    return {
        "format": "dinkster.stable-plan/1",
        "selectionSha256": sha256(canonical(selection)),
        "predecessor": sha256(predecessor),
        "channel": candidate,
        "groups": groups,
        "objects": inventory,
        "channelChanged": candidate != original,
        "liveBlockers": [
            "Offline rehearsal only; no live publication adapter or release approval.",
        ],
    }


def rehearse(
    root: Path,
    baseline: bytes,
    selection: dict[str, Any],
    objects: dict[str, bytes],
    *,
    key: Ed25519PrivateKey,
    keys: dict[str, bytes],
    approval_sha256: str,
) -> dict[str, Any]:
    """Apply only to an explicitly marked disposable fixture, serializing writers.

    Initialize the fixture with a signed channels/stable.json and the literal
    marker below. No production endpoint or credentials are accepted. Recovery
    reuses identical content-addressed selections; Stable always moves last.
    """
    if read_bytes(root / "OFFLINE-REHEARSAL") != b"disposable Stable fixture\n":
        raise ValueError("not a disposable offline rehearsal store")
    selection_id = sha256(canonical(selection))
    if approval_sha256 != selection_id:
        raise ValueError("selection differs from reviewed approval digest")
    pointer = root / "channels/stable.json"
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("rehearsal storage cannot contain symbolic links")
    predecessor = read_bytes(pointer)
    record = root / "selections" / f"{selection_id}.json"
    with lock_file(root / "stable.lock", timeout=0):
        if read_bytes(pointer) != predecessor:
            raise ValueError("Stable predecessor changed while acquiring lock")
        if record.exists():
            saved = _proof(read_bytes(record), keys, "dinkster.stable-rehearsal/1")
            if saved["selection"] != selection or sha256(predecessor) not in {
                saved["channelSha256"],
                selection["predecessor"],
            }:
                raise ValueError("selection replay does not match current Stable")
            original = canonical(saved["predecessor"])
        else:
            original = predecessor
        result = plan(original, baseline, selection, objects, keys=keys)
        signed = sign_channel(result["channel"], "stable", key)
        verify_channel(signed, "stable", keys=keys)
        for path in result["objects"]:
            destination = root / path
            if destination.exists() and read_bytes(destination) != objects[path]:
                raise ValueError(f"conflicting immutable object: {path}")
        for path, row in result["objects"].items():
            destination = root / path
            if not destination.exists():
                atomic_write(destination, objects[path])
            data = read_bytes(destination)
            if len(data) != row["size"] or sha256(data) != row["sha256"]:
                raise ValueError(f"staged readback differs: {path}")
        verify_frontend_wheel(
            root / result["groups"]["editor"]["wheel"], result["groups"]["editor"]["reference"]
        )
        if read_bytes(pointer) != predecessor:
            raise ValueError("stale predecessor before Stable replacement")
        target = signed if result["channelChanged"] else predecessor
        # A durable prepared record permits identical recovery after a crash
        # between pointer replacement and return. It is not an activation flag.
        atomic_write(
            record,
            sign_envelope(
                {
                    "format": "dinkster.stable-rehearsal/1",
                    "selection": selection,
                    "baselineProof": parse_metadata(baseline),
                    "plan": result,
                    "predecessor": parse_metadata(original),
                    "channelSha256": sha256(target),
                },
                key,
            ),
        )
        if read_bytes(pointer) != predecessor:
            raise ValueError("stale predecessor at conditional Stable replacement")
        if result["channelChanged"] and predecessor != target:
            atomic_write(pointer, target)
        if read_bytes(pointer) != target:
            raise ValueError("Stable pointer readback differs")
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predecessor", type=Path, required=True)
    parser.add_argument("--baseline-proof", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--fixture-keys", type=Path, required=True)
    parser.add_argument("--objects", type=Path, required=True)
    args = parser.parse_args()
    # Planning accepts public fixture keys only and never reads signing secrets.
    keys = {
        name: bytes.fromhex(cast("str", value))
        for name, value in parse_metadata(read_bytes(args.fixture_keys)).items()
    }
    objects = {
        path.relative_to(args.objects).as_posix(): read_bytes(path)
        for path in args.objects.rglob("*")
        if path.is_file()
    }
    result = plan(
        read_bytes(args.predecessor),
        read_bytes(args.baseline_proof),
        parse_metadata(read_bytes(args.selection)),
        objects,
        keys=keys,
    )
    print(canonical(result).decode("ascii"))


if __name__ == "__main__":
    main()
