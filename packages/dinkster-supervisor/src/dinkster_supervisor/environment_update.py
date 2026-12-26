"""One release review for terminal and Home, bound to local selection and impact."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import cast

from packaging.utils import parse_wheel_filename
from packaging.version import InvalidVersion, Version

from .environment_artifacts import EnvironmentCatalog
from .environment_frontend import select_compiler, select_frontend
from .environment_history import is_software_metadata
from .environment_state import (
    EnvironmentError,
    Generation,
    content_digest,
    interpreter,
    read_current,
    read_document,
    update_selection_identity,
    write_document,
)


def review_registry(
    root: Path, source: Path, catalog: EnvironmentCatalog, base: dict[str, object]
) -> dict[str, object] | None:
    selected = source / "dinkster.lock"
    if not selected.is_file():
        return None
    installed = read_document(selected)
    rows = cast("list[dict[str, str]]", installed["packs"])
    registry = {row["pack"] for row in rows if row["source"].partition(":")[0] == "registry"}
    if not registry:
        return None
    generation = Generation.read(source / "build.json")
    if generation.drift(source):
        raise EnvironmentError("Repair changed software before reviewing registry updates")
    # The planner uses adjacent installed-wheels.json when present. Give it only
    # the target manifests and the installed source selection, never old wheels.
    with tempfile.TemporaryDirectory(prefix="dinkster-update-plan-") as directory:
        scratch = Path(directory)
        (scratch / "engine-manifest.json").write_bytes(catalog.engine_bytes)
        write_document(scratch / "base-manifest.json", base)
        write_document(scratch / selected.name, installed)
        result = subprocess.run(
            [
                str(interpreter(source)),
                "-I",
                "-B",
                "-m",
                "dinkster.manager",
                "--root",
                str(root),
                "plan-registry-sources",
                "--engine-update",
                "--engine-manifest",
                str(scratch / "engine-manifest.json"),
                "--engine-release",
                catalog.channel.engine_release,
                "--installed-lock",
                str(scratch / selected.name),
                "--variant",
                str(base["variant"]),
                "--base-id",
                str(base["id"]),
            ],
            capture_output=True,
            text=True,
        )
    if result.returncode:
        raise EnvironmentError("Registry update review refused: " + result.stderr.strip())
    plan = cast("dict[str, object]", json.loads(result.stdout))
    bindings = cast("dict[str, dict[str, object]]", plan["publishedBindings"])
    executions = registry | {
        f"{name}~{part}"
        for name, binding in bindings.items()
        for part in cast("dict[str, object]", binding.get("parts", {}))
    }
    if (
        plan["previousSources"] != installed
        or plan["engineRelease"] != catalog.channel.engine_release
        or plan["baseId"] != base["id"]
        or plan["variant"] != base["variant"]
        or bindings.keys() != registry
        or cast("dict[str, object]", plan["sourceWheels"]).keys() != registry
        or cast("dict[str, object]", plan["dependencyLocks"]).keys() != executions
    ):
        raise EnvironmentError("Incomplete registry update review")
    return {
        key: plan[key]
        for key in (
            "sources",
            "sourceWheels",
            "publishedBindings",
            "dependencyLocks",
            "securityRegistries",
        )
    }


def review_update(
    root: Path,
    catalog: EnvironmentCatalog,
    variant: str,
    mirrors: tuple[str, ...],
    *,
    inputs: dict[str, object],
    base: dict[str, object],
    base_id: str,
    desktop_version: str | None = None,
) -> dict[str, object]:
    """Describe immutable software inputs without changing local preferences or settings."""
    selection = update_selection_identity(root)
    settings = read_document(root / "environment.json")
    current = read_current(root)
    source = root / "builds" / str(current)
    generation = Generation.read(source / "build.json")
    if generation.source == "local":
        raise EnvironmentError(
            "Channel review requires a published installation, not local sources"
        )
    source_channel = settings["channel"]
    channel = catalog.channel_name
    switching = channel != source_channel
    channel_reference = {
        "channel": channel,
        "mirrors": list(mirrors),
        "path": f"channels/{channel}.json",
        "sha256": hashlib.sha256(catalog.channel_envelope).hexdigest()
        if catalog.channel_envelope is not None
        else None,
    }
    manifest = source / "engine-manifest.json"
    old_engine = read_document(manifest) if manifest.is_file() else {}
    frontend = select_frontend(catalog.engine, catalog.document)
    retained_libraries = cast("dict[str, dict[str, object]]", inputs["retainedLibraries"])
    if "dinkster-frontend" in retained_libraries:
        frontend = cast("dict[str, object]", retained_libraries["dinkster-frontend"]["wheel"])
    previous_frontend = select_frontend(old_engine)
    previous_compiler: dict[str, object] = {}
    compiler = select_compiler(catalog.engine, catalog.document)
    if compiler is None:
        locks = cast("dict[str, dict[str, object]]", catalog.engine.get("dependencies", {}))
        locked = cast("list[dict[str, object]]", locks.get(variant, {}).get("wheels", []))
        compiler = next((row for row in locked if row.get("name") == "dinkster-workflow"), None)
    if "dinkster-workflow" in retained_libraries:
        compiler = cast("dict[str, object]", retained_libraries["dinkster-workflow"]["wheel"])
    retained: dict[str, str] = {}
    for name, _expected in generation.files:
        if is_software_metadata(name):
            actual = content_digest(source / name)
            retained[name] = actual
    wheels = source / "installed-wheels.json"
    if wheels.is_file():
        for wheel in cast("list[dict[str, object]]", read_document(wheels)["wheels"]):
            name, version, _, _ = parse_wheel_filename(cast("str", wheel["filename"]))
            if name == "dinkster-frontend":
                previous_frontend = {"version": str(version), "sha256": wheel["sha256"]}
            elif name == "dinkster-workflow":
                previous_compiler = {"version": str(version), "sha256": wheel["sha256"]}
    components: list[dict[str, object]] = []

    def component(
        kind: str,
        name: str,
        old_version: object,
        old_digest: object,
        new_version: object,
        new_digest: object,
    ) -> None:
        def identity(version: object, digest: object) -> dict[str, object] | None:
            if version is None and digest is None:
                return None
            return {"version": version, "digest": digest}

        before, after = identity(old_version, old_digest), identity(new_version, new_digest)
        older = False
        if isinstance(old_version, str) and isinstance(new_version, str):
            try:
                older = Version(new_version) < Version(old_version)
            except InvalidVersion:
                pass
        components.append(
            {
                "kind": kind,
                "name": name,
                "current": before,
                "target": after,
                "changed": before != after,
                "downgrade": older,
            }
        )

    component(
        "engine",
        "engine",
        generation.engine_version,
        generation.engine_release,
        catalog.engine["version"],
        catalog.channel.engine_release,
    )
    component("base", variant, None, generation.base, None, base_id)
    component(
        "editor",
        "editor",
        (previous_frontend or {}).get("version"),
        (previous_frontend or {}).get("sha256"),
        (frontend or {}).get("version"),
        (frontend or {}).get("sha256"),
    )
    if compiler or previous_compiler:
        component(
            "compiler",
            "dinkster-workflow",
            previous_compiler.get("version"),
            previous_compiler.get("sha256"),
            (compiler or {}).get("version"),
            (compiler or {}).get("sha256"),
        )
    tools = cast("dict[str, object]", catalog.document.get("tools", {}))
    tools_version = None
    reference = None
    if tools:
        from .environment_tools import tools_reference

        reference = tools_reference(tools)
        tools_version = reference["label"][11:].rsplit("-", 1)[0]
    component("tools", "tools", None, None, tools_version, tools.get("sha256"))
    components[-1]["application"] = "launcher"
    components[-1]["currentVerified"] = False
    components[-1]["inScope"] = False
    components[-1]["changed"] = False
    components[-1]["reference"] = reference
    selected = source / "dinkster.lock"
    installed = (
        {
            cast("str", row["pack"]): row
            for row in cast("list[dict[str, object]]", read_document(selected).get("packs", []))
        }
        if selected.is_file()
        else {}
    )
    target_lock = inputs.get("catalogLock")
    registry = cast("dict[str, object] | None", inputs.get("registry"))
    target = (
        read_document(Path(target_lock))
        if isinstance(target_lock, str)
        else (cast("dict[str, object]", registry["sources"]) if registry else None)
    )
    proposed = (
        {
            cast("str", row["pack"]): row
            for row in cast("list[dict[str, object]]", target.get("packs", []))
        }
        if target is not None
        else installed
    )
    for name in sorted(installed.keys() | proposed.keys()):
        before, after = installed.get(name, {}), proposed.get(name, {})
        component(
            "pack",
            name,
            before.get("version"),
            before.get("artifactDigest"),
            after.get("version"),
            after.get("artifactDigest"),
        )
        if registry and name in cast("dict[str, object]", registry["publishedBindings"]):
            locks = cast("dict[str, object]", registry["dependencyLocks"])
            current_locks = {
                path.parent.name: read_document(path)
                for path in (source / "packs").glob("*/pack-lock.json")
                if path.parent.name.partition("~")[0] == name
            }
            target_locks = {
                key: lock for key, lock in locks.items() if key.partition("~")[0] == name
            }
            if current_locks != target_locks:
                components[-1].update(changed=True, dependenciesChanged=True)
    impact: dict[str, object] | None = None
    if switching:
        from .home import installation_project_impact

        # Unknown impact must never become an empty list of affected projects.
        impact = installation_project_impact(root)
    minimum = catalog.document.get("minimumDesktopVersion")
    if desktop_version is not None and isinstance(minimum, str):
        if Version(desktop_version) < Version(minimum):
            raise EnvironmentError(f"This software requires Desktop {minimum} or later")
    if selection != update_selection_identity(root):
        raise EnvironmentError("Installation changed during review; request a new plan")
    bound = {
        "root": str(root),
        "selection": selection,
        "sourceChannel": source_channel,
        "channel": channel,
        "variant": variant,
        "mirrors": list(mirrors),
        "channelReference": channel_reference,
        "channelManifest": catalog.document,
        "engineManifest": catalog.engine,
        "baseManifest": base,
        "baseId": base_id,
        "inputs": inputs,
        "components": components,
        "retainedSoftware": retained,
        "impact": impact,
        "desktopVersion": desktop_version,
    }
    approval = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(bound, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
                "ascii"
            )
        ).hexdigest()
    )
    return {
        "operation": "update",
        "root": str(root),
        "current": current,
        "selectionApproval": selection,
        "sourceChannel": source_channel,
        "channel": channel,
        "channelChanged": switching,
        "channelReference": channel_reference,
        "variant": variant,
        "engineRelease": catalog.channel.engine_release,
        "baseId": base_id,
        "version": catalog.engine["version"],
        "components": components,
        "downloadBytes": None,
        "downgrade": any(row["downgrade"] for row in components),
        "stale": catalog.cached_channel,
        "impact": impact,
        "approval": approval,
        "minimumDesktopVersion": minimum,
        "gpus": [],
        "refusal": None,
    }
