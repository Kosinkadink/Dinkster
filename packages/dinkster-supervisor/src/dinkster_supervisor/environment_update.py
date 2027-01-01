"""One release review for terminal and Home, bound to local selection and impact."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import cast

import dinkster_registry_plan
from packaging.utils import parse_wheel_filename
from packaging.version import InvalidVersion, Version

from .environment_artifacts import EnvironmentCatalog, engine_package_versions, runtime_inputs
from .environment_frontend import select_compiler, select_frontend
from .environment_generations import SAMPLING_PACKS, validate_sampling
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
    root: Path,
    source: Path,
    catalog: EnvironmentCatalog,
    base: dict[str, object],
    *,
    selections: dict[str, dict[str, object]] | None = None,
) -> dict[str, object] | None:
    selected = source / "dinkster.lock"
    if not selected.is_file():
        return None
    installed = read_document(selected)
    rows = cast("list[dict[str, str]]", installed["packs"])
    registry = (
        set(selections)
        if selections is not None
        else {row["pack"] for row in rows if row["source"].partition(":")[0] == "registry"}
    )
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
                str(dinkster_registry_plan.COMMAND),
                "--root",
                str(root),
                *(
                    [
                        argument
                        for name, row in selections.items()
                        for argument in ("--add", f"{name}@{row['version']}")
                    ]
                    if selections is not None
                    else ["--engine-update"]
                ),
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
    bindings = cast("dict[str, dict[str, object]]", plan.get("publishedBindings", {}))
    locks = cast("dict[str, dict[str, object]]", plan["dependencyLocks"])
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
        or (selections is None and bindings.keys() != registry)
        or cast("dict[str, object]", plan["sourceWheels"]).keys() != registry
        or (selections is None and locks.keys() != executions)
        or {name.partition("~")[0] for name in locks} != registry
    ):
        raise EnvironmentError("Incomplete registry update review")
    if SAMPLING_PACKS.intersection(registry):
        versions = engine_package_versions(catalog.engine, str(base["variant"]), base)
        validate_sampling(
            cast("dict[str, object]", plan["sources"]), versions.get("dinkster-inference")
        )
    if selections is not None:
        for row in cast(
            "list[dict[str, object]]", cast("dict[str, object]", plan["sources"])["packs"]
        ):
            name = cast("str", row["pack"])
            if name in selections and any(
                row.get(key) != selections[name].get(key)
                for key in ("version", "artifactDigest", "publisher")
            ):
                raise EnvironmentError(f"Registry source {name} changed; review a new plan")
    return {
        "sources": plan["sources"],
        "sourceWheels": plan["sourceWheels"],
        "publishedBindings": bindings,
        "dependencyLocks": locks,
        "securityRegistries": plan["securityRegistries"],
    }


def select_update_inputs(
    source: Path,
    catalog: EnvironmentCatalog,
    registry: dict[str, object] | None,
    review: dict[str, object],
    store: Path,
) -> tuple[EnvironmentCatalog, dict[str, object] | None]:
    """Retain every unselected runtime and pack input through candidate construction."""
    plan = cast("list[str]", review["plan"])
    if "runtime" not in cast("list[str]", review["selected"]):
        from .environment_library import library_plan
        from .environment_sources import installed_release_catalog

        root = source.parent.parent
        previous_facts = set(library_plan(root, str(catalog.engine["version"])))
        catalog = installed_release_catalog(source, catalog.channel_name)
        plan[:] = [line for line in plan if line not in previous_facts]
        plan.extend(library_plan(root, str(catalog.engine["version"])))
    variant = cast("str", review["variant"])
    runtime = runtime_inputs(catalog, variant, store)
    review.update(
        engineRelease=catalog.channel.engine_release,
        version=catalog.engine["version"],
        baseId=catalog.channel.base_for(variant),
        runtimeInputs=runtime,
        runtimeDownloadBytes=sum(cast("int", row["size"]) for row in runtime if not row["cached"]),
    )
    plan[0] = f"update engine {review['version']} with {variant} base {review['baseId']}"
    plan[:] = [
        line
        for line in plan
        if not line.startswith(("artifact payload size ", "runtime cache: ", "runtime input "))
    ]
    plan.append(
        f"runtime cache: {review['runtimeDownloadBytes']} bytes missing; pack payloads are separate"
    )
    plan.extend(
        f"runtime input {row['path']}: sha256:{row['sha256']} "
        f"({row['size']} bytes; {'cached' if row['cached'] else 'not cached'})"
        for row in runtime
    )
    if registry is None:
        return catalog, None
    chosen = {
        row["name"]
        for row in cast("list[dict[str, object]]", review["components"])
        if row["kind"] == "pack" and row.get("selected")
    }
    merged = deepcopy(registry)
    merged["retainSourcesOnly"] = not chosen
    installed = read_document(source / "dinkster.lock")
    targets = {
        row["pack"]: row
        for row in cast(
            "list[dict[str, object]]", cast("dict[str, object]", registry["sources"])["packs"]
        )
    }
    merged["sources"] = {
        **installed,
        "packs": [
            targets[row["pack"]] if row["pack"] in chosen else row
            for row in cast("list[dict[str, object]]", installed["packs"])
        ],
    }
    locks = {
        path.parent.name: read_document(path)
        for path in (source / "packs").glob("*/pack-lock.json")
        if path.parent.name.partition("~")[0] not in chosen
    }
    locks.update(
        (name, lock)
        for name, lock in cast("dict[str, dict[str, object]]", registry["dependencyLocks"]).items()
        if name.partition("~")[0] in chosen
    )
    merged["dependencyLocks"] = locks
    merged["sourceWheels"] = {
        name: wheel
        for name, wheel in cast("dict[str, object]", registry["sourceWheels"]).items()
        if name in chosen
    }
    return catalog, merged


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
    selected: list[str] | None = None,
    refresh_registry: bool = False,
) -> dict[str, object]:
    """Describe immutable software inputs without changing local preferences or settings."""
    selection = update_selection_identity(root)
    settings = read_document(root / "environment.json")
    current = read_current(root)
    source = root / "builds" / str(current)
    generation = Generation.read(source / "build.json")
    if selected is not None and (
        inputs.get("files")
        or inputs.get("catalogLock")
        or inputs.get("inference")
        or base.get("source") == "user-defined"
        or base_id == "pending local build"
        or variant != generation.variant
        or inputs.get("inProcessPacks") != list(generation.in_process_packs)
        or inputs.get("isolatedInferencePacks") != sorted(generation.isolated_inference_packs)
    ):
        raise EnvironmentError("Selective updates require published channel and pack inputs")
    if refresh_registry:
        inputs = {
            **inputs,
            "registry": review_registry(root, source, catalog, base)
            if inputs.get("catalogLock") is None
            else None,
        }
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
    selected_lock = source / "dinkster.lock"
    installed = (
        {
            cast("str", row["pack"]): row
            for row in cast(
                "list[dict[str, object]]", read_document(selected_lock).get("packs", [])
            )
        }
        if selected_lock.is_file()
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
    runtime_changed = switching or any(
        row["changed"]
        for row in components
        if row["kind"] in {"engine", "base", "editor", "compiler"}
    )
    choices: list[dict[str, object]] = []
    if runtime_changed:
        choices.append({"id": "runtime", "kind": "runtime", "name": "Runtime", "components": []})
    for row in components:
        row["choiceId"] = None
        row["selected"] = False
        if not row["changed"]:
            continue
        choice_id = "runtime"
        if row["kind"] == "pack":
            independent = not runtime_changed
            name = cast("str", row["name"])
            if (
                runtime_changed
                and not switching
                and registry is not None
                and name in installed
                and name in proposed
            ):
                from .environment_sources import installed_release_catalog

                old_catalog = installed_release_catalog(source, catalog.channel_name)
                try:
                    retained_review = review_registry(
                        root,
                        source,
                        catalog,
                        base,
                        selections={name: installed[name]},
                    )
                    standalone_review = review_registry(
                        root,
                        source,
                        old_catalog,
                        old_catalog.bases[generation.variant],
                        selections={name: proposed[name]},
                    )
                    current_locks = {
                        path.parent.name: read_document(path)
                        for path in (source / "packs").glob("*/pack-lock.json")
                        if path.parent.name.partition("~")[0] == name
                    }
                    target_locks = {
                        key: lock
                        for key, lock in cast(
                            "dict[str, object]", registry["dependencyLocks"]
                        ).items()
                        if key.partition("~")[0] == name
                    }
                    independent = bool(
                        retained_review
                        and standalone_review
                        and retained_review["dependencyLocks"] == current_locks
                        and standalone_review["dependencyLocks"] == target_locks
                    )
                except EnvironmentError:
                    # A pack that cannot run on either runtime travels with the runtime.
                    independent = False
            if not independent:
                row["couplingReason"] = "This pack requires the compatible runtime and lock set."
            if independent:
                choice_id = f"pack:{name}"
                choices.append({"id": choice_id, "kind": "pack", "name": name, "components": []})
        row["choiceId"] = choice_id
        choice = next(choice for choice in choices if choice["id"] == choice_id)
        cast("list[str]", choice["components"]).append(f"{row['kind']}:{row['name']}")
    available = [cast("str", choice["id"]) for choice in choices]
    if selected is not None and (
        not selected or len(set(selected)) != len(selected) or not set(selected) <= set(available)
    ):
        raise EnvironmentError("Select distinct available update choices; request a new plan")
    chosen = sorted(available if selected is None else selected)
    if switching and chosen != sorted(available):
        raise EnvironmentError("Changing channel requires the complete target selection")
    for choice in choices:
        choice["selected"] = choice["id"] in chosen
    for row in components:
        row["selected"] = row["choiceId"] in chosen
    impact: dict[str, object] | None = None
    if chosen:
        from dinkster_library import LibraryError

        from .home import installation_project_impact

        # Unknown impact must never become an empty list of affected projects.
        try:
            impact = installation_project_impact(root)
        except (OSError, ValueError, LibraryError):
            if switching:
                raise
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
        "selected": chosen,
        "choices": choices,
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
        "choices": choices,
        "availableChangeCount": len(choices),
        "selectedChangeCount": len(chosen),
        "selected": chosen,
        "restartRequired": bool(chosen),
        "downloadEstimate": {
            "kind": "unknown",
            "bytes": None,
            "reason": "The full pack and helper download total is unknown. "
            "runtimeDownloadBytes counts verified missing runtime payloads only; "
            "review stages no artifacts.",
        },
        "downloadBytes": None,
        "downgrade": any(row["downgrade"] and row["selected"] for row in components),
        "stale": catalog.cached_channel,
        "impact": impact,
        "impactKnown": impact is not None,
        "approval": approval,
        "minimumDesktopVersion": minimum,
        "gpus": [],
        "refusal": None,
    }
