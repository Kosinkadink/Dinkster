"""Plan and apply a locked managed generation."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from platform import machine
from typing import cast

from dinkster_registry import InstallError
from dinkster_store import default_project
from dinkster_workers.provision import ProvisionError


def setup_preflight(root: Path, *, cancelled: bool = False) -> dict[str, object]:
    from .environment_state import library_engine, retryable_setup_root, shared_library

    parent = root
    while not parent.exists():
        parent = parent.parent
    refusal = None
    if (engine := library_engine(shared_library())) is not None:
        refusal = {
            "code": "library-held",
            "message": f"Another installation's engine ({engine}) is using the library. "
            "Stop that engine before setting up. Nothing was downloaded or changed.",
        }
    if (
        not root.is_absolute()
        or root.is_symlink()
        or root.is_junction()
        or (root.exists() and not root.is_dir())
        or (
            root.is_dir()
            and not cancelled
            and any(path.name != "registries.toml" for path in root.iterdir())
            and not retryable_setup_root(root)
        )
    ):
        refusal = {"code": "invalid-root", "message": "Choose a new or empty installation folder."}
    return {"freeBytes": shutil.disk_usage(parent).free, "refusal": refusal}


def plan_setup(args: argparse.Namespace) -> dict[str, object]:
    from dinkster_registry_plan.compatibility import target_markers
    from dinkster_registry_plan.registry import (
        RegistryConfig,
        StaticPackIndex,
        load_registries,
        plan_registry_sources,
        select_registry,
    )
    from dinkster_workers.pack_environment import fetch_wheel

    from .environment_inference import inference_placements

    artifacts = importlib.import_module("dinkster_supervisor.environment_artifacts")
    state = importlib.import_module("dinkster_supervisor.environment_state")
    stores = importlib.import_module("dinkster_supervisor.environment_stores")
    runtime_module = importlib.import_module("dinkster_supervisor.environment_runtime")
    inference_placements(getattr(args, "inference_pack", ()))
    if (getattr(args, "engine_release", None) is None) != (getattr(args, "base_id", None) is None):
        raise state.EnvironmentError(
            "exact release selection requires both --engine-release and --base-id"
        )
    for option, required in (
        ("source_approval", "engine_source"),
        ("frontend_approval", "frontend_version"),
        ("inference_approval", "inference"),
    ):
        if getattr(args, option, None) and not getattr(args, required, None):
            raise state.EnvironmentError(
                f"--{option.replace('_', '-')} requires --{required.replace('_', '-')}"
            )
    root = args.root.expanduser().resolve()
    args.port = args.port if args.port is not None else 3639
    runtime_module.validate_assignment(1, args.engine, args.port, tuple(args.gpu))
    if state.read_current(root) is not None:
        raise state.EnvironmentError("environment already has an active snapshot; use update")
    preflight = setup_preflight(args.root.expanduser().absolute())
    if preflight["refusal"] is not None:
        refusal = cast("dict[str, str]", preflight["refusal"])
        if refusal["code"] != "library-held" or args.yes:
            raise state.EnvironmentError(refusal["message"], reason=refusal)
    variant = args.variant
    if variant is None and sys.platform == "darwin" and machine().lower() == "arm64":
        variant = "mac-arm64"
    if variant is None:
        raise state.EnvironmentError("setup requires an explicit --variant")
    store = stores.select_store(root, args.data)
    channel = args.channel or "stable"
    mirrors = tuple(args.mirror or ("https://releases.dinkster.org",))
    if args.frontend_version and args.offline:
        raise state.EnvironmentError("--frontend-version requires online release metadata")
    catalog = artifacts.discover(mirrors, channel, store=store, offline=args.offline)
    if args.frontend_version:
        frontend = importlib.import_module("dinkster_supervisor.environment_frontend")
        document = {
            **catalog.document,
            "frontend": frontend.resolve_frontend(args.frontend_version, engine=catalog.engine),
        }
        frontend.select_frontend(catalog.engine, document)
        catalog = replace(catalog, document=document)
    base_id = catalog.channel.base_for(variant)
    base = catalog.bases[variant]
    from .environment_hardware import setup_gpus

    gpus = list(args.gpu) if args.gpu else setup_gpus(base, variant)
    if getattr(args, "engine_release", None) not in (None, catalog.channel.engine_release) or (
        getattr(args, "base_id", None) not in (None, base_id)
    ):
        raise state.EnvironmentError(
            "selected channel does not match the approved engine release/base"
        )
    inference = None
    if args.inference:
        if args.offline:
            raise state.EnvironmentError(
                "explicit inference selection requires online release metadata"
            )
        selection = importlib.import_module("dinkster_supervisor.environment_inference")
        inference = (
            selection.locked_inference(args.inference, catalog.engine, variant)
            if "inferenceCommit" in catalog.engine
            else selection.resolve_inference(args.inference, args.package_index)
        )
    defaults = catalog.engine.get("defaultPacks")
    if not isinstance(defaults, dict) or not defaults:
        raise state.EnvironmentError("target engine has no default pack declaration")
    config_path = args.registries or root / "registries.toml"
    config = (
        load_registries(config_path)
        if args.registries is not None or config_path.is_file()
        else RegistryConfig()
    )
    selector = args.registry or ("" if config.registries else "https://registry.dinkster.org")
    missing: list[str] = []
    skipped: list[str] = []
    engine_packages = artifacts.engine_package_versions(
        catalog.engine, variant, base, inference=inference
    )
    sources, locks = plan_registry_sources(
        config,
        select_registry(config, selector),
        cast("dict[str, str]", defaults),
        engine_version=cast("str", catalog.engine["version"]),
        engine_packages=engine_packages,
        skipped=skipped,
        markers=target_markers(base),
        variant=variant,
        base_id=base_id,
        index=StaticPackIndex(
            store / "metadata" / "registry", offline=args.offline, read_only=True
        ),
        errors=missing if args.offline and not args.plan else None,
    )
    runtime = artifacts.runtime_inputs(catalog, variant, store, inference=inference)
    payloads = {
        (wheel.sha256, wheel.filename): wheel
        for lock in locks
        for package in lock.packages
        for wheel in package.wheels
    }
    cached_payloads: dict[str, str | None] = {}
    for wheel in payloads.values():
        identity = wheel.sha256 + "/" + wheel.filename
        try:
            cached_payloads[identity] = str(fetch_wheel(wheel, store / "wheels", offline=True))
        except ProvisionError:
            cached_payloads[identity] = None
    if args.offline and not args.plan:
        from dinkster_store import object_path
        from dinkster_workers.pack_lock import GenerationPackages, plan_pack
        from packaging.tags import parse_tag
        from packaging.utils import parse_wheel_filename

        archives = importlib.import_module("dinkster_supervisor.environment_archives")
        constraints = importlib.import_module("dinkster_supervisor.environment_constraints")
        missing.extend(
            f"runtime input missing or corrupt: {row['path']}; sha256:{row['sha256']}"
            for row in runtime
            if not row["cached"]
        )
        with tempfile.TemporaryDirectory(prefix="dinkster-offline-preflight-") as directory:
            retained_base = object_path(store / "bases", base_id)
            if not retained_base.exists():
                parts = artifacts.artifact_rows(base["archive"]["parts"], "filename")
                cached_parts = tuple(
                    object_path(store / "downloads", base_id) / row["filename"] for row in parts
                )
                try:
                    retained_base = archives.extract_base(
                        cached_parts,
                        Path(directory) / "base",
                        platform=base["platform"]["os"],
                        executable=base["interpreter"]["executable"],
                        expected_parts=parts,
                    ).parent
                except (OSError, ValueError) as exc:
                    missing.append(f"cached base interpreter unavailable: {exc}")
            try:
                compatibility = constraints.wheel_compatibility(
                    retained_base / base["interpreter"]["executable"]
                )
            except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
                missing.append(f"cannot select offline pack wheels: {exc}")
            else:
                versions = {
                    str(parse_wheel_filename(row["name"])[0]): str(
                        parse_wheel_filename(row["name"])[1]
                    )
                    for row in catalog.engine["artifacts"]
                    if row["name"].endswith(".whl")
                    and parse_wheel_filename(row["name"])[0] not in base["replaces"]
                }
                if catalog.engine.get("dependencies") is not None:
                    versions.update(
                        {
                            row["name"]: row["version"]
                            for row in artifacts.dependency_wheels(
                                catalog.engine["dependencies"][variant]
                            )
                            if row["name"] not in base["replaces"]
                        }
                    )
                versions.update({row["name"]: row["version"] for row in base["wheels"]})
                facts = GenerationPackages(
                    versions,
                    compatibility["markers"]["python_full_version"],
                    frozenset(tag for text in compatibility["tags"] for tag in parse_tag(text)),
                    compatibility["markers"],
                )
                for lock in locks:
                    selected = plan_pack(
                        lock,
                        facts,
                        variant=variant,
                        own_environment_size=0,
                        wheel_store=store / "wheels",
                        offline=True,
                    )
                    missing.extend(f"pack {lock.pack}: {error}" for error in selected.conflicts)
                    for wheel in selected.wheels:
                        if cached_payloads[wheel.sha256 + "/" + wheel.filename] is None:
                            missing.append(
                                f"pack {lock.pack}: wheel missing or corrupt: {wheel.filename}; "
                                f"sha256:{wheel.sha256}"
                            )
        if missing:
            raise InstallError("offline setup inputs missing or corrupt:\n" + "\n".join(missing))
    plan = [
        f"Environment: {root}",
        f"Store: {store}",
        f"Engine binding: {args.engine}; listen on 127.0.0.1:{args.port}; "
        f"CUDA_VISIBLE_DEVICES={','.join(gpus)}",
        f"Engine: {catalog.engine['version']} ({catalog.channel.engine_release})",
        f"Runtime: Python {base['python']}; {variant}; base {base_id}",
        *skipped,
        *(
            f"Pack: {entry.pack}@{entry.version}; {entry.source}; {entry.artifact_digest}"
            for entry in sources.packs
        ),
        *(
            f"Dependency lock: {lock.pack}; "
            f"sha256:{hashlib.sha256(lock.to_json().encode('ascii')).hexdigest()}; "
            f"Python {lock.requires_python}; engine API {lock.engine or 'exact packages'}"
            for lock in locks
        ),
        *(
            f"Pack payload: {wheel.filename}; sha256:{wheel.sha256}; "
            f"{wheel.size} bytes; {wheel.url}; "
            f"{'cached' if cached_payloads[wheel.sha256 + '/' + wheel.filename] else 'not cached'}"
            for wheel in payloads.values()
        ),
        *(
            f"Runtime payload: {row['path']}; sha256:{row['sha256']}; "
            f"{row['size']} bytes; {'cached' if row['cached'] else 'not cached'}"
            for row in runtime
        ),
        "Missing runtime payload bytes: "
        f"{sum(cast('int', row['size']) for row in runtime if not row['cached'])}",
        f"Pack payload upper bound: {sum(wheel.size for wheel in payloads.values())} bytes; "
        "includes all locked alternatives before target-interpreter selection",
        "No runtime or pack payloads acquired; no snapshot built or activated",
    ]
    if catalog.cached_channel:
        plan.append("Use the last acquired channel selection")
    if inference is not None:
        plan.append(inference["notice"])
    result: dict[str, object] = {
        "refusal": preflight["refusal"],
        **({"inference": inference} if inference is not None else {}),
        **({"frontend": catalog.document["frontend"]} if args.frontend_version else {}),
        "root": str(root),
        "store": str(store),
        "channel": channel,
        "engineVersion": catalog.engine["version"],
        "engineApiVersion": engine_packages.get("dinkster-api", catalog.engine["version"]),
        "engineRelease": catalog.channel.engine_release,
        "baseId": base_id,
        "variant": variant,
        "engine": args.engine,
        "port": args.port,
        "gpus": gpus,
        "runtimeInputs": runtime,
        "sources": json.loads(sources.record_json()),
        "dependencyLocks": {lock.execution_id: json.loads(lock.to_json()) for lock in locks},
        "skippedPackVersions": skipped,
        "maximumPackPayloadBytes": sum(wheel.size for wheel in payloads.values()),
        "cachedPackPayloads": cached_payloads,
        "plan": plan,
    }
    for selection in ("inference", "frontend"):
        selected = result.get(selection)
        if selected is None:
            continue
        approval = (
            "sha256:" + hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()
        )
        if getattr(args, selection + "_approval", None) not in (None, approval):
            raise state.EnvironmentError(
                f"{selection} selection changed after planning; request a new plan"
            )
        result[selection + "Approval"] = approval
    runtime_bytes = sum(cast("int", row["size"]) for row in runtime if not row["cached"])
    if runtime_bytes > cast("int", preflight["freeBytes"]):
        raise state.EnvironmentError(
            "The drive has too little free space for the runtime download.",
            reason={"code": "insufficient-space"},
        )
    pack_bytes = sum(
        wheel.size
        for wheel in payloads.values()
        if cached_payloads[wheel.sha256 + "/" + wheel.filename] is None
    )
    identity = {
        key: result.get(key)
        for key in (
            "root",
            "store",
            "channel",
            "variant",
            "engine",
            "port",
            "gpus",
            "engineRelease",
            "baseId",
            "sources",
            "dependencyLocks",
            "inference",
            "frontend",
        )
    }
    identity["mirrors"] = mirrors
    identity["packageIndex"] = args.package_index
    identity["name"] = getattr(args, "name", None)
    identity["library"] = str(state.shared_library())
    identity["inProcessPacks"] = getattr(args, "in_process_pack", None)
    identity["inferencePacks"] = getattr(args, "inference_pack", [])
    approval = "sha256:" + hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if getattr(args, "pack_estimate_identity", None) not in (None, approval):
        raise state.EnvironmentError("setup inputs changed after planning; request a new plan")
    result.update(
        approval=approval,
        packEstimateIdentity=approval,
        runtimeDownloadBytes=runtime_bytes,
        downloadEstimate={
            "kind": "upper-bound",
            "bytes": runtime_bytes + pack_bytes,
            "reason": "Runtime and default-pack download upper bound. Includes all locked wheel "
            "alternatives before interpreter selection. Not expanded installation size.",
        },
    )
    return result


def apply_setup(
    args: argparse.Namespace, approved: dict[str, object], result: dict[str, object] | None = None
) -> int:
    from dinkster_registry import LockedPack, Lockfile
    from dinkster_registry_plan.registry import registry_source_lock
    from dinkster_store import pack_archive_path
    from dinkster_store.primitives import atomic_write
    from dinkster_workers.pack_environment import fetch_wheel
    from dinkster_workers.pack_lock import PackLock

    from .environment_generations import require_uv
    from .environment_progress import preparation_progress

    preparation_progress("preparing-packs")
    observed = plan_setup(args)
    if observed["refusal"] is not None:
        from .environment_state import EnvironmentError

        refusal = cast("dict[str, str]", observed["refusal"])
        raise EnvironmentError(refusal["message"], reason=refusal)
    if observed["approval"] != approved["approval"]:
        raise InstallError("setup inputs changed after planning; request a new plan")
    require_uv()
    store = Path(cast("str", approved["store"]))
    sources = Lockfile.from_record_json(json.dumps(approved["sources"]))
    locks = {
        name: PackLock.from_json(json.dumps(document))
        for name, document in cast("dict[str, object]", approved["dependencyLocks"]).items()
    }
    with tempfile.TemporaryDirectory(prefix="dinkster-setup-") as directory:
        staging = Path(directory)
        archives = staging / "artifacts"
        archives.mkdir()
        admitted: list[LockedPack] = []
        for entry in sources.packs:
            preparation_progress("preparing-packs")
            wheel = next(
                package for package in locks[entry.pack].packages if package.name == entry.pack
            )
            try:
                payload = fetch_wheel(wheel.wheels[0], store / "wheels", offline=True)
            except ProvisionError:
                if args.offline:
                    raise
                # Shared cache writes belong to the locked snapshot builder.
                payload = fetch_wheel(wheel.wheels[0], staging / "wheels")
            archive = pack_archive_path(archives, entry.artifact_digest)
            archive.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(payload, archive)
            admitted.append(
                registry_source_lock(
                    entry, archive, engine_version=cast("str", approved["engineApiVersion"])
                )
            )
        catalog = staging / "dinkster.lock"
        atomic_write(catalog, Lockfile.of(admitted).record_json())
        preparation_progress("prepared-packs", len(admitted), len(admitted))
        from . import environment

        prepared = environment.argument_parser().parse_args(
            ["--root", cast("str", approved["root"]), "setup", "--yes"]
        )
        vars(prepared).update(vars(args))
        prepared.yes, prepared.plan = True, False
        prepared.root = Path(cast("str", approved["root"]))
        prepared.data = store
        prepared.channel = approved["channel"]
        prepared.variant = approved["variant"]
        prepared.gpu = approved["gpus"]
        prepared.engine_release = approved["engineRelease"]
        prepared.base_id = approved["baseId"]
        prepared.catalog_lock, prepared.artifacts = catalog, archives
        prepared.require_defaults = True
        prepared.pack_estimate_identity = None
        pack_paths: list[Path] = []
        for lock in locks.values():
            path = staging / (lock.execution_id + ".pack-lock.json")
            lock.write(path)
            pack_paths.append(path)
        prepared.pack_lock = pack_paths
        prepared.mirror = args.mirror or ["https://releases.dinkster.org"]
        if args.inference:
            prepared.inference_approval = approved["inferenceApproval"]
        if args.frontend_version:
            prepared.frontend_approval = approved["frontendApproval"]
        return (
            environment.run(prepared)
            if result is None
            else environment.install_generation(prepared, result)
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dinkster setup",
        description="Plan and build a managed snapshot from published locks",
    )
    confirmation = parser.add_mutually_exclusive_group()
    confirmation.add_argument("--yes", action="store_true", help="apply without prompting")
    confirmation.add_argument(
        "--plan", action="store_true", help="inspect published setup without applying"
    )
    parser.add_argument("--json", action="store_true", help="emit the setup plan as JSON")
    parser.add_argument("--root", type=Path, default=default_project())
    parser.add_argument("--data", type=Path)
    parser.add_argument("--variant")
    parser.add_argument("--engine", default="main")
    parser.add_argument("--port", type=int, default=3639)
    parser.add_argument("--gpu", action="append", default=[])
    parser.add_argument("--channel", choices=("stable", "nightly"))
    parser.add_argument("--inference", help="exact inference version or full source commit")
    parser.add_argument("--frontend-version", help="exact published dinkster-frontend version")
    parser.add_argument(
        "--package-index", help="simple package index for inference and dependencies"
    )
    parser.add_argument("--mirror", action="append", default=[])
    parser.add_argument("--registry", default=os.environ.get("DINKSTER_REGISTRY", ""))
    parser.add_argument(
        "--registries", type=Path, default=os.environ.get("DINKSTER_REGISTRIES") or None
    )
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = plan_setup(args)
        if not args.plan:
            print("\n".join(cast("list[str]", result["plan"])), file=sys.stderr)
            if not args.yes:
                if not sys.stdin.isatty():
                    raise InstallError(
                        "confirmation requires a terminal; use --yes to apply or --plan to inspect"
                    )
                if input("Apply this plan? [y/N] ").strip().lower() not in {"y", "yes"}:
                    return 0
            return apply_setup(args, result)
    except (InstallError, ProvisionError, OSError, ValueError) as exc:
        print(f"setup refused: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(result, sort_keys=True)
        if args.json
        else "\n".join(cast("list[str]", result["plan"]))
    )
    return 0
