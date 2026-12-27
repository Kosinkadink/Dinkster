"""Registry review shipped with the supervisor, executed by the engine interpreter."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
from typing import cast

from dinkster_registry import InstallError, Lockfile
from dinkster_store.primitives import read_bytes, read_text
from packaging.markers import default_environment
from packaging.utils import parse_wheel_filename

from dinkster.registries import (
    DEFAULT_REGISTRIES_FILENAME,
    RegistryConfig,
    StaticPackIndex,
    load_registries,
    plan_registry_changes,
    plan_registry_sources,
    read_registry_pack_locks,
    select_registry,
    static_pack_release,
    static_release_wheel,
)


def registry_config(args: argparse.Namespace) -> RegistryConfig:
    """An explicit file is mandatory; the project default is optional."""
    if args.registries:
        return load_registries(Path(args.registries))
    if args.root:
        default_path = Path(args.root) / DEFAULT_REGISTRIES_FILENAME
        if default_path.is_file():
            return load_registries(default_path)
    return RegistryConfig()


def _cmd_plan_registry_sources(args: argparse.Namespace) -> None:
    artifacts = importlib.import_module("dinkster_supervisor.environment_artifacts")
    validate_manifest = artifacts.validate_manifest
    errors: list[str] = []
    try:
        engine = validate_manifest(
            read_bytes(args.engine_manifest),
            args.engine_release,
            None,
            allow_source=args.installed_lock is not None,
        )
    except (OSError, ValueError) as exc:
        if not args.collect_errors or args.engine_version is None:
            raise InstallError(f"target engine metadata refused: {exc}") from exc
        errors.append(f"target engine metadata refused: {exc}")
        engine = {"version": args.engine_version}
    engine_packages: dict[str, str] = (
        artifacts.engine_package_versions(engine, args.variant)
        if "artifacts" in engine or engine.get("source") == "git"
        else {}
    )
    if args.installed_lock is not None:
        installed_wheels = args.installed_lock.parent / "installed-wheels.json"
        if installed_wheels.is_file():
            try:
                rows = json.loads(read_bytes(installed_wheels))["wheels"]
                engine_packages = {
                    str(parse_wheel_filename(row["filename"])[0]): str(
                        parse_wheel_filename(row["filename"])[1]
                    )
                    for row in rows
                }
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise InstallError(f"target engine wheel identities cannot be read: {exc}") from exc
    markers = cast("dict[str, str]", dict(default_environment()))
    if args.installed_lock is not None:
        base_path = args.installed_lock.parent / "base-manifest.json"
        if base_path.is_file():
            try:
                base = validate_manifest(read_bytes(base_path), args.base_id, args.variant)
                python = cast("str", base["python"])
                markers.update(
                    python_full_version=python,
                    python_version=".".join(python.split(".")[:2]),
                    implementation_version=python,
                )
            except (OSError, ValueError) as exc:
                raise InstallError(f"target interpreter metadata refused: {exc}") from exc
    skipped: list[str] = []
    defaults = engine.get("defaultPacks")
    if args.installed_lock is None and (not isinstance(defaults, dict) or not defaults):
        raise InstallError("target engine has no default pack declaration")
    config = registry_config(args)
    selector = args.registry or ("" if config.registries else "https://registry.dinkster.org")
    index = StaticPackIndex(args.index_snapshot, offline=args.offline, read_only=True)
    installed = Lockfile()
    if args.installed_lock is not None:
        try:
            installed = Lockfile.from_record_json(read_text(args.installed_lock, encoding="utf-8"))
        except (InstallError, OSError, ValueError) as exc:
            if not args.collect_errors:
                raise InstallError(f"installed sources cannot be read: {exc}") from exc
            errors.append(f"installed sources cannot be read: {exc}")
        updates = tuple(args.update) if args.update is not None else None
        if args.engine_update:
            if args.add or updates is not None:
                raise InstallError("engine update cannot be combined with explicit pack changes")
            updates = tuple(
                entry.pack
                for entry in installed.packs
                if entry.publisher == "dinkster" and entry.source.partition(":")[0] == "registry"
            )
        selected = select_registry(config, args.registry) if args.registry else None
        try:
            # An empty --update means all publishers, never the intent of an engine update.
            if args.engine_update and not updates:
                sources, locks = installed, ()
            else:
                sources, locks = plan_registry_changes(
                    config,
                    installed,
                    selections=tuple(args.add),
                    updates=updates,
                    engine_version=cast("str", engine["version"]),
                    engine_packages=engine_packages,
                    markers=markers,
                    skipped=skipped,
                    variant=args.variant,
                    base_id=args.base_id,
                    selected=selected,
                    index=index,
                    errors=errors if args.collect_errors else None,
                )
            if args.engine_update:
                retained = Lockfile.of(
                    [
                        entry
                        for entry in installed.packs
                        if entry.publisher != "dinkster"
                        and entry.source.partition(":")[0] == "registry"
                    ]
                )
                locks += read_registry_pack_locks(
                    config,
                    retained,
                    variant=args.variant,
                    base_id=args.base_id,
                    selected=selected,
                    index=index,
                    errors=errors if args.collect_errors else None,
                    engine_packages=engine_packages,
                    markers=markers,
                )
        except InstallError as exc:
            if not args.collect_errors:
                raise
            errors.append(str(exc))
            sources, locks = installed, ()
    else:
        if args.add or args.update is not None or args.engine_update:
            raise InstallError("pack changes require --installed-lock")
        sources, locks = plan_registry_sources(
            config,
            select_registry(config, selector),
            cast("dict[str, str]", defaults),
            engine_version=cast("str", engine["version"]),
            engine_packages=engine_packages,
            markers=markers,
            skipped=skipped,
            variant=args.variant,
            base_id=args.base_id,
            index=index,
        )
    payloads = {
        (wheel.sha256, wheel.filename): wheel.size
        for lock in locks
        for package in lock.packages
        for wheel in package.wheels
    }
    source_wheels: dict[str, object] = {}
    bindings: dict[str, object] = {}
    selected_registry = select_registry(config, args.registry) if args.registry else None
    for entry in sources.packs:
        if entry in installed.packs and entry.pack not in {lock.pack for lock in locks}:
            continue
        registry = config.registry_for(entry, selected_registry)
        release = static_pack_release(registry, entry.pack, entry.version, index=index)
        wheel, identity = static_release_wheel(registry, release)
        if args.engine_update:
            bindings[entry.pack] = cast("dict[str, object]", release["installLocks"])[args.variant]
        if identity != entry.artifact_digest:
            raise InstallError(f"{entry.pack}: published source identity changed")
        source_wheels[entry.pack] = {
            "filename": wheel.filename,
            "size": wheel.size,
            "sha256": wheel.sha256,
            "url": wheel.url,
        }
    print(
        json.dumps(
            {
                "engineVersion": engine["version"],
                "engineRelease": args.engine_release,
                "variant": args.variant,
                "baseId": args.base_id,
                "sources": json.loads(sources.record_json()),
                "previousSources": json.loads(installed.record_json())
                if args.installed_lock is not None
                else {"packs": []},
                "sourceWheels": source_wheels,
                **({"publishedBindings": bindings} if args.engine_update else {}),
                "securityRegistries": {
                    entry.source: config.registry_for(entry, selected_registry).endpoint
                    if entry.source == "registry" or entry.source.startswith("registry:")
                    else entry.source
                    for entry in sources.packs
                },
                "dependencyLocks": {
                    lock.execution_id: json.loads(lock.to_json()) for lock in locks
                },
                "skippedPackVersions": skipped,
                "errors": errors,
                "maximumPackPayloadBytes": sum(payloads.values()),
                "plan": skipped
                + [
                    (
                        f"select {entry.pack}@{entry.version} from {entry.source} "
                        f"({entry.artifact_digest}) using its published {args.variant} lock"
                        if entry.pack in {lock.pack for lock in locks}
                        else f"retain {entry.pack}@{entry.version} from {entry.source} "
                        f"({entry.artifact_digest}) with its existing dependency lock"
                    )
                    for entry in sources.packs
                ],
            },
            sort_keys=True,
        )
    )


def configure(source_plan: argparse.ArgumentParser) -> None:
    source_plan.add_argument("--engine-manifest", type=Path, required=True)
    source_plan.add_argument("--engine-release", required=True)
    source_plan.add_argument("--engine-version", help="recorded version for diagnostic collection")
    source_plan.add_argument("--variant", required=True)
    source_plan.add_argument("--base-id", required=True)
    source_plan.add_argument("--index-snapshot", type=Path)
    source_plan.add_argument("--offline", action="store_true")
    source_plan.add_argument("--installed-lock", type=Path)
    source_plan.add_argument("--collect-errors", action="store_true")
    source_plan.add_argument("--engine-update", action="store_true")
    source_plan.add_argument("--add", action="append", default=[], metavar="PACK@VERSION")
    source_plan.add_argument(
        "--update", nargs="*", metavar="PACK", help="update selected registry packs; default: all"
    )
    source_plan.set_defaults(handler=_cmd_plan_registry_sources)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.set_defaults(registries=None, registry=None)
    configure(parser)
    try:
        _cmd_plan_registry_sources(parser.parse_args())
    except InstallError as exc:
        parser.exit(1, f"{exc}\n")
