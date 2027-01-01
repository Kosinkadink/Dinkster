"""Plan and materialize environment-owned requirements without changing library records."""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from dinkster_assets import (
    AssetError,
    AssetNeed,
    AssetRef,
    AssetSource,
    AssetVault,
    PackAssetCatalog,
    ProvenanceStore,
    RemoteSource,
    acquire_need,
)
from dinkster_library import LibraryClient, LibraryError
from dinkster_registry.artifact import unpack_artifact
from dinkster_registry.install import Lockfile
from dinkster_schema import NodeSchema, canonical_name, claim_covers
from dinkster_store import pack_archive_path
from dinkster_store.library_paths import default_library_root
from dinkster_store.primitives import read_text
from dinkster_workers import PackManifest, load_manifest
from dinkster_workers.catalog import read_catalog
from dinkster_workers.pack_wheel import pack_manifest_path

from .workflow_requirements import (
    VARIANTS,
    PackRequirement,
    RequirementError,
    WorkflowRequirements,
    _object,
    generation_device,
    manifest_unavailability,
    node_problems,
    plan_workflow_requirements,
    project_requirements,
)


def load_project_requirements(
    root: Path,
    *,
    manifests: tuple[PackManifest, ...] = (),
) -> tuple[WorkflowRequirements, tuple[dict[str, object], ...]]:
    """Snapshot explicitly registered scoped records and verified local bytes.

    The local environment operator owns environment.json; a saved workflow cannot
    add references or authorize another scope. Activation must compare both
    requirements and input revisions/digests before replacing current.
    """
    project = _object(json.loads(read_text(root / "environment.json", "utf-8")), "project")
    if project.get("format") != "dinkster.project/1":
        raise RequirementError("expected a dinkster.project/1 project")
    additions = _object(project.get("additions", {}), "project additions")
    if set(additions) - {"packs", "assets"}:
        raise RequirementError("unknown project addition fields")
    packs: list[PackRequirement] = []
    raw_packs = additions.get("packs", [])
    raw_assets = additions.get("assets", [])
    references = project.get("workflows", [])
    if not all(isinstance(value, list) for value in (raw_packs, raw_assets, references)):
        raise RequirementError("project workflows, added packs and added assets must be lists")
    for raw in cast("list[object]", raw_packs):
        pack = _object(raw, "added pack")
        if set(pack) != {"pack", "version"} or any(
            not isinstance(value, str) or not value.strip() for value in pack.values()
        ):
            raise RequirementError("added pack requires exact nonempty pack and version strings")
        packs.append(PackRequirement(cast(str, pack["pack"]), cast(str, pack["version"])))
    explicit = WorkflowRequirements(
        tuple(packs),
        tuple(
            AssetRef.from_wire(_object(raw, "added asset"))
            for raw in cast("list[object]", raw_assets)
        ),
    )
    selected: set[tuple[str, str]] = set()
    for raw in cast("list[object]", references):
        ref = _object(raw, "workflow reference")
        if set(ref) != {"scope", "id"} or any(
            not isinstance(value, str) or not value.strip() for value in ref.values()
        ):
            raise RequirementError("workflow reference requires nonempty scope and id strings")
        selected.add((cast(str, ref["scope"]), cast(str, ref["id"])))
    if not selected:
        return project_requirements((), additions=explicit), ()
    library = project_library(root)
    if not (library / "vault").is_dir():
        raise RequirementError("project workflow vault is unavailable")
    vault = AssetVault(library / "vault")
    try:
        with LibraryClient(library) as helper:
            records: list[dict[str, object]] = []
            documents: list[object] = []
            for scope, record_id in sorted(selected):
                raw = helper.call("workflows.read", scope=scope, id=record_id)["record"]
                if raw is None:
                    raise RequirementError(f"workflow record {scope}/{record_id} is unavailable")
                record = dict(_object(raw, "workflow record"))
                if record["mediaType"] != "application/x-dinkster-workflow+json":
                    raise RequirementError(f"record {scope}/{record_id} is not a workflow")
                data = AssetRef(
                    cast(str, record["digest"]), cast(str, record["name"]), 0, resolver=vault
                ).read_bytes()
                documents.append(json.loads(data))
                records.append(record)

            def provider(node: str) -> str | None:
                owners = {
                    canonical_name(manifest.name)
                    for manifest in manifests
                    for part in (manifest, *manifest.parts)
                    if any(claim_covers(claim, node) for claim in part.namespaces)
                }
                if len(owners) > 1:
                    raise RequirementError(f"ambiguous target providers for node {node}")
                return next(iter(owners), None)

            requirements = project_requirements(documents, additions=explicit, provider=provider)
            for record in records:
                raw = helper.call("workflows.read", scope=record["scope"], id=record["id"])[
                    "record"
                ]
                if raw is None or any(
                    _object(raw, "workflow record")[key] != record[key]
                    for key in ("revision", "digest")
                ):
                    raise RequirementError("project workflow inputs changed; request a new plan")
            return requirements, tuple(
                {key: record[key] for key in ("scope", "id", "revision", "digest")}
                for record in records
            )
    except LibraryError as exc:
        raise RequirementError(
            f"cannot read project workflows through library helper: {exc}"
        ) from exc


def project_library(root: Path) -> Path:
    return Path(default_library_root(root))


def plan_project_requirements(
    root: Path,
    *,
    variant: str,
    source_generation: Path | None = None,
    target_generation: Path | None = None,
    catalog_lock: Path | None = None,
    artifacts: Path | None = None,
    target_device: str | None = None,
) -> dict[str, object]:
    """Plan from operator-supplied, already admitted release metadata.

    Environment acquisition admits the catalog's exact artifact identities.
    This boundary verifies cached archives, never downloads or trusts workflow leads.
    Only this project's verified vault bytes count as locally materialized.
    """
    device = target_device
    if target_device is not None:
        from dinkster_workers.manifest import KNOWN_ACCELERATORS

        if target_device not in KNOWN_ACCELERATORS:
            raise RequirementError("unsupported acquired target device")
        if target_generation is None or catalog_lock is None or artifacts is None:
            raise RequirementError("acquired target device requires target, catalog and artifacts")
    elif variant not in VARIANTS:
        selected = target_generation if target_generation is not None else source_generation
        if selected is None:
            raise RequirementError("custom workflow target requires a snapshot")
        device = generation_device(selected, variant)
    installed = (
        Lockfile.from_record_json(read_text(source_generation / "dinkster.lock", "utf-8"))
        if source_generation is not None
        else Lockfile()
    )
    target = (
        Lockfile.from_record_json(read_text(catalog_lock, "utf-8"))
        if catalog_lock is not None
        else Lockfile()
    )
    if target.packs and artifacts is None:
        raise RequirementError("trusted target artifact cache is unavailable; supply --artifacts")
    manifests: dict[str, PackManifest] = {}
    if artifacts is not None:
        with TemporaryDirectory(prefix="dinkster-workflow-plan-") as scratch:
            for pack in target.packs:
                archive = pack_archive_path(artifacts, pack.artifact_digest)
                extracted = unpack_artifact(
                    archive, Path(scratch) / pack.pack, pack.artifact_digest
                )
                manifest = load_manifest(pack_manifest_path(extracted))
                if canonical_name(manifest.name) != pack.pack:
                    raise RequirementError(
                        f"target manifest identity does not match pack {pack.pack}"
                    )
                manifests[pack.pack] = manifest
    requirements, inputs = load_project_requirements(root, manifests=tuple(manifests.values()))
    if requirements.packs and catalog_lock is None:
        raise RequirementError("trusted target pack catalog is unavailable; supply --catalog-lock")
    declared = PackAssetCatalog()
    declared.replace_all((pack, None, manifest.assets) for pack, manifest in manifests.items())
    library = project_library(root)
    vault = AssetVault(library / "vault") if (library / "vault").is_dir() else None

    def available(asset: AssetRef) -> bool:
        if vault is None:
            return False
        try:
            with replace(asset, resolver=vault).open():
                return True
        except (AssetError, OSError):
            return False

    def leads(digest: str) -> list[AssetSource]:
        sources: list[AssetSource] = [
            RemoteSource(url)
            for url in (provenance.sources(digest) if provenance is not None else ())
            if url.startswith(("http://", "https://"))
        ]
        need = declared.need_for(digest)
        if need is not None:
            sources.extend(need.sources)
        return sources

    def unavailable(pack: PackRequirement) -> str | None:
        entry = target.get(pack.pack)
        if entry is None:
            return f"select a trusted release providing {', '.join(pack.node_types) or pack.pack}"
        if pack.version is not None and entry.version != pack.version:
            return f"explicit version {pack.version} is unavailable in the selected target release"
        manifest = manifests[entry.pack]
        for node in pack.node_types:
            if not any(
                claim_covers(claim, node)
                for part in (manifest, *manifest.parts)
                for claim in part.namespaces
            ):
                return f"select a trusted provider of node {node}"
        return manifest_unavailability(pack, manifest, variant, device=device)

    with ExitStack() as stack:
        provenance = (
            ProvenanceStore(stack.enter_context(LibraryClient(library)))
            if library.is_dir()
            else None
        )
        plan = plan_workflow_requirements(
            requirements,
            installed_packs={pack.pack: pack.version for pack in installed.packs},
            asset_available=available,
            sources_for=leads,
            pack_unavailable=unavailable,
        )
    result: dict[str, object] = {
        "requirements": requirements.to_wire(),
        "plan": plan.to_wire(),
        "inputs": list(inputs),
    }
    if catalog_lock is not None:
        result["catalogDigest"] = hashlib.sha256(target.record_json().encode()).hexdigest()
    return result


def apply_project_requirements(
    root: Path,
    *,
    approved: dict[str, object],
    generation: Path,
    variant: str,
    source_generation: Path | None = None,
    catalog_lock: Path | None = None,
    artifacts: Path | None = None,
) -> dict[str, object]:
    """Materialize only an unchanged approved plan over an admitted target snapshot."""
    from .generation_packs import load_generation_packs

    current = plan_project_requirements(
        root,
        variant=variant,
        source_generation=source_generation,
        target_generation=generation,
        catalog_lock=catalog_lock,
        artifacts=artifacts,
    )
    if current != approved:
        raise RequirementError("project requirement plan changed; request a new plan")
    actions = _object(current["plan"], "project plan")
    if actions["errors"]:
        raise RequirementError("project requirement plan has blocking errors")
    target_variant, specs = load_generation_packs(generation)
    if target_variant != variant:
        raise RequirementError("target snapshot variant differs from approved plan")
    target = Lockfile.from_record_json(read_text(generation / "dinkster.lock", "utf-8"))
    selected = (
        Lockfile.from_record_json(read_text(catalog_lock, "utf-8"))
        if catalog_lock is not None
        else Lockfile()
    )
    if (
        catalog_lock is not None
        and hashlib.sha256(selected.record_json().encode()).hexdigest() != current["catalogDigest"]
    ):
        raise RequirementError("target catalog changed; request a new plan")

    manifests = tuple(
        load_manifest(path) for path in dict.fromkeys(spec.manifest for spec in specs)
    )

    def checked_requirements() -> WorkflowRequirements:
        requirements, inputs = load_project_requirements(root, manifests=manifests)
        if requirements.to_wire() != current["requirements"] or list(inputs) != current["inputs"]:
            raise RequirementError("project workflow inputs changed; request a new plan")
        return requirements

    requirements = checked_requirements()
    for pack in requirements.packs:
        installed = target.get(pack.pack)
        if installed is None or (pack.version is not None and installed.version != pack.version):
            raise RequirementError(f"target snapshot lacks approved pack {pack.pack}")
        if installed != selected.get(installed.pack):
            raise RequirementError(f"target pack {installed.pack} differs from selected catalog")
    # Source archives exclude generated catalogs. Check the sealed candidate before
    # acquiring assets, without importing code from a workflow or its pack hints.
    if requirements.instances:
        schemas: dict[str, NodeSchema] = {}
        owners: dict[str, str] = {}
        choices: dict[str, tuple[str, ...]] = {}
        unavailable: dict[str, str] = {}
        for spec in specs:
            manifest = load_manifest(spec.manifest, part=spec.part)
            catalog = read_catalog(manifest)
            if catalog is not None:
                schemas.update(catalog.schemas)
                owners.update(dict.fromkeys(catalog.schemas, canonical_name(manifest.name)))
                choices.update(catalog.combo_choices)
            unavailable.update(spec.node_unavailability)
        problems = node_problems(requirements, schemas, owners, choices, unavailable)
        if problems:
            raise RequirementError("; ".join(problems))
    for raw in cast("list[object]", actions["assets"]):
        action = _object(raw, "asset action")
        for name in cast("list[str]", action.get("packagedFrom", [])):
            if target.get(name) is None or target.get(name) != selected.get(name):
                raise RequirementError(f"target pack {name} differs from selected catalog")
    declared = PackAssetCatalog()
    declared.replace_all(
        (canonical_name(manifest.name), manifest.path.parent, manifest.assets)
        for manifest in manifests
    )

    def revalidate(_source: AssetSource | None = None, _size: int = 0) -> None:
        checked_requirements()

    vault = AssetVault(project_library(root) / "vault")
    for raw in cast("list[object]", actions["assets"]):
        revalidate()
        action = _object(raw, "asset action")
        ref = AssetRef.from_wire(action)
        sources: list[AssetSource] = [
            RemoteSource(url) for url in cast("list[str]", action["sources"])
        ]
        need = declared.need_for(ref.digest)
        if need is not None:
            sources.extend(
                source
                for source in need.sources
                if not isinstance(source, RemoteSource)
                and source.pack in cast("list[str]", action.get("packagedFrom", []))
            )
        result = acquire_need(
            AssetNeed(
                name=ref.name,
                digest=ref.digest,
                size=ref.size,
                media_type=ref.media_type,
                sources=tuple(sources),
            ),
            vault,
            pack_roots=declared.pack_roots(),
            before_publish=revalidate,
        )
        if not result.ok:
            raise RequirementError(f"asset {ref.name} ({ref.digest}): {result.detail}")
    after = plan_project_requirements(
        root,
        variant=variant,
        source_generation=generation,
        catalog_lock=catalog_lock,
        artifacts=artifacts,
    )
    if any(
        after.get(key) != current.get(key) for key in ("requirements", "inputs", "catalogDigest")
    ):
        raise RequirementError("project workflow inputs changed; request a new plan")
    if any(_object(after["plan"], "project plan").values()):
        raise RequirementError("target snapshot does not satisfy the approved requirements")
    return after
