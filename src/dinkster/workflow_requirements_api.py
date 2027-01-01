"""Read-only workflow plans over host-owned manifests and local asset grants."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import cast

from aiohttp import web
from dinkster_assets import AssetError, AssetRef, AssetSource, MountsError, RemoteSource
from dinkster_schema import AssetWidget
from dinkster_server import LIBRARY_KEY, STATE_KEY, ServerLibrary, principal_for
from dinkster_server.preflight import parse_asset_consent
from dinkster_server.projects import validate_project
from dinkster_server.routes.execution import PLAN_WORKFLOW_KEY, plan_routes
from dinkster_store.http_endpoints import EndpointError, install_routes, invalid_request
from dinkster_values.asset_folders import use_asset_folders
from dinkster_workers import PackManifest

from .mounts_api import MOUNTS_KEY, MountService
from .project_folders import ProjectFolders
from .workflow_requirements import (
    VARIANTS,
    PackRequirement,
    RequirementError,
    generation_device,
    manifest_unavailability,
    node_problems,
    plan_workflow_requirements,
    project_requirements,
)


def _asset_present(
    asset: AssetRef, library: ServerLibrary, mounts: MountService | None, project: str | None
) -> bool:
    try:
        with replace(asset, resolver=library.vault).open():
            return True
    except (AssetError, OSError):
        pass
    if mounts is None:
        return False
    selected = mounts.project_context(project).mounts if project is not None else mounts.mount_ids()
    ready = {str(row["id"]) for row in mounts.table.descriptors() if row["state"] == "ready"}
    for mount_id in selected:
        grant = mounts.table.get(mount_id)
        if grant is None or mount_id not in ready:
            continue
        try:
            entries = mounts.table.entries(mount_id)
        except AssetError:
            continue
        for entry in entries:
            if entry.digest != asset.digest:
                continue
            try:
                ref = mounts.table.ref(entry.virtual_path)
                if not ref.local_path().resolve(strict=True).is_relative_to(grant.path.resolve()):
                    continue
                # Bind to this selected mount, not the table's global digest lookup.
                with ref.open():
                    if mounts.table.get(mount_id) == grant:
                        return True
            except (AssetError, OSError):
                continue
    return False


def add_workflow_requirement_routes(
    app: web.Application,
    *,
    manifests: Callable[[], Mapping[str, PackManifest]],
    engine_variant: str | None = None,
    generation: Path | None = None,
) -> None:
    async def handle_plan(request: web.Request, body: object) -> web.Response:
        principal = principal_for(request)
        if not principal.local or principal.kind != "human" or principal.delegation_id is not None:
            raise EndpointError(403, "local-operator-required", "A local operator is required.")
        library = request.app.get(LIBRARY_KEY)
        if library is None:
            raise EndpointError(503, "library-required", "A library is required.")
        try:
            if not isinstance(body, dict):
                raise RequirementError("request body must be an object")
            raw = cast("dict[str, object]", body)
            if set(raw) - {"workflows", "variant", "project", "assetSources"}:
                raise RequirementError("unknown workflow plan fields")
            workflows = raw.get("workflows")
            if not isinstance(workflows, list) or not workflows:
                raise RequirementError("workflows must be a non-empty list")
            variant = raw.get("variant", engine_variant)
            if variant is None:
                raise RequirementError(
                    "engine variant is undeclared; supply variant or launch with --engine-variant"
                )
            if not isinstance(variant, str):
                raise RequirementError("variant must be a string")
            device = None
            if variant not in VARIANTS:
                if generation is None or variant != engine_variant:
                    raise RequirementError(
                        f"variant must be one of {', '.join(VARIANTS)} "
                        "or the selected snapshot's variant"
                    )
                device = await asyncio.to_thread(generation_device, generation, variant)
            project = raw.get("project")
            if "project" in raw:
                await validate_project(request, project)
            if project is not None:
                ProjectFolders.validate_project(cast(str, project))
            consent = parse_asset_consent({"assetSources": raw.get("assetSources", {})})
            if isinstance(consent, str):
                raise RequirementError(consent)
            _, hinted = consent
            state = request.app[STATE_KEY]
            requirements = project_requirements(
                cast("list[object]", workflows),
                provider=lambda node: (
                    state.node_packs.get(node, "core") if node in state.schemas else None
                ),
            )
        except (ValueError, OSError, AssetError, MountsError) as exc:
            raise invalid_request(str(exc)) from exc
        installed = {pack: info.version or None for pack, info in state.packs.items()}
        declared = manifests()
        problems = node_problems(
            requirements,
            state.schemas,
            state.node_packs,
            state.choices,
            state.engine.pin_execution().node_unavailability,
        )

        def unavailable(pack: PackRequirement) -> str | None:
            manifest = declared.get(pack.pack)
            if pack.pack not in installed:
                return None  # The missing node diagnostic names the required provider.
            if manifest is None:
                return "check the installed pack manifest before running"
            return manifest_unavailability(pack, manifest, cast("str", variant), device=device)

        def sources(digest: str) -> list[AssetSource]:
            leads: list[AssetSource] = [RemoteSource(url) for url in hinted.get(digest, ())]
            if library.provenance is not None:
                leads.extend(
                    RemoteSource(url)
                    for url in library.provenance.sources(digest)
                    if url.startswith(("http://", "https://"))
                )
            if library.pack_assets is not None:
                need = library.pack_assets.need_for(digest)
                if need is not None:
                    leads.extend(need.sources)
            return leads

        mounts = request.app.get(MOUNTS_KEY)
        # A filename alone is not a digest or permission to download a model.
        named: set[tuple[str, str, str]] = set()
        for node, values in requirements.instances:
            schema = state.schemas.get(node)
            if schema is None:
                continue
            for spec in schema.inputs:
                widget = spec.widget
                if not isinstance(widget, AssetWidget) or not widget.kind.startswith("model/"):
                    continue
                name = values.get(spec.id)
                if isinstance(name, str) and name:
                    named.add((node, widget.kind, name))
        if named:
            context = (
                mounts.project_context(cast(str, project))
                if mounts is not None and project is not None
                else None
            )
            with use_asset_folders(context):
                for node, kind, name in sorted(named):
                    try:
                        if mounts and await asyncio.to_thread(mounts.table.bind_name, name, kind):
                            continue
                    except (AssetError, OSError):
                        pass
                    problems.append(f"node {node}: select {name!r} in a project {kind} folder")
        plan = await asyncio.to_thread(
            plan_workflow_requirements,
            requirements,
            installed_packs=installed,
            asset_available=lambda asset: _asset_present(
                asset, library, mounts, cast("str | None", project)
            ),
            sources_for=sources,
            pack_unavailable=unavailable,
        )
        plan = replace(plan, errors=(*plan.errors, *problems))
        return web.json_response(plan.to_wire(), headers={"Cache-Control": "no-store"})

    app[PLAN_WORKFLOW_KEY] = handle_plan
    install_routes(app, plan_routes)
