"""Project-visible byte grants for disposable retained editor pack calls."""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

from aiohttp import web
from dinkster_assets import AssetRef
from dinkster_assets.declared import PROJECTED_INDEX_KINDS_ENV
from dinkster_assets.model import AssetResolution, hidden_model_identities, local_file_signature
from dinkster_protocol.pack_functions import PackFunctionAnswer, PackFunctionRequest
from dinkster_protocol.pack_surfaces import PackRoute
from dinkster_server.auth import RAW_PRINCIPAL_KEY, current_principal, principal_for, resolve_scope
from dinkster_server.library import LIBRARY_KEY
from dinkster_server.pack_call_context import PackCallContext
from dinkster_server.projects import retained_project, validate_project
from dinkster_store.http_endpoints import EndpointError, endpoint_for
from dinkster_store.machine_authority import CALLER_KEY, credential_verifier
from dinkster_store.primitives import atomic_write
from dinkster_values.asset_folders import use_asset_folders
from dinkster_workers import SandboxPolicy

from .compose import ServingComposer
from .mounts_api import MountService
from .scoped_pack_calls import ScopedPackResources


@asynccontextmanager
async def retained_resources(
    request: web.Request,
    mounts: MountService | None,
    protected_roots: tuple[str, ...],
) -> AsyncIterator[ScopedPackResources]:
    """Intersect catalog visibility with live byte authority and exact files.

    Folder selections only narrow existing grants. No directory, original
    index, private binding, shared writable scratch or whole vault is exposed.
    """
    project = retained_project(request)
    caller = request.get(CALLER_KEY)
    endpoint = endpoint_for(request)
    if not project or caller is None or endpoint is None or endpoint.capability is None:
        raise EndpointError(403, "target-project-unavailable", "Choose the initiating project.")
    principal = principal_for(request)
    raw = request.get(RAW_PRINCIPAL_KEY, principal)
    capability = endpoint.capability
    uid = await validate_project(request, project)
    library = request.app.get(LIBRARY_KEY)
    scope = (
        resolve_scope(principal, "assets:read", None) if principal.allows("assets:read") else None
    )
    context = mounts.project_context(project) if mounts is not None and scope == "local" else None

    def folder_grants() -> object:
        if mounts is None or context is None:
            return None
        # Scan progress and index publication change availability, not authority.
        return (
            tuple(
                (mounts.table.get(identifier), mounts.settings_table.get(identifier))
                for identifier in context.mounts
            ),
            mounts.model_settings(),
        )

    initial_grants = folder_grants()
    granted: dict[Path, tuple[str, tuple[int, ...]]] = {}
    rows: list[dict[str, object]] = []

    async def recheck() -> None:
        live = current_principal(request.app, raw, stream=True)
        if (
            not caller.local
            or caller.expires <= time.time()
            or live.authorization_error is not None
            or live.principal_id != principal.principal_id
            or live.issuer != principal.issuer
            or not live.allows(capability)
            or await validate_project(request, project) != uid
        ):
            raise EndpointError(403, "pack-call-authority-ended", "Pack call authority ended.")
        if mounts is not None and context is not None:
            mounts.refresh_grants()
            if mounts.project_context(project) != context or folder_grants() != initial_grants:
                raise EndpointError(403, "pack-call-authority-ended", "Project folders changed.")
        if granted:
            if scope is None or not live.allows_in(scope, "assets:read") or library is None:
                raise EndpointError(403, "pack-call-authority-ended", "Asset authority ended.")
            for path, (digest, signature) in granted.items():
                if (
                    await asyncio.to_thread(library.asset_access, scope, digest) == "denied"
                    or local_file_signature(path.stat(), path) != signature
                ):
                    raise EndpointError(403, "pack-call-authority-ended", "Asset grants changed.")

    await recheck()
    with tempfile.TemporaryDirectory(prefix="pack-call-") as temporary:
        directory = Path(temporary)
        indexes: dict[tuple[str, Path, str], dict[str, object]] = {}
        indexed_kinds: set[str] = set()

        def include(ref: AssetRef, *, kind: str = "", mount_id: str = "") -> None:
            if library is None or scope is None:
                return
            if library.asset_access(scope, ref.digest) == "denied":
                return
            root: Path | None = None
            if mount_id and mounts is not None:
                mount = mounts.table.get(mount_id)
                path = mounts.table.resolve_location(ref.virtual_path, ref.digest)
                if mount is None or path is None:
                    return
                root = mount.path.resolve(strict=True)
                resolution = mounts.table.resolve_asset(ref.digest)
                if resolution is None or resolution.path != path:
                    resolution = AssetResolution(path)
            else:
                resolution = library.stored_assets.resolve_asset(ref.digest)
            if resolution is None:
                return
            path = resolution.path.resolve(strict=True)
            if path in granted:
                return
            if context is not None:
                with use_asset_folders(context):
                    if hidden_model_identities(path, ref.digest):
                        return
            stat = path.stat()
            root = root or path.parent
            key = (mount_id, root, kind)
            if key not in indexes:
                indexes[key] = {}
                rows.append(
                    {
                        "id": mount_id or f"asset-{len(rows)}",
                        "root": str(root),
                        "index": str(directory / f"{len(rows)}.json"),
                        "mode": "read",
                        "kind": kind,
                        "priority": len(rows),
                        "state": "ready",
                    }
                )
            indexes[key][path.relative_to(root).as_posix()] = {
                "digest": ref.digest,
                "size": stat.st_size,
                "mtimeNs": stat.st_mtime_ns,
                **(
                    {"verification": resolution.verification.to_json()}
                    if resolution.verification is not None
                    else {}
                ),
            }
            granted[path] = (ref.digest, local_file_signature(stat, path))

        def collect() -> None:
            if library is None or scope is None:
                return
            if mounts is not None and context is not None:
                for mount in mounts.table.ready_snapshot():
                    definition = mounts.table.get(mount.mount_id)
                    if (
                        mount.mount_id in context.mounts
                        and definition is not None
                        and definition == mounts.settings_table.get(mount.mount_id)
                    ):
                        # A ready, empty catalog is different from unavailable access.
                        if mounts.table.ready(mount.mount_id) and definition.path.is_dir():
                            indexed_kinds.add(mount.asset_kind)
                        for ref in mount.refs:
                            include(ref, kind=mount.asset_kind, mount_id=mount.mount_id)
            after: tuple[float, str] | None = None
            while True:
                page = library.store.query_assets(scope, project=project, limit=200, after=after)
                for observations in page:
                    include(observations[-1].asset, kind=observations[-1].kind)
                if len(page) < 200:
                    break
                last = page[-1]
                after = (max(item.created for item in last), last[-1].asset.digest)

        collecting = asyncio.create_task(asyncio.to_thread(collect))
        try:
            await asyncio.shield(collecting)
        except asyncio.CancelledError:
            await collecting
            raise
        for position, entries in enumerate(indexes.values()):
            atomic_write(directory / f"{position}.json", json.dumps(entries))
        snapshot = directory / "mounts.json"
        atomic_write(snapshot, json.dumps({"mounts": rows, "outputMount": None}))
        paths = (str(directory), *(str(path) for path in granted))
        await recheck()
        yield ScopedPackResources(
            SandboxPolicy(
                ro_binds=paths,
                protected_roots=protected_roots,
                protected_ro_exceptions=paths,
            ),
            {
                "DINKSTER_MOUNTS_SNAPSHOT": str(snapshot),
                PROJECTED_INDEX_KINDS_ENV: json.dumps(sorted(indexed_kinds)),
            },
            recheck,
        )


def retained_pack_context(
    request: web.Request,
    composer: ServingComposer,
    mounts: MountService | None,
    protected_roots: tuple[str, ...],
) -> PackCallContext:
    """Keep resource lifetimes inside the operation, not an individual waiter."""
    principal = principal_for(request)
    project = retained_project(request)
    assert project is not None

    async def lookup(node: str, function: str, args: Sequence[object]) -> object:
        async with retained_resources(request, mounts, protected_roots) as resources:
            return await composer.call_lookup(node, function, args, resources=resources)

    async def function(
        call: PackFunctionRequest, progress: Callable[[float, str], None]
    ) -> PackFunctionAnswer:
        async with retained_resources(request, mounts, protected_roots) as resources:
            return await composer.call_pack_function(call, progress, resources=resources)

    async def route(
        pack: str, declaration: PackRoute, data: Mapping[str, object], digest: str
    ) -> dict[str, object]:
        async with retained_resources(request, mounts, protected_roots) as resources:
            return await composer.call_pack_route(
                pack, declaration, data, digest, resources=resources
            )

    return PackCallContext(
        (
            project,
            principal.principal_id,
            principal.issuer or "",
            principal.browser_session_id or "",
            credential_verifier(request),
        ),
        lookup,
        function,
        route,
    )
