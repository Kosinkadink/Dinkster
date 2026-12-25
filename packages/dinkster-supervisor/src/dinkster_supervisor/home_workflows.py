"""Machine-owner saved workflows, without engine or general asset authority."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, cast

from aiohttp import web
from dinkster_assets import AssetVault
from dinkster_library import AsyncLibraryClient, LibraryError
from dinkster_library._workflows import WORKFLOW_MEDIA_TYPE
from dinkster_library.asset_identity import digest_bytes, is_digest
from dinkster_library.client import MAX_MESSAGE
from dinkster_shared_routes.records import (
    CreateRecordBody,
    RecordParams,
    ScopeQuery,
    UpdateRecordBody,
    UploadQuery,
)
from dinkster_store.http_endpoints import EndpointError, StreamBody, invalid_request
from dinkster_store.primitives import open_read

from .supervisor import is_loopback

if TYPE_CHECKING:
    from .home import HomeLibrary


def _owner(request: web.Request, scope: str | None) -> None:
    if (
        not is_loopback(request)
        or "Authorization" in request.headers
        or scope not in (None, "local")
    ):
        raise EndpointError(403, "forbidden", "Only the machine owner may save local workflows.")


def _workflow(data: bytes) -> None:
    try:
        document: object = json.loads(data)
        if not isinstance(document, dict):
            raise ValueError("workflow must be an object")
        value = cast("dict[str, object]", document)
        if (
            value.get("format") != "dinkster-workflow"
            or value.get("formatVersion") != 1
            or not isinstance(value.get("graphs"), dict)
        ):
            raise ValueError("expected an editor workflow document")
        json.dumps(value, allow_nan=False)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise invalid_request(f"invalid workflow JSON: {error}") from error


def _document(root: Path, digest: str) -> bytes:
    if not is_digest(digest):
        raise invalid_request("digest must be 'blake3:<64 hex>'")
    try:
        with open_read(root / "vault" / digest[7:9] / digest[7:], "rb") as source:
            data = source.read(MAX_MESSAGE + 1)
    except OSError as error:
        raise EndpointError(409, "missing", "Upload the workflow bytes first.") from error
    if len(data) > MAX_MESSAGE:
        raise EndpointError(413, "too-large", "Workflow exceeds the upload limit.")
    if digest_bytes(data) != digest:
        raise EndpointError(409, "asset-integrity-error", "Stored workflow bytes changed.")
    _workflow(data)
    return data


async def _project(client: AsyncLibraryClient, identifier: object) -> None:
    project = (await client.call("projects.get", id=identifier))["project"]
    if project is None or cast("dict[str, object]", project)["deleted"]:
        raise LibraryError("missing", "project is unavailable")


async def _record(client: AsyncLibraryClient, identifier: str) -> dict[str, object]:
    record = (await client.call("records.get", scope="local", id=identifier))["record"]
    if record is None:
        raise LibraryError("missing", "no such workflow")
    value = cast("dict[str, object]", record)
    if value["mediaType"] != WORKFLOW_MEDIA_TYPE:
        raise LibraryError("missing", "no such workflow")
    await _project(client, value.get("project", "default"))
    return value


class HomeWorkflows:
    def __init__(self, library: HomeLibrary | None) -> None:
        self.library = library

    async def upload(
        self, request: web.Request, query: UploadQuery, body: StreamBody
    ) -> web.Response:
        _owner(request, query.scope)
        if query.fields() - {"scope"}:
            raise invalid_request("Home accepts only workflow bytes, not file or media imports")
        if body.length is not None and body.length > MAX_MESSAGE:
            raise EndpointError(413, "too-large", "Workflow exceeds the upload limit.")
        assert self.library is not None
        # Admission precedes consuming the stream. Once admitted, engine startup
        # waits for this binding's close rather than replaying a consumed upload.
        async with self.library.borrow() as client:
            root = self.library.root
            data = bytearray()
            try:
                async with asyncio.timeout(30):
                    async for chunk in body.content.iter_chunked(65536):
                        data.extend(chunk)
                        if len(data) > MAX_MESSAGE:
                            raise EndpointError(
                                413, "too-large", "Workflow exceeds the upload limit."
                            )
            except TimeoutError as error:
                raise EndpointError(408, "upload-timeout", "Workflow upload timed out.") from error
            except (ConnectionError, OSError, web.RequestPayloadError) as error:
                raise invalid_request("workflow upload was interrupted") from error
            contents = bytes(data)
            _workflow(contents)
            digest = digest_bytes(contents)
            declared = request.headers.get("X-Dinkster-Digest")
            if declared is not None and declared != digest:
                raise invalid_request("declared digest does not match workflow bytes")

            def publish() -> None:
                vault = AssetVault(root / "vault")
                with vault.writer(digest) as writer:
                    writer.write(contents)
                    writer.commit()

            await asyncio.to_thread(publish)
            result = await client.call(
                "grants.put",
                scope="local",
                grant={
                    "digest": digest,
                    "kind": "asset/file",
                    "mediaType": "application/octet-stream",
                    "extension": "bin",
                    "byteSize": len(contents),
                },
            )
            return web.json_response({"digest": digest}, status=201 if result["created"] else 200)

    async def create(self, request: web.Request, body: CreateRecordBody) -> web.Response:
        _owner(request, body.scope)
        if body.media_type != WORKFLOW_MEDIA_TYPE:
            raise EndpointError(403, "forbidden", "Home saves workflow records only.")
        assert self.library is not None
        async with self.library.borrow() as client:
            if not (await client.call("grants.has", scope="local", digest=body.digest))["granted"]:
                raise EndpointError(409, "missing", "Upload the workflow bytes first.")
            await asyncio.to_thread(_document, self.library.root, body.digest)
            result = await client.call(
                "records.create",
                scope="local",
                project=body.project if body.project is not None else "default",
                record={
                    "name": body.name,
                    "digest": body.digest,
                    "mediaType": body.media_type,
                    "folder": body.folder,
                    "labels": body.labels,
                },
            )
            return web.json_response(result["record"], status=201)

    async def get(
        self, request: web.Request, params: RecordParams, query: ScopeQuery
    ) -> web.Response:
        _owner(request, query.scope)
        assert self.library is not None
        async with self.library.borrow() as client:
            return web.json_response(await _record(client, params.record_id))

    async def update(
        self, request: web.Request, params: RecordParams, body: UpdateRecordBody
    ) -> web.Response:
        _owner(request, body.scope)
        if body.media_type not in (None, WORKFLOW_MEDIA_TYPE):
            raise EndpointError(403, "forbidden", "Home saves workflow records only.")
        assert self.library is not None
        async with self.library.borrow() as client:
            current = await _record(client, params.record_id)
            if body.project is not None and body.project != current.get("project", "default"):
                raise invalid_request("copy the workflow to put it in another project")
            if body.digest is not None:
                if not (await client.call("grants.has", scope="local", digest=body.digest))[
                    "granted"
                ]:
                    raise EndpointError(409, "missing", "Upload the workflow bytes first.")
                await asyncio.to_thread(_document, self.library.root, body.digest)
            patch = {
                "mediaType" if key == "media_type" else key: value
                for key, value in asdict(body).items()
                if key not in {"scope", "revision", "project"} and value is not None
            }
            result = await client.call(
                "records.patch",
                scope="local",
                id=params.record_id,
                revision=body.revision,
                patch=patch,
            )
            if result["record"] is None:
                raise LibraryError("missing", "no such workflow")
            return web.json_response(result["record"])
