"""Invocation-bound partner work with engine-selected destinations and identities."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, cast
from urllib.parse import unquote, urlsplit
from uuid import UUID, uuid5

from aiohttp import ClientSession, ClientTimeout, DummyCookieJar
from dinkster_assets import AssetRef, digest_bytes, is_digest
from dinkster_protocol import Invocation
from dinkster_protocol.partner_operations import (
    PARTNER_CHUNK_BYTES,
    PARTNER_MEDIA_BYTES,
    validate_partner_message,
)
from dinkster_schema import TypeExpr
from dinkster_values import IMAGE_TYPE, MASK_TYPE, EncodedPayload, iter_value_tree
from dinkster_values.image_codec import render_image_png, render_mask_png

from .account import AccountError

if TYPE_CHECKING:
    from .partner_run import _PartnerRun


def _inputs(
    value: object, assets: dict[str, AssetRef], expected: TypeExpr | None = None, name: str = ""
) -> object:
    if isinstance(value, AssetRef):
        assets[value.digest] = value
        return {
            "digest": value.digest,
            "name": value.name,
            "size": value.size,
            "mediaType": value.media_type,
        }
    if isinstance(value, Mapping):
        return {key: _inputs(child, assets) for key, child in value.items()}
    if isinstance(value, list | tuple):
        element = expected.element if expected is not None and expected.kind == "list" else expected
        return [_inputs(child, assets, element, name) for child in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if expected is not None and expected.kind == "asset" and expected.element is not None:
        kind = expected.element.runtime_type_id()
        if kind in (IMAGE_TYPE, MASK_TYPE):
            # Bind renderer-derived bytes before trusting any worker upload or submission.
            data = render_mask_png(value) if kind == MASK_TYPE else render_image_png(value)
            asset = AssetRef(digest_bytes(data), f"{name}.png", len(data), "image/png")
            return _inputs(asset, assets)
    raise AccountError("Partner inputs must be JSON or asset references")


class BoundPartnerOperation:
    def __init__(self, run: _PartnerRun, invocation: Invocation, step_id: str) -> None:
        self.run = run
        self.node_type = invocation.node_type
        self.version = invocation.effective_schema.version
        self.step_id = step_id
        self.invocation_id = str(uuid5(UUID(run.run_id), invocation.node_id))
        self.assets: dict[str, AssetRef] = {}
        self.inputs = {
            name: _inputs(
                value.resolve(),
                self.assets,
                spec.type if (spec := invocation.effective_schema.input(name)) else None,
                name,
            )
            for name, value in invocation.inputs.items()
        }
        self.job_id: str | None = None
        self.submission: dict[str, object] | None = None
        self.uploads: dict[str, bytearray] = {}
        self.uploaded: set[str] = set()
        self.descriptors: dict[str, Mapping[str, object]] = {}
        self.downloads: dict[str, bytes] = {}
        self.transferred = 0
        self.requests = 0
        self.lock = asyncio.Lock()

    @classmethod
    async def bind(cls, run: _PartnerRun, invocation: Invocation) -> BoundPartnerOperation | None:
        if not invocation.node_type.startswith("dinkster.remote."):
            return None
        if invocation.job_ref is None or str(UUID(invocation.job_ref)) != run.run_id:
            raise AccountError("Partner invocation belongs to another run")
        matches = [
            call
            for call in run._calls
            if re.fullmatch(
                re.escape(str(call["path"])).replace(r"\[\*\]", r"\[[0-9]+\]"),
                invocation.node_id,
            )
        ]
        if len(matches) != 1:
            raise AccountError("Partner invocation is outside the admitted call plan")
        call = matches[0]
        if (call["nodeType"], call["schemaVersion"]) != (
            invocation.node_type,
            invocation.effective_schema.version,
        ):
            raise AccountError("Partner invocation differs from the admitted schema")
        for value in invocation.inputs.values():
            for leaf in iter_value_tree(value):
                if (
                    isinstance(leaf.payload, EncodedPayload)
                    and leaf.payload.is_deferred_unmaterialized
                ):
                    await leaf.payload.materialize_async()
        # Materialization may wait for a worker while the authorized run ends.
        run.require_live()
        bound = cls(run, invocation, str(call["id"]))
        selectors = cast(Mapping[str, object], call["inputs"])
        if any(bound.inputs.get(name) != value for name, value in selectors.items()):
            raise AccountError("Partner selectors differ from the admitted call plan")
        provided = cast(Mapping[str, object], call.get("providedInputs", {}))
        if any(bool(bound.inputs.get(name)) != value for name, value in provided.items()):
            raise AccountError("Partner input presence differs from the admitted call plan")
        previous = run._operations.setdefault(invocation.node_id, bound)
        if previous.inputs != bound.inputs or previous.step_id != bound.step_id:
            raise AccountError("Partner retry changed the original invocation")
        return previous

    def _worker_result(self, value: object, descriptors: dict[str, Mapping[str, object]]) -> object:
        if isinstance(value, dict):
            if "downloadUrl" in value:
                url = value.get("downloadUrl")
                digest, size = value.get("digest"), value.get("size")
                if (
                    not isinstance(url, str)
                    or not isinstance(digest, str)
                    or not is_digest(digest)
                    or type(size) is not int
                ):
                    raise AccountError("Invalid partner media descriptor")
                parsed, base = urlsplit(url), urlsplit(self.run.services.gateway_base)
                prefix = f"{base.path}/v1/downloads/{self.job_id}/"
                output = unquote(parsed.path.removeprefix(prefix))
                if (
                    (parsed.scheme, parsed.netloc) != (base.scheme, base.netloc)
                    or not parsed.path.startswith(prefix)
                    or not output
                    or output in {".", ".."}
                    or "/" in output
                    or "\\" in output
                    or parsed.fragment
                    or not 0 <= size <= PARTNER_MEDIA_BYTES
                ):
                    raise AccountError("Partner media is outside this job's gateway")
                previous = descriptors.get(digest, self.descriptors.get(digest))
                if previous is not None and previous["size"] != size:
                    raise AccountError("Partner media changed its declared size")
                descriptors[digest] = {"downloadUrl": url, "size": size}
                # Only descriptive scalars cross IPC; locators and authorization stay here.
                return {
                    key: child
                    for key, child in value.items()
                    if key
                    in {
                        "digest",
                        "size",
                        "mediaType",
                        "name",
                        "width",
                        "height",
                        "stream",
                        "frameIndex",
                        "frameCount",
                        "fps",
                    }
                    and (child is None or isinstance(child, str | int | float | bool))
                }
            return {key: self._worker_result(child, descriptors) for key, child in value.items()}
        if isinstance(value, list):
            return [self._worker_result(child, descriptors) for child in value]
        return value

    async def _job(self, method: str, path: str, document: object = None) -> dict[str, object]:
        result = await self.run.gateway_request(
            method,
            path,
            document,
            headers={
                "Idempotency-Key": self.invocation_id,
                "X-Dinkster-Job-Capabilities": "same-job-continuation-v1",
            }
            if method == "POST"
            else None,
        )
        if not isinstance(result, dict):
            raise AccountError("Invalid partner job response")
        job = result.get("job", result)
        if not isinstance(job, dict):
            raise AccountError("Invalid partner job response")
        identifier = str(UUID(str(job.get("jobId"))))
        if self.job_id is not None and identifier != self.job_id:
            raise AccountError("Partner response changed job identity")
        self.job_id = identifier
        descriptors: dict[str, Mapping[str, object]] = {}
        safe = cast(dict[str, object], self._worker_result(result, descriptors))
        self.descriptors.update(descriptors)
        return safe

    async def __call__(
        self,
        operation: str,
        document: Mapping[str, object],
        payload: bytes = b"",
    ) -> tuple[dict[str, object], bytes]:
        validate_partner_message(document, payload)
        async with self.lock:
            self.run.require_live()
            self.requests += 1
            if self.requests > 4096:
                raise AccountError("Partner invocation exceeds the operation limit")
            if document.get("gateway") != self.run.services.gateway_base:
                raise AccountError("Partner gateway differs from the engine selection")
            if operation == "upload":
                return await self._upload(document, payload), b""
            if payload:
                raise AccountError("Only media uploads accept binary data")
            if operation == "submit":
                return await self._submit(document), b""
            if self.job_id is None or (
                operation != "read" and document.get("jobId") != self.job_id
            ):
                raise AccountError("Partner operation names no owned job")
            if operation == "poll":
                return await self._job("GET", f"/v1/jobs/{self.job_id}"), b""
            if operation == "cancel":
                await self.run.gateway_request("DELETE", f"/v1/jobs/{self.job_id}")
                return {}, b""
            if operation == "read":
                return await self._read(document)
            raise AccountError("Unsupported partner operation")

    async def _submit(self, document: Mapping[str, object]) -> dict[str, object]:
        raw = document.get("submission")
        if not isinstance(raw, dict) or set(raw) - {
            "nodeType",
            "schemaVersion",
            "schemaSignature",
            "inputs",
            "routing",
            "resultDelivery",
            "waitSeconds",
            "expectedJobId",
        }:
            raise AccountError("Invalid partner submission")
        if (
            (raw.get("nodeType"), raw.get("schemaVersion")) != (self.node_type, self.version)
            or raw.get("inputs") != self.inputs
            or set(self.assets) != self.uploaded
            or raw.get("routing") != {"mode": "pooled"}
            or raw.get("resultDelivery") != "client"
        ):
            raise AccountError("Partner submission differs from the actual invocation")
        continuation = raw.get("expectedJobId")
        if continuation is not None and continuation != self.job_id:
            raise AccountError("Partner continuation names another job")
        submission = {key: value for key, value in raw.items() if key != "expectedJobId"}
        steps = cast(list[Mapping[str, object]], self.run._manifest["steps"])
        step = next(item for item in steps if item["id"] == self.step_id)
        if raw.get("schemaSignature") != step["schema_signature"]:
            raise AccountError("Partner signature differs from the admitted manifest")
        if self.submission is not None and submission != self.submission:
            raise AccountError("Partner retry changed the original submission")
        self.submission = submission
        return await self._job(
            "POST",
            "/v1/jobs",
            {
                **raw,
                "waitSeconds": 0,
                "runId": self.run.run_id,
                "runStepId": self.step_id,
                "runInvocationId": self.invocation_id,
            },
        )

    async def _upload(self, document: Mapping[str, object], payload: bytes) -> dict[str, object]:
        digest, offset = document.get("digest"), document.get("offset")
        if not isinstance(digest, str) or digest not in self.assets or type(offset) is not int:
            raise AccountError("Upload names no invocation input asset")
        asset = self.assets[digest]
        buffer = self.uploads.setdefault(digest, bytearray())
        if offset < 0 or offset > len(buffer) or offset + len(payload) > asset.size:
            raise AccountError("Upload offset exceeds its input asset")
        if offset < len(buffer):
            if buffer[offset : offset + len(payload)] != payload:
                raise AccountError("Upload retry changed bytes")
        else:
            if self.transferred + len(payload) > PARTNER_MEDIA_BYTES:
                raise AccountError("Partner invocation media exceeds the transfer limit")
            buffer.extend(payload)
            self.transferred += len(payload)
        if document.get("final") is True and digest not in self.uploaded:
            if len(buffer) != asset.size or digest_bytes(bytes(buffer)) != digest:
                raise AccountError("Upload content differs from its input asset")
            result = await self.run.gateway_request(
                "POST",
                "/v1/uploads",
                payload=bytes(buffer),
                headers={
                    "Content-Type": asset.media_type,
                    "X-Dinkster-Digest": digest,
                },
            )
            if not isinstance(result, dict) or result.get("digest") != digest:
                raise AccountError("Gateway did not accept the input asset")
            self.uploaded.add(digest)
        return {"digest": digest, "offset": len(buffer)}

    async def _read(self, document: Mapping[str, object]) -> tuple[dict[str, object], bytes]:
        digest, offset = document.get("digest"), document.get("offset")
        if not isinstance(digest, str) or digest not in self.descriptors or type(offset) is not int:
            raise AccountError("Read names no owned job output")
        descriptor = self.descriptors[digest]
        size = cast(int, descriptor["size"])
        if not 0 <= offset <= size:
            raise AccountError("Read offset exceeds its output")
        if digest not in self.downloads:
            retained = sum(map(len, self.downloads.values())) + sum(map(len, self.uploads.values()))
            if retained + size > PARTNER_MEDIA_BYTES:
                raise AccountError("Partner invocation media exceeds the transfer limit")
            async with (
                ClientSession(
                    cookie_jar=DummyCookieJar(), trust_env=False, timeout=ClientTimeout(total=15)
                ) as client,
                client.get(str(descriptor["downloadUrl"]), allow_redirects=False) as response,
            ):
                if response.status != 200:
                    raise AccountError("Partner output download refused")
                data = bytearray()
                async for chunk in response.content.iter_chunked(PARTNER_CHUNK_BYTES):
                    data.extend(chunk)
                    if len(data) > size:
                        raise AccountError("Partner output exceeds its declared size")
            if len(data) != size or digest_bytes(bytes(data)) != digest:
                raise AccountError("Partner output content does not match its descriptor")
            self.run.require_live()
            self.downloads[digest] = bytes(data)
        chunk = self.downloads[digest][offset : offset + PARTNER_CHUNK_BYTES]
        if self.transferred + len(chunk) > PARTNER_MEDIA_BYTES:
            raise AccountError("Partner invocation media exceeds the transfer limit")
        self.transferred += len(chunk)
        return {"size": size}, chunk
