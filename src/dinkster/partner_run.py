"""Consume browser-issued run authority without native account credentials."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from asyncio import sleep
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, cast
from uuid import UUID, uuid4

from aiohttp import ClientError, ClientSession, ClientTimeout, DummyCookieJar
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from dinkster_protocol import Invocation

from .account import AccountError, _base64url, _text
from .partner_operations import BoundPartnerOperation
from .services import Services

if TYPE_CHECKING:
    from dinkster_server.queue import Job

    from .pending_run import PendingRunActions


class PartnerRuns:
    """Own one-run authority through the server's preparation and cleanup hooks."""

    def __init__(
        self,
        services: Services,
        receive_grant: Callable[
            [Mapping[str, str], Sequence[Mapping[str, object]]],
            Awaitable[tuple[Mapping[str, object], Mapping[str, object]]],
        ],
        *,
        pending_actions: PendingRunActions | None = None,
        acknowledge: Callable[[Mapping[str, object]], Awaitable[Mapping[str, object]]]
        | None = None,
    ) -> None:
        """Receive grants from a cancellation-cooperative handoff.

        The handoff must cancel pending issuance or revoke authority it cannot
        deliver. A grant returned during cancellation is consumed only to revoke it.
        Acknowledgement authenticates the exact verified grant to its issuer;
        an ambiguous reply must raise, never authorize dispatch or resubmit work.
        """
        if acknowledge is not None and pending_actions is None:
            raise ValueError("Issuer acknowledgement requires one-use pending consumption")
        self.services = services
        self.receive_grant = receive_grant
        self.pending_actions = pending_actions
        self.acknowledge = acknowledge
        self._runs: dict[str, _PartnerRun] = {}
        self._preparing: set[str] = set()
        self._generation_session = uuid4().hex

    async def prepare_run(self, job: Job, link: Mapping[str, object] | None) -> None:
        from dinkster_server.partner_runs import partner_call_plan

        assert job.execution is not None and job.execution.schemas is not None
        graph = job.compiled_graph.graph if job.compiled_graph is not None else job.graph
        targets = job.compiled_graph.targets if job.compiled_graph is not None else job.targets
        if job.compiled_graph is None and job.execution.resolve_providers is not None:
            graph = job.execution.resolve_providers(graph)
        plan = partner_call_plan(
            graph,
            targets,
            job.execution.schemas,
            partner_nodes=job.execution.partner_nodes,
            native_asset_inputs=job.execution.native_asset_inputs,
        )
        if plan["problems"]:
            raise AccountError("The partner call plan cannot be authorized")
        calls = cast("list[Mapping[str, object]]", plan["calls"])
        if not calls:
            return
        if link is None or link.get("issuer") != self.services.identity_base:
            raise AccountError("The project has no matching partner account link")
        if job.run_id in self._runs:
            raise AccountError("The partner run was already prepared")
        run = _PartnerRun(self.services, job.run_id, _text(link, "id"))
        self._runs[job.run_id] = run
        self._preparing.add(job.run_id)
        binding = {
            "project_id": run.project_id,
            "engine_public_key": run._public,
            "run_id": run.run_id,
        }
        try:
            # Grant delivery cannot change the plan pinned by admission.
            delivery = asyncio.ensure_future(
                self.receive_grant(binding, json.loads(json.dumps(calls)))
                if self.pending_actions is None
                else self.pending_actions.receive(job, binding, json.loads(json.dumps(calls)))
            )
            cancelled = False
            cancellation_deadline = 0.0
            while not delivery.done():
                try:
                    if cancelled:
                        done, _ = await asyncio.wait(
                            {delivery},
                            timeout=max(
                                0.0, cancellation_deadline - asyncio.get_running_loop().time()
                            ),
                        )
                        if not done:
                            delivery.cancel()
                            break
                    else:
                        await asyncio.shield(delivery)
                except asyncio.CancelledError:
                    if not cancelled:
                        cancellation_deadline = asyncio.get_running_loop().time() + 5.0
                    cancelled = True
                    # A late grant can only be consumed for revocation, never dispatch.
                    await run.finish()
            # Join the cancelled handoff too: it may return already-issued authority.
            while not delivery.done():
                try:
                    await asyncio.shield(delivery)
                except asyncio.CancelledError:
                    cancelled = True
            grant, manifest = delivery.result()
            if cancelled:
                await run.finish()
            expired = (
                not cancelled
                and self.pending_actions is not None
                and self.pending_actions.expired(job.run_id)
            )
            await run.start(grant, manifest, calls, revoke_only=expired)
            if self.pending_actions is not None:
                assert run._binding is not None
                await self.pending_actions.consume(job, run._binding)
                if self.acknowledge is not None:
                    result = await self.acknowledge(dict(run._binding))
                    if result.get("id") != run._pass_id or result.get("acknowledged") is not True:
                        raise AccountError("The issuer did not confirm this run's acceptance")
                    # Historical acknowledgement is not current execution authority.
                    await run._check(run._token)
                    await self.pending_actions.confirm(job, run._binding)
                    run.require_live()
            payer = run._binding.get("payer_id") if run._binding is not None else None
            generation_scope = (
                hashlib.sha256(
                    json.dumps(
                        [
                            self._generation_session,
                            job.execution.partner_generation_scope,
                            self.services.identity_base,
                            job.authority_id,
                            run.project_id,
                            job.project,
                            job.project_uid,
                            job.scope,
                            payer,
                        ],
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest()
                if isinstance(payer, str) and payer and job.execution.partner_generation_scope
                else None
            )
            job.execution = replace(
                job.execution,
                partner_operation=run.bind,
                partner_generation_scope=generation_scope,
            )
        except BaseException:
            self._preparing.discard(job.run_id)
            await self.finish_run(job.run_id)
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise asyncio.CancelledError from None
            raise
        finally:
            self._preparing.discard(job.run_id)

    async def finish_run(self, run_id: str) -> None:
        run = self._runs.get(run_id)
        try:
            if self.pending_actions is not None:
                self.pending_actions.finish(run_id)
        finally:
            # A failed local tombstone must not skip remote authority cleanup.
            if run is not None:
                await run.finish()
                if run_id not in self._preparing:
                    self._runs.pop(run_id, None)


class _PartnerRun:
    """Keep run credentials and signing authority exclusively in the engine.

    The caller supplies a browser-issued grant and the admitted call plan. This
    class never signs in, issues a pass, or reads native account state.
    """

    def __init__(
        self,
        services: Services,
        job_ref: str,
        project_id: str,
    ) -> None:
        self.services = services
        self.run_id = str(UUID(job_ref))
        self.project_id = str(UUID(project_id))
        self._key = Ed25519PrivateKey.generate()
        self._public = _base64url(
            self._key.public_key().public_bytes(
                serialization.Encoding.Raw, serialization.PublicFormat.Raw
            )
        )
        self._lock = asyncio.Lock()
        self._ended = False
        self._claimed = False
        self._registration_attempted = False
        self._token = ""
        self._renewal = ""
        self._pass_id = ""
        self._binding: dict[str, object] | None = None
        self._manifest: dict[str, object] = {}
        self._calls: list[Mapping[str, object]] = []
        self._operations: dict[str, BoundPartnerOperation] = {}
        self._expiry = 0
        self._refresh_task: asyncio.Task[None] | None = None

    def authorization_request(self, manifest_digest: str) -> dict[str, str]:
        """Public binding for the browser; it contains no execution credential."""
        return {
            "project_id": self.project_id,
            "engine_public_key": self._public,
            "run_id": self.run_id,
            "manifest_digest": manifest_digest,
        }

    async def _request(
        self,
        base: str,
        method: str,
        path: str,
        token: str,
        document: object = None,
        *,
        signed: bool = False,
        payload: bytes | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> object:
        url = base + path
        body = b"" if document is None else json.dumps(document, ensure_ascii=True).encode("ascii")
        headers = {"Authorization": f"Bearer {token}", "Cache-Control": "no-store"}
        if document is not None:
            headers["Content-Type"] = "application/json"
        if payload is not None:
            body = payload
        headers.update(extra_headers or {})
        if signed:
            # Only the engine's operator selection can choose paid QA execution.
            headers = {
                name: value
                for name, value in headers.items()
                if name.lower() != "x-dinkster-partner-mode"
            }
            headers["X-Dinkster-Partner-Mode"] = self.services.partner_mode
            proof_payload = {
                "iat": int(time.time()),
                "method": method,
                "url": url,
                "body_sha256": hashlib.sha256(body).hexdigest(),
                "token_sha256": hashlib.sha256(token.encode("ascii")).hexdigest(),
                "headers": {
                    name.lower(): value
                    for name, value in headers.items()
                    if name.lower() not in {"authorization", "cache-control"}
                },
            }
            protected = _base64url(b'{"alg":"Ed25519"}')
            encoded = _base64url(json.dumps(proof_payload).encode("ascii"))
            message = f"{protected}.{encoded}"
            headers["X-Dinkster-Run-Proof"] = (
                f"{message}.{_base64url(self._key.sign(message.encode('ascii')))}"
            )
        try:
            async with (
                ClientSession(
                    cookie_jar=DummyCookieJar(), trust_env=False, timeout=ClientTimeout(total=15)
                ) as client,
                client.request(
                    method,
                    url,
                    data=body if document is not None or payload is not None else None,
                    headers=headers,
                    allow_redirects=False,
                ) as response,
            ):
                if not 200 <= response.status < 300:
                    raise AccountError(f"Run authority request refused (HTTP {response.status})")
                if response.status == 204:
                    return None
                raw = bytearray()
                async for chunk in response.content.iter_chunked(64 * 1024):
                    raw.extend(chunk)
                    if len(raw) > 1024 * 1024:
                        raise AccountError("Run authority response is too large")
                return json.loads(raw)
        except (ClientError, TimeoutError, ValueError):
            raise AccountError("Run authority request failed; no exchange was retried") from None

    async def _check(self, token: str) -> None:
        raw = await self._request(
            self.services.identity_base, "POST", "/v1/run-passes/introspect", token
        )
        if not isinstance(raw, dict):
            raise AccountError("Invalid run authority response")
        claims = cast(dict[str, object], raw)
        expiry, issued, deadline = (claims.get(name) for name in ("exp", "iat", "deadline"))
        digest = hashlib.sha256(
            json.dumps(self._manifest, sort_keys=True, separators=(",", ":")).encode("ascii")
        ).hexdigest()
        expected = self.authorization_request(digest)
        if (
            any(claims.get(name) != value for name, value in expected.items())
            or claims.get("iss") != self.services.identity_base
            or claims.get("aud") != f"{self.services.gateway_audience}:run"
            or claims.get("purpose") != "partner-run"
            or claims.get("pass_id") != self._pass_id
            or type(expiry) is not int
            or type(issued) is not int
            or type(deadline) is not int
            or not issued <= time.time() < expiry <= deadline
        ):
            raise AccountError("Run authority does not match this execution")
        binding = {name: value for name, value in claims.items() if name not in {"iat", "exp"}}
        if self._binding is not None and binding != self._binding:
            raise AccountError("Run authority changed during renewal")
        self._binding = binding
        self._expiry = expiry

    def require_live(self) -> None:
        if self._ended or time.time() >= self._expiry:
            raise AccountError("The partner run has ended or expired")

    async def bind(self, invocation: Invocation) -> BoundPartnerOperation | None:
        self.require_live()
        return await BoundPartnerOperation.bind(self, invocation)

    async def gateway_request(
        self,
        method: str,
        path: str,
        document: object = None,
        *,
        payload: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> object:
        self.require_live()
        result = await self._request(
            self.services.gateway_base,
            method,
            path,
            self._token,
            document,
            signed=True,
            payload=payload,
            extra_headers=headers,
        )
        self.require_live()
        return result

    async def start(
        self,
        grant: Mapping[str, object],
        manifest: Mapping[str, object],
        calls: Sequence[Mapping[str, object]],
        *,
        revoke_only: bool = False,
    ) -> None:
        """Validate the issued binding and gateway-derived plan before dispatch."""
        async with self._lock:
            if self._claimed:
                raise AccountError("The partner run was already consumed or ended")
            self._claimed = True
            try:
                self._pass_id = str(UUID(_text(grant, "id")))
                token = _text(grant, "access_token")
                renewal = _text(grant, "renewal_token")
                self._manifest = json.loads(json.dumps(dict(manifest), ensure_ascii=True))
                admitted = json.loads(json.dumps(list(calls), ensure_ascii=True))
                self._calls = admitted
                await self._check(token)
                # Even cancellation may return unrelated authority. Adopt its
                # revocation credential only after verifying this run's binding.
                self._token = token
                self._renewal = renewal
                if revoke_only:
                    raise AccountError("The pending run expired before gateway preparation")
                if self._ended:
                    raise AccountError("The partner run has ended")
                # A lost PUT response does not establish that registration failed.
                self._registration_attempted = True
                await self._request(
                    self.services.gateway_base,
                    "PUT",
                    f"/v1/runs/{self.run_id}",
                    self._token,
                    self._manifest,
                    signed=True,
                )
                derived = await self._request(
                    self.services.gateway_base,
                    "POST",
                    "/v1/run-manifests",
                    self._token,
                    admitted,
                    signed=True,
                )
                if not isinstance(derived, dict) or derived.get("manifest") != self._manifest:
                    raise AccountError(
                        "The submitted call plan differs from the authorized manifest"
                    )
                self.require_live()
                self._refresh_task = asyncio.create_task(self._renew())
            except BaseException:
                await self.finish()
                raise

    async def _renew(self) -> None:
        while not self._ended:
            assert self._binding is not None
            margin = 0 if self._expiry == self._binding["deadline"] else 60
            await sleep(max(1, self._expiry - time.time() - margin))
            await self.refresh()

    async def refresh(self) -> None:
        """Renew only this live run, retaining its original authority binding."""
        async with self._lock:
            if self._ended:
                return
            if time.time() + 60 < self._expiry:
                return
            try:
                result = await self._request(
                    self.services.identity_base,
                    "POST",
                    f"/v1/run-passes/{self._pass_id}/renew",
                    self._renewal,
                    {},
                )
                if not isinstance(result, dict) or result.get("id") != self._pass_id:
                    raise AccountError("Invalid run renewal response")
                token = _text(cast(dict[str, object], result), "access_token")
                await self._check(token)
                if self._ended:
                    return
                await self._request(
                    self.services.gateway_base,
                    "PUT",
                    f"/v1/runs/{self.run_id}",
                    token,
                    self._manifest,
                    signed=True,
                )
                self._token = token
                self.require_live()
            except BaseException:
                await self.finish()
                raise

    async def finish(self) -> None:
        """Stop renewal and revoke the run, including its outstanding jobs."""
        self._ended = True
        failure: Exception | None = None
        task = self._refresh_task
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as error:
                failure = error
            finally:
                self._refresh_task = None
        try:
            self._operations.clear()
        finally:
            # The engine ends gateway work even when the worker cannot send cancellation.
            remote_ended = not self._token and not self._renewal
            if self._registration_attempted and self._token and self._binding is not None:
                try:
                    await self._request(
                        self.services.gateway_base,
                        "DELETE",
                        f"/v1/runs/{self.run_id}",
                        self._token,
                        signed=True,
                    )
                    remote_ended = True
                except AccountError:
                    pass
            if self._renewal and self._pass_id:
                try:
                    await self._request(
                        self.services.identity_base,
                        "DELETE",
                        f"/v1/run-passes/{self._pass_id}",
                        self._renewal,
                    )
                    remote_ended = True
                except AccountError:
                    pass
            if not remote_ended:
                raise AccountError("Remote run termination is unconfirmed")
        if failure is not None:
            raise failure
