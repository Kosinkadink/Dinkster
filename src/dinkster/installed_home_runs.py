"""Bind a dedicated managed engine to the running supervisor, never a renderer URL."""

from __future__ import annotations

import asyncio
import contextlib
import json
import secrets
from collections.abc import AsyncIterator, Callable, Mapping
from pathlib import Path
from typing import cast

import aiohttp
from aiohttp import web
from dinkster_library import LibraryClient, LibraryError
from dinkster_library._workflows import WORKFLOW_MEDIA_TYPE
from dinkster_server.app import STATE_KEY
from dinkster_server.auth import Principal, load_authenticator
from dinkster_server.library import LIBRARY_KEY
from dinkster_store.http_endpoints import EndpointError
from dinkster_store.primitives import atomic_write, read_text
from dinkster_supervisor.environment_state import dinkster_home
from dinkster_supervisor.environment_stores import installation_id
from dinkster_supervisor.home import OpenTarget, running_status
from dinkster_supervisor.home_enrollment import HomeEnrollment
from dinkster_supervisor.home_remote_access import RemoteAccessConsent

from .development_home_runs import DevelopmentHomeRuns, InstalledHome, relay_origin
from .development_home_workflow import DevelopmentWorkflow
from .remote_home import _check_project
from .services import resolve_services


class InstalledRuns:
    def __init__(self, root: Path, identity: str, library: LibraryClient):
        self.root = root.resolve(strict=True)
        self.identity = relay_origin(identity, owned=True)
        self.read_only = identity == resolve_services().identity_base
        self.library = library
        self.output_allowed: Callable[[str], str | None] = lambda _: None
        self.pending: tuple[str, str] | None = None
        self.approved: dict[str, object] | None = None
        self.discovery = asyncio.Event()
        self.relay: DevelopmentHomeRuns | None = None
        self.enrollment = HomeEnrollment(dinkster_home(), RemoteAccessConsent(dinkster_home()))
        self.acl = self.root / ("remote-workflows.json" if self.read_only else "remote-run.toml")
        self.approval = self.root / "remote-approval.json"

    async def authenticate(self, token: str) -> Principal | None:
        return await self.relay.authenticate(token) if self.relay else None

    async def prepare(self, run_id: str, link: Mapping[str, object] | None) -> None:
        if self.relay is None:
            raise EndpointError(403, "home-request-required", "Home access ended")
        await self.relay.prepare_remote_run(run_id, link)

    async def lifetime(self, app: web.Application) -> AsyncIterator[None]:
        task = asyncio.create_task(self._poll(app))
        try:
            yield
        finally:
            self.relay = None
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _poll(self, app: web.Application) -> None:
        while True:
            try:
                record = self.enrollment.active(self.identity)
                if record and (
                    self.acl.is_file()
                    or (not self.read_only and (self.root / "remote-compute").is_dir())
                ):
                    await self._connect(app, record)
            except (OSError, ValueError, EndpointError, LibraryError, aiohttp.ClientError):
                # A new connection never inherits the previous approval.
                pass
            finally:
                self.relay = None
                self.pending = None
                self.approved = None
                self.discovery.set()
            await asyncio.sleep(1)

    async def _connect(self, app: web.Application, record: dict[str, str]) -> None:
        running = await asyncio.to_thread(running_status)
        if not running:
            return
        url, status = running
        opened = status.get("open")
        epoch, home_id = status.get("selectionEpoch"), status.get("homeId")
        target = OpenTarget(self.root, "main")
        if (
            status.get("state") != "ready"
            or not isinstance(opened, dict)
            or opened.get("root") != str(self.root)
            or opened.get("engine") != target.engine
            or not isinstance(home_id, str)
            or type(epoch) is not int
        ):
            return
        home = InstalledHome(home_id, epoch, target, self.enrollment, self.output_allowed)
        approval: str | None = None
        acl = read_text(self.acl) if self.acl.is_file() else None
        selection = json.loads(acl or "null") if self.read_only else None
        if self.read_only and (
            not isinstance(selection, dict)
            or selection.get("enrollment") != record["id"]
            or selection.get("subject") != record["subject"]
            or not isinstance(selection.get("project"), str)
            or not isinstance(selection.get("uid"), str)
        ):
            return

        def authorize() -> Principal | None:
            try:
                if read_text(self.acl) != acl or (
                    approval is not None and read_text(self.approval) != approval
                ):
                    return None
                if selection is not None:
                    return Principal(
                        record["subject"],
                        {"project:" + selection["uid"]: frozenset({"assets:read"})},
                    )
                return load_authenticator(self.acl).principal(record["subject"])
            except (ValueError, OSError):
                return None

        def workflows(message: Mapping[str, object]) -> dict[str, object]:
            if (
                selection is None
                or message.get("project") != selection["project"]
                or message.get("expectedProjectUid") != selection["uid"]
            ):
                raise EndpointError(403, "project-refused", "Choose the authorized project")
            project, uid = selection["project"], selection["uid"]
            try:
                _check_project(self.library, project, uid)
                page = self.library.call(
                    "records.list",
                    scope="local",
                    project=project,
                    mediaType=WORKFLOW_MEDIA_TYPE,
                    limit=100,
                )
                _check_project(self.library, project, uid)
            except (LibraryError, ValueError):
                raise EndpointError(409, "project-changed", "Project changed") from None
            rows = [
                {k: row[k] for k in ("id", "name", "revision")}
                for row in cast(list[dict], page["records"])
            ]
            if page.get("cursor") or len(json.dumps(rows)) > 9800:
                raise EndpointError(413, "list-too-large", "Workflow list too large")
            return {"workflows": rows, "expectedProjectUid": uid}

        relay = DevelopmentHomeRuns(
            home,
            url,
            record,
            authorize=authorize,
            authorized_installations=lambda: frozenset({installation_id(self.root)}),
            job_for_run=lambda rid: app[STATE_KEY].queue.job_for_run(rid),
            offline_nodes=frozenset(),
            saved_workflows=workflows if selection is not None else None,
        )
        if self.read_only:
            self.relay = relay
            while authorize() and home.ready() and self.enrollment.permits(record):
                await relay.step()
                await asyncio.sleep(0.25)
            return

        from .shared_compute import dispatch_compute

        relay.compute = lambda operation, message: dispatch_compute(
            relay, home, app[STATE_KEY], operation, message, app.get(LIBRARY_KEY)
        )
        reader = DevelopmentWorkflow(relay, self.library) if acl is not None else None
        self.relay = relay
        challenge = ""
        pending = None
        while (
            home.ready()
            and self.enrollment.permits(record)
            and self.acl.is_file() == (acl is not None)
        ):
            grant = await relay.step(reader)
            if grant and reader and approval is None:
                if pending != grant:
                    pending = grant
                    challenge = secrets.token_hex(32)
                    self.pending = (grant, challenge)
                    atomic_write(
                        self.root / "remote-request.json",
                        json.dumps(
                            {
                                "challenge": challenge,
                                "subject": record["subject"],
                                "grant": grant,
                                "enrollment": record["id"],
                                "home": home_id,
                                "selection": epoch,
                            }
                        ),
                        mode=0o600,
                    )
                if self.approval.is_file():
                    raw = read_text(self.approval)
                    choice = json.loads(raw)
                    if isinstance(choice, dict) and choice.get("challenge") == challenge:
                        nodes, targets = choice.get("nodes"), choice.get("targets")
                        saved = choice.get("record")
                        if (
                            not isinstance(saved, str)
                            or not isinstance(nodes, list)
                            or not isinstance(targets, list)
                            or not nodes
                            or not targets
                            or not all(isinstance(v, str) and v for v in nodes + targets)
                        ):
                            raise ValueError("Invalid Home approval")
                        approval = raw
                        relay.offline_nodes = frozenset(nodes)
                        try:
                            permit = await reader.select_run(grant, saved, tuple(targets), self.acl)
                        except (KeyError, TypeError, AttributeError, RecursionError) as exc:
                            raise ValueError("Invalid saved workflow") from exc
                        if (
                            choice.get("uid") != permit.uid
                            or type(choice.get("revision")) is not int
                            or choice.get("revision") != permit.revision
                            or choice.get("digest") != permit.digest
                            or (
                                "outputId" in choice
                                and choice["outputId"] != self.output_allowed(permit.project)
                            )
                        ):
                            raise ValueError("Saved workflow changed")
                        self.pending = None
                        self.approved = dict(
                            project=permit.project,
                            uid=permit.uid,
                            record=saved,
                            revision=permit.revision,
                            outputId=self.output_allowed(permit.project),
                        )
            if grant:
                self.discovery.set()
            await asyncio.sleep(0.25)
