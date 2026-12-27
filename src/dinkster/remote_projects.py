"""Remote choices and separately authorized saved runs for one signed-in browser."""

from __future__ import annotations

import asyncio
import json
import math
import re
import secrets
from dataclasses import dataclass, field
from typing import cast
from uuid import UUID

from dinkster_server.routes.identity import RemoteProjectsBody

from .account import AccountError, AccountSession
from .development_home_runs import relay_origin, run_fingerprint
from .workflow_overview import OVERVIEW_FORMAT


@dataclass(frozen=True)
class _Inspection:
    project: str
    uid: str
    record: str
    revision: int
    generation: str
    run: str | None
    name: str | None
    fingerprint: str | None
    owner: str
    shared_workflow: str | None


@dataclass
class _Choice:
    enrollment: UUID
    installation: str
    revision: str
    inspection: _Inspection | None
    handle: str = field(default_factory=lambda: secrets.token_hex(32))
    run_handle: str = field(default_factory=lambda: secrets.token_hex(32))
    cursors: dict[str, str] = field(default_factory=dict)
    listed: dict[tuple[str, str], str] = field(default_factory=dict)


def _rows(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise AccountError("Invalid Home response")
    return cast("list[dict[str, object]]", value)


def _text(value: object) -> str:
    if not isinstance(value, str) or not value or len(value) > 2048:
        raise AccountError("Invalid Home field")
    return value


class RemoteProjects:
    def __init__(self, account: AccountSession, session: str, subject: str):
        self.account = account
        self.session = session
        self.subject = subject
        self.choices: dict[str, _Choice] = {}
        self.refresh = asyncio.Lock()

    def current(self) -> None:
        if not self.account.matches_session(self.session):
            self.choices.clear()
            raise AccountError("Account changed")

    async def homes(self, only: UUID | None = None, *, runs: bool = False) -> list[dict[str, str]]:
        async with self.refresh:
            self.current()
            previous = {
                (c.enrollment, c.installation, c.revision, c.inspection): c
                for c in self.choices.values()
            }
            choices = {
                key: c
                for key, c in self.choices.items()
                if (only is not None and c.enrollment != only)
                or (not runs and c.inspection and c.inspection.shared_workflow)
            }
            rows: list[dict[str, str]] = []
            try:
                inventory = await asyncio.to_thread(self.account.homes)
                for home in _rows(inventory.get("homes")):
                    self.current()
                    shared = "sharedWith" in home
                    if shared and not runs:
                        continue
                    owner = _text(home.get("subject"))
                    if (shared and home["sharedWith"] != self.subject) or (
                        owner != self.subject
                    ) != shared:
                        raise AccountError("Different Home owner")
                    enrollment = UUID(_text(home.get("id")))
                    if only is not None and enrollment != only:
                        continue
                    label = _text(home.get("name"))
                    installations: list[dict[str, object]] = []
                    revision = ""
                    offer = None
                    if home.get("online") is True:
                        try:
                            status = await asyncio.to_thread(
                                self.account.development_home_request,
                                enrollment,
                                "/supervisor/status",
                            )
                            revision = _text(status.get("readRevision"))
                            installations = _rows(status.get("installations"))
                            offer = status.get("inspection")
                        except AccountError:
                            self.current()
                    if not installations:
                        installations = [{"handle": "offline", "selected": False}]
                    for item in installations:
                        key = _text(item.get("handle"))
                        selected = item.get("selected") is True and key != "offline"
                        inspection = None
                        if (
                            selected
                            and isinstance(offer, dict)
                            and offer.get("handle") == key
                            and offer.get("format") == OVERVIEW_FORMAT
                        ):
                            version = offer.get("revision")
                            if (
                                not isinstance(version, int)
                                or isinstance(version, bool)
                                or version < 1
                                or version > 2**53 - 1
                            ):
                                raise AccountError("Invalid workflow revision")
                            inspection = _Inspection(
                                _text(offer.get("project")),
                                _text(offer.get("uid")),
                                _text(offer.get("record")),
                                version,
                                _text(offer.get("generation")),
                                _text(offer["runHandle"]) if "runHandle" in offer else None,
                                _text(offer["projectName"]) if "projectName" in offer else None,
                                _text(offer.get("runFingerprint"))
                                if not shared and "runHandle" in offer
                                else None,
                                owner,
                                _text(offer.get("workflowName")) if shared else None,
                            )
                        if shared and not inspection:
                            continue
                        binding = (
                            enrollment,
                            key if selected else "offline:" + key,
                            revision,
                            inspection,
                        )
                        choice = previous.get(binding) or _Choice(*binding)
                        choices[choice.handle] = choice
                        row = {
                            "handle": choice.handle,
                            "label": label,
                            "state": "ready" if selected else "offline",
                        }
                        if "name" in item:
                            row["installationLabel"] = _text(item["name"])
                        if inspection:
                            row["inspectionProject"] = inspection.project
                        if shared:
                            row["owner"] = "@" + _text(home.get("ownerHandle"))
                        rows.append(row)
                self.current()
            except Exception:
                self.choices.clear()
                raise
            self.choices = choices
            return rows

    async def run(self, body: RemoteProjectsBody) -> dict[str, object]:
        rows = await self.homes(runs=True)
        items = []
        for row in rows:
            choice = self.choices[row["handle"]]
            pin = choice.inspection
            if not pin or not pin.run or not pin.name:
                continue
            if body.operation == "listDestinations":
                item: dict[str, object] = dict(
                    handle=choice.run_handle,
                    homeLabel=row["label"],
                    installationLabel=row["installationLabel"],
                    id=pin.project,
                    uid=pin.uid,
                    name=pin.name,
                )
                if pin.shared_workflow:
                    item["saved"] = dict(
                        name=pin.shared_workflow,
                        owner=row["owner"],
                        record=pin.record,
                        revision=pin.revision,
                    )
                items.append(item)
                continue
            if body.handle != choice.run_handle or body.id != pin.project or body.uid != pin.uid:
                continue
            keys = {"clientId": _text(body.clientId), "jobId": _text(body.jobId)}
            if any(UUID(k).version != 4 or str(UUID(k)) != k.lower() for k in keys.values()):
                raise AccountError("Invalid job key")
            document = None
            path = f"/api/jobs/{body.clientId}/{body.jobId}"
            if body.operation == "submit":
                if pin.shared_workflow:
                    if body.graph is not None or body.targets is not None:
                        raise AccountError("Shared runs use the saved workflow")
                elif not body.graph or not isinstance(body.graph.value, dict) or not body.targets:
                    raise AccountError("Missing graph or targets")
                elif run_fingerprint(body.graph.value, body.targets) != pin.fingerprint:
                    raise AccountError("The saved workflow does not match this run")
                environment = await asyncio.to_thread(
                    self.account.development_home_request,
                    choice.enrollment,
                    "/api/environment",
                    handle=choice.installation,
                    project=pin.project,
                    expected_project_uid=pin.uid,
                    expected_session=self.session,
                )
                dest = environment.get("runDestination")
                if (
                    not isinstance(dest, dict)
                    or dest.get("principalId") != pin.owner
                    or dest.get("ownerId") != pin.owner
                    or self.choices.get(choice.handle) is not choice
                ):
                    raise AccountError("Destination changed")
                path = "/api/project-runs"
                document = dict(
                    **keys,
                    project=pin.project,
                    expectedProjectUid=pin.uid,
                    expectedEnvironmentId=_text(dest.get("environmentId")),
                    destination=dest,
                    record=pin.record,
                    revision=pin.revision,
                )
            result = await asyncio.to_thread(
                self.account.development_home_request,
                choice.enrollment,
                path,
                document,
                handle=pin.run,
                expected_session=self.session,
            )
            await self.homes(choice.enrollment, runs=True)
            if self.choices.get(choice.handle) is not choice or any(
                result.get(k) != v for k, v in keys.items()
            ):
                raise AccountError("Job changed")
            state = result.get("state")
            if state not in ("queued", "running", "completed", "failed", "cancelled", "refused"):
                state = "unknown"
            receipt: dict[str, object] = {**keys, "state": state}
            outputs = result.get("outputs")
            if (
                pin.shared_workflow
                and body.operation == "lookup"
                and state == "completed"
                and isinstance(outputs, dict)
                and all(
                    isinstance(ports, dict)
                    and all(
                        value is None
                        or isinstance(value, (str, int))
                        or isinstance(value, float)
                        and math.isfinite(value)
                        for value in ports.values()
                    )
                    for ports in outputs.values()
                )
                and len(json.dumps(outputs)) <= 7168
            ):
                receipt["outputs"] = outputs
            return receipt
        if body.operation != "listDestinations":
            raise AccountError("Choose a live run destination")
        return {"items": items}

    async def request(self, body: RemoteProjectsBody) -> dict[str, object]:
        relay_origin(self.account.services.identity_base)
        if body.operation in ("listDestinations", "submit", "lookup"):
            return await self.run(body)
        if body.operation == "listHomes":
            return {"homes": await self.homes()}
        self.current()
        choice = self.choices.get(body.handle or "")
        if (
            choice is None
            or choice.installation.startswith("offline:")
            or (choice.inspection and choice.inspection.shared_workflow)
        ):
            raise AccountError("Choose a live Home")
        if body.operation in ("inspectWorkflow", "checkInspection") and choice.inspection:
            pin = choice.inspection
            await self.homes(choice.enrollment)
            if self.choices.get(choice.handle) is not choice:
                raise AccountError("Workflow changed")
            if body.operation == "checkInspection":
                return {"current": True}
            data = await asyncio.to_thread(
                self.account.development_workflow,
                choice.enrollment,
                session=self.session,
                subject=self.subject,
                handle=choice.installation,
                project=pin.project,
                uid=pin.uid,
                record=pin.record,
                revision=pin.revision,
            )
            await self.homes(choice.enrollment)
            if self.choices.get(choice.handle) is not choice:
                raise AccountError("Workflow changed")
            return data
        if body.operation == "openOriginal":
            cursor = choice.listed.get((_text(body.id), _text(body.uid)))
        elif body.operation == "listProjects":
            cursor = "" if body.cursor is None else choice.cursors.get(body.cursor)
        else:
            raise AccountError("Unknown operation")
        if cursor is None:
            raise AccountError("Choose the project again")
        path = "/api/projects" + ("?cursor=" + cursor if cursor else "")
        page = await asyncio.to_thread(
            self.account.development_home_request,
            choice.enrollment,
            path,
            handle=choice.installation,
        )
        # A refresh may withdraw a choice while a page is in flight. Never resurrect it.
        await self.homes(choice.enrollment)
        if self.choices.get(choice.handle) is not choice:
            raise AccountError("Home changed")
        items = [
            {k: _text(row.get(k)) for k in ("id", "uid", "name")}
            for row in _rows(page.get("items"))
        ]
        if body.operation == "openOriginal":
            if not any(row["id"] == body.id and row["uid"] == body.uid for row in items):
                raise AccountError("Project changed")
            # The local editor cannot safely consume a remote original yet.
            return {"status": "unavailable"}
        token = None
        if page.get("cursor") is not None:
            following = _text(page["cursor"])
            if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", following) or following <= cursor:
                raise AccountError("Invalid Home cursor")
            token = secrets.token_hex(32)
            if len(choice.cursors) >= 1024:
                choice.cursors.pop(next(iter(choice.cursors)))
            choice.cursors[token] = following
        for row in items:
            choice.listed[row["id"], row["uid"]] = cursor
        return {"items": items, "cursor": token}
