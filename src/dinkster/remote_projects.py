"""Read-only remote choices for one signed-in browser. No editor or execution authority."""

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


@dataclass(frozen=True)
class _Inspection:
    project: str
    uid: str
    record: str
    revision: int
    generation: str


@dataclass
class _Choice:
    enrollment: UUID
    installation: str
    revision: str
    inspection: _Inspection | None
    handle: str = field(default_factory=lambda: secrets.token_hex(32))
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


def _overview(data: bytes) -> dict[str, object]:
    """Only inert root geometry crosses the renderer boundary. No values or schemas."""
    try:
        doc = json.loads(data)
        root = doc["root"]
        graph = doc["graphs"][root]
        view = doc["view"]["graphs"][root]["nodes"]
        nodes = []
        indices: dict[str, int] = {}
        for key, node in graph["nodes"].items():
            position = view[key]["position"]
            x, y = position["x"], position["y"]
            if not all(
                type(n) in (int, float) and math.isfinite(n) and abs(n) <= 1e7 for n in (x, y)
            ):
                raise ValueError
            indices[key] = len(nodes)
            nodes.append({"label": _text(node["type"]), "x": x, "y": y})
        links = [
            {"from": indices[link["from"]["node"]], "to": indices[link["to"]["node"]]}
            for link in graph["links"].values()
        ]
        if not nodes:
            raise ValueError
        return {"nodes": nodes, "links": links}
    except (KeyError, AttributeError, TypeError, ValueError, OverflowError, RecursionError):
        raise AccountError("Unsupported workflow overview") from None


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

    async def homes(self, only: UUID | None = None) -> list[dict[str, str]]:
        async with self.refresh:
            self.current()
            previous = {
                (c.enrollment, c.installation, c.revision, c.inspection): c
                for c in self.choices.values()
            }
            choices = {
                key: c
                for key, c in self.choices.items()
                if only is not None and c.enrollment != only
            }
            rows: list[dict[str, str]] = []
            try:
                inventory = await asyncio.to_thread(self.account.homes)
                for home in _rows(inventory.get("homes")):
                    self.current()
                    if home.get("subject") != self.subject:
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
                        if selected and isinstance(offer, dict) and offer.get("handle") == key:
                            version = offer.get("revision")
                            if (
                                not isinstance(version, int)
                                or isinstance(version, bool)
                                or version < 1
                            ):
                                raise AccountError("Invalid workflow revision")
                            inspection = _Inspection(
                                _text(offer.get("project")),
                                _text(offer.get("uid")),
                                _text(offer.get("record")),
                                version,
                                _text(offer.get("generation")),
                            )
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
                        rows.append(row)
                self.current()
            except Exception:
                self.choices.clear()
                raise
            self.choices = choices
            return rows

    async def request(self, body: RemoteProjectsBody) -> dict[str, object]:
        from .development_home_runs import loopback_origin

        loopback_origin(self.account.services.identity_base)
        if body.operation == "listHomes":
            return {"homes": await self.homes()}
        self.current()
        choice = self.choices.get(body.handle or "")
        if choice is None or choice.installation.startswith("offline:"):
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
            return _overview(data)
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
