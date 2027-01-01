"""One private editor journal across Home's two listeners, separate from saved work."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import aiohttp
from aiohttp import web
from dinkster_library import LibraryError
from dinkster_store.http_endpoints import EndpointError
from dinkster_store.primitives import open_sqlite

from .environment_state import dinkster_home
from .routes.home import RecoveryRead, RecoveryWrite
from .security.origins import listener_origins
from .supervisor import is_loopback

if TYPE_CHECKING:
    from .home import Home, HomeLibrary


def _local_id(request: web.Request) -> str:
    if not is_loopback(request) or "Authorization" in request.headers:
        raise EndpointError(403, "not-local", "An engine is required for remote identities.")
    return "local"


async def local_person(request: web.Request) -> web.Response:
    return web.json_response(
        [
            {
                "principalId": _local_id(request),
                "kind": "human",
                "local": True,
                "categories": {},
                "scopes": ["local"],
                "self": True,
            }
        ],
        headers={"Cache-Control": "no-store"},
    )


def _exchange(root: Path, person: str, uid: str, body: RecoveryRead) -> web.Response:
    folder = dinkster_home() / "editor-recovery"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = (os.path.normcase(str(root.resolve())), person, uid, body.slot)
    with closing(open_sqlite(folder / "drafts.sqlite")) as db, db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS drafts (library TEXT, person TEXT, uid TEXT, slot TEXT, "
            "revision TEXT NOT NULL, draft TEXT, PRIMARY KEY(library, person, uid, slot))"
        )
        # A copied project can have the same UID and no draft on either side.
        # Bind even the first write to this journal and scope without exposing local paths.
        db.execute("CREATE TABLE IF NOT EXISTS journal AS SELECT randomblob(16) AS seed")
        (seed,) = db.execute("SELECT seed FROM journal").fetchone()
        namespace = (os.path.normcase(str(folder.resolve())), *key)
        binding = hashlib.sha256(seed + json.dumps(namespace).encode()).hexdigest()
        if isinstance(body, RecoveryWrite):
            if body.bindingId != binding:
                raise EndpointError(409, "recovery-binding-changed", "Draft location changed.")
            db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT revision, draft FROM drafts WHERE library=? AND person=? AND uid=? AND slot=?",
            key,
        ).fetchone()
        revision, draft = row if row else (None, None)
        if isinstance(body, RecoveryWrite):
            if revision != body.expectedRevision:
                raise EndpointError(409, "stale-recovery", "Read the current draft before merging.")
            # Even clearing a draft advances its revision. An old create cannot resurrect it.
            revision, draft = uuid4().hex, body.draft
            db.execute(
                "INSERT OR REPLACE INTO drafts VALUES (?, ?, ?, ?, ?, ?)", (*key, revision, draft)
            )
    return web.json_response(
        {
            "personId": person,
            "projectUid": uid,
            "slot": body.slot,
            "bindingId": binding,
            "revision": revision,
            "draft": draft,
        },
        headers={"Cache-Control": "no-store"},
    )


async def _engine_scope(request: web.Request, url: str, project: str) -> tuple[str, Any]:
    # Never inherit cookies from another request or follow credentials to a redirect.
    headers = {
        name: request.headers[name]
        for name in ("Cookie", "Authorization", "Sec-Fetch-Site")
        if name in request.headers
    }
    async with aiohttp.ClientSession(
        headers=headers, cookie_jar=aiohttp.DummyCookieJar(), timeout=aiohttp.ClientTimeout(total=5)
    ) as session:

        async def read(path: str) -> Any:
            async with session.get(url + path, allow_redirects=False) as response:
                if response.status in (401, 403, 404):
                    raise EndpointError(403, "recovery-denied", "Project access required.")
                if response.status != 200:
                    raise ValueError("engine unavailable")
                return await response.json()

        principals = await read("/api/principals")
        [caller] = [row for row in principals if row["self"] is True]
        person = caller["principalId"]
        if caller["kind"] != "human" or not isinstance(person, str) or not person:
            raise EndpointError(403, "recovery-denied", "A human session is required.")
        return person, (await read(f"/api/projects/{project}"))["project"]


async def recovery(
    request: web.Request,
    project: str,
    body: RecoveryRead,
    home: Home,
    library: HomeLibrary | None,
    installation_library: Callable[[Path], Path],
) -> web.Response:
    socket = request.transport.get_extra_info("sockname") if request.transport else None
    origin = request.headers.get("Origin")
    if (
        not socket
        or not home.machine_authority.resolve(request).local
        or origin != f"{request.scheme}://{request.host}"
        or origin not in listener_origins((socket[0],), socket[1], secure=request.secure)
        or "X-Dinkster-Actor-Kind" in request.headers
        or any(len(request.headers.getall(name, [])) > 1 for name in ("Cookie", "Authorization"))
    ):
        raise EndpointError(403, "recovery-denied", "Use the local Home editor.")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", project) or len(body.slot) > 256:
        raise EndpointError(400, "invalid-request", "Invalid project or workspace slot.")
    target, epoch, url = home.target, home.selection_epoch, home.link.base_url
    try:
        if home.engine_absent and library is not None:
            person = _local_id(request)
            async with library.borrow() as client:
                record = (await client.call("projects.get", id=project))["project"]
                root = library.root
        elif target and home.link.state == "ready" and url:
            person, record = await _engine_scope(request, url, project)
            root = await asyncio.to_thread(installation_library, target.root)
        else:
            raise ValueError("no active library")
        if home.selection_epoch != epoch or home.link.base_url != url or home.setup.busy:
            raise ValueError("library changed")
        selected = cast("dict[str, object]", record) if isinstance(record, dict) else None
        if not selected or selected.get("id") != project or selected.get("deleted") is not False:
            raise EndpointError(404, "missing", "Project unavailable.")
        uid = selected.get("uid")
        if not isinstance(uid, str) or not uid or uid != body.projectUid or person != body.personId:
            raise EndpointError(409, "recovery-binding-changed", "Project or person changed.")
        return await asyncio.to_thread(_exchange, root, person, uid, body)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        LibraryError,
        sqlite3.Error,
        aiohttp.ClientError,
    ) as error:
        raise EndpointError(
            503, "recovery-unavailable", "Keep the local draft and retry."
        ) from error
