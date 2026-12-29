"""Private admission seam for an explicitly installed browser consent host."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from typing import Protocol

from aiohttp import web

from .queue import Job


class RunConsentHost(Protocol):
    requires_browser: bool

    async def login_page(self, request: web.Request, project: str) -> web.Response: ...

    async def login_start(self, request: web.Request, project: str) -> web.Response: ...

    async def login_finish(self, request: web.Request, code: str) -> web.Response: ...

    def discovery(self, node_types: Collection[str]) -> Mapping[str, object] | None: ...

    async def project_scope(
        self, request: web.Request, project: str, project_uid: str | None
    ) -> str: ...

    async def admit(
        self, request: web.Request, project: str, project_uid: str | None, scope: str
    ) -> Callable[[Job], Mapping[str, object]]: ...

    async def browser(self, request: web.Request) -> web.Response: ...

    async def confirm(self, request: web.Request, challenge: str) -> web.Response: ...

    async def cancel_if_unapproved(self, request: web.Request, job: Job) -> None: ...

    async def current(self, request: web.Request, ticket: str, nonce: str) -> web.Response: ...


RUN_CONSENT_KEY: web.AppKey[RunConsentHost] = web.AppKey("run_consent_host")
