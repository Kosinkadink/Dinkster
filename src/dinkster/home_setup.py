"""Local QA Home controls. A setup cookie is never an engine credential."""

from __future__ import annotations

import asyncio
import json
import secrets
from pathlib import Path
from typing import cast
from uuid import UUID

from aiohttp import ClientError, ClientSession, ClientTimeout, web
from dinkster_library import LibraryError
from dinkster_library._workflows import WORKFLOW_MEDIA_TYPE
from dinkster_server.auth import BROWSER_AUTH_KEY, Principal, load_authenticator
from dinkster_server.routes.identity import HOME_SETUP_KEY, HomeSetupBody
from dinkster_store.http_endpoints import EndpointError
from dinkster_store.primitives import atomic_write, read_text
from dinkster_supervisor import home_workflows
from dinkster_supervisor.environment_state import dinkster_home, library_root
from dinkster_supervisor.environment_stores import installation_id
from dinkster_supervisor.home import request_home, running_status
from dinkster_supervisor.supervisor import is_loopback

from .account import AccountSession, AccountSignIn
from .development_home_runs import loopback_origin
from .development_home_workflow import _plain_graph
from .installed_home_runs import InstalledRuns
from .remote_home import _check_project, allow_project, enroll, withdraw
from .services import Services

_PATH = "/api/account/home-setup"
_COOKIE = "dinkster-home-setup"


def _reply(**fields: object) -> web.Response:
    return web.json_response(
        fields, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"}
    )


class _Setup:
    def __init__(self, runs: InstalledRuns, account: AccountSession):
        self.runs = runs
        self.account = account
        self.lock = asyncio.Lock()
        self.token = ""
        self.identity: tuple[str, str] | None = None
        self.binding: tuple[object, ...] | None = None
        self.attempt = AccountSignIn()
        self.login: asyncio.Task[None] | None = None
        self.review: tuple[object, ...] | None = None

    def authenticate(self, request: web.Request) -> Principal | None:
        # Only bootstrap this one handler. No browser principal for other routes,
        # tickets, live streams, or delegated agents, even after sign-in.
        if (
            request.path == _PATH
            and request.method == "POST"
            and is_loopback(request)
            and "Authorization" not in request.headers
            and "X-Dinkster-Actor-Kind" not in request.headers
            and request.headers.get("Sec-Fetch-Site") == "same-origin"
            and len(request.headers.getall("Origin", [])) == 1
        ):
            return Principal("home-setup", {}, local=True)
        return None

    def current(self, principal: Principal) -> bool:
        return False

    def signed_in(self, principal_id: str) -> Principal | None:
        return None

    async def close(self, _: web.Application) -> None:
        self.token = ""
        self.review = self.identity = self.binding = None
        self.attempt.cancel()
        if self.login:
            await self.login
            self.login = None
        if self.account.setup_session is not None:
            self.account.setup_session.clear()

    async def start(self, request: web.Request, binding: tuple[object, ...]) -> web.Response:
        await self.close(request.app)
        self.attempt = AccountSignIn()
        self.binding = binding
        self.token = secrets.token_urlsafe(32)
        loop = asyncio.get_running_loop()
        ready: asyncio.Future[str] = loop.create_future()

        async def login() -> None:
            try:
                await asyncio.to_thread(
                    self.account.login,
                    sign_in=self.attempt,
                    open_browser=lambda url: loop.call_soon_threadsafe(ready.set_result, url),
                )
                identity = await asyncio.to_thread(
                    self.account.authenticated_identity, "machines:manage"
                )
                if self.token and identity:
                    self.identity = identity
            except (ValueError, OSError):
                pass
            finally:
                if not ready.done():
                    ready.set_result("")

        self.login = asyncio.create_task(login())
        url = await asyncio.shield(ready)
        if not url:
            raise EndpointError(409, "home-setup-unavailable", "Could not start sign-in.")
        response = _reply(authorizationUrl=url)
        response.set_cookie(_COOKIE, self.token, path=_PATH, httponly=True, samesite="Strict")
        return response

    async def handle(self, request: web.Request, body: HomeSetupBody) -> web.Response:
        if not self.authenticate(request):
            raise EndpointError(403, "home-setup-forbidden", "Use the local Home window.")
        try:
            async with self.lock:
                return await self.perform(request, body)
        except (
            ValueError,
            OSError,
            ClientError,
            LibraryError,
            KeyError,
            TypeError,
            AttributeError,
            RecursionError,
        ) as exc:
            raise EndpointError(
                409, "home-setup-changed", "Check the Home and review again."
            ) from exc

    async def perform(self, request: web.Request, body: HomeSetupBody) -> web.Response:
        runs = self.runs
        running = await asyncio.to_thread(running_status)
        if not running or loopback_origin(running[0]) != request.headers["Origin"]:
            raise EndpointError(403, "home-setup-forbidden", "Use the current Home.")
        url, status = running
        opened = status.get("open")
        if (
            status.get("state") != "ready"
            or not isinstance(opened, dict)
            or opened.get("root") != str(runs.root)
            or opened.get("engine") != "main"
            or not isinstance(status.get("homeId"), str)
            or type(status.get("selectionEpoch")) is not int
        ):
            raise ValueError
        binding = (url, status["homeId"], status["selectionEpoch"], installation_id(runs.root))
        op = body.operation
        if op == "sign-in":
            return await self.start(request, binding)
        owns = (
            bool(self.token)
            and secrets.compare_digest(
                request.cookies.get(_COOKIE, "").encode(), self.token.encode()
            )
            and binding == self.binding
        )
        if op == "sign-out" and owns:
            await self.close(request.app)
            response = _reply(ok=True)
            response.del_cookie(_COOKIE, path=_PATH)
            return response
        if op in {"withdraw-run", "revoke"}:
            # As with the local CLI, stopping access never needs an online issuer.
            withdraw(runs.root)
            self.review = None
            if op == "revoke":
                await self.consent(url, False)
            return _reply(ok=True)
        consent = runs.enrollment.consent.read()
        record = runs.enrollment.active(runs.identity)
        identity = self.identity if owns else None
        if identity and op == "status" and not self.account.matches_session(identity[0]):
            identity = None
        if identity and record and identity[1] != record["subject"]:
            raise EndpointError(403, "home-owner-required", "Sign in as the enrolled owner.")
        if op == "status":
            uid = None
            if record and identity and runs.acl.is_file():
                principal = load_authenticator(runs.acl).principal(identity[1])
                if principal:
                    uid = next((k[8:] for k in principal.grants if k.startswith("project:")), None)
            return _reply(
                dedicated=True,
                signedIn=bool(identity),
                pending=bool(owns and self.login and not self.login.done()),
                enabled=consent.enabled,
                enrollment=record["id"] if record and identity else None,
                allowedUid=uid,
                approved=runs.approved if uid and runs.relay and runs.relay.authorize() else None,
            )
        if (
            not identity
            or await asyncio.to_thread(self.account.authenticated_identity, "machines:manage")
            != identity
        ):
            raise EndpointError(403, "home-owner-required", "Sign in as the Home owner.")
        session, subject = identity
        if op == "enable":
            await self.consent(url, True)
            return _reply(ok=True)
        if op == "enroll" and body.name and consent.enabled:
            await asyncio.to_thread(enroll, self.account, url, subject, body.name, consent.revision)
            # Home's initial pulse can precede registration at Identity. Confirm
            # presence before advertising this installation to a teammate.
            async with ClientSession(timeout=ClientTimeout(total=10)) as client:
                await runs.enrollment.pulse(client)
            if runs.enrollment.connection != "connected":
                raise ValueError
            return _reply(ok=True)
        if not record or not runs.enrollment.permits(record):
            raise ValueError
        home = UUID(record["id"])
        if op == "projects":
            return _reply(projects=await asyncio.to_thread(self.choices, None))
        if op in {"shares", "share", "unshare"}:
            if op == "share" and not (
                body.uid
                and body.revision
                and body.record
                and runs.approved
                and runs.approved["record"] == body.record
                and runs.approved["uid"] == body.uid
                and runs.approved["revision"] == body.revision
            ):
                raise ValueError
            result = await asyncio.to_thread(
                self.account.shared_workflow,
                home,
                op,
                expected_session=session,
                expected_selection=(body.uid, body.revision)
                if body.uid and body.revision
                else None,
                team=UUID(body.team) if body.team else None,
                email=body.email,
                record=body.record,
                share=UUID(body.shareId) if body.shareId else None,
            )
            if op == "shares":
                return _reply(
                    teams=[
                        dict(id=t["id"], name=t["name"]) for t in cast(list[dict], result["teams"])
                    ],
                    shares=[
                        dict(
                            id=s["id"],
                            label=s["email"][:1] + "***@" + s["email"].split("@")[-1],
                            team=s["team"],
                            **(
                                dict(computeLabel=s["label"], compute=s["compute"])
                                if "compute" in s
                                else dict(
                                    project=s["project"], record=s["record"], revision=s["revision"]
                                )
                            ),
                        )
                        for s in cast(list[dict], result["shares"])
                    ],
                )
            return _reply(ok=True)
        if not body.project or not body.uid:
            raise ValueError
        if op == "allow-project":
            allow_project(runs.root, runs.library, subject, body.project, body.uid)
            self.review = None
            return _reply(ok=True)
        _check_project(runs.library, body.project, body.uid)
        if op == "workflows":
            return _reply(workflows=await asyncio.to_thread(self.choices, body.project))
        if op not in {"pending-run", "approve-run"} or not body.record or not body.revision:
            raise ValueError
        return await self.approval(body, home, session)

    async def consent(self, url: str, enabled: bool) -> None:
        result = await asyncio.to_thread(
            request_home, url + "/supervisor/remote-access", {"enabled": enabled}
        )
        if not result or result.get("enabled") is not enabled:
            raise ValueError

    def choices(self, project: str | None) -> list[dict]:
        rows = []
        arguments: dict[str, object] = {}
        while True:
            if project:
                page = self.runs.library.call(
                    "records.list",
                    scope="local",
                    project=project,
                    mediaType=WORKFLOW_MEDIA_TYPE,
                    **arguments,
                )
                rows.extend(
                    dict(record=r["id"], revision=r["revision"], name=r["name"])
                    for r in cast(list[dict], page["records"])
                )
            else:
                page = self.runs.library.call("projects.list", **arguments)
                rows.extend(
                    dict(project=r["id"], uid=r["uid"], name=r["name"])
                    for r in cast(list[dict], page["items"])
                    if not r["deleted"] and r.get("uid")
                )
            cursor = page.get("cursor")
            if not cursor:
                return rows
            arguments["cursor"] = cursor

    async def approval(self, body: HomeSetupBody, home: UUID, session: str) -> web.Response:
        runs = self.runs
        if not body.project or not body.uid or not runs.acl.is_file():
            raise ValueError

        async def discover() -> dict[str, object]:
            # The issuer can return the HTTP reply before the poller receives
            # its acknowledgement and processes the selection locally.
            runs.discovery.clear()
            result = await asyncio.to_thread(
                self.account.development_home_request,
                home,
                "/supervisor/status",
                expected_session=session,
            )
            await asyncio.wait_for(runs.discovery.wait(), timeout=5)
            return result

        discovery = await discover()
        relay = runs.relay
        pending = runs.pending
        if (
            not relay
            or not pending
            or relay.record["id"] != str(home)
            or self.binding
            != (relay.listener, relay.home.home_id, relay.epoch, installation_id(runs.root))
        ):
            raise ValueError
        grant, challenge = pending
        rows = await relay.resolve({"grant": grant, "read": "/supervisor/status"})
        (handle,) = (r["handle"] for r in rows if r["selected"])
        if not any(
            r["selected"] and r["handle"] == handle
            for r in cast(list[dict], discovery["installations"])
        ):
            raise ValueError
        if (
            runs.relay is not relay
            or pending != runs.pending
            or not self.account.matches_session(session)
            or not relay.principal().allows_in("project:" + body.uid, "jobs:submit")
        ):
            raise ValueError
        _check_project(runs.library, body.project, body.uid)
        row = cast(dict, runs.library.call("records.get", scope="local", id=body.record)["record"])
        output = runs.output_allowed(body.project)
        if not output:
            raise EndpointError(
                409,
                "home-output-required",
                "Set one writable project output folder and restart the Home engine.",
            )
        if (
            row["revision"] != body.revision
            or row["mediaType"] != WORKFLOW_MEDIA_TYPE
            or row["project"] != body.project
            or row["id"] != body.record
            or not runs.library.call("grants.has", scope="local", digest=row["digest"])["granted"]
        ):
            raise ValueError
        data = home_workflows._document(Path(library_root(runs.root)), row["digest"])
        doc = json.loads(data)
        nodes = sorted({n["type"] for n in doc["graphs"][doc["root"]]["nodes"].values()})
        choices = list(_plain_graph(data, frozenset(nodes))["nodes"])
        review = (
            session,
            pending,
            handle,
            body.project,
            body.uid,
            body.record,
            body.revision,
            row["digest"],
            output,
        )
        if body.operation == "pending-run":
            self.review = review
            return _reply(challenge=challenge, outputId=output, nodes=nodes, targetChoices=choices)
        if (
            review != self.review
            or body.challenge != challenge
            or body.outputId != output
            or not body.targets
            or len(body.targets) > 16
            or not set(body.targets) <= set(choices)
        ):
            raise ValueError
        self.review = None
        approval = json.dumps(
            dict(
                challenge=challenge,
                uid=body.uid,
                record=body.record,
                revision=body.revision,
                digest=row["digest"],
                outputId=output,
                nodes=nodes,
                targets=body.targets,
            )
        )
        atomic_write(runs.approval, approval, mode=0o600)
        try:
            await discover()
            if (
                runs.relay is not relay
                or not runs.approved
                or runs.approved["record"] != body.record
                or read_text(runs.approval) != approval
            ):
                raise ValueError
        except BaseException:
            # A failed confirmation must not activate on a later discovery.
            if runs.approval.is_file() and read_text(runs.approval) == approval:
                runs.approval.unlink(missing_ok=True)
            raise
        return _reply(ok=True)


def add_home_setup(app: web.Application, runs: InstalledRuns, services: Services) -> None:
    setup = _Setup(
        runs,
        AccountSession(
            services,
            home=dinkster_home() / "home-operator",
            install_root=runs.root,
            home_setup=True,
        ),
    )
    app[BROWSER_AUTH_KEY] = setup
    app[HOME_SETUP_KEY] = setup.handle
    app.on_cleanup.append(setup.close)
