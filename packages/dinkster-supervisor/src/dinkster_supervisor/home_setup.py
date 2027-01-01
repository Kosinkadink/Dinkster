"""Always-on installation planning and one cooperatively cancelled job."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import socket
import sqlite3
import sys
import tempfile
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

from aiohttp import web
from dinkster_store.http_endpoints import EndpointError
from packaging.version import Version

from .environment_artifacts import discover
from .environment_hardware import (
    detect_graphics_cards,
    hardware_selection,
)
from .environment_progress import PreparationCancelled
from .environment_removal import default_setup_root, removal_facts, remove_installation
from .environment_setup import setup_preflight
from .environment_state import (
    Journal,
    content_digest,
    dinkster_home,
    library_engine,
    read_document,
    shared_library,
)
from .environment_stores import select_store
from .home_context import installation_context, resolve_installation_root
from .home_sources import development_arguments, move_facts, refusal
from .routes.setup import Operation, SetupQuery

RELEASE_MIRROR = "https://releases.dinkster.org"


class SetupRefused(ValueError):
    def __init__(self, code: str, message: str, *, plan: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.plan = plan


def library_refusal(root: Path | None = None) -> dict[str, str] | None:
    if root is not None and (context := installation_context(root)) is not None:
        return cast("dict[str, str] | None", context.call(root, "setup-refusal"))
    engine = library_engine(shared_library())
    if engine is None:
        return None
    return {
        "code": "library-held",
        "message": f"Another installation's engine ({engine}) is using the library. "
        "Stop that engine before setting up. Nothing was downloaded or changed.",
    }


async def environment_command(
    root: Path, *arguments: str, owner: str | None = None
) -> dict[str, object]:
    context = installation_context(root)
    command = [
        sys.executable,
        "-I",
        "-B",
        "-m",
        "dinkster_supervisor.environment",
        "--root",
        str(root),
        *arguments,
    ]
    if context is not None:
        command = context.environment_command("--root", str(root), *arguments)
    launching = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *command,
            *(("--mirror", RELEASE_MIRROR) if arguments[0] == "setup" else ()),
            *(
                ("--desktop-version", desktop)
                if arguments[0] == "update"
                and (desktop := os.environ.get("DINKSTER_DESKTOP_VERSION"))
                else ()
            ),
            "--json",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            env={**os.environ, "DINKSTER_LAUNCHING_HOME": owner} if owner else None,
        )
    )
    planning = "--plan" in arguments
    try:
        # Recover the child even when shutdown interrupts a read-only launch.
        process = await asyncio.shield(launching) if planning else await launching
        output, _ = await process.communicate()
    except asyncio.CancelledError:
        if planning:
            process = await launching
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
            await process.communicate()
        raise
    result = cast("dict[str, object]", json.loads(output))
    if (
        process.returncode
        and result.get("status") != "cancelled"
        and not (arguments[0] == "doctor" and result.get("status") == "drift")
    ):
        reason = result.get("reason")
        raise SetupRefused(
            "pack-space-refused"
            if arguments[0] == "packs-apply"
            and isinstance(reason, dict)
            and cast("dict[str, object]", reason).get("code") == "pack-space-refused"
            else str(result.get("errorCode") or f"{arguments[0]}-failed"),
            str(result.get("error") or "Installation operation failed."),
        )
    return result


def cancelled_setup_identity(root: Path) -> str | None:
    """Identify only the unchanged files left by a completed cancellation."""
    if (context := installation_context(root)) is not None:
        return cast("str | None", context.call(root, "cancelled-setup"))
    try:
        if root.is_symlink() or root.is_junction():
            return None
        children = {path.name for path in root.iterdir()}
        if children - {".lock", "journal", "builds", "runtime", "engine-state", "environment-id"}:
            return None
        identity = hashlib.sha256()
        pending = [root]
        while pending:
            path = pending.pop()
            if path.is_symlink() or path.is_junction():
                return None
            info = path.stat()
            if path.is_dir():
                pending.extend(sorted(path.iterdir()))
                content = None
            elif path.is_file():
                content = content_digest(path)
            else:
                return None
            identity.update(
                json.dumps(
                    [str(path.relative_to(root)), info.st_dev, info.st_ino, content]
                ).encode()
            )
        if (root / "builds").exists() and any((root / "builds").iterdir()):
            return None
        journals = list((root / "journal").glob("*"))
        if not journals and children - {".lock"}:
            return None
        for path in journals:
            journal = Journal.read(path)
            if (
                journal.operation != "setup"
                or journal.previous is not None
                or journal.stage != "rolled-back"
                or journal.error not in {"setup cancelled", "pack preparation cancelled"}
            ):
                return None
        return identity.hexdigest()
    except (OSError, ValueError):
        return None


def setup_facts(
    root: Path, channel: str, requested: str | None, *, cancelled: bool = False
) -> dict[str, object]:
    if (context := installation_context(root)) is not None:
        facts = cast(
            "dict[str, object]", context.call(root, "setup-facts", channel, requested, cancelled)
        )
        facts["root"] = str(context.windows_path(cast("str", facts["root"])))
        return facts
    if not root.is_absolute():
        raise SetupRefused("invalid-root", "Choose an absolute installation folder.")
    preflight = setup_preflight(root, cancelled=cancelled)
    refusal = cast("dict[str, str] | None", preflight["refusal"])
    facts: dict[str, object] = {
        "root": str(root.resolve()),
        "channel": channel,
        "variant": None,
        "buildLabel": None,
        "buildReason": None,
        "engineRelease": None,
        "baseId": None,
        "buildDetails": None,
        "detectedCards": None,
        "choices": None,
        "gpus": [],
        "downloadBytes": None,
        "runtimeDownloadBytes": None,
        "downloadEstimate": None,
        "freeBytes": preflight["freeBytes"],
        "refusal": refusal,
    }
    if refusal is not None and refusal["code"] != "library-held":
        return facts
    try:
        catalog = discover(
            (RELEASE_MIRROR,), channel, store=select_store(root, None), allow_cached_channel=False
        )
    except (OSError, ValueError) as exc:
        facts["refusal"] = refusal or {
            "code": "build-unavailable",
            "message": f"The {channel} build metadata is unavailable: {exc}",
        }
        return facts
    try:
        selection = hardware_selection(catalog.bases, detect_graphics_cards(), requested)
    except ValueError as exc:
        raise SetupRefused("unsupported-build", str(exc)) from exc
    facts.update(selection)
    facts["refusal"] = refusal or selection["refusal"]
    if selection["refusal"] is not None or selection["variant"] is None:
        return facts
    variant = cast("str", facts["variant"])
    facts.update(
        engineRelease=catalog.channel.engine_release,
        baseId=catalog.channel.base_for(variant),
    )
    base = catalog.bases[variant]
    python = base.get("python")
    torch = next(
        (
            cast("str", wheel["version"])
            for wheel in cast("list[dict[str, object]]", base.get("wheels", []))
            if wheel["name"] == "torch"
        ),
        None,
    )
    if python and torch:
        local = Version(torch).local or ""
        cuda = re.fullmatch(r"cu(\d+)(\d)", local)
        rocm = re.fullmatch(r"rocm(\d+(?:\.\d+)+)", local)
        graphics_library = None
        if cuda:
            graphics_library = {"name": "CUDA", "version": f"{cuda[1]}.{cuda[2]}"}
        elif rocm:
            graphics_library = {"name": "ROCm", "version": rocm[1]}
        elif local == "xpu":
            sycl = next(
                (
                    cast("str", wheel["version"])
                    for wheel in cast("list[dict[str, object]]", base.get("wheels", []))
                    if wheel["name"] == "intel-sycl-rt"
                ),
                None,
            )
            if sycl:
                graphics_library = {"name": "Intel oneAPI", "version": sycl}
        facts["buildDetails"] = {
            "python": python,
            "pytorch": torch,
            "graphicsLibrary": graphics_library,
            "dinkster": catalog.engine["version"],
        }
    return facts


def restore_facts(root: Path, entry: int) -> dict[str, object]:
    from .environment_restore_plan import plan_restore

    if type(entry) is not int or entry < 1:
        raise SetupRefused("invalid-entry", "Choose a recorded history entry.")
    if (context := installation_context(root)) is not None:
        return cast("dict[str, object]", context.call(root, "restore-plan", entry))
    return plan_restore(root, entry)


class SetupJobs:
    def __init__(
        self,
        completed: Callable[[Path], Awaitable[None]],
        *,
        owner: str,
        prepare: Callable[[str], Awaitable[None]] | None = None,
        installations: Callable[[], frozenset[Path]] | None = None,
        updated: Callable[[Path], Awaitable[None]] | None = None,
        moving: Callable[[Path], Awaitable[None]] | None = None,
        moved: Callable[[Path, Path], Awaitable[None]] | None = None,
        removed: Callable[[Path], Awaitable[None]] | None = None,
    ) -> None:
        self._completed = completed
        self._owner = owner
        self._prepare = prepare
        self._installations = installations
        self._updated = updated
        self._moving = moving
        self._moved = moved
        self._removed = removed
        self._previews: dict[str, tuple[float, Path, dict[str, object], str | None]] = {}
        self._plans: dict[str, dict[str, object]] = {}
        self._pack_identities: dict[str, str | None] = {}
        self._pack_reviews: dict[
            str, tuple[tempfile.TemporaryDirectory[str], dict[str, object]]
        ] = {}
        self._jobs: dict[str, dict[str, object]] = {}
        self._running_plan: dict[str, object] | None = None
        self._cancelled_roots: dict[Path, str] = {}
        self._task: asyncio.Task[None] | None = None
        self._planning: set[asyncio.Task[dict[str, object]]] = set()
        self._progress: Path | None = None
        self._lock = asyncio.Lock()
        self._progress_lock = asyncio.Lock()
        self._closed = False

    async def _plan_command(self, root: Path, *arguments: str) -> dict[str, object]:
        if self._closed:
            raise SetupRefused("home-stopping", "Home is stopping. No new plan was started.")
        task = asyncio.create_task(environment_command(root, *arguments, "--plan"))
        self._planning.add(task)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.cancelling():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if self._closed:
                raise SetupRefused("home-stopping", "Home stopped planning.") from None
            raise
        finally:
            self._planning.discard(task)

    @property
    def busy(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def active_job(self) -> dict[str, object] | None:
        job_id = next(reversed(self._jobs), None)
        return self._jobs[job_id] if job_id is not None else None

    async def plan(
        self,
        root: Path,
        channel: str,
        variant: str | None,
        name: str | None = None,
        *,
        preview: bool = False,
        port: int | None = None,
    ) -> dict[str, object]:
        from .environment_stores import display_name

        if name is not None:
            name = display_name(name)
        resolved = await asyncio.to_thread(resolve_installation_root, root)
        if (
            self.busy
            and self._running_plan is not None
            and self._running_plan.get("operation", "setup") == "setup"
            and root.is_absolute()
            and str(resolved) == self._running_plan["root"]
            and channel == self._running_plan["channel"]
            and variant in (None, self._running_plan["variant"])
            and name in (None, self._running_plan.get("name"))
        ):
            return self._running_plan
        identity = self._cancelled_roots.get(resolved)
        if identity is not None and identity == await asyncio.to_thread(
            cancelled_setup_identity, root
        ):
            facts = await asyncio.to_thread(setup_facts, root, channel, variant, cancelled=True)
        else:
            facts = await asyncio.to_thread(setup_facts, root, channel, variant)
        if port is not None:
            facts["port"] = port
        if preview and facts["engineRelease"] is not None:
            # A preview can only resume this read. It is never a startable plan.
            token = uuid4().hex
            self._previews[token] = (time.monotonic(), root, facts, name)
            if len(self._previews) > 16:
                del self._previews[next(iter(self._previews))]
            return {"preview": token, "build": facts}
        return await self._finish_plan(root, facts, name)

    async def finish_preview(self, token: str, query: SetupQuery) -> dict[str, object]:
        preview = self._previews.pop(token, None)
        if preview is None or time.monotonic() - preview[0] > 30:
            raise SetupRefused("unknown-preview", "Check the available builds again.")
        _, root, facts, name = preview
        if (
            query.stage != "plan"
            or query.channel != facts["channel"]
            or (query.root is not None and Path(query.root) != root)
            or query.variant not in (None, facts["variant"])
            or query.name not in (None, name)
        ):
            raise SetupRefused("plan-changed", "Check the selected installation again.")
        return await self._finish_plan(root, facts, name)

    async def _finish_plan(
        self, root: Path, facts: dict[str, object], name: str | None
    ) -> dict[str, object]:
        pack_identity = None
        if facts["engineRelease"] is not None:
            if "port" not in facts:
                if (context := installation_context(root)) is not None:
                    facts["port"] = await asyncio.to_thread(context.call, root, "port")
                else:
                    with socket.socket() as listener:
                        listener.bind(("127.0.0.1", 0))
                        facts["port"] = listener.getsockname()[1]
            try:
                result = await self._plan_command(
                    root,
                    "setup",
                    "--channel",
                    cast("str", facts["channel"]),
                    "--variant",
                    cast("str", facts["variant"]),
                    "--engine-release",
                    cast("str", facts["engineRelease"]),
                    "--base-id",
                    cast("str", facts["baseId"]),
                    "--estimate-packs",
                    "--port",
                    str(facts["port"]),
                    *(("--name", name) if name is not None else ()),
                    *(
                        argument
                        for gpu in cast("list[str]", facts["gpus"])
                        for argument in ("--gpu", gpu)
                    ),
                )
            except (OSError, ValueError):
                if facts["refusal"] is None:
                    raise
                result = {}
            facts["runtimeDownloadBytes"] = result.get("runtimeDownloadBytes")
            facts["downloadEstimate"] = result.get("downloadEstimate")
            for key in (
                "approval",
                "sources",
                "dependencyLocks",
                "skippedPackVersions",
                "engineVersion",
                "engineApiVersion",
                "runtimeInputs",
                "store",
            ):
                if key in result:
                    facts[key] = result[key]
            pack_identity = cast("str | None", result.get("packEstimateIdentity"))
            if (
                facts["refusal"] is None
                and isinstance(facts["runtimeDownloadBytes"], int)
                and facts["runtimeDownloadBytes"] > cast("int", facts["freeBytes"])
            ):
                facts["refusal"] = {
                    "code": "insufficient-space",
                    "message": "The drive has too little free space for the runtime download.",
                }
        plan_id = uuid4().hex
        if name is not None:
            facts["name"] = name
        facts["id"] = plan_id
        self._plans[plan_id] = facts
        self._pack_identities[plan_id] = pack_identity
        while len(self._plans) > 16:
            oldest = next(iter(self._plans))
            del self._plans[oldest]
            del self._pack_identities[oldest]
        return facts

    async def plan_update(
        self, root: Path, channel: str | None = None, selected: list[str] | None = None
    ) -> dict[str, object]:
        if selected is not None and not selected:
            raise SetupRefused("empty-selection", "Select at least one update choice.")
        if not root.is_absolute() or self._installations is None:
            raise SetupRefused("unknown-installation", "Choose a registered installation.")
        root = await asyncio.to_thread(resolve_installation_root, root)
        if root not in await asyncio.to_thread(self._installations):
            raise SetupRefused("unknown-installation", "Choose a registered installation.")
        running = self._running_plan
        if (
            self.busy
            and running is not None
            and running.get("operation") == "update"
            and running["root"] == str(root)
        ):
            if (channel or running["sourceChannel"]) != running["channel"]:
                raise SetupRefused("setup-active", "An update for another channel is running.")
            if selected is not None and sorted(selected) != running.get("selected"):
                raise SetupRefused("setup-active", "An update with another selection is running.")
            return running
        facts = await self._plan_command(
            root,
            "update",
            *(("--channel", channel) if channel is not None else ()),
            *(argument for choice in selected or () for argument in ("--select", choice)),
        )
        if selected is not None:
            facts["explicitSelection"] = selected
        facts["root"] = str(root)
        plan_id = uuid4().hex
        facts["id"] = plan_id
        self._plans[plan_id] = facts
        self._pack_identities[plan_id] = None
        while len(self._plans) > 16:
            oldest = next(iter(self._plans))
            del self._plans[oldest]
            del self._pack_identities[oldest]
        return facts

    async def plan_packs(
        self,
        root: Path,
        selections: tuple[str, ...],
        *,
        project: str,
        revision: int,
        scope: str,
    ) -> dict[str, object]:
        if not root.is_absolute() or self._installations is None:
            raise SetupRefused("unknown-installation", "Choose a registered installation.")
        if installation_context(root) is not None:
            raise SetupRefused("native-installation-required", "Use a native managed installation.")
        root = await asyncio.to_thread(resolve_installation_root, root)
        if root not in await asyncio.to_thread(self._installations):
            raise SetupRefused("unknown-installation", "Choose a registered installation.")
        if not selections or not project or revision < 1:
            raise ValueError(
                "Pack installation requires selections and an observed project revision."
            )
        if scope not in {"every-project", "only-project"}:
            raise ValueError("Choose the project scope.")
        for identity in tuple(self._pack_reviews):
            retained, plan = self._pack_reviews[identity]
            if (
                plan["operation"] != "packs-running"
                and cast("float", plan.get("expiresAt", float("inf"))) <= time.time()
            ):
                del self._pack_reviews[identity]
                retained.cleanup()
        if len(self._pack_reviews) >= 16:
            raise SetupRefused("too-many-plans", "Too many pack reviews are pending.")
        directory = dinkster_home() / "pack-reviews"
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        identity = uuid4().hex
        destination = root.with_name(f"dinkster-{identity}") if scope == "only-project" else None
        retained = tempfile.TemporaryDirectory(prefix="review-", dir=directory)
        plan: dict[str, object] = {
            "id": identity,
            "operation": "packs-plan",
            "root": str(root),
            "selections": list(selections),
            "project": project,
            "revision": revision,
            "inputs": str(Path(retained.name) / "inputs"),
            "scope": scope,
            **({"destination": str(destination)} if destination is not None else {}),
        }
        self._pack_reviews[identity] = retained, plan
        try:
            return await self.start(identity, operation="packs-plan")
        except BaseException:
            self._pack_reviews.pop(identity)[0].cleanup()
            raise

    async def start(
        self, plan_id: str, *, operation: str = "setup", approval: str | None = None
    ) -> dict[str, object]:
        async with self._lock:
            if self._closed:
                raise SetupRefused("setup-stopping", "The process is shutting down.")
            if self._task is not None and not self._task.done():
                raise SetupRefused(
                    "setup-active", "Another installation job is still running or cleaning up."
                )
            pack_review = self._pack_reviews.get(plan_id)
            previous = (
                (pack_review[1] if pack_review is not None else None)
                if operation in {"packs-plan", "packs-apply"}
                else self._plans.get(plan_id)
            )
            if previous is None or previous.get("operation", "setup") != operation:
                raise KeyError(plan_id)
            if operation == "setup" and (
                refusal := await asyncio.to_thread(
                    library_refusal, Path(cast("str", previous["root"]))
                )
            ):
                raise SetupRefused(refusal["code"], refusal["message"])
            previous_identity = None if pack_review is not None else self._pack_identities[plan_id]
            if operation in {"packs-plan", "packs-apply"}:
                if operation == "packs-apply" and (
                    approval != previous.get("approval")
                    or cast("float", previous["expiresAt"]) <= time.time()
                ):
                    raise SetupRefused("plan-changed", "Review a fresh pack installation plan.")
                facts = previous
            elif operation == "remove":
                facts = await self.plan_removal(Path(cast("str", previous["root"])))
                if facts["refusal"] is not None:
                    reason = cast("dict[str, str]", facts["refusal"])
                    raise SetupRefused(reason["code"], reason["message"], plan=facts)
                if any(
                    facts[key] != previous[key]
                    for key in ("deletedManagedSoftware", "retainedSharedSoftware")
                ):
                    raise SetupRefused("plan-changed", "Review a new removal plan.")
            elif operation in {"move", "development"}:
                facts = await self.plan_sources(previous, operation=operation)
                if facts.get("refusal") or facts.get("refusals"):
                    reason = (
                        cast("dict[str, str]", facts["refusal"])["code"]
                        if operation == "move"
                        else "plan-refused"
                    )
                    raise SetupRefused(reason, "Review the refused fields.", plan=facts)
                if operation == "development" and facts.get("approval") != previous.get("approval"):
                    facts["refusal"] = {"code": "plan-changed"}
                    raise SetupRefused("plan-changed", "Review changed source inputs.", plan=facts)
            elif operation in {"check", "cleanup", "repair"}:
                facts = await self.plan_maintenance(
                    Path(cast("str", previous["root"])), operation=operation
                )
                if facts["root"] != previous["root"]:
                    raise SetupRefused(
                        "plan-changed", "The installation target changed. Review a new plan."
                    )
                if operation == "repair" and facts["approval"] != previous["approval"]:
                    raise SetupRefused("plan-changed", "Review the changed repair selection.")
            elif operation == "restore":
                root = Path(cast("str", previous["root"]))
                if self._installations is None or root not in await asyncio.to_thread(
                    self._installations
                ):
                    raise SetupRefused("unknown-installation", "Choose a registered installation.")
                proposal = await asyncio.to_thread(
                    restore_facts, root, cast("int", previous["entry"])
                )
                if proposal != previous["proposal"]:
                    raise SetupRefused(
                        "plan-changed", "The restore proposal changed. Review a new plan."
                    )
                facts = previous
            elif operation == "update":
                try:
                    facts = await self.plan_update(
                        Path(cast("str", previous["root"])),
                        cast("str", previous["channel"]),
                        cast("list[str] | None", previous.get("explicitSelection")),
                    )
                except SetupRefused as exc:
                    raise SetupRefused("plan-changed", "Review a fresh update proposal.") from exc
                if facts["stale"] or facts["approval"] != previous["approval"]:
                    raise SetupRefused("plan-changed", "Review a fresh update proposal.")
            else:
                facts = await self.plan(
                    Path(cast("str", previous["root"])),
                    cast("str", previous["channel"]),
                    cast("str | None", previous["variant"]),
                    cast("str | None", previous.get("name")),
                    port=cast("int | None", previous.get("port")),
                )
            if self._closed:
                raise SetupRefused("setup-stopping", "The process is shutting down.")
            refusal = facts.get("refusal")
            if isinstance(refusal, dict):
                refusal = cast("dict[str, str]", refusal)
                raise SetupRefused(refusal["code"], refusal["message"])
            if (
                operation
                not in {
                    "restore",
                    "check",
                    "cleanup",
                    "repair",
                    "move",
                    "development",
                    "remove",
                    "packs-plan",
                    "packs-apply",
                }
                and facts["variant"] is None
            ):
                raise SetupRefused("build-not-chosen", "Choose a build before starting setup.")
            if operation not in {
                "restore",
                "check",
                "cleanup",
                "repair",
                "move",
                "development",
                "remove",
                "packs-plan",
                "packs-apply",
            } and (
                previous_identity != self._pack_identities[cast("str", facts["id"])]
                or any(
                    facts[key] != previous[key]
                    for key in (
                        "root",
                        "channel",
                        "variant",
                        "engineRelease",
                        "baseId",
                        "gpus",
                        *(("selectionApproval",) if operation == "update" else ()),
                    )
                )
            ):
                raise SetupRefused(
                    "plan-changed", "The installation selection changed. Review a new plan."
                )
            job_id = uuid4().hex
            job: dict[str, object] = {
                "id": job_id,
                "root": facts["root"],
                "channel": facts.get("channel"),
                "variant": facts.get("variant"),
                "state": "running",
                "progress": None,
                "error": None,
                "installation": None,
                "operation": operation,
            }
            self._jobs[job_id] = job
            while len(self._jobs) > 16:
                oldest = next(
                    (
                        identity
                        for identity, previous_job in self._jobs.items()
                        if identity != job_id
                        and (
                            previous_job["operation"] != "packs-plan"
                            or previous_job.get("planId") not in self._pack_reviews
                        )
                    ),
                    None,
                )
                if oldest is None:
                    break
                del self._jobs[oldest]
            self._progress = dinkster_home() / "setup-jobs" / f"{job_id}.json"
            context = installation_context(Path(cast("str", facts["root"])))
            if context is not None:
                self._progress = context.windows_path(
                    f"/home/dinkster/.dinkster/setup-jobs/{job_id}.json"
                )
            self._running_plan = facts
            if operation == "packs-apply":
                # Exclude concurrent applies until the locked transaction decides admission.
                facts["operation"] = "packs-running"
                job["planId"] = plan_id
            self._cancelled_roots.pop(Path(cast("str", facts["root"])), None)
            self._task = asyncio.create_task(
                self._run(job, facts, self._progress, previous_identity)
            )
            return job

    async def plan_removal(self, root: Path) -> dict[str, object]:
        if not root.is_absolute() or self._installations is None:
            raise SetupRefused("unknown-installation", "Choose a registered installation.")
        if root not in await asyncio.to_thread(self._installations):
            raise SetupRefused("unknown-installation", "Choose a registered installation.")
        facts = await asyncio.to_thread(removal_facts, root)
        plan_id = uuid4().hex
        facts["id"] = plan_id
        self._plans[plan_id] = facts
        self._pack_identities[plan_id] = None
        while len(self._plans) > 16:
            oldest = next(iter(self._plans))
            del self._plans[oldest]
            del self._pack_identities[oldest]
        return facts

    async def plan_sources(self, body: dict[str, object], *, operation: str) -> dict[str, object]:
        root_value = body.get("root")
        if (
            not isinstance(root_value, str)
            or not Path(root_value).is_absolute()
            or self._installations is None
        ):
            raise SetupRefused("unknown-installation", "Choose a registered installation.")
        root = await asyncio.to_thread(resolve_installation_root, Path(root_value))
        if root not in await asyncio.to_thread(self._installations):
            raise SetupRefused("unknown-installation", "Choose a registered installation.")
        if operation == "move":
            destination = body.get("destination")
            if not isinstance(destination, str):
                raise ValueError("Supply a destination string.")
            facts = await asyncio.to_thread(move_facts, root, destination)
        else:
            arguments, refusals = await asyncio.to_thread(development_arguments, body)
            facts = {
                "operation": operation,
                "root": str(root),
                "engine": body.get("engine"),
                "packs": body.get("packs", []),
                "editor": body.get("editor", {"kind": "released"}),
                "refusals": refusals,
                "refusal": None,
                "arguments": arguments,
                **({"name": body["name"]} if "name" in body else {}),
            }
            if not refusals:
                try:
                    result = await self._plan_command(root, *arguments)
                    facts["approval"] = result["sourceApproval"]
                except (OSError, ValueError) as error:
                    facts["refusal"] = refusal(error)
        plan_id = uuid4().hex
        facts["id"] = plan_id
        self._plans[plan_id] = facts
        self._pack_identities[plan_id] = None
        while len(self._plans) > 16:
            oldest = next(iter(self._plans))
            del self._plans[oldest]
            del self._pack_identities[oldest]
        return facts

    async def plan_maintenance(self, root: Path, *, operation: str) -> dict[str, object]:
        if not root.is_absolute() or self._installations is None:
            raise SetupRefused("unknown-installation", "Choose a registered installation.")
        root = await asyncio.to_thread(resolve_installation_root, root)
        if root not in await asyncio.to_thread(self._installations):
            raise SetupRefused("unknown-installation", "Choose a registered installation.")
        plan_id = uuid4().hex
        facts: dict[str, object] = {"id": plan_id, "operation": operation, "root": str(root)}
        if operation == "repair":
            facts.update(await self._plan_command(root, "doctor", "--repair"))
            facts["operation"] = operation
        self._plans[plan_id] = facts
        self._pack_identities[plan_id] = None
        while len(self._plans) > 16:
            oldest = next(iter(self._plans))
            del self._plans[oldest]
            del self._pack_identities[oldest]
        return facts

    async def plan_restore(self, root: Path, entry: int) -> dict[str, object]:
        if not root.is_absolute() or self._installations is None:
            raise SetupRefused("unknown-installation", "Choose a registered installation.")
        root = await asyncio.to_thread(resolve_installation_root, root)
        if root not in await asyncio.to_thread(self._installations):
            raise SetupRefused("unknown-installation", "Choose a registered installation.")
        proposal = await asyncio.to_thread(restore_facts, root, entry)
        alternatives: list[dict[str, object]] = []
        for alternative in cast("list[dict[str, object]]", proposal["alternatives"]):
            plan_id = uuid4().hex
            self._plans[plan_id] = {
                "id": plan_id,
                "operation": "restore",
                "root": str(root),
                "entry": entry,
                "approval": alternative["approval"],
                "proposal": proposal,
            }
            self._pack_identities[plan_id] = None
            alternatives.append({**alternative, "planId": plan_id})
        while len(self._plans) > max(16, len(alternatives)):
            oldest = next(iter(self._plans))
            del self._plans[oldest]
            del self._pack_identities[oldest]
        return {**proposal, "root": str(root), "alternatives": alternatives}

    async def _run(
        self,
        job: dict[str, object],
        plan: dict[str, object],
        progress: Path,
        pack_identity: str | None,
    ) -> None:
        root = Path(cast("str", job["root"]))
        operation = cast("str", job["operation"])
        outcome: dict[str, object] = {
            "state": "failed",
            "error": {
                "code": f"{operation}-interrupted",
                "message": "Installation job was interrupted.",
            },
        }
        try:
            if operation not in {"check", "cleanup", "packs-plan"} and self._prepare is not None:
                await self._prepare(operation)
            # Only setup allocates a listener; maintenance preserves assignments.
            context = installation_context(root)
            if operation == "packs-plan":
                arguments = [
                    "packs-plan",
                    *cast("list[str]", plan["selections"]),
                    "--output",
                    cast("str", plan["inputs"]),
                    "--project",
                    cast("str", plan["project"]),
                    "--revision",
                    str(plan["revision"]),
                    *(
                        ("--destination", cast("str", plan["destination"]))
                        if "destination" in plan
                        else ()
                    ),
                ]
            elif operation == "packs-apply":
                arguments = [
                    "packs-apply",
                    "--input",
                    cast("str", plan["inputs"]),
                    "--approval",
                    cast("str", plan["approval"]),
                    "--scope",
                    cast("str", plan["scope"]),
                ]
            elif operation == "remove":
                if self._moving is not None:
                    await self._moving(root)
                arguments = []
            elif operation == "move":
                if self._moving is not None:
                    await self._moving(root)
                arguments = ["move", cast("str", plan["destination"])]
            elif operation == "development":
                arguments = [
                    *cast("list[str]", plan["arguments"]),
                    "--approve",
                    cast("str", plan["approval"]),
                ]
            elif operation == "check":
                arguments = ["doctor"]
            elif operation == "cleanup":
                arguments = ["cleanup"]
            elif operation == "repair":
                arguments = ["doctor", "--repair", "--approve", cast("str", plan["approval"])]
            elif operation == "restore":
                arguments = [
                    "restore",
                    str(plan["entry"]),
                    "--approve",
                    cast("str", plan["approval"]),
                ]
            else:
                if operation == "update":
                    assignments = [
                        "--approve",
                        cast("str", plan["approval"]),
                        *(
                            argument
                            for choice in cast("list[str]", plan.get("explicitSelection") or [])
                            for argument in ("--select", choice)
                        ),
                    ]
                else:
                    assignments = ["--port", str(plan["port"])]
                arguments = [
                    operation,
                    "--channel",
                    cast("str", plan["channel"]),
                    "--variant",
                    cast("str", plan["variant"]),
                    *(
                        (
                            "--engine-release",
                            cast("str", plan["engineRelease"]),
                            "--base-id",
                            cast("str", plan["baseId"]),
                        )
                        if operation == "setup"
                        else ()
                    ),
                    *(("--pack-estimate-identity", pack_identity) if pack_identity else ()),
                    *assignments,
                    *(
                        argument
                        for gpu in cast("list[str]", plan["gpus"])
                        for argument in ("--gpu", gpu)
                    ),
                ]
            if operation == "remove":
                try:
                    result = await asyncio.to_thread(remove_installation, root, plan, progress)
                except PreparationCancelled:
                    result = {"status": "cancelled"}
            else:
                if operation == "setup" and "name" in plan:
                    arguments.extend(("--name", cast("str", plan["name"])))
                result = await environment_command(
                    root,
                    *arguments,
                    "--progress",
                    str(progress),
                    *(
                        ("--yes",)
                        if operation not in {"check", "packs-plan", "packs-apply"}
                        else ()
                    ),
                    # Setup launches the first engine before Home opens the installation.
                    owner=self._owner if operation == "setup" and context is None else None,
                )
            if result["status"] == "cancelled":
                identity = (
                    await asyncio.to_thread(cancelled_setup_identity, root)
                    if operation == "setup"
                    else None
                )
                if identity is not None:
                    self._cancelled_roots[root] = identity
                    while len(self._cancelled_roots) > 16:
                        del self._cancelled_roots[next(iter(self._cancelled_roots))]
                outcome = {"state": "cancelled"}
            else:
                if operation == "packs-plan":
                    plan.update(
                        operation="packs-apply",
                        approval=result["approval"],
                        expiresAt=cast("dict[str, object]", result["packPlan"])["expires"],
                    )
                if operation == "setup":
                    await self._completed(root)
                if operation == "packs-apply" and "destination" in result:
                    root = Path(cast("str", result["destination"]))
                if operation == "move":
                    root = Path(cast("str", plan["destination"]))
                outcome = {
                    "state": "completed",
                    "installation": {"root": str(root), "engine": "main"},
                    **(
                        {"result": result}
                        if operation in {"check", "cleanup", "remove", "packs-plan", "packs-apply"}
                        else {}
                    ),
                    **({"planId": plan["id"]} if operation == "packs-plan" else {}),
                }
                if operation == "remove":
                    outcome["installation"] = None
                    if self._removed is not None:
                        await self._removed(root)
                if operation == "move" and isinstance(result.get("warning"), dict):
                    outcome["error"] = {
                        **cast("dict[str, object]", result["warning"]),
                        "message": "The move completed, but source cleanup needs attention.",
                    }
        except (OSError, ValueError, LookupError, RuntimeError, sqlite3.Error) as exc:
            outcome = {
                "state": "failed",
                "error": {
                    "code": getattr(exc, "code", f"{operation}-failed"),
                    **(
                        {"message": "The installation operation failed.", "detail": str(exc)}
                        if operation in {"move", "development"}
                        else {"message": str(exc)}
                    ),
                },
            }
        finally:
            try:
                error = outcome.get("error")
                if (
                    operation == "packs-apply"
                    and isinstance(error, dict)
                    and cast("dict[str, object]", error).get("code") == "pack-space-refused"
                ):
                    # Only this transaction refusal guarantees no consumption or allocation.
                    plan["operation"] = "packs-apply"
                elif operation == "packs-apply" or (
                    operation == "packs-plan" and outcome["state"] != "completed"
                ):
                    self._pack_reviews.pop(cast("str", plan["id"]))[0].cleanup()
                async with self._progress_lock:
                    context = installation_context(root)
                    if context is not None:
                        await asyncio.to_thread(context.call, root, "progress", job["id"], "clean")
                    else:
                        progress.unlink(missing_ok=True)
                        progress.with_name(progress.name + ".cancel").unlink(missing_ok=True)
                if operation == "move" and self._moved is not None:
                    await self._moved(Path(cast("str", job["root"])), root)
                if (
                    job["operation"]
                    in {"update", "restore", "repair", "development", "packs-apply"}
                    and self._updated is not None
                ):
                    await self._updated(root)
            except (OSError, ValueError, RuntimeError) as exc:
                committed = operation in {"move", "development"} and outcome["state"] == "completed"
                outcome["error"] = {
                    "code": f"{operation}-cleanup-failed",
                    **(
                        {
                            "message": (
                                "The installation operation completed, but Home could not refresh."
                                if committed
                                else "The installation operation failed."
                            ),
                            "detail": str(exc),
                        }
                        if operation in {"move", "development"}
                        else {"message": str(exc)}
                    ),
                }
                if not committed:
                    outcome = {"state": "failed", "error": outcome["error"]}
            finally:
                job.update(outcome)
                self._running_plan = None

    async def get(self, job_id: str) -> dict[str, object]:
        job = self._jobs[job_id]
        if job["state"] in {"running", "cancelling"} and self._progress is not None:
            with contextlib.suppress(OSError, ValueError):
                root = Path(cast("str", job["root"]))
                context = installation_context(root)
                observed = (
                    await asyncio.to_thread(read_document, self._progress)
                    if context is None
                    else cast(
                        "dict[str, object]",
                        await asyncio.to_thread(context.call, root, "progress", job_id, "read"),
                    )
                )
                total = observed["total"]
                job["progress"] = {
                    "stage": observed["stage"],
                    "completed": observed["completed"],
                    "total": total or None,
                    "unit": "bytes" if observed["stage"] == "downloading" else "items",
                }
        return job

    async def cancel(self, job_id: str) -> dict[str, object]:
        job = self._jobs[job_id]
        async with self._progress_lock:
            if job["state"] in {"running", "cancelling"}:
                assert self._progress is not None
                root = Path(cast("str", job["root"]))
                context = installation_context(root)
                if context is not None:
                    await asyncio.to_thread(context.call, root, "progress", job_id, "cancel")
                else:
                    self._progress.parent.mkdir(parents=True, exist_ok=True)
                    self._progress.with_name(self._progress.name + ".cancel").touch()
                if job["state"] == "running":
                    job["state"] = "cancelling"
            elif job["operation"] in {"packs-plan", "packs-apply"} and "planId" in job:
                review = self._pack_reviews.get(cast("str", job["planId"]))
                if review is not None and review[1]["operation"] == "packs-apply":
                    del self._pack_reviews[cast("str", job["planId"])]
                    review[0].cleanup()
                    job.update(state="cancelled", result=None)
        return job

    async def close(self) -> None:
        # A start can hold the job lock while awaiting read-only revalidation.
        self._closed = True
        planning = tuple(self._planning)
        for task in planning:
            if not task.cancelling():
                task.cancel()
        await asyncio.gather(*planning, return_exceptions=True)
        async with self._lock:
            if self._task is not None and not self._task.done():
                assert self.active_job is not None
                await self.cancel(cast("str", self.active_job["id"]))
                await self._task
            for retained, _ in self._pack_reviews.values():
                retained.cleanup()
            self._pack_reviews.clear()


SETUP_KEY = web.AppKey("home_setup", SetupJobs)


async def active_job(request: web.Request) -> web.Response:
    jobs = request.app[SETUP_KEY]
    active = jobs.active_job
    return web.json_response(
        {"activeJob": None if active is None else await jobs.get(cast("str", active["id"]))}
    )


async def plan_setup(request: web.Request, query: SetupQuery) -> web.Response:
    try:
        jobs = request.app[SETUP_KEY]
        root = (
            Path(query.root)
            if query.root is not None
            else await asyncio.to_thread(default_setup_root)
        )
        if query.stage == "location":
            return web.json_response(
                {
                    "location": {"root": str(root), "channel": query.channel},
                    "activeJob": jobs.active_job,
                }
            )
        # Older clients request both stages in one round trip.
        async with asyncio.timeout(30 if query.stage == "plan" and query.preview is None else 15):
            if query.preview is not None:
                plan = await jobs.finish_preview(query.preview, query)
            else:
                plan = await jobs.plan(
                    root, query.channel, query.variant, query.name, preview=query.stage == "build"
                )
        active = jobs.active_job
        return web.json_response(
            {
                **(plan if "preview" in plan else {"plan": plan}),
                "activeJob": None if active is None else await jobs.get(cast("str", active["id"])),
            }
        )
    except TimeoutError as exc:
        raise EndpointError(504, "setup-timeout", "Setup checks timed out. Try again.") from exc
    except (OSError, ValueError) as exc:
        raise EndpointError(400, getattr(exc, "code", "invalid-setup"), str(exc)) from exc


async def start(request: web.Request, operation: Operation, plan_id: str) -> web.Response:
    try:
        job = await request.app[SETUP_KEY].start(plan_id, operation=operation)
        return web.json_response(job, status=202)
    except KeyError as exc:
        raise EndpointError(404, "unknown-plan", "Review a new installation plan.") from exc
    except SetupRefused as exc:
        if exc.plan is not None:
            raise EndpointError(
                409,
                exc.code,
                str(exc),
                refusal=exc.plan.get("refusal"),
                refusals=exc.plan.get("refusals", {}),
            ) from exc
        raise EndpointError(409, exc.code, str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise EndpointError(400, "invalid-setup", str(exc)) from exc


async def plan_sources(
    request: web.Request,
    operation: Literal["move", "remove", "development"],
    form: dict[str, object],
) -> web.Response:
    try:
        jobs = request.app[SETUP_KEY]
        if operation == "remove":
            plan = await jobs.plan_removal(Path(cast("str", form["root"])))
        else:
            plan = await jobs.plan_sources(form, operation=operation)
        active = jobs.active_job
        return web.json_response(
            {
                "plan": plan,
                "activeJob": None if active is None else await jobs.get(cast("str", active["id"])),
            }
        )
    except (OSError, ValueError) as error:
        raise EndpointError(400, getattr(error, "code", "invalid-form"), str(error)) from error


async def job(request: web.Request, job_id: str, cancel: bool) -> web.Response:
    try:
        jobs = request.app[SETUP_KEY]
        answer = await jobs.cancel(job_id) if cancel else await jobs.get(job_id)
        status = 202 if cancel and answer["state"] == "cancelling" else 200
        return web.json_response(answer, status=status)
    except KeyError as exc:
        raise EndpointError(
            404, "unknown-job", "That installation job is not known to this process."
        ) from exc
    except (OSError, ValueError) as exc:
        raise EndpointError(503, "setup-unavailable", str(exc)) from exc
