"""Disposable pack-call workers with host-selected resources and live revocation."""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeVar

from dinkster_values import TypeRegistry
from dinkster_workers import (
    BubblewrapLauncher,
    IsolatedWorker,
    LaunchSpec,
    PackManifest,
    SandboxPolicy,
    SeatbeltLauncher,
)
from dinkster_workers.host import TYPE_PROVIDERS_ENV, type_providers_to_env
from dinkster_workers.manifest import add_pack_root_to_import_path
from dinkster_workers.windows_sandbox import WindowsProcessLauncher

from .pack_spec import PackSpec

T = TypeVar("T")


@dataclass(frozen=True)
class ScopedPackResources:
    """An existing authority's projected OS grants, never decoded from a request.

    ``recheck`` raises when the initiating session, project or resource grants
    change. Environment entries name only stores included in ``policy``.
    """

    policy: SandboxPolicy
    environment: Mapping[str, str]
    recheck: Callable[[], Awaitable[None]]


class _RevocableLauncher:
    """Keep a process handle so revocation cannot wait for cooperative shutdown."""

    supports_shared_memory = False

    def __init__(self, policy: SandboxPolicy) -> None:
        if sys.platform == "win32":
            self._launcher = WindowsProcessLauncher(policy)
        elif sys.platform == "darwin":
            self._launcher = SeatbeltLauncher(policy)
        else:
            self._launcher = BubblewrapLauncher(policy)
        self.process: asyncio.subprocess.Process | None = None
        self.revoked = False

    async def launch(self, spec: LaunchSpec) -> asyncio.subprocess.Process:
        if self.revoked:
            raise RuntimeError("pack call authority ended")
        process = await self._launcher.launch(spec)
        self.process = process
        if self.revoked:
            self.revoke()
            await process.wait()
            raise RuntimeError("pack call authority ended")
        return process

    def revoke(self) -> None:
        self.revoked = True
        if self.process is not None and self.process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self.process.kill()


class ScopedPackWorker:
    """Run one call, killing its worker on cancellation or authority loss."""

    def __init__(
        self,
        worker: IsolatedWorker,
        launcher: _RevocableLauncher,
        recheck: Callable[[], Awaitable[None]],
    ) -> None:
        self.worker = worker
        self._launcher = launcher
        self._recheck = recheck

    async def run(self, call: Callable[[IsolatedWorker], Awaitable[T]]) -> T:
        async def invoke() -> T:
            await self._recheck()
            await self.worker.start()
            await self._recheck()
            return await call(self.worker)

        running = asyncio.create_task(invoke())
        try:
            while not running.done():
                await asyncio.wait({running}, timeout=0.1)
                await self._recheck()
            answer = await running
            await self._recheck()
            return answer
        finally:
            # A cancelled Python thread can continue executing pack code.
            # Kill the OS process before awaiting its cooperative cleanup.
            self._launcher.revoke()
            if not running.done():
                running.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await running


@asynccontextmanager
async def scoped_pack_worker(
    spec: PackSpec,
    manifest: PackManifest,
    registry: TypeRegistry,
    resources: ScopedPackResources,
    *,
    providers: Mapping[str, PackManifest],
    scratch_root: Path | None,
) -> AsyncIterator[ScopedPackWorker]:
    """Use the admitted interpreter and code, without the ordinary worker's stores.

    A fresh process never shares pack globals or writable scratch with another
    person, project, call, or ordinary execution worker. Requested containment
    fails closed through the existing platform launcher.
    """
    imports: list[str] = []
    for item in (manifest, *providers.values()):
        imports.append(str(item.root))
        add_pack_root_to_import_path(item, imports)
    imports = list(dict.fromkeys(imports))
    policy = replace(
        resources.policy,
        ro_binds=tuple(dict.fromkeys((*resources.policy.ro_binds, *imports))),
        protected_ro_exceptions=tuple(
            dict.fromkeys((*resources.policy.protected_ro_exceptions, *imports))
        ),
        env_passthrough=(),
    )
    environment = {
        **resources.environment,
        "PYTHONPATH": os.pathsep.join(imports),
        TYPE_PROVIDERS_ENV: type_providers_to_env(providers),
    }
    launcher = _RevocableLauncher(policy)
    worker = IsolatedWorker(
        manifest.path,
        registry,
        python=spec.python,
        part=manifest.part,
        extra_env=environment,
        launcher=launcher,
        use_shm=False,
        scratch_root=scratch_root,
        start_timeout=spec.start_timeout,
        aimdo_arm="off",
    )
    try:
        yield ScopedPackWorker(worker, launcher, resources.recheck)
    finally:
        launcher.revoke()
        await worker.close()
