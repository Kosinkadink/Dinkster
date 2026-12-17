"""Local worker admission. The control connection belongs to the service process,
not to any of its remote engine conversations.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dinkster_memory import (
    BudgetExceeded,
    GovernorReservationService,
    MemoryGovernor,
    PressureSignal,
    ReservationRequest,
    ReservationTimeout,
)

from .boundary import read_frame, write_frame


class _Resident:
    def __init__(self) -> None:
        self.sizes: dict[str, int] = {}

    def footprint(self, device: str) -> int:
        return self.sizes.get(device, 0)

    def footprint_devices(self) -> tuple[str, ...]:
        return tuple(self.sizes)

    async def shed(self, pressure: PressureSignal) -> int:
        # Only the engine holding the worker's resource pins can approve eviction.
        return 0


class HostAdmission:
    def __init__(self, governor: MemoryGovernor) -> None:
        self.governor = governor
        self._reservations = GovernorReservationService(governor)

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        resident = _Resident()
        self.governor.register_shedder(resident, name="worker")
        holds: dict[int, asyncio.Task[None]] = {}

        async def hold(key: int, requests: list[ReservationRequest], wait: bool) -> None:
            try:
                async with self._reservations.reserve(requests, wait=wait):
                    await write_frame(writer, {"id": key}, [])
                    await asyncio.Future[None]()
            except (BudgetExceeded, ReservationTimeout) as exc:
                await write_frame(writer, {"id": key, "error": str(exc)}, [])

        try:
            while (frame := await read_frame(reader)) is not None:
                header, _ = frame
                if "resident" in header:
                    sizes: dict[str, int] = header["resident"]
                    if any(type(size) is not int or size < 0 for size in sizes.values()):
                        raise ValueError("invalid worker footprint")
                    resident.sizes = sizes
                if "reserve" in header:
                    key = header["id"]
                    if key in holds:
                        raise ValueError("duplicate host reservation")
                    requests = [
                        ReservationRequest(device, size) for device, size in header["reserve"]
                    ]
                    holds[key] = asyncio.create_task(hold(key, requests, header["wait"]))
                elif "release" in header:
                    # Publish the new footprint before waking blocked admissions.
                    task = holds.pop(header["release"])
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        finally:
            self.governor.unregister_shedder(resident)
            for task in holds.values():
                task.cancel()
            await asyncio.gather(*holds.values(), return_exceptions=True)
            writer.close()


class HostMemoryClient:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._writer = writer
        self._ids = itertools.count()
        self._pending: dict[int, asyncio.Future[str | None]] = {}
        self._reader = asyncio.create_task(self._receive(reader))

    @classmethod
    async def connect(cls, path: Path) -> HostMemoryClient:
        return cls(*await asyncio.open_unix_connection(path))

    async def _receive(self, reader: asyncio.StreamReader) -> None:
        try:
            while (frame := await read_frame(reader)) is not None:
                header, _ = frame
                pending = self._pending.get(header["id"])
                if pending is not None and not pending.done():
                    pending.set_result(header.get("error"))
        finally:
            self._writer.close()
            for pending in self._pending.values():
                if not pending.done():
                    pending.set_result("execution host disconnected")

    async def reserve(self, requests: Sequence[ReservationRequest], *, wait: bool) -> int:
        if self._writer.is_closing():
            raise ConnectionError("execution host disconnected")
        costs = [(r.residency, r.nbytes) for r in requests]
        key = next(self._ids)
        pending: asyncio.Future[str | None] = asyncio.get_running_loop().create_future()
        self._pending[key] = pending
        try:
            await write_frame(self._writer, {"id": key, "reserve": costs, "wait": wait}, [])
            error = await pending
            if error is not None:
                raise RuntimeError(f"host memory admission failed: {error}")
            return key
        except BaseException:
            if not self._writer.is_closing():
                await self.release(key)
            raise
        finally:
            del self._pending[key]

    async def release(self, key: int) -> None:
        await write_frame(self._writer, {"release": key}, [])

    async def report(self, consumers: Mapping[str, Any], *, release: int | None = None) -> None:
        sizes: dict[str, int] = {}
        for body in consumers.values():
            for device, size in body["footprints"].items():
                sizes[device] = sizes.get(device, 0) + size
        header: dict[str, object] = {"resident": sizes}
        if release is not None:
            header["release"] = release
        await write_frame(self._writer, header, [])

    async def close(self) -> None:
        self._writer.close()
        await self._reader
