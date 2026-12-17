"""Local worker admission. The control connection belongs to the service process,
not to any of its remote engine conversations.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from dinkster_memory import (
    BudgetExceeded,
    DetailedConsumer,
    GovernorReservationService,
    MemoryGovernor,
    ReleasableConsumer,
    ReservationRequest,
    ReservationTimeout,
    Shedder,
)

from .boundary import read_frame, write_frame
from .relay import MemoryRelay, RelayPools, consumer_snapshot, trim_private_pool
from .transport import connect_endpoint


class HostAdmission:
    def __init__(self, governor: MemoryGovernor) -> None:
        self.governor = governor
        self._reservations = GovernorReservationService(governor)

    async def serve(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        process: asyncio.subprocess.Process,
    ) -> None:
        relay = MemoryRelay(
            lambda frame: write_frame(writer, frame, []), None, pools=RelayPools(self.governor, 10)
        )
        holds: dict[int, asyncio.Task[None]] = {}

        async def hold(key: int, requests: list[ReservationRequest], wait: bool) -> None:
            try:
                async with self._reservations.reserve(requests, wait=wait):
                    try:
                        await write_frame(writer, {"id": key}, [])
                    except ConnectionError:
                        # The grant may already have reached the worker.
                        writer.close()
                    await asyncio.Future[None]()
            except (BudgetExceeded, ReservationTimeout) as exc:
                await write_frame(writer, {"id": key, "error": str(exc)}, [])

        try:
            while (frame := await read_frame(reader)) is not None:
                header, _ = frame
                if "pools" in header:
                    for name, pool, private in header["pools"]:
                        relay.register(
                            f"worker:{process.pid}",
                            name,
                            detailed=False,
                            pool=pool,
                            private=private,
                        )
                if "consumers" in header:
                    for body in header["consumers"].values():
                        if any(
                            type(size) is not int or size < 0
                            for size in body["footprints"].values()
                        ):
                            raise ValueError("invalid worker footprint")
                    relay.on_release_reply(header)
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
            writer.close()
            # EOF alone is not proof that a synchronous call or a warm pool is gone.
            await reap_service(process)
            relay.process_died()
            for task in holds.values():
                task.cancel()
            await asyncio.gather(*holds.values(), return_exceptions=True)


async def reap_service(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        try:
            process.terminate()
            await asyncio.wait_for(process.wait(), 5)
        except TimeoutError:
            process.kill()
        except ProcessLookupError:
            pass
    await process.wait()


class HostMemoryClient:
    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        on_loss: Callable[[], None],
    ) -> None:
        self._writer = writer
        self._ids = itertools.count()
        self._pending: dict[int, asyncio.Future[str | None]] = {}
        self._consumers: Mapping[str, Shedder] = {}
        self.devices = {"ram"}
        self._on_loss: Callable[[], None] | None = on_loss
        self._reader = asyncio.create_task(self._receive(reader))

    @classmethod
    async def connect(cls, endpoint: str, on_loss: Callable[[], None]) -> HostMemoryClient:
        return cls(*await connect_endpoint(endpoint), on_loss)

    async def bind(self, consumers: Mapping[str, Shedder]) -> None:
        self._consumers = consumers
        pools: dict[int, int] = {}
        declarations = [
            (
                name,
                pools.setdefault(id(pool), len(pools)),
                not isinstance(pool, (ReleasableConsumer, DetailedConsumer)),
            )
            for name, pool in consumers.items()
        ]
        await write_frame(self._writer, {"pools": declarations, "consumers": self._snapshot()}, [])

    def _snapshot(self) -> dict[str, object]:
        return {
            name: consumer_snapshot(pool, self.devices, details=False)
            for name, pool in self._consumers.items()
        }

    async def _trim(self, queries: asyncio.Queue[Mapping[str, Any]]) -> None:
        while True:
            header = await queries.get()
            pool = self._consumers[header["consumer"]]
            freed = await trim_private_pool(pool, header["device"], header["bytesNeeded"])
            await write_frame(
                self._writer,
                {
                    "type": "memoryReleaseResult",
                    "requestId": header["requestId"],
                    "freedBytes": freed,
                    "consumers": self._snapshot(),
                },
                [],
            )

    async def _receive(self, reader: asyncio.StreamReader) -> None:
        # Serialize trims without blocking grant replies or disconnect detection.
        queries: asyncio.Queue[Mapping[str, Any]] = asyncio.Queue()
        try:
            async with asyncio.TaskGroup() as group:
                trimmer = group.create_task(self._trim(queries))
                while (frame := await read_frame(reader)) is not None:
                    header, _ = frame
                    if header.get("type") == "memoryReleaseQuery":
                        queries.put_nowait(header)
                        continue
                    pending = self._pending.get(header["id"])
                    if pending is not None and not pending.done():
                        pending.set_result(header.get("error"))
                trimmer.cancel()
        finally:
            self._writer.close()
            for pending in self._pending.values():
                if not pending.done():
                    pending.set_result("execution host disconnected")
            if self._on_loss is not None:
                self._on_loss()

    async def reserve(self, requests: Sequence[ReservationRequest], *, wait: bool) -> int:
        if self._writer.is_closing():
            raise ConnectionError("execution host disconnected")
        costs = [(r.residency, r.nbytes) for r in requests]
        self.devices.update(r.residency for r in requests)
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
        footprints = {name: {"footprints": body["footprints"]} for name, body in consumers.items()}
        header: dict[str, object] = {"consumers": footprints}
        if release is not None:
            header["release"] = release
        await write_frame(self._writer, header, [])

    async def close(self) -> None:
        self._on_loss = None
        self._writer.close()
        await self._reader
