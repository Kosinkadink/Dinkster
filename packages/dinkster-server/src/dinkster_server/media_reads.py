"""Keep a shared media worker alive only while HTTP readers need it."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Generator
from contextlib import contextmanager
from functools import partial
from threading import Event

from aiohttp import web
from dinkster_store.http_policy import while_connected
from dinkster_values.media_work import media_work
from dinkster_values.model import EncodedPayload
from dinkster_video_runtime.inspection import FrameInspection
from dinkster_video_runtime.renditions import frame_inspector

INSPECTION_KEY: web.AppKey[FrameInspection] = web.AppKey("frame_inspection")


@contextmanager
def read_video_payload(
    payload: EncodedPayload,
    loop: asyncio.AbstractEventLoop,
    check: Callable[[], None],
) -> Generator[object]:
    """Read worker storage only after the inspection thread owns admission."""
    future = asyncio.run_coroutine_threadsafe(payload.readable_here_async(), loop)
    try:
        while True:
            check()
            try:
                readable = future.result(timeout=0.02)
                break
            except TimeoutError:
                if future.done():
                    raise
                continue
        yield readable
    finally:
        future.cancel()


class MediaRead[T]:
    def __init__(self, render: Callable[[], Awaitable[T]]) -> None:
        self.readers = 0
        self.stopped = Event()
        self.task = asyncio.create_task(self.produce(render))

    async def produce(self, render: Callable[[], Awaitable[T]]) -> T:
        with media_work(self.stopped):
            return await render()


async def read_media[T](
    request: web.Request,
    pending: dict[str, MediaRead[T]],
    key: str,
    render: Callable[[], Awaitable[T]],
    *,
    ownership: str = "",
) -> T:
    key = json.dumps([ownership, key])
    read = pending.get(key)
    if read is None:

        async def produce() -> T:
            inspection = request.app.get(INSPECTION_KEY)
            token = frame_inspector.set(
                partial(inspection.inspect, ownership=ownership) if inspection is not None else None
            )
            try:
                return await render()
            finally:
                frame_inspector.reset(token)

        read = pending[key] = MediaRead(produce)
    read.readers += 1
    try:
        # Cancelling one reader must not cancel another reader's worker.
        return await while_connected(request, asyncio.shield(read.task))
    finally:
        read.readers -= 1
        if not read.readers:
            del pending[key]
            read.stopped.set()
            if not read.task.done():
                read.task.cancel()
            await asyncio.gather(read.task, return_exceptions=True)
