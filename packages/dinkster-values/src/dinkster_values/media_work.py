"""Cooperative cancellation for borrowed media sources and decoder workers."""

from __future__ import annotations

import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Event

_stopped: ContextVar[tuple[Event, ...]] = ContextVar("media_work_stopped", default=())


@dataclass(frozen=True)
class MediaFeedback:
    cancelled: Callable[[], bool]
    progress: Callable[[int, int, str], None]
    preview: Callable[[bytes, int, int], None] | None


media_feedback: ContextVar[MediaFeedback | None] = ContextVar("media_feedback", default=None)
inspection_video_threads: ContextVar[int | None] = ContextVar(
    "inspection_video_threads", default=None
)
# A window can traverse several decoder prefixes before emitting one picture.
preview_frames_left: ContextVar[int | None] = ContextVar("preview_frames_left", default=None)


def charge_preview_frame() -> None:
    remaining = preview_frames_left.get()
    if remaining is not None:
        check_media_work()
        if remaining <= 0:
            raise ValueError("preview window exceeds source frame budget")
        preview_frames_left.set(remaining - 1)


def video_thread_count(pixels: int = 0) -> int:
    # Inspection pays for each native thread stack and retained picture,
    # including when a recorded IMAGE opens its own video decoder.
    limit = inspection_video_threads.get()
    if limit is not None:
        return 1 if pixels >= 3840 * 2160 else limit
    return min(max(2, os.cpu_count() or 4), 16)


def check_media_work() -> None:
    feedback = media_feedback.get()
    if feedback is not None and feedback.cancelled():
        raise InterruptedError("media work cancelled")
    if any(stopped.is_set() for stopped in _stopped.get()):
        raise ConnectionAbortedError("no media consumers remain")


@contextmanager
def media_work(stopped: Event) -> Generator[None]:
    token = _stopped.set((*_stopped.get(), stopped))
    try:
        check_media_work()
        yield
    finally:
        _stopped.reset(token)
