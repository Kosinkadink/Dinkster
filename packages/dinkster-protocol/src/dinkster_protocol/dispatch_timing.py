"""Diagnostic timing of what happens between a run's start and its first node's start.

Off unless ``DINKSTER_DISPATCH_TIMING`` names a file. Every process that inherits the
variable appends one JSON object per line to that file: the engine process, and each
worker process it launches. A process that cannot open the file writes the same lines
to its standard error, prefixed with the variable's name.

Each line has ``t``, the reading of the system-wide performance counter in nanoseconds when
the measured work began, and ``dur``, how long it took (zero for an instant). Readings
from different processes on one machine are on the same clock, so the lines of the
engine and of a worker order against each other. ``kind`` says what a line measures:

- ``work``: synchronous code. The thread that ran it did nothing else for ``dur``, and
  when ``loop`` is true that thread was running an event loop, which served no other
  task for that time.
- ``wait``: code that awaited. Other tasks ran meanwhile; ``dur`` is how long this one
  waited for the result.
- ``mark``: an instant, such as the emission of an event.
- ``blocked``: the event loop of this process woke later than it asked to, by ``dur``.
- ``collect``: the cyclic garbage collector ran for ``dur``, a millisecond or more, inside
  whatever this process was doing; ``generation`` 2 is a collection of the whole heap.

``task`` numbers the asyncio task that ran the measured code, within its process. A
wait that is for another task's result names that task as ``awaits``, so a reader can
follow what one task was waiting for across the tasks that did the work.

Recording never changes what the measured code does, raises nothing into it and adds
no await to it. ``tools/dispatch_timing_report.py`` reads the file.
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import json
import os
import sys
import threading
import time
import weakref
from collections.abc import Generator
from typing import Any, BinaryIO, Literal

ENV = "DINKSTER_DISPATCH_TIMING"
# The event loop is reported as blocked when a wake-up is this late.
_LAG_THRESHOLD_NS = 20_000_000
_PROBE_INTERVAL_SECONDS = 0.01
_COLLECTION_THRESHOLD_NS = 1_000_000

_path = os.environ.get(ENV) or None
_lock = threading.Lock()
_sink: BinaryIO | None = None
_to_stderr = False
_probes: dict[int, asyncio.Task[None]] = {}
_tasks: weakref.WeakKeyDictionary[asyncio.Future[Any], int] = weakref.WeakKeyDictionary()
_task_count = 0
_collection_began = 0
_collections: list[tuple[int, int, int, int, int, str]] = []


def enabled() -> bool:
    return _path is not None


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def task_of(task: asyncio.Future[Any] | None) -> int | None:
    """The number records give ``task``, for a wait to name the task it is for."""
    global _task_count  # noqa: PLW0603 - one numbering per process
    if _path is None or task is None:
        return None
    with _lock:
        number = _tasks.get(task)
        if number is None:
            _task_count += 1
            number = _tasks[task] = _task_count
    return number


def _current_task() -> int | None:
    try:
        return task_of(asyncio.current_task())
    except RuntimeError:
        return None


def _write(record: dict[str, object]) -> None:
    global _sink, _to_stderr  # noqa: PLW0603 - one sink per process
    line = (json.dumps(record, separators=(",", ":"), default=str) + "\n").encode()
    with _lock:
        if _sink is None and not _to_stderr:
            assert _path is not None
            try:
                # Unbuffered appends keep the lines of several processes whole.
                _sink = open(_path, "ab", buffering=0)  # noqa: SIM115 - process lifetime
            except OSError:
                _to_stderr = True
        with contextlib.suppress(OSError, ValueError):
            if _sink is not None:
                _sink.write(line)
            else:
                sys.stderr.write(f"{ENV} {line.decode()}")


def _on_collection(phase: str, info: dict[str, int]) -> None:
    """Note a collection for the next record to carry out.

    A collection can begin while this module holds its lock, so nothing here takes it or
    writes: the facts wait in a list until ``_record`` runs outside a collection."""
    global _collection_began  # noqa: PLW0603 - one collection runs at a time
    if phase == "start":
        _collection_began = now()
        return
    began = _collection_began
    took = now() - began
    if took >= _COLLECTION_THRESHOLD_NS:
        name = threading.current_thread().name
        wall = time.time_ns() - took
        _collections.append((began, took, wall, info["generation"], info["collected"], name))


def _record_collections() -> None:
    while _collections:
        try:
            began, took, wall, generation, collected, thread = _collections.pop(0)
        except IndexError:  # another thread carried the last one out
            return
        _write(
            {
                "t": began,
                "dur": took,
                "wall": wall,
                "pid": os.getpid(),
                "thread": thread,
                "kind": "collect",
                "name": "gc.collect",
                "generation": generation,
                "collected": collected,
            }
        )


def _record(
    kind: Literal["work", "wait", "mark", "blocked"],
    name: str,
    start_ns: int,
    duration_ns: int,
    detail: dict[str, object],
    *,
    loop: bool,
) -> None:
    _write(
        {
            "t": start_ns,
            "dur": duration_ns,
            "wall": time.time_ns() - duration_ns,
            "pid": os.getpid(),
            "thread": threading.current_thread().name,
            "task": _current_task(),
            "loop": loop,
            "kind": kind,
            "name": name,
            **detail,
        }
    )
    if _collections:
        _record_collections()


def now() -> int:
    """The clock every record uses, in nanoseconds.

    The performance counter counts from one origin for every process on a machine, and
    on Windows before Python 3.13 it is the only such clock finer than a timer tick.
    """
    return time.perf_counter_ns()


def mark(name: str, **detail: object) -> None:
    """Record an instant."""
    if _path is not None:
        _record("mark", name, now(), 0, detail, loop=_on_loop())


@contextlib.contextmanager
def work(name: str, **detail: object) -> Generator[dict[str, object]]:
    """Time synchronous code. The yielded mapping takes facts learned while it ran."""
    if _path is None:
        yield detail
        return
    started = now()
    try:
        yield detail
    finally:
        _record("work", name, started, now() - started, detail, loop=_on_loop())


@contextlib.contextmanager
def wait(name: str, **detail: object) -> Generator[dict[str, object]]:
    """Time code that awaits. The yielded mapping takes facts learned while it waited."""
    if _path is None:
        yield detail
        return
    started = now()
    try:
        yield detail
    finally:
        _record("wait", name, started, now() - started, detail, loop=True)


def finish_work(name: str, started_ns: int, **detail: object) -> None:
    """Record synchronous code that began at ``started_ns`` and has just ended."""
    if _path is not None:
        elapsed = now() - started_ns
        _record("work", name, started_ns, elapsed, detail, loop=_on_loop())


def finish_wait(name: str, started_ns: int, **detail: object) -> None:
    """Record awaiting code that began at ``started_ns`` and has just ended."""
    if _path is not None:
        _record("wait", name, started_ns, now() - started_ns, detail, loop=True)


def time_calls(target: object, method: str, name: str) -> None:
    """Record, from now on, every call of ``target.method`` as synchronous work.

    Each record carries the call's first positional argument as ``operation``. The
    method is replaced on that one object by a wrapper that passes every argument and
    the result through. Does nothing when timing is off.
    """
    if _path is None:
        return
    call = getattr(target, method)

    def timed(*args: Any, **arguments: Any) -> Any:
        with work(name, operation=args[0] if args else None):
            return call(*args, **arguments)

    setattr(target, method, timed)


def watch_loop() -> None:
    """Report, from now on, every time the running event loop wakes late.

    Does nothing when timing is off, outside an event loop, when the loop is already
    watched, or when ``DINKSTER_DISPATCH_TIMING_LOOP`` is ``0``. The watcher is one
    task that sleeps and reads the clock; it holds nothing the measured code uses.
    """
    if _path is None or os.environ.get(f"{ENV}_LOOP") == "0":
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if (known := _probes.get(id(loop))) is not None and not known.done():
        return

    async def probe() -> None:
        interval_ns = int(_PROBE_INTERVAL_SECONDS * 1e9)
        while True:
            asked = now()
            await asyncio.sleep(_PROBE_INTERVAL_SECONDS)
            late = now() - asked - interval_ns
            if _collections:
                _record_collections()
            if late >= _LAG_THRESHOLD_NS:
                _record("blocked", "event_loop", asked + interval_ns, late, {}, loop=True)

    _probes[id(loop)] = loop.create_task(probe(), name="dinkster-dispatch-timing-loop-watch")


if _path is not None:
    gc.callbacks.append(_on_collection)


__all__ = [
    "ENV",
    "enabled",
    "finish_wait",
    "finish_work",
    "mark",
    "now",
    "task_of",
    "time_calls",
    "wait",
    "watch_loop",
    "work",
]
