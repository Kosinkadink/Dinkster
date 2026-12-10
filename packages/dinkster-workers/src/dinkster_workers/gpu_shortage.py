"""A worker that is short of accelerator memory asks its engine for more.

A process that has created a CUDA context holds several hundred MiB of
device memory until it exits, whatever its allocator frees. The engine can
give that memory back only by stopping the process, so a worker whose own
and its peers' caches are already empty asks the engine to stop the other
idle workers; each one starts again on its next call. Starting a worker
again costs seconds, so a worker that says how much it lacks is answered
only when the stopped contexts could cover it.
"""

from __future__ import annotations

import sys
from collections.abc import Callable

Request = Callable[["int | None", float], int]

_request: Request | None = None


def cuda_initialized() -> bool:
    """Whether this process holds a CUDA context. Never imports torch."""
    torch = sys.modules.get("torch")
    try:
        return torch is not None and bool(torch.cuda.is_initialized())
    except Exception:  # noqa: BLE001 - a torch without CUDA support holds no context
        return False


def install(request: Request | None) -> Request | None:
    """Set this process's route to its engine and return the previous one."""
    global _request  # noqa: PLW0603 - one engine conversation serves the process
    previous, _request = _request, request
    return previous


def stop_idle_gpu_workers(short_bytes: int | None = None, timeout: float = 30.0) -> int:
    """Ask the engine to stop the other idle workers that hold a CUDA context.

    With ``short_bytes``, the device memory this worker still lacks, the
    engine stops them only when their contexts could cover it. Returns how
    many it stopped, 0 outside a worker or when the engine did not answer
    within ``timeout`` seconds. Blocks the calling thread, so it answers 0
    at once on the thread that serves the engine conversation.
    """
    request = _request
    return 0 if request is None else request(short_bytes, timeout)
